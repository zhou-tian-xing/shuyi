"""Encode shuyi positions into KataGo's tensor layout.

The vendored model is game-agnostic: it only needs 22 bit planes and 19 global
values, with plane 0 acting as the on-board mask (metrics_pytorch derives its
mask from `binaryInputNCHW[:, 0]`, so plane 0 must be exactly 1 on every cell).
The semantics of the other planes are ours; they only have to agree between the
data writer and the inference engine.

Plane layout
    0        on board (always 1) -- also the policy/value mask
    1        side to move is Red
    2..10    mover's stone numbered 1..9
    11..19   opponent's stone numbered 1..9
    20       empty cell
    21       constant 1 (bias plane)

Global layout
    0        A (komi-like offset, points) / 10
    1..9     mover's remaining count of number n / 3
    10..18   opponent's remaining count of number n / 3

Deliberately absent: move history, ply, current margin.  They are easy to add by
swapping a plane, but each one has to be added on the engine side too, so they
wait until the port is otherwise green.
"""
import numpy as np

from . import spec

PLANE_ON_BOARD = 0
PLANE_SIDE_RED = 1
PLANE_MOVER_BASE = 2
PLANE_OPPONENT_BASE = 11
PLANE_EMPTY = 20
PLANE_BIAS = 21

DOWNSTREAM_VALUE_SCALE = 10.0
HAND_SCALE = 3.0


def encode(side, board, hand, a):
    """Build the network inputs for a batch of positions.

    side   [N]    int, 0 = Red to move
    board  [N,81] int8, +n = Red stone n, -n = Black stone n
    hand   [N,18] int, index side*9 + (n-1) holds the remaining count of number n
    a      scalar or [N] float, the komi-like offset (our A)

    Returns (planes [N,22,81] float32, globals [N,19] float32).
    """
    side = np.asarray(side, dtype=np.int64).reshape(-1)
    board = np.asarray(board, dtype=np.int64).reshape(len(side), spec.NUM_CELLS)
    hand = np.asarray(hand, dtype=np.int64).reshape(len(side), 18)
    a = np.broadcast_to(np.asarray(a, dtype=np.float32).reshape(-1) if np.ndim(a) else
                        np.float32(a), (len(side),)).astype(np.float32)

    n = len(side)
    planes = np.zeros((n, spec.NUM_BIN_FEATURES, spec.NUM_CELLS), dtype=np.float32)
    planes[:, PLANE_ON_BOARD, :] = 1.0
    planes[:, PLANE_BIAS, :] = 1.0
    planes[:, PLANE_SIDE_RED, :] = (side == 0)[:, None]

    red = np.maximum(board, 0)
    black = np.maximum(-board, 0)
    mine = np.where((side == 0)[:, None], red, black)
    theirs = np.where((side == 0)[:, None], black, red)
    for number in range(1, spec.NUMBERS + 1):
        planes[:, PLANE_MOVER_BASE + number - 1, :] = (mine == number)
        planes[:, PLANE_OPPONENT_BASE + number - 1, :] = (theirs == number)
    planes[:, PLANE_EMPTY, :] = (board == 0)

    g = np.zeros((n, spec.NUM_GLOBAL_FEATURES), dtype=np.float32)
    g[:, 0] = a / DOWNSTREAM_VALUE_SCALE
    own = hand[:, :9]
    opp = hand[:, 9:]
    g[:, 1:10] = own / HAND_SCALE
    g[:, 10:19] = opp / HAND_SCALE
    return planes, g


def pack_planes(planes):
    """[N,22,81] float32 -> [N,22,11] uint8, the on-disk packing KataGo unpacks."""
    bits = (planes > 0.5).astype(np.uint8)
    return np.packbits(bits, axis=2)


def unpack_planes(packed, pos_len=spec.POS_LEN):
    """Inverse of pack_planes; mirrors data_processing_pytorch.load_npz_file."""
    bits = np.unpackbits(packed.astype(np.uint8), axis=2)[:, :, :pos_len * pos_len]
    return bits.reshape(bits.shape[0], bits.shape[1], pos_len, pos_len).astype(np.float32)
