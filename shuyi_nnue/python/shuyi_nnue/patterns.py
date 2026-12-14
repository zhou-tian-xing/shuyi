"""Pattern encoding, the Python half of `include/shuyi_nnue/pattern.h`.

Keep the two in lockstep: the model file stores codebook *indices*, so a
different encoding on either side does not fail loudly -- it silently evaluates
the wrong patterns.  `tests/test_patterns.py` pins the counting properties and
`tests/test_parity.py` compares indices produced by the C++ tool with the ones
produced here, on real positions.
"""

from __future__ import annotations

import numpy as np

BOARD_SIZE = 9
CELLS = BOARD_SIZE * BOARD_SIZE
OFF_BOARD = 19
STATES = 20
ARMS = 4
# Sorted multisets of 4 arm slots drawn from 20 states: C(23, 4).
ARM_MULTISETS = 8855
CODEBOOK_SIZE = STATES * ARM_MULTISETS


def _binom_table(n_max: int = 24, k_max: int = 5) -> np.ndarray:
    table = np.zeros((n_max, k_max), dtype=np.int32)
    for n in range(n_max):
        table[n, 0] = 1
        for k in range(1, k_max):
            table[n, k] = table[n - 1, k - 1] + table[n - 1, k] if n >= 1 else 0
    return table


BINOM = _binom_table()


def _build_arm_cells() -> np.ndarray:
    """arm[cells, 4] -> neighbour cell index, or -1 when off the board.

    The order matches `pattern::crossCells`: the cell itself is not an arm.
    """
    arm = np.full((CELLS, ARMS), -1, dtype=np.int32)
    for y in range(BOARD_SIZE):
        for x in range(BOARD_SIZE):
            c = y * BOARD_SIZE + x
            k = 0
            if y + 1 < BOARD_SIZE:
                arm[c, k] = c + BOARD_SIZE
                k += 1
            if y > 0:
                arm[c, k] = c - BOARD_SIZE
                k += 1
            if x > 0:
                arm[c, k] = c - 1
                k += 1
            if x + 1 < BOARD_SIZE:
                arm[c, k] = c + 1
                k += 1
    return arm


ARM_CELLS = _build_arm_cells()


def group_of(cell: int) -> int:
    return ((cell // BOARD_SIZE) // 3) * 3 + ((cell % BOARD_SIZE) // 3)


CELL_GROUP = np.array([group_of(c) for c in range(CELLS)], dtype=np.int32)


def encode_slot(values: np.ndarray) -> np.ndarray:
    """Board stone values (-9..9) to slot values (0..19), vectorised."""
    values = np.asarray(values)
    return np.where(values > 0, values, np.where(values < 0, 9 - values, 0)).astype(np.int32)


def cross_indices(boards: np.ndarray) -> np.ndarray:
    """Codebook index of every cell, for a batch of boards.

    `boards` is (N, 81) int8 in the engine's stone encoding (+n red, -n black).
    Returns (N, 81) int32 in [0, CODEBOOK_SIZE).
    """
    boards = np.asarray(boards, dtype=np.int32)
    if boards.ndim == 1:
        boards = boards[None, :]
    n = boards.shape[0]
    center = encode_slot(boards)
    arms = np.full((n, CELLS, ARMS), OFF_BOARD, dtype=np.int32)
    for k in range(ARMS):
        target = ARM_CELLS[:, k]
        valid = target >= 0
        values = encode_slot(boards[:, np.clip(target, 0, None)])
        arms[:, valid, k] = values[:, valid]
    arms.sort(axis=-1)
    w = arms + np.arange(ARMS, dtype=np.int32)
    rank = np.zeros((n, CELLS), dtype=np.int32)
    for k in range(ARMS):
        rank += BINOM[w[..., k], k + 1]
    return center * ARM_MULTISETS + rank


def cross_cells(cell: int) -> list[int]:
    """Cells whose cross contains `cell` (same order as `pattern::crossCells`)."""
    x, y = cell % BOARD_SIZE, cell // BOARD_SIZE
    out = [cell]
    if y + 1 < BOARD_SIZE:
        out.append(cell + BOARD_SIZE)
    if y > 0:
        out.append(cell - BOARD_SIZE)
    if x > 0:
        out.append(cell - 1)
    if x + 1 < BOARD_SIZE:
        out.append(cell + 1)
    return out


def cross_index(board: np.ndarray, cell: int) -> int:
    return int(cross_indices(np.asarray(board, dtype=np.int8)[None, :])[0, cell])


def arm_multiset_table() -> np.ndarray:
    """Inverse of the arm rank: table[rank] is the sorted four-slot multiset.

    The pattern index keeps only the multiset, so a network that produces the
    codebook from the raw pattern (`CrossMapping` in model.py) needs to decode
    an index back into the five slots before it can embed them.
    """
    table = np.zeros((ARM_MULTISETS, ARMS), dtype=np.int32)
    for a in range(STATES):
        for b in range(a, STATES):
            for c in range(b, STATES):
                for d in range(c, STATES):
                    rank = int(BINOM[a, 1] + BINOM[b + 1, 2] + BINOM[c + 2, 3]
                               + BINOM[d + 3, 4])
                    table[rank] = (a, b, c, d)
    return table

