"""The rules, again, in Python -- for building corpus and for labels.

This is a second implementation of `core/src/position.cpp` and exists only to
generate positions and to compute the final score of a finished game; nothing in
the engine depends on it.  The C++ board is the one that is tested against the
reference rules (`tests/test_board.cpp`).

Scoring: for every cell, `sgn(max red number in the cross - max black number in
the cross)`.  Placement (nopass / blocking): number n may not go next to an
enemy stone of number >= n.  Classic has no placement restriction.
"""

from __future__ import annotations

import numpy as np

BOARD_SIZE = 9
CELLS = 81
TOTAL_STONES = 54


def _neighbor_max(field: np.ndarray) -> np.ndarray:
    """Max of `field` over the four orthogonal neighbours only (self excluded)."""
    out = np.zeros_like(field)
    out[1:, :] = np.maximum(out[1:, :], field[:-1, :])
    out[:-1, :] = np.maximum(out[:-1, :], field[1:, :])
    out[:, 1:] = np.maximum(out[:, 1:], field[:, :-1])
    out[:, :-1] = np.maximum(out[:, :-1], field[:, 1:])
    return out


def _cross_max(field: np.ndarray) -> np.ndarray:
    """Max of `field` over the cross neighbourhood (self + 4 orthogonal)."""
    return np.maximum(field, _neighbor_max(field))


class Board:
    __slots__ = ("stones", "remaining", "side", "ply", "passes", "ruleset")

    def __init__(self, ruleset: str = "nopass", stones: np.ndarray | None = None):
        self.stones = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8) if stones is None else stones.copy()
        self.remaining = np.full((2, 10), 3, dtype=np.int8)
        self.remaining[:, 0] = 0
        self.side = 0
        self.ply = 0
        self.passes = 0
        self.ruleset = ruleset
        if stones is not None:
            self._rebuild_hands()

    def _rebuild_hands(self) -> None:
        self.remaining[:] = 3
        self.remaining[:, 0] = 0
        for v in range(1, 10):
            self.remaining[0, v] -= int((self.stones == v).sum())
            self.remaining[1, v] -= int((self.stones == -v).sum())

    def clone(self) -> "Board":
        other = Board.__new__(Board)
        other.stones = self.stones.copy()
        other.remaining = self.remaining.copy()
        other.side = self.side
        other.ply = self.ply
        other.passes = self.passes
        other.ruleset = self.ruleset
        return other

    @property
    def flat(self) -> np.ndarray:
        return self.stones.reshape(CELLS)

    def raw_score(self) -> int:
        red = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int16)
        black = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int16)
        for v in range(1, 10):
            red[self.stones == v] = v
            black[self.stones == -v] = v
        rmax = _cross_max(red)
        bmax = _cross_max(black)
        return int((np.sign(rmax - bmax)).sum())

    def blocking_reach(self) -> np.ndarray:
        """(9,9) largest *enemy* number adjacent to each cell, for the side to move."""
        enemy_sign = 1 if self.side == 1 else -1  # enemy stones have this sign
        field = np.where(self.stones * enemy_sign > 0, np.abs(self.stones), 0).astype(np.int16)
        return _neighbor_max(field)

    def legal_mask(self) -> np.ndarray:
        """(81, 9) bool over (cell, number-1)."""
        mask = (self.stones.reshape(CELLS) == 0)[:, None] & (self.remaining[self.side, 1:] > 0)[None, :]
        if self.ruleset != "classic":
            reach = self.blocking_reach().reshape(CELLS)
            numbers = np.arange(1, 10)[None, :]
            mask = mask & (numbers > reach[:, None])
        return mask

    def has_placement(self) -> bool:
        return bool(self.legal_mask().any())

    def game_over(self) -> bool:
        if self.ply >= TOTAL_STONES:
            return True
        if self.ruleset == "nopass":
            return not self.has_placement()
        if self.ruleset == "blocking":
            return self.passes >= 2
        return False

    def legal_moves(self) -> list[tuple[int, int]]:
        mask = self.legal_mask()
        cells, numbers = np.nonzero(mask)
        return [(int(c), int(n) + 1) for c, n in zip(cells, numbers)]

    def play(self, cell: int, number: int) -> bool:
        if self.stones.reshape(-1)[cell] != 0:
            return False
        if self.remaining[self.side, number] <= 0:
            return False
        if self.ruleset != "classic":
            if number <= int(self.blocking_reach().reshape(-1)[cell]):
                return False
        self.stones.reshape(-1)[cell] = number if self.side == 0 else -number
        self.remaining[self.side, number] -= 1
        self.side ^= 1
        self.ply += 1
        return True

    def pass_turn(self) -> None:
        self.side ^= 1
        self.ply += 1
        self.passes += 1

    def terminal_total(self, a_value: float) -> float:
        return float(self.raw_score()) + a_value


def raw_scores(boards: np.ndarray) -> np.ndarray:
    """(N, 81) int8 stones -> (N,) int16 raw score P, vectorised over the batch."""
    b = np.asarray(boards).reshape(-1, BOARD_SIZE, BOARD_SIZE).astype(np.int16)
    red = np.where(b > 0, b, 0).astype(np.int16)
    black = np.where(b < 0, -b, 0).astype(np.int16)

    def cross_max(field: np.ndarray) -> np.ndarray:
        out = field.copy()
        out[:, 1:, :] = np.maximum(out[:, 1:, :], field[:, :-1, :])
        out[:, :-1, :] = np.maximum(out[:, :-1, :], field[:, 1:, :])
        out[:, :, 1:] = np.maximum(out[:, :, 1:], field[:, :, :-1])
        out[:, :, :-1] = np.maximum(out[:, :, :-1], field[:, :, 1:])
        return out

    return (np.sign(cross_max(red) - cross_max(black)).sum(axis=(1, 2))).astype(np.int16)


def legal_masks(boards: np.ndarray, sides: np.ndarray, ruleset: str = "nopass") -> np.ndarray:
    """(N, 81, 9) bool: which (cell, number) each position's side to move may play."""
    b = np.asarray(boards).reshape(-1, BOARD_SIZE, BOARD_SIZE).astype(np.int16)
    n = b.shape[0]
    empty = b.reshape(n, CELLS) == 0
    # Remaining hand: three of each number, minus what that side already placed.
    side_sign = np.where(np.asarray(sides) == 0, 1, -1).astype(np.int16)[:, None, None]
    own = np.clip(b * side_sign, 0, 9).reshape(n, CELLS)
    counts = np.zeros((n, 10), dtype=np.int16)
    for number in range(1, 10):
        counts[:, number] = (own == number).sum(axis=1)
    remaining = (3 - counts)[:, 1:10]  # (n, 9)
    mask = empty[:, :, None] & (remaining[:, None, :] > 0)
    if ruleset != "classic":
        enemy = np.where(b * side_sign < 0, -b * side_sign, 0).astype(np.int16)
        reach = np.zeros((n, CELLS), dtype=np.int16)
        field = enemy.reshape(n, BOARD_SIZE, BOARD_SIZE)
        out = np.zeros_like(field)
        out[:, 1:, :] = np.maximum(out[:, 1:, :], field[:, :-1, :])
        out[:, :-1, :] = np.maximum(out[:, :-1, :], field[:, 1:, :])
        out[:, :, 1:] = np.maximum(out[:, :, 1:], field[:, :, :-1])
        out[:, :, :-1] = np.maximum(out[:, :, :-1], field[:, :, 1:])
        reach = out.reshape(n, CELLS)
        numbers = np.arange(1, 10)[None, None, :]
        mask = mask & (numbers > reach[:, :, None])
    return mask


def random_game(rng: np.random.Generator, ruleset: str = "nopass", plies: int = 54) -> list[Board]:
    """A random legal game; returns the list of positions *before* each move."""
    board = Board(ruleset)
    positions = []
    while not board.game_over() and board.ply < plies:
        positions.append(board.clone())
        if not board.has_placement():
            board.pass_turn()
            continue
        moves = board.legal_moves()
        cell, number = moves[int(rng.integers(len(moves)))]
        board.play(cell, number)
    positions.append(board.clone())
    return positions
