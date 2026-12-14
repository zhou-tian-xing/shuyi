#!/usr/bin/env python3
"""Pure-Python checks on the pattern encoding (no torch, no C++).

These are the properties the codebook design depends on: 177,100 rows, arm
canonicalisation that survives the eight symmetries of the square, and the
combinadic rank being a bijection over sorted arm multisets.
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shuyi_nnue import patterns  # noqa: E402


def test_sizes() -> None:
    assert patterns.STATES == 20 and patterns.ARMS == 4
    assert patterns.ARM_MULTISETS == 8855
    assert patterns.CODEBOOK_SIZE == 177100
    # C(23, 4) with the table the encoder uses.
    assert patterns.BINOM[23, 4] == 8855


def test_rank_is_bijective() -> None:
    seen = set()
    for multiset in itertools.combinations_with_replacement(range(20), 4):
        rank = int(sum(patterns.BINOM[multiset[k] + k, k + 1] for k in range(4)))
        assert 0 <= rank < patterns.ARM_MULTISETS
        seen.add(rank)
    assert len(seen) == patterns.ARM_MULTISETS


def test_indices_in_range() -> None:
    rng = np.random.default_rng(7)
    boards = rng.integers(-9, 10, size=(64, 81)).astype(np.int8)
    boards[rng.random((64, 81)) < 0.5] = 0
    indices = patterns.cross_indices(boards)
    assert indices.shape == (64, 81)
    assert indices.min() >= 0 and indices.max() < patterns.CODEBOOK_SIZE


def test_symmetry() -> None:
    rng = np.random.default_rng(11)
    board = rng.integers(-9, 10, size=81).astype(np.int8)
    board[rng.random(81) < 0.5] = 0
    flat = board.reshape(9, 9)
    rotated = np.rot90(flat, 1).reshape(-1)
    mirrored = np.fliplr(flat).reshape(-1)
    base = patterns.cross_indices(board[None, :])[0]
    rot = patterns.cross_indices(rotated[None, :])[0]
    mir = patterns.cross_indices(mirrored[None, :])[0]
    # np.rot90 sends the stone at (x, y) to (x' = y, y' = 8 - x), and np.fliplr
    # sends it to (x' = 8 - x, y).  Both are symmetries of the cross, so the
    # canonical index must not notice.
    for y in range(9):
        for x in range(9):
            assert base[y * 9 + x] == rot[(8 - x) * 9 + y]
            assert base[y * 9 + x] == mir[y * 9 + (8 - x)]


def test_cross_cells() -> None:
    assert patterns.cross_cells(40) == [40, 49, 31, 39, 41]
    assert patterns.cross_cells(0) == [0, 9, 1]
    assert len(patterns.cross_cells(4)) == 4


def test_arm_multiset_table_inverts_rank() -> None:
    table = patterns.arm_multiset_table()
    assert table.shape == (patterns.ARM_MULTISETS, patterns.ARMS)
    for rank in range(patterns.ARM_MULTISETS):
        arms = sorted(int(v) for v in table[rank])
        assert list(table[rank]) == arms
        rebuilt = int(sum(patterns.BINOM[arms[k] + k, k + 1] for k in range(4)))
        assert rebuilt == rank


def test_center_and_arm_encoding() -> None:
    # A red 9 at the centre and nothing else: the centre's own cross is
    # (red 9, 4 empty arms).
    board = np.zeros(81, dtype=np.int8)
    board[40] = 9
    index = patterns.cross_indices(board[None, :])[0, 40]
    arms = [0, 0, 0, 0]
    expected = 9 * patterns.ARM_MULTISETS + int(
        sum(patterns.BINOM[arms[k] + k, k + 1] for k in range(4))
    )
    assert index == expected
    # A corner cell carries two off-board arms.
    corner = patterns.cross_indices(board[None, :])[0, 0]
    arms = [0, 0, patterns.OFF_BOARD, patterns.OFF_BOARD]
    expected = int(sum(patterns.BINOM[arms[k] + k, k + 1] for k in range(4)))
    assert corner == expected


def main() -> int:
    failures = 0
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_") or not callable(fn):
            continue
        try:
            fn()
            print(f"{name:36s} ok")
        except AssertionError as exc:  # noqa: PERF203 - a test script
            failures += 1
            print(f"{name:36s} FAILED: {exc}")
    print(f"\n{failures} failures")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
