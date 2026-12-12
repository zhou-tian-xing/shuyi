#!/usr/bin/env python3
"""How much of a multi-shard replay is *new* board, and how much is the same board again?

The 2026-12-09 arm trains on gen_001+gen_002+gen_003 at once.  That looks like 636k
positions, but self-play restarts from the same opening distribution every generation,
so the same board can appear in two generations.  If the overlap is large, "3x data"
is really "2x data", and the arm understates how much fresh positions would help.

Positions are matched by the board (81 cells) plus the hand, which in this rule set is
all the state a policy/value target depends on.

    python training/replay_overlap.py --shard a.bin b.bin c.bin
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_resnet import _read_shard  # noqa: E402


def board_keys(data):
    """One hashable key per position: 81 cells, the hand, and whose turn it is."""
    cells = np.ascontiguousarray(data["board"]).reshape(len(data), -1)
    keys = cells.astype(np.uint8).tobytes()
    stride = cells.shape[1]
    return [keys[i * stride:(i + 1) * stride] for i in range(len(data))]


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", nargs="+", required=True)
    args = parser.parse_args(argv)

    seen = {}
    per = []
    for path in args.shard:
        data, _version, _ruleset = _read_shard(path)
        keys = board_keys(data)
        own = len(set(keys))
        fresh = sum(1 for k in set(keys) if k not in seen)
        per.append((path, len(data), own, fresh))
        for k in keys:
            seen[k] = seen.get(k, 0) + 1

    total_rows = sum(row[1] for row in per)
    print(f"{'shard':<52}{'rows':>9}{'unique':>9}{'new':>9}")
    for path, rows, own, fresh in per:
        print(f"{Path(path).parent.parent.name + '/' + Path(path).name:<52}"
              f"{rows:>9}{own:>9}{fresh:>9}")
    union = len(seen)
    print(f"\nunion rows {total_rows}  distinct boards {union} "
          f"({union / total_rows:.1%} of rows)  cross-shard duplicates "
          f"{total_rows - union} ({(total_rows - union) / total_rows:.1%})")
    for path, rows, own, fresh in per:
        print(f"  {Path(path).parent.parent.name}: {fresh} boards appear here for the "
              f"first time ({fresh / max(1, rows):.1%} of its rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
