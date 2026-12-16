#!/usr/bin/env python3
"""Policy-target shape as a function of ply, for one shard.

Used to test whether tree reuse dilutes targets: with no reuse every ply is a
fresh search, so entropy/support should be flat in ply; with reuse the later
plies carry inherited visit mass, so they should fatten.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
from train_model import load_shards  # noqa: E402

RULESET_CODES = {"classic": 0, "blocking": 1, "nopass": 2}
BUCKETS = [(0, 2), (2, 5), (5, 10), (10, 20), (20, 30), (30, 50), (50, 999)]


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", required=True)
    parser.add_argument("--ruleset", default="nopass")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args(argv)

    data = load_shards([args.shard], max_samples=args.limit or 10 ** 9,
                       ruleset=RULESET_CODES[args.ruleset])
    pol = data["policy"].astype(np.float64)
    pol = np.clip(pol, 0.0, None)
    pol /= np.maximum(pol.sum(axis=1, keepdims=True), 1e-12)
    ent = -(pol * np.log(np.maximum(pol, 1e-12))).sum(axis=1)
    support = (pol > 1e-9).sum(axis=1)
    top1 = pol.max(axis=1)
    ply = data["ply"].astype(np.int32)

    print(f"{Path(args.shard).name}  {len(data)} rows  {len(np.unique(data['game']))} games")
    print(f"{'ply':>10s} {'rows':>7s} {'entropy':>8s} {'support':>8s} {'top1':>7s}")
    for lo, hi in BUCKETS:
        m = (ply >= lo) & (ply < hi)
        if not m.any():
            continue
        print(f"{f'{lo}-{hi - 1}':>10s} {int(m.sum()):7d} {ent[m].mean():8.3f} "
              f"{support[m].mean():8.1f} {top1[m].mean():7.3f}")
    print(f"{'ALL':>10s} {len(pol):7d} {ent.mean():8.3f} {support.mean():8.1f} {top1.mean():7.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
