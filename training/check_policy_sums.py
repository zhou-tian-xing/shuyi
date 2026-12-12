#!/usr/bin/env python3
"""Check that every policy row in a shard is a normalised distribution.

The self-play writer divides visits by the total; after tree reuse the numerator is
"visits added this move" and the denominator must be the sum of exactly those.  If the
two ever disagree the trainer would quietly learn from rows that sum to 0.6 or 1.3, and
the only visible symptom is a policy cross-entropy that is off by log(1/sum).

    python training/check_policy_sums.py --shard runs/.../shard_000.bin
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_resnet import _read_shard  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", required=True)
    parser.add_argument("--tol", type=float, default=2e-3)
    args = parser.parse_args(argv)
    data, _version, _ruleset = _read_shard(args.shard)
    sums = data["policy"].astype(np.float64).sum(axis=1)
    bad = int((np.abs(sums - 1.0) > args.tol).sum())
    print(f"{args.shard}: rows {len(sums)}  sum min {sums.min():.6f}  "
          f"mean {sums.mean():.6f}  max {sums.max():.6f}  off-by-tol {bad}")
    if bad:
        worst = np.argsort(-np.abs(sums - 1.0))[:5]
        for i in worst:
            print(f"  row {int(i)}: sum {sums[i]:.6f} ply {int(data['ply'][i])}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
