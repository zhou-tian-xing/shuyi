#!/usr/bin/env python3
"""What is actually in a self-play shard, and how much of it is low value?

Each generation trains on exactly one shard (one pass, never reused), so the
question "should we drop part of it" is about rows *inside* one shard: decided
positions, forced moves, duplicated boards, the random first move.  This counts
them before anyone drops anything.

    python training/shard_stats.py --shard runs/.../gen_003/selfplay/shard_000.bin
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_resnet import load_shards  # noqa: E402

RULESET_CODES = {"classic": 0, "blocking": 1, "nopass": 2}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", required=True)
    parser.add_argument("--ruleset", default="nopass")
    args = parser.parse_args(argv)

    data = load_shards([args.shard], max_samples=10**9,
                       ruleset=RULESET_CODES[args.ruleset])
    n = len(data)
    print(f"{args.shard}\n  positions {n}  games {len(np.unique(data['game']))}  "
          f"positions/game {n / max(1, len(np.unique(data['game']))):.1f}")

    value = data["value"].astype(np.float64)
    root = data["rootValue"].astype(np.float64)
    print(f"  outcome value: mean {value.mean():.3f}  "
          f"share 0/1 {np.isin(value, [0.0, 1.0]).mean():.1%}")
    print(f"  search value (rootValue): mean |v-0.5| {np.abs(root - 0.5).mean():.3f}  "
          f"decided(|v-0.5|>0.4) {(np.abs(root - 0.5) > 0.4).mean():.1%}  "
          f">0.25 {(np.abs(root - 0.5) > 0.25).mean():.1%}")

    policy = data["policy"]
    support = (policy > 1e-6).sum(axis=1)
    entropy = -np.where(policy > 0, policy * np.log(np.maximum(policy, 1e-12)), 0).sum(axis=1)
    top1 = policy.max(axis=1)
    print(f"  policy: support mean {support.mean():.1f}  "
          f"forced(support<=1) {(support <= 1).mean():.1%}  "
          f"entropy mean {entropy.mean():.2f}  top1 mean {top1.mean():.3f}  "
          f"top1>0.9 {(top1 > 0.9).mean():.1%}")

    ply = data["ply"].astype(int)
    print(f"  ply: mean {ply.mean():.1f}  max {ply.max()}  "
          f"ply<2 {(ply < 2).mean():.1%}  ply>60 {(ply > 60).mean():.1%}")

    # 同一局面（board+hand+side）在分片里出现几次：自对弈的不同对局会走到同一个局面
    seen = Counter()
    for i in range(0, n, 4096):
        chunk = data[i : i + 4096]
        for board, hand, side in zip(chunk["board"], chunk["hand"], chunk["side"]):
            key = hashlib.blake2b(board.tobytes() + hand.tobytes() + bytes([int(side)]),
                                  digest_size=8).digest()
            seen[key] += 1
    total = sum(seen.values())
    dup = sum(count - 1 for count in seen.values() if count > 1)
    print(f"  duplicate positions: {dup} rows ({dup / max(1, total):.1%}), "
          f"{sum(1 for c in seen.values() if c > 1)} positions repeated")

    drop = np.abs(root - 0.5) > 0.4
    print(f"  if we dropped positions the search already called decided: {int(drop.sum())} rows "
          f"({drop.mean():.1%}) would go")
    return 0


if __name__ == "__main__":
    sys.exit(main())
