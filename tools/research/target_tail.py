#!/usr/bin/env python3
"""Where does the target mass actually sit?  Splits each row's policy into
"head" (moves with >= 1% probability) and "tail" (everything else), so the
support/entropy difference between two shards can be read as information vs
single-visit probes.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
from train_model import load_shards  # noqa: E402

RULESET_CODES = {"classic": 0, "blocking": 1, "nopass": 2}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", required=True)
    parser.add_argument("--limit", type=int, default=60000)
    parser.add_argument("--ruleset", default="nopass")
    args = parser.parse_args(argv)

    data = load_shards([args.shard], max_samples=args.limit, ruleset=RULESET_CODES[args.ruleset])
    pol = np.clip(data["policy"].astype(np.float64), 0.0, None)
    pol /= np.maximum(pol.sum(axis=1, keepdims=True), 1e-12)
    support = (pol > 1e-9).sum(axis=1)
    ent = -(pol * np.log(np.maximum(pol, 1e-12))).sum(axis=1)
    # A visit share of 1/800 = 0.00125; "probe" = one or two root visits.
    tiny = (pol > 1e-9) & (pol < 0.005)
    tail_mass = (pol * tiny).sum(axis=1)
    tail_moves = tiny.sum(axis=1)
    top1 = pol.max(axis=1)
    top5 = np.sort(pol, axis=1)[:, -5:].sum(axis=1)

    print(f"{Path(args.shard).name}  {len(pol)} rows")
    print(f"  support      {support.mean():7.1f}")
    print(f"  entropy      {ent.mean():7.3f} nats")
    print(f"  max_prob     {top1.mean():7.3f}")
    print(f"  top5 mass    {top5.mean():7.3f}")
    print(f"  moves <0.5%  {tail_moves.mean():7.1f}   carrying {100 * tail_mass.mean():.1f}% of mass")
    inside = np.sort(pol, axis=1)[:, -10:].sum(axis=1)
    print(f"  top10 mass   {inside.mean():7.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
