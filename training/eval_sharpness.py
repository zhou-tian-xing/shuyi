#!/usr/bin/env python3
"""Measure how sharp a model's raw policy is on real positions.

Why: a policy that puts 0.9 on one move is not explorable by self-play; games
collapse onto a few lines, the data loses diversity, and the next model sharpens
further.  Entropy of the *network* output (over legal moves) is the cheap number
that says whether that is happening, and it is comparable across architectures
because it is measured on the same positions.

    python training/eval_sharpness.py --data shard.bin --limit 3000 \
        --model a.bin --model-b b.bin ...

Prints, per model: mean entropy (nats), mean top-1 probability, and the share of
positions whose top-1 probability is above 0.8.  Also prints the same statistics
for the stored search targets, which is the distribution the model was asked to
imitate.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

import arch_nbtft  # noqa: E402
from train_model import load_shards, make_inputs, make_legal_mask  # noqa: E402

RULESET_CODES = {"classic": 0, "blocking": 1, "nopass": 2}


def stats(probs, legal, mask):
    """probs: [n,729] softmax over legal; legal: [n,729] bool mask."""
    p = probs.clamp_min(1e-9)
    ent = -(p * p.log()).sum(dim=1)
    top1 = p.max(dim=1).values
    return float(ent.mean()), float(top1.mean()), float((top1 > 0.8).float().mean())


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", action="append", required=True,
                        help="repeat for each model to compare")
    parser.add_argument("--data", required=True)
    parser.add_argument("--limit", type=int, default=3000)
    parser.add_argument("--a", type=float, default=0.5)
    parser.add_argument("--ruleset", default="nopass")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)

    data = load_shards([args.data], max_samples=args.limit,
                       ruleset=RULESET_CODES[args.ruleset])
    if len(data) == 0:
        raise SystemExit("no positions loaded")
    a_values = np.full(len(data), args.a, dtype=np.float32)
    legal = make_legal_mask(data, RULESET_CODES[args.ruleset])
    target = torch.from_numpy(data["policy"]).float()
    target = target * legal
    target = target / target.sum(dim=1, keepdim=True).clamp_min(1e-9)

    device = torch.device(args.device)
    t_ent, t_top1, t_sharp = stats(target, legal, None)
    print(f"data  {args.data}  {len(data)} positions  A={args.a}")
    print(f"{'model':>46s} {'entropy':>8s} {'top1':>7s} {'top1>0.8':>9s}")
    print(f"{'search targets':>46s} {t_ent:8.3f} {t_top1:7.3f} {t_sharp:9.3f}")
    for path in args.model:
        net = arch_nbtft.load_v5(path).to(device).eval()
        x, g, _ = make_inputs(data, net.stem_conv.in_channels, a_values,
                              net.stem_global.in_features, ruleset=RULESET_CODES[args.ruleset])
        ent_sum = top_sum = sharp_sum = 0.0
        count = 0
        with torch.no_grad():
            for start in range(0, len(x), 512):
                bx = x[start : start + 512].to(device)
                bg = g[start : start + 512].to(device)
                bm = legal[start : start + 512].to(device)
                logits = net(bx, bg)[0]
                logits = logits.masked_fill(~bm, -1e4)
                probs = F.softmax(logits, dim=1)
                e, t, s = stats(probs, bm, None)
                n = bx.shape[0]
                ent_sum += e * n
                top_sum += t * n
                sharp_sum += s * n
                count += n
        print(f"{Path(path).name:>46s} {ent_sum / count:8.3f} {top_sum / count:7.3f} "
              f"{sharp_sum / count:9.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
