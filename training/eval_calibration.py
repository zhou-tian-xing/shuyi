#!/usr/bin/env python3
"""Is the policy sharp *and* right, or just sharp?  Calibration against the search.

Entropy alone says nothing: a model that puts 0.9 where the search also puts 0.9
is exactly what we want, and one that puts 0.9 where the search is flat is the
failure mode (confidently wrong).  This compares, per position, the model's top-1
probability with the search target's top-1 probability, bucketed by how confident
the search itself was:

    bucket (search top1)   count   mean target   mean model   agree   confident-wrong

A model that is "sharp in the wrong place" shows a high `mean model` in the low
search-confidence buckets and a low `agree`; a well-calibrated one tracks the
target and agrees almost always where the search is sure.

    python training/eval_calibration.py --data shard.bin --limit 4000 \
        --model parent.bin --model-b child.bin

`agree` = model argmax == search argmax over legal moves.
`confident-wrong` = model top1 > 0.7 while the argmax disagrees with the search.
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
BUCKETS = [(0.0, 0.35), (0.35, 0.5), (0.5, 0.65), (0.65, 0.8), (0.8, 1.01)]


def report(name, model_top1, model_arg, target_top1, target_arg):
    print(f"\n{name}")
    print(f"{'search top1':>14s} {'count':>7s} {'target':>8s} {'model':>8s} "
          f"{'agree':>7s} {'conf-wrong':>11s}")
    for low, high in BUCKETS:
        mask = (target_top1 >= low) & (target_top1 < high)
        count = int(mask.sum())
        if count == 0:
            continue
        agree = float((model_arg[mask] == target_arg[mask]).float().mean())
        wrong = float(((model_top1[mask] > 0.7) & (model_arg[mask] != target_arg[mask]))
                      .float().mean())
        print(f"{f'[{low:.2f},{high:.2f})':>14s} {count:7d} {float(target_top1[mask].mean()):8.3f} "
              f"{float(model_top1[mask].mean()):8.3f} {agree:7.3f} {wrong:11.3f}")
    print(f"{'all':>14s} {len(target_top1):7d} {float(target_top1.mean()):8.3f} "
          f"{float(model_top1.mean()):8.3f} "
          f"{float((model_arg == target_arg).float().mean()):7.3f} "
          f"{float(((model_top1 > 0.7) & (model_arg != target_arg)).float().mean()):11.3f}")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", action="append", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--limit", type=int, default=4000)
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
    target = torch.from_numpy(data["policy"]).float() * legal
    target = target / target.sum(dim=1, keepdim=True).clamp_min(1e-9)
    target_top1 = target.max(dim=1).values
    target_arg = target.argmax(dim=1)
    print(f"data {args.data}  {len(data)} positions  A={args.a}")

    device = torch.device(args.device)
    for path in args.model:
        net = arch_nbtft.load_v5(path).to(device).eval()
        x, g, _ = make_inputs(data, net.stem_conv.in_channels, a_values,
                              net.stem_global.in_features, ruleset=RULESET_CODES[args.ruleset])
        top1 = []
        arg = []
        with torch.no_grad():
            for start in range(0, len(x), 512):
                bx = x[start : start + 512].to(device)
                bg = g[start : start + 512].to(device)
                bm = legal[start : start + 512].to(device)
                logits = net(bx, bg)[0].masked_fill(~bm, -1e4)
                probs = F.softmax(logits, dim=1)
                top1.append(probs.max(dim=1).values.cpu())
                arg.append(probs.argmax(dim=1).cpu())
        report(Path(path).name, torch.cat(top1), torch.cat(arg), target_top1, target_arg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
