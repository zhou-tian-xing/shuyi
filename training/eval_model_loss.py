#!/usr/bin/env python3
"""Score a .bin model on a shard's positions: policy CE and value MSE.

Why this exists: the arena says how strong a model plays, but not whether the
network is a *better predictor* than another one.  When a bigger trunk stops
gaining Elo the question is "is it learning less from the same data?" -- and that
is answered by running both models over the same held-out positions.

    python training/eval_model_loss.py --model a.bin --data shard.bin --limit 4000
    python training/eval_model_loss.py --model a.bin --model-b b.bin --data shard.bin

Both models are read from their SHUYINN5 files (so folded BatchNorm is what gets
scored), and the loss is the same policy cross-entropy / value MSE the trainer
reports, without the score/ownership terms.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import arch_nbtft  # noqa: E402
from train_model import input_batch, load_shards, make_inputs, make_legal_mask  # noqa: E402

RULESET_CODES = {"classic": 0, "blocking": 1, "nopass": 2}


def load_model(path, device):
    net = arch_nbtft.load_v5(str(path))
    net = net.to(device).eval()
    return net


def score(net, x, g, policy, value, legal, device, batch=512):
    total_policy = 0.0
    total_value = 0.0
    top1 = 0
    top5 = 0
    count = 0
    with torch.no_grad():
        for start in range(0, len(x), batch):
            bx = input_batch(x[:, :net.stem_conv.in_channels], slice(start, start + batch), device, g.shape[1])
            bg = g[start : start + batch].to(device)
            bp = policy[start : start + batch].to(device)
            bv = value[start : start + batch].to(device)
            bm = legal[start : start + batch].to(device)
            logits, val, _ = net(bx, bg)[:3]
            logits = logits.masked_fill(~bm, -1e4)
            logp = torch.log_softmax(logits, dim=1)
            nll = -(bp * logp).sum(dim=1)
            total_policy += float(nll.sum())
            total_value += float(((val - bv) ** 2).sum())
            top = torch.topk(logits, 5, dim=1).indices
            target = bp.argmax(dim=1)
            top1 += int((top[:, 0] == target).sum())
            top5 += int((top == target[:, None]).any(dim=1).sum())
            count += int(bx.shape[0])
    return {
        "positions": count,
        "policy_ce": total_policy / max(1, count),
        "value_mse": total_value / max(1, count),
        "top1": top1 / max(1, count),
        "top5": top5 / max(1, count),
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-b", default="")
    parser.add_argument("--data", required=True)
    parser.add_argument("--limit", type=int, default=0, help="0 = every position")
    parser.add_argument("--a", type=float, default=0.5)
    parser.add_argument("--ruleset", default="nopass")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)

    data = load_shards([args.data], max_samples=args.limit or 10**9,
                       ruleset=RULESET_CODES[args.ruleset])
    if len(data) == 0:
        raise SystemExit("no positions loaded")
    a_values = np.full(len(data), args.a, dtype=np.float32)
    policy = torch.from_numpy(data["policy"]).float()
    value = torch.from_numpy(data["value"]).float()
    legal = make_legal_mask(data, RULESET_CODES[args.ruleset])
    if policy.shape[1] != arch_nbtft.POLICY:
        raise SystemExit(f"policy width {policy.shape[1]} != {arch_nbtft.POLICY}")

    device = torch.device(args.device)
    print(f"data   {args.data}  {len(data)} positions  A={args.a}")
    print(f"{'model':>44s} {'policy_ce':>10s} {'value_mse':>10s} {'top1':>7s} {'top5':>7s}")
    for path in [args.model] + ([args.model_b] if args.model_b else []):
        net = load_model(path, device)
        x, g, _ = make_inputs(data, net.stem_conv.in_channels, a_values,
                              net.stem_global.in_features, packed=True,
                              ruleset=RULESET_CODES[args.ruleset])
        result = score(net, x, g, policy, value, legal, device)
        print(f"{Path(path).name:>44s} {result['policy_ce']:10.4f} {result['value_mse']:10.5f} "
              f"{result['top1']:7.4f} {result['top5']:7.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
