#!/usr/bin/env python3
"""Is the value head the weak part? Three numbers decide which fix applies.

At 512 visits every leaf the search touches is scored by the value head, and its
readout is `1x1 conv -> 1 channel -> mean over the board -> 32 -> 1`, i.e. the
board's spatial structure is averaged away before the only non-linearity that
sees it.  That is a plausible bottleneck, but "plausible" is not a reason to
change the architecture.  So measure three things on a held-out shard:

  MSE          mean squared error against the trainer's own value target, next to
               the `always 0.5` baseline it has to beat;
  AUC          how well V *orders* positions (win above loss), which is what the
               search actually needs; MSE charges for calibration it may not use;
  spread       the standard deviation of V across positions.  A head that outputs
               a near-constant value has no ordering power no matter its MSE.

They separate the three candidate causes:

  AUC low                          -> the readout cannot see enough: widen it
                                      (more channels before pooling, wider fc);
  AUC fine, MSE poor, spread low    -> calibration/scale: fix the loss form or
                                      temper V, do not touch the architecture;
  both average and still improving  -> under-trained: loss weight or its own LR.

Reading a shard costs nothing on a GPU and little on a CPU, so this runs against
the same corpora the model was trained on without renting anything.

    python training/probe_value_head.py --shard runs/.../gen_003/selfplay/shard_000.bin \
        --model runs/training/.../models/b10c128-....bin
"""
import argparse
import struct
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import train_resnet as T  # noqa: E402

ANCHOR = 0.5          # nopass: A = +0.5, the value the run trains at


def auc(scores, labels):
    """Rank-based AUC without scipy: P(score of a win > score of a loss)."""
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    wins = labels > 0.5
    losses = labels < 0.5
    nw, nl = int(wins.sum()), int(losses.sum())
    if not nw or not nl:
        return float("nan")
    # ties get the average rank, which is what the Mann-Whitney statistic wants
    return float((ranks[wins].sum() - nw * (nw + 1) / 2) / (nw * nl))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--shard", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=0,
                        help="only score the first N positions (0 = all)")
    args = parser.parse_args()

    data, version, ruleset = T._read_shard(args.shard)
    if args.limit:
        data = data[: args.limit]
    with args.model.open("rb") as handle:
        head = handle.read(28)
    _, channels, blocks, planes, globals_width = struct.unpack("<IIIII", head[8:])
    model = T.ResNet(channels, blocks, planes, ruleset, globals_width)
    model.use_score_head = True
    T.load_bin(model, args.model)
    model.eval().to(args.device)
    print(f"{args.model.name}: {blocks}x{channels} on {args.shard.name} "
          f"({len(data)} positions, {len(np.unique(data['game']))} games)")

    a_values = np.full(len(data), ANCHOR, dtype=np.float32)
    x, g, _ = T.make_inputs(data, planes, a_values, globals_width)
    win, tie = T.value_from_score(data, a_values)
    # The trainer's value label: decisive results move to 0/1, ties to 0.5.
    target = win * (1.0 - 0.5 * tie) + 0.5 * tie

    predicted = np.empty(len(data), dtype=np.float64)
    with torch.no_grad():
        for start in range(0, len(data), args.batch):
            stop = min(start + args.batch, len(data))
            out = model(x[start:stop].to(args.device), g[start:stop].to(args.device))
            # `forward` already squeezes the value to [B]; flatten in case a
            # future head keeps the trailing dim.
            predicted[start:stop] = out[1].detach().cpu().numpy().reshape(-1)

    mse = float(np.mean((predicted - target) ** 2))
    base_rate = float(np.mean(target))
    baseline = float(np.mean((base_rate - target) ** 2))
    decisive = tie < 0.5
    order = auc(predicted[decisive], target[decisive])
    print(f"  spread of V      {predicted.std():.3f}   (range {predicted.min():.3f}"
          f"..{predicted.max():.3f})")
    print(f"  MSE              {mse:.4f}   always-{base_rate:.2f} baseline {baseline:.4f}"
          f"   -> explains {100 * (1 - mse / baseline):.0f}% of the variance")
    print(f"  AUC (decisive)   {order:.3f}   over {int(decisive.sum())} positions")
    print(f"  ties             {float(tie.mean()):.1%}")
    print()
    if order != order:
        print("  no decisive positions: nothing to rank")
    elif order < 0.65:
        print("  verdict: the ordering itself is weak -> the readout cannot see"
              " enough.  Widen it (more channels before pooling, wider fc).")
    elif baseline and (1 - mse / baseline) < 0.30:
        print("  verdict: ordering is fine but the scale is off -> calibration,"
              " not capacity.  Fix the loss form or temper V.")
    else:
        print("  verdict: ordering and calibration are both usable -> the head is"
              " not obviously the bottleneck; look elsewhere or train it longer.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
