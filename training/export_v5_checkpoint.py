#!/usr/bin/env python3
"""Export a v5 training checkpoint (.pt) to a SHUYINN5 model file.

The trainer only exports after its epoch loop, and its `--resume` path checks
the shape against *this* invocation's flags (including the global-feature width,
which depends on --a-cond), so stopping a run early and shipping what it has is
awkward there.  This does the one thing that is needed: read the saved weights,
fold the BatchNorms like save_v5 always does, and write the file.

    python training/export_v5_checkpoint.py --checkpoint gen_000/candidate_last.pt \
        --out gen_000/models/name.bin --channels 336 --mid 168 --heads 8 \
        --trunk nbt2,nbt2,nbt2,tf,nbt2,nbt2,nbt2,tf,nbt2,nbt2,nbt2,tf

The checkpoint keeps the epoch index it was saved at (0-based), which is printed
so the name's step count can be derived from the real number of epochs.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import arch_nbtft  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--channels", type=int, default=arch_nbtft.CHANNELS)
    parser.add_argument("--mid", type=int, default=arch_nbtft.MID)
    parser.add_argument("--heads", type=int, default=arch_nbtft.HEADS)
    parser.add_argument("--trunk", default=",".join(arch_nbtft.TRUNK))
    parser.add_argument("--ruleset", default="nopass",
                        choices=("classic", "blocking", "nopass"))
    args = parser.parse_args(argv)

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    trunk = tuple(args.trunk.split(","))
    weights = checkpoint["model"]
    wide_heads = "value_head.score_fc1.weight" in weights
    if wide_heads:
        nested_tf = "blocks.0.down_norm.weight" in weights
        args.channels = 768 if nested_tf else arch_nbtft.WIDE_CHANNELS
        args.mid, args.heads = 256, 8
        trunk = arch_nbtft.NESTED_TF_TRUNK if nested_tf else arch_nbtft.WIDE_TRUNK
    model = arch_nbtft.NbtftNet(channels=args.channels, mid=args.mid, trunk=trunk,
                                heads=args.heads,
                                input_planes=weights["stem_conv.weight"].shape[1],
                                globals_=weights["stem_global.weight"].shape[1],
                                ownership_classes=weights["ownership_head.conv.bias"].numel(),
                                wide_heads=wide_heads)
    if "value_head.search_value_head.weight" in weights:
        model.value_head.enable_search_value("value_head.search_error_head.weight" in weights)
    model.load_state_dict(weights)
    model.eval()
    params = sum(p.numel() for p in model.parameters())
    arch_nbtft.save_v5(model, args.out, ruleset={"classic": 0, "blocking": 1,
                                                 "nopass": 2}[args.ruleset])
    print(f"wrote {args.out} from epoch {checkpoint.get('epoch')} "
          f"({params / 1e6:.2f}M params, {Path(args.out).stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
