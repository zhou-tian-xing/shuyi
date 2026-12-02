#!/usr/bin/env python3
"""Measure what a candidate trunk shape costs on the training box.

The architecture switch (nbt + transformer, see
docs/reports/NETWORK_ARCH_GAP.zh-CN.md) is decided by one ratio: net evaluations
per second, because self-play is search-bound and every simulation costs exactly
one evaluation.  Parameter counts say nothing about that, and neither does the
GPU model: a 3080 runs our 6x96 trunk at ~49k evals/s, and the same card runs an
18.6M-parameter trunk at whatever this script prints.

Two numbers are reported per shape:

  evals/s   forward only, batch 16 and 64 -- the shape self-play actually uses
  samples/s forward + backward at batch 256 with AMP -- the training cost

  python training/bench_arch.py --device cuda
  python training/bench_arch.py --device cuda --shapes nbtft:7nbt3tf:192 nbt:10x192

The reference row is our shipping trunk, loaded from train_resnet itself, so the
comparison is against the code that trains the real models rather than a copy.
"""
import argparse
import importlib.util
import os
import re
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
CELLS = 81
POLICY = 729
PLANES = 37
GLOBALS = 24


def load_trainer():
    spec = importlib.util.spec_from_file_location(
        "train_resnet", REPO / "training" / "train_resnet.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class NbtBlock(nn.Module):
    """1x1 down, two 3x3 convolutions, 1x1 up.  Batch norm per convolution."""

    def __init__(self, channels, inner):
        super().__init__()
        self.down = nn.Conv2d(channels, inner, 1, bias=False)
        self.bn0 = nn.BatchNorm2d(inner)
        self.conv1 = nn.Conv2d(inner, inner, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(inner)
        self.conv2 = nn.Conv2d(inner, inner, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(inner)
        self.up = nn.Conv2d(inner, channels, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(channels)

    def forward(self, x):
        y = F.mish(self.bn0(self.down(x)))
        y = F.mish(self.bn1(self.conv1(y)))
        y = F.mish(self.bn2(self.conv2(y)))
        return F.mish(x + self.bn3(self.up(y)))


class TransformerBlock(nn.Module):
    """Post-LN self attention over the 81 cells, then a 2x FFN."""

    def __init__(self, channels, heads=6, ffn=2):
        super().__init__()
        # Head count must divide the channel width; the real blocks use 6 or 8
        # and a benchmark shape may be narrower than either.
        self.heads = heads if channels % heads == 0 else (8 if channels % 8 == 0 else 1)
        self.q = nn.Linear(channels, channels)
        self.k = nn.Linear(channels, channels)
        self.v = nn.Linear(channels, channels)
        self.out = nn.Linear(channels, channels)
        self.ln1 = nn.LayerNorm(channels)
        self.ff1 = nn.Linear(channels, channels * ffn)
        self.ff2 = nn.Linear(channels * ffn, channels)
        self.ln2 = nn.LayerNorm(channels)

    def forward(self, x):
        b, c, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2)          # [B, 81, C]
        q = self.q(tokens).view(b, h * w, self.heads, c // self.heads).transpose(1, 2)
        k = self.k(tokens).view(b, h * w, self.heads, c // self.heads).transpose(1, 2)
        v = self.v(tokens).view(b, h * w, self.heads, c // self.heads).transpose(1, 2)
        attention = torch.softmax(q @ k.transpose(-2, -1) / (c // self.heads) ** 0.5, dim=-1)
        y = (attention @ v).transpose(1, 2).reshape(b, h * w, c)
        tokens = self.ln1(tokens + self.out(y))
        tokens = self.ln2(tokens + self.ff2(F.mish(self.ff1(tokens))))
        return tokens.transpose(1, 2).reshape(b, c, h, w)


class CandidateNet(nn.Module):
    def __init__(self, channels, kinds, inner=None):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(PLANES, channels, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(channels))
        blocks = []
        for kind in kinds:
            if kind == "nbt":
                blocks.append(NbtBlock(channels, inner or channels))
            else:
                blocks.append(TransformerBlock(channels))
        self.blocks = nn.ModuleList(blocks)
        self.policy = nn.Conv2d(channels, 9, 1)
        self.hand = nn.Linear(GLOBALS, 9)
        self.value_conv = nn.Conv2d(channels, 1, 1)
        self.value_fc1 = nn.Linear(1 + GLOBALS, 96)
        self.value_fc2 = nn.Linear(96, 1)

    def forward(self, x, globals_):
        h = F.mish(self.stem(x))
        for block in self.blocks:
            h = block(h)
        p = self.policy(h).permute(0, 2, 3, 1)
        p = p + self.hand(globals_).unsqueeze(1).unsqueeze(1)
        logits = p.reshape(p.shape[0], -1)
        v = self.value_conv(h).mean(dim=(2, 3))
        v = torch.sigmoid(self.value_fc2(F.mish(self.value_fc1(torch.cat([v, globals_], 1)))))
        return logits, v.squeeze(1)


def load_v5_module():
    spec = importlib.util.spec_from_file_location("arch_nbtft", REPO / "training" / "arch_nbtft.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_shape(name, trainer):
    """'resnet:6x96', 'nbt:10x192', 'nbtft:7nbt3tf:192' or 'v5' -> (label, factory).

    `v5` builds the shipping trunk itself rather than a candidate lookalike: the
    candidates exist to choose a shape, and once the shape is chosen the number
    that matters is the one this exact class produces.
    """
    if name == "v5":
        arch = load_v5_module()
        net = arch.NbtftNet()
        label = (f"v5 tf{sum(1 for b in net.trunk if b == 'tf')}"
                 f" b{sum(1 for b in net.trunk if b == 'nbt')}c{net.mid}"
                 f"nbt ({arch.layer_count(net)} layers)")
        return label, lambda: arch.NbtftNet()
    if name.startswith("resnet:"):
        blocks, channels = name.split(":", 1)[1].split("x")
        def factory():
            net = trainer.ResNet(channels=int(channels), blocks=int(blocks),
                                 input_planes=PLANES, globals=GLOBALS)
            net.use_score_head = True
            return net
        return f"resnet b{blocks}c{channels}", factory
    kind, shape, *rest = name.split(":")
    if kind == "nbt":
        # nbt:10x192 -- same BxC spelling as resnet:, so the rows read alike.
        count, channels = shape.split("x")
        kinds = ["nbt"] * int(count)
        channels = int(channels)
        inner = int(channels)
    elif kind == "nbtft":
        # nbtft:7nbt3tf:192 -- block sequence, then the channel width.
        if not rest:
            raise SystemExit(f"bad shape {name}: expected nbtft:7nbt3tf:CHANNELS")
        kinds = []
        for count, block_kind in re.findall(r"(\d+)(nbt|tf)", shape):
            kinds += [block_kind] * int(count)
        if not kinds:
            raise SystemExit(f"bad shape {name}: expected e.g. 7nbt3tf")
        channels = int(rest[0])
        inner = int(rest[1]) if len(rest) > 1 else channels
    else:
        raise SystemExit(f"bad shape {name}")
    return (f"{kind} {shape} c{channels} inner{inner}",
            lambda: CandidateNet(int(channels), kinds, int(inner)))


def time_forward(net, batch, device, rounds=20, warmup=3):
    x = torch.randn(batch, PLANES, 9, 9, device=device)
    g = torch.randn(batch, GLOBALS, device=device)
    with torch.no_grad():
        for _ in range(warmup):
            net(x, g)
    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.no_grad():
        for _ in range(rounds):
            net(x, g)
    if device.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    return seconds / rounds, batch / (seconds / rounds)


def time_train(net, batch, device, rounds=10, warmup=2):
    optimiser = torch.optim.Adam(net.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    x = torch.randn(batch, PLANES, 9, 9, device=device)
    g = torch.randn(batch, GLOBALS, device=device)
    target = torch.randint(0, POLICY, (batch,), device=device)

    def step():
        optimiser.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            out = net(x, g)
            # The trainer's net returns (policy, value, score) when its score head
            # is on; the candidate trunks return two.
            logits, value = out[0], out[1]
            loss = F.cross_entropy(logits, target) + value.mean()
            if len(out) > 2:
                loss = loss + out[2].abs().mean()
        scaler.scale(loss).backward()
        scaler.step(optimiser)
        scaler.update()

    for _ in range(warmup):
        step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(rounds):
        step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    return seconds / rounds, batch * rounds / seconds


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--shapes", nargs="+",
                        default=["resnet:6x96", "nbt:10x192", "nbtft:7nbt3tf:192",
                                 "nbtft:10nbt6tf:256"],
                        help="resnet:BxC, nbt:NxCHANNELS, nbtft:<kinds>:CHANNELS")
    parser.add_argument("--batch", type=int, default=256, help="training batch")
    parser.add_argument("--forward-batches", type=int, nargs="+", default=[16, 64])
    parser.add_argument("--train-steps", type=int, default=10)
    args = parser.parse_args(argv)
    device = torch.device(args.device)
    trainer = load_trainer()
    print(f"device {args.device}")
    rows = []
    for name in args.shapes:
        label, factory = parse_shape(name, trainer)
        net = factory().to(device)
        params = sum(p.numel() for p in net.parameters())
        forwards = []
        for batch in args.forward_batches:
            _, per_second = time_forward(net, batch, device)
            forwards.append((batch, per_second))
        _, samples = time_train(net, args.batch, device, rounds=args.train_steps)
        rows.append((label, params, forwards, samples))
        print(f"{label}: {params/1e6:.2f}M params, train {samples:.0f} samples/s")
        for batch, per_second in forwards:
            print(f"    forward batch {batch:3d}: {per_second:9.0f} evals/s")
        del net
        if device.type == "cuda":
            torch.cuda.empty_cache()
    print()
    print("| shape | params | evals/s @16 | evals/s @64 | train samples/s |")
    print("|---|---:|---:|---:|---:|")
    for label, params, forwards, samples in rows:
        values = dict(forwards)
        print(f"| {label} | {params/1e6:.2f}M | {values.get(16, 0):.0f} | "
              f"{values.get(64, 0):.0f} | {samples:.0f} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
