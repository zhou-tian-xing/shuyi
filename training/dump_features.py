#!/usr/bin/env python3
"""Write real positions in the layout `shuyi_nn_v5_dump` / `nn_v5_bench --features` read.

Real features, not noise, are what makes a CPU/CUDA comparison meaningful: with
uniform random inputs the trunk of a deep net amplifies every rounding difference
and the same build disagrees on one GPU and agrees on another.

    python training/dump_features.py --shard runs/.../shard_000.bin --count 16 --out /tmp/pos.txt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_model import arch_nbtft, load_shards, make_inputs  # noqa: E402


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", required=True, help="self-play shard to sample positions from")
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--input-planes", type=int, choices=(37, 40, 41, 42), default=37)
    parser.add_argument("--globals", type=int, choices=(24, 25), default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--ruleset", default="nopass")
    parser.add_argument("--a", type=float, default=0.5, help="A fed to the global features")
    args = parser.parse_args(argv)

    ruleset = {"classic": 0, "blocking": 1, "nopass": 2}[args.ruleset]
    data = load_shards([args.shard], max_samples=args.count, ruleset=ruleset)
    globals_width = args.globals or (arch_nbtft.ABSOLUTE_OWNERSHIP_GLOBALS
                                    if args.input_planes == arch_nbtft.ABSOLUTE_OWNERSHIP_PLANES
                                    else arch_nbtft.GLOBALS)
    x, g, _ = make_inputs(data, args.input_planes, np.full(len(data), args.a, dtype=np.float32), globals_width,
                          ruleset=ruleset)
    x = x.numpy() if hasattr(x, "numpy") else np.asarray(x)
    g = g.numpy() if hasattr(g, "numpy") else np.asarray(g)
    count = x.shape[0]
    with open(args.out, "w", encoding="ascii") as handle:
        handle.write(f"{count}\n")
        for index in range(count):
            handle.write(" ".join(f"{value:.7g}" for value in x[index].reshape(-1)))
            handle.write(" ")
            handle.write(" ".join(f"{value:.7g}" for value in g[index]))
            handle.write("\n")
    print(f"{count} positions -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
