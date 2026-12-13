#!/usr/bin/env python3
"""Does `ctx` tell apart positions whose best move is different?

`ctx` is the mean of the 81 pattern embeddings plus nine region means plus the
globals.  A mean is blind to *arrangement*: moving one stone changes the mean by
one 81st, and two boards that are permutations of each other pool to the same
vector.  The policy, however, has to answer "which cell, next to which stone",
so if the summary is permutation-blind then no readout can learn it and the
policy head is doomed regardless of width.

This measures it without training anything: take positions whose target policy
is known, find each one's nearest neighbour in `ctx`, and compare the two target
policies.  If neighbours do no better than random pairs, `ctx` lacks the
information and the fix is a spatial feature, not a wider head.

    python shuyi_nnue/python/tools/ctx_neighbors.py --positions 4096
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "training"))
sys.path.insert(0, str(REPO / "shuyi_nnue" / "python"))
sys.path.insert(0, str(REPO / "shuyi_nnue" / "python" / "tools"))

from shuyi_nnue import export, patterns  # noqa: E402
from train_distill import globals_batch  # noqa: E402


def build_ctx(boards, sides, plies, raw, a_half, codebook, chunk=8192):
    out = []
    for begin in range(0, len(boards), chunk):
        sl = slice(begin, begin + chunk)
        idx = patterns.cross_indices(boards[sl])
        g = globals_batch(boards[sl], sides[sl], plies[sl], raw[sl], a_half[sl])
        out.append(export.build_ctx(idx, g, codebook))
    return np.concatenate(out)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(REPO / "build/shuyi_nnue/runs/corpus_gen020.npz"))
    parser.add_argument("--model", default=str(REPO / "build/shuyi_nnue/runs/nnue_v2a.bin"))
    parser.add_argument("--positions", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=5)
    args = parser.parse_args()

    blob = np.load(args.data)
    n_all = len(blob["boards"])
    rng = np.random.default_rng(args.seed)
    pick = np.sort(rng.choice(n_all, size=min(args.positions, n_all), replace=False))
    boards = np.asarray(blob["boards"])[pick]
    sides = blob["sides"][pick]
    plies = blob["plies"][pick]
    raw = blob["raw"][pick].astype(np.float32)
    a_half = (blob["a_half"][pick].astype(np.float32) if "a_half" in blob
              else np.full(len(pick), 1.0, dtype=np.float32))
    top1 = blob["policy_idx"][pick][:, 0].astype(np.int64)
    pidx = blob["policy_idx"][pick]  # cache: npz decompresses on every __getitem__
    codebook = export.read_model(args.model).codebook
    ctx = build_ctx(boards, sides, plies, raw, a_half, codebook)
    del boards, sides, plies, raw
    print(f"{len(ctx)} positions, ctx {ctx.shape}", flush=True)

    # Pairwise distances on the pooled vector: 4096^2 is small enough for BLAS.
    sq = (ctx * ctx).sum(1)
    dist = sq[:, None] + sq[None, :] - 2.0 * ctx @ ctx.T
    np.fill_diagonal(dist, np.inf)
    nn = dist.argmin(1)
    nn_d = np.sqrt(np.maximum(dist[np.arange(len(nn)), nn], 0.0))
    base = np.sqrt(np.maximum(np.median(dist[np.arange(len(nn)), np.random.default_rng(1).integers(0, len(nn), len(nn))]), 0.0))
    hit = float((top1 == top1[nn]).mean())
    hit5 = float(np.mean([top1[i] in set(pidx[nn[i], :5]) for i in range(len(nn))]))
    rand = np.random.default_rng(2).integers(0, len(nn), len(nn))
    print(f"  neighbour identical top-1: {hit:.3f}   (random pair {float((top1 == top1[rand]).mean()):.3f})")
    print(f"  neighbour in top-5       : {hit5:.3f}")
    print(f"  neighbour distance       : {nn_d.mean():.3f} (median random {base:.3f})")
    # How much does one ply move the summary?  Consecutive rows of a corpus are
    # consecutive plies, so this is the size of the signal the head must amplify.
    step = np.sqrt(((ctx[1:] - ctx[:-1]) ** 2).sum(1))
    print(f"  one-ply change in ctx    : {np.median(step):.3f} (median, {len(step)} pairs)")
    print(f"  ctx norm                 : {np.median(np.sqrt(sq)):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
