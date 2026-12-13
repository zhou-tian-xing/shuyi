#!/usr/bin/env python3
"""How much score signal is in the 344-dim pooled vector at all?

The student's value head reads `ctx`: the mean of the 81 pattern embeddings, the
nine per-region means, and 24 global features -- 344 numbers, then a 64-32 MLP.
Before blaming the corpus ("not enough data") it is worth asking whether that
summary can carry the answer at all: two positions with the same bag of patterns
but a different adjacency pattern must get the same prediction, so there is a
hard ceiling no training set can lift.

This script measures that ceiling with a *linear* readout (closed-form ridge on
`ctx`), which is the best a 344-dim summary can do without any nonlinearity
help.  If ridge reaches the MLP's accuracy on held-out games, the head and the
optimiser are fine and the summary is the wall; if ridge is much worse, the
signal is there but the head fails to use it.

    python shuyi_nnue/python/tools/repr_readout.py --data corpus_gen020.npz \
        --model build/shuyi_nnue/runs/nnue_v2a.bin
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "training"))
sys.path.insert(0, str(REPO / "shuyi_nnue" / "python"))

from shuyi_nnue import export, patterns  # noqa: E402

CHUNK = 40000


def ctx_chunks(boards, sides, plies, raw, a_half, codebook, chunk=CHUNK):
    """Yield (start, ctx) with ctx = [mean(32), regions(288), globals(24)]."""
    for begin in range(0, len(boards), chunk):
        sl = slice(begin, begin + chunk)
        b = boards[sl]
        idx = patterns.cross_indices(b)
        n = len(b)
        f = b.reshape(n, 9, 9).astype(np.int16)
        g = np.zeros((n, 24), dtype=np.float32)
        for side, sign in ((0, 1), (1, -1)):
            own = f * sign
            for number in range(1, 10):
                g[:, side * 9 + number - 1] = (3 - (own == number).sum(axis=(1, 2))) / 3.0
        g[:, 18] = np.where(sides[sl] == 0, 1.0, -1.0)
        g[:, 19] = plies[sl] / 54.0
        g[:, 20] = (b == 0).sum(axis=1) / 81.0
        g[:, 21] = raw[sl] / 30.0
        a = a_half[sl].astype(np.float32) * 0.5
        g[:, 22] = np.clip(a / 10.0, -2.0, 2.0)
        g[:, 23] = np.clip(np.abs(a) / 10.0, 0.0, 2.0)
        yield begin, export.build_ctx(idx, g, codebook)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", default=str(REPO / "build/shuyi_nnue/runs/nnue_v2a.bin"))
    parser.add_argument("--score-field", default="score")
    parser.add_argument("--val-fraction", type=float, default=0.05,
                        help="games held out; split is by game, like the trainer")
    parser.add_argument("--ridge", type=float, default=100.0)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    blob = np.load(args.data)
    boards = np.asarray(blob["boards"])
    if args.limit and args.limit < len(boards):
        boards = boards[: args.limit]
    n = len(boards)
    sides = blob["sides"][:n]
    plies = blob["plies"][:n]
    raw = blob["raw"][:n].astype(np.float32)
    games = blob["games"][:n]
    a_half = (blob["a_half"][:n].astype(np.float32) if "a_half" in blob
              else np.full(n, round(float(blob["a"]) * 2), dtype=np.float32))
    target = blob[args.score_field][:n].astype(np.float32)
    codebook = export.read_model(args.model).codebook

    rng = np.random.default_rng(3)
    unique = np.unique(games)
    rng.shuffle(unique)
    val_games = set(unique[: max(1, int(len(unique) * args.val_fraction))].tolist())
    is_val = np.isin(games, list(val_games))
    print(f"{n} positions, {len(unique)} games, {int(is_val.sum())} held out", flush=True)

    dim = 10 * codebook.shape[1] + 24  # kValueInput: mean + 9 regions + globals
    xtx = np.zeros((dim + 1, dim + 1), dtype=np.float64)
    xty = np.zeros(dim + 1, dtype=np.float64)
    count = 0
    for start, ctx in ctx_chunks(boards, sides, plies, raw, a_half, codebook):
        keep = ~is_val[start : start + len(ctx)]
        if not keep.any():
            continue
        x = np.concatenate([ctx[keep], np.ones((int(keep.sum()), 1), np.float32)], axis=1)
        x = x.astype(np.float64)
        xtx += x.T @ x
        xty += x.T @ target[start : start + len(ctx)][keep].astype(np.float64)
        count += int(keep.sum())
    print(f"train rows {count}", flush=True)
    lam = args.ridge
    reg = np.eye(dim + 1) * lam
    reg[-1, -1] = 0.0
    w = np.linalg.solve(xtx + reg, xty)

    errs, errs_mean, ys, ps = [], [], [], []
    for start, ctx in ctx_chunks(boards, sides, plies, raw, a_half, codebook):
        keep = is_val[start : start + len(ctx)]
        if not keep.any():
            continue
        x = np.concatenate([ctx[keep], np.ones((int(keep.sum()), 1), np.float32)], axis=1)
        y = target[start : start + len(ctx)][keep]
        pred = x.astype(np.float64) @ w
        errs.append(np.abs(pred - y))
        ys.append(y)
        ps.append(pred)
    errs = np.concatenate(errs)
    ys = np.concatenate(ys)
    ps = np.concatenate(ps)
    mean_pred = float(np.mean(target))
    mae_mean = float(np.mean(np.abs(ys - mean_pred)))
    mae = float(errs.mean())
    rmse = float(np.sqrt(np.mean((ps - ys) ** 2)))
    var = float(np.var(ys))
    print(f"holdout {len(ys)} positions")
    print(f"  predict the mean: MAE {mae_mean:.2f}")
    print(f"  ridge on ctx    : MAE {mae:.2f}, RMSE {rmse:.2f}, "
          f"R2 {1.0 - rmse * rmse / max(1e-9, var):.3f}")
    print(f"  current MLP     : MAE 1.27 (measured earlier on the final-score target)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
