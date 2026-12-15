#!/usr/bin/env python3
"""Score a value head on the two distributions that decide the gate.

`gate_probe.py` answers the question for a match: on the positions a real 300 ms
game against V0 reaches, does the head rank the mover's chances?  This tool adds
the second half of the comparison: the same head on a held-out self-play
generation, so a change can be read as "in-distribution / on the gate" at once.

For every position the label is the actual final total from the mover's view
(the match total, or the corpus `score` field); the win label is its sign.  The
corpus also carries the searched `rootValue`, which is what the win head is
trained on, so its BCE and within-side correlation are reported too.

`--hands-zero` repeats every section with the 18 hand counts of the global
vector zeroed.  The hands follow from the board, so this leaves the target
intact; it measures how much of the head's ranking comes from the hand
distribution rather than from the board.

    python shuyi_nnue/python/tools/value_probe.py \
        --torch-model build/shuyi_nnue/runs/spatial5_best.pt \
        --match build/shuyi_nnue/runs/match_gate_v5_s5_narrow.json \
        --corpus build/shuyi_nnue/runs/corpus_gen022.npz
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "training"))
sys.path.insert(0, str(REPO / "shuyi_nnue" / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

from gate_probe import binary_metrics, replay, student_batch, within_side_corr  # noqa: E402
from shuyi_nnue import export, patterns  # noqa: E402
from shuyi_nnue.board import raw_scores  # noqa: E402
from shuyi_nnue.model import ShuyiNnue  # noqa: E402


def load_heads(torch_model: str, model_bin: str):
    """Return (predict, spatial) where predict(idx, g, contest) -> (win, score)."""
    if torch_model:
        net = ShuyiNnue.from_checkpoint(torch_model)
        spatial = bool(net.spatial)

        def predict(idx, g, contest):
            with torch.no_grad():
                out = net(torch.from_numpy(idx.astype(np.int64)), torch.from_numpy(g),
                          None if contest is None else torch.from_numpy(contest))
            # ShuyiNnue.forward returns the win logit.
            return torch.sigmoid(out["win"]).numpy(), out["score"].numpy()
    else:
        arrays = export.read_model(model_bin)
        spatial = bool(arrays.spatial)

        def predict(idx, g, contest):
            out = export.numpy_forward(arrays, idx, g, contest)
            return out["win"], out["score"]
    return predict, spatial


def sections(label: str, idx: np.ndarray, g: np.ndarray, sides: np.ndarray, boards: np.ndarray,
             finals: np.ndarray, predict, spatial: bool,
             root_value: np.ndarray | None, hands_zero: bool) -> None:
    """Print one block: the label is the mover's final total `finals`."""
    n = len(boards)
    contest = None
    if spatial:
        contest = export.contest_from_boards(boards)
    if hands_zero:
        g = g.copy()
        g[:, :18] = 0.0
    win, score = predict(idx, g, contest)
    won = (finals > 0).astype(np.float32)
    print(f"\n== {label} (n={n}){' [hands=0]' if hands_zero else ''} ==", flush=True)
    print(f"  actual: mover-win {won.mean():.3f}  final mean {finals.mean():+.2f} "
          f"std {finals.std():.2f}  |m|>=8 {np.mean(np.abs(finals) >= 8):.2f}")
    print(f"  win  : {binary_metrics(win, won)}")
    print(f"  win  within-side corr {within_side_corr(win, won, sides):+.3f}")
    print(f"  score: MAE {np.abs(score - finals).mean():.2f} "
          f"corr {np.corrcoef(score, finals)[0, 1]:+.3f} "
          f"within-side {within_side_corr(score, finals, sides):+.3f} "
          f"mean {score.mean():+.2f} std {score.std():.2f}")
    if root_value is not None:
        root = root_value.astype(np.float32)
        print(f"  vs searched rootValue: BCE "
              f"{binary_metrics(win, root).split(' corr')[0]} "
              f"within-side corr {within_side_corr(win, root, sides):+.3f}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--torch-model", default="",
                        help="torch checkpoint from a --trunk-blocks run")
    parser.add_argument("--model", default="", help="SHUYINUE file (v5 or older)")
    parser.add_argument("--match", action="append", default=[],
                        help="gate match JSON; repeatable; labels are the game totals")
    parser.add_argument("--corpus", action="append", default=[],
                        help="held-out corpus .npz; repeatable; labels are the corpus score")
    parser.add_argument("--corpus-limit", type=int, default=30000,
                        help="positions sampled from the corpus (0 = all)")
    parser.add_argument("--komi", type=float, default=1.0, help="A used for gate matches")
    parser.add_argument("--hands-zero", action="store_true",
                        help="also report every section with the hand counts zeroed")
    args = parser.parse_args()
    if not args.torch_model and not args.model:
        parser.error("give --torch-model or --model")

    predict, spatial = load_heads(args.torch_model, args.model)
    for match in args.match:
        games = json.loads(Path(match).read_text(encoding="utf-8"))
        positions, finals = [], []
        for game in games:
            pos, _played, final_red = replay(game, args.komi)
            positions.extend(pos)
            finals.extend([final_red if p["side"] == 0 else -final_red for p in pos])
        finals = np.asarray(finals, dtype=np.float32)
        boards = np.stack([p["flat"] for p in positions])
        idx, g, sides = student_batch(positions, 2.0 * args.komi)
        name = Path(match).stem
        for zero in ((False, True) if args.hands_zero else (False,)):
            sections(f"{name}", idx, g, sides, boards, finals, predict, spatial, None, zero)

    if args.corpus:
        boards, sides, plies, a_half, score, win_target = [], [], [], [], [], []
        for path in args.corpus:
            blob = np.load(path)
            n = len(blob["boards"])
            take = n if args.corpus_limit <= 0 else min(n, args.corpus_limit)
            step = max(1, n // take)
            keep = np.arange(0, n, step)[:take]
            boards.append(blob["boards"][keep])
            sides.append(blob["sides"][keep])
            plies.append(blob["plies"][keep])
            a_half.append(blob["a_half"][keep].astype(np.float32))
            score.append(blob["score"][keep].astype(np.float32))
            win_target.append(blob["win"][keep].astype(np.float32))
        boards = np.concatenate(boards)
        sides = np.concatenate(sides)
        plies = np.concatenate(plies)
        a_half = np.concatenate(a_half)
        finals = np.concatenate(score)
        root = np.concatenate(win_target)
        from train_distill import globals_batch
        idx = patterns.cross_indices(boards)
        g = globals_batch(boards, sides, plies, raw_scores(boards).astype(np.float32), a_half)
        name = "corpus " + ",".join(Path(p).stem for p in args.corpus)
        for zero in ((False, True) if args.hands_zero else (False,)):
            sections(name, idx, g, sides, boards, finals, predict, spatial, root, zero)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
