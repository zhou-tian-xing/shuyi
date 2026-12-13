#!/usr/bin/env python3
"""Relabel a selfplay corpus with the teacher's value heads.

The student's score target is the game's final total: one sample from a
high-variance distribution, which is why its residual error (~1.3 points) is as
large as the differences between the moves that matter.  The teacher's heads were
trained on 20x more positions by a 336-channel trunk, so their opinion of a
position is a better-behaved label -- this is the "NN teaching NNUE" part of the
plan, applied to the value head only.

The policy target is kept as it is: the shard's root visit distribution at 256
visits is already a search label, and distilling the teacher's *policy* is a
separate (weaker) signal.

Output is a corpus in the format `train_distill.py` reads, with two extra fields:

    score_teacher   the teacher's score prediction, in points, mover's view
    win_teacher     the teacher's win probability, mover's view
    score           the blend (--blend x teacher + (1 - --blend) x final total)

The blend follows Rapfi's 75/25 rule: the teacher carries a systematic view of
the position, the final total carries the ground truth of how it actually ended.

    python shuyi_nnue/python/tools/relabel_teacher.py --data \
        build/shuyi_nnue/runs/corpus_gen0*.npz --positions 400000 --out \
        build/shuyi_nnue/runs/corpus_teacher400k.npz
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "training"))
sys.path.insert(0, str(REPO / "shuyi_nnue" / "python"))

import torch  # noqa: E402

import arch_nbtft  # noqa: E402
import train_model  # noqa: E402

POLICY = 729
STUDENT_GLOBALS = 24


def load_corpus(paths: list[str]) -> dict:
    pieces: dict[str, list[np.ndarray]] = {}
    for path in paths:
        blob = np.load(path)
        for name in blob.files:
            if name == "a":
                continue
            pieces.setdefault(name, []).append(blob[name])
    return {name: np.concatenate(values) if len(values) > 1 else values[0]
            for name, values in pieces.items()}


def teacher_inputs(boards: np.ndarray, sides: np.ndarray, plies: np.ndarray,
                   a_half: np.ndarray):
    """Shard-layout inputs for the v5 trunk, hands rebuilt from the board."""
    n = len(boards)
    data = np.zeros(n, dtype=train_model.V2_DTYPE)
    data["board"] = boards.reshape(n, 81)
    data["side"] = sides
    data["ply"] = plies
    b = boards.reshape(n, 9, 9).astype(np.int16)
    hand = np.zeros((n, 18), dtype=np.uint8)
    for number in range(1, 10):
        hand[:, number - 1] = 3 - (b == number).sum(axis=(1, 2))
        hand[:, 9 + number - 1] = 3 - (b == -number).sum(axis=(1, 2))
    data["hand"] = hand
    return train_model.make_inputs(
        data, input_planes=arch_nbtft.PLANES,
        a_values=a_half.astype(np.float32) * 0.5,
        globals_width=arch_nbtft.GLOBALS,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--teacher", default=str(
        REPO / "runs/training/tf2-b12c336nbt2-nopass-20261208/gen_019/models/"
               "tf2-b12c336nbt2-s1181419-d22463501.bin"))
    parser.add_argument("--positions", type=int, default=400000)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--blend", type=float, default=0.75)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    net = arch_nbtft.load_v5(args.teacher).to(device).eval()
    corpus = load_corpus(args.data)
    n_all = len(corpus["boards"])
    print(f"{n_all} positions in {len(args.data)} corpus file(s)", flush=True)

    rng = np.random.default_rng(args.seed)
    take = min(args.positions, n_all)
    pick = np.sort(rng.choice(n_all, size=take, replace=False))
    boards = np.asarray(corpus["boards"])[pick]
    sides = np.asarray(corpus["sides"])[pick]
    plies = np.asarray(corpus["plies"])[pick]
    raw = np.asarray(corpus["raw"])[pick].astype(np.float32)
    games = np.asarray(corpus["games"])[pick]
    a_half = np.asarray(corpus["a_half"][pick] if "a_half" in corpus
                        else np.full(take, round(float(corpus["a"]) * 2)), dtype=np.float32)
    final = np.asarray(corpus["score"])[pick].astype(np.float32)
    win = np.asarray(corpus["win"])[pick].astype(np.float32)
    sparse = "policy_idx" in corpus
    p_idx = np.asarray(corpus["policy_idx"])[pick] if sparse else None
    p_prob = np.asarray(corpus["policy_prob"])[pick] if sparse else None

    t_score = np.zeros(take, dtype=np.float32)
    t_win = np.zeros(take, dtype=np.float32)
    start = time.time()
    done = 0
    for begin in range(0, take, args.batch):
        sl = slice(begin, begin + args.batch)
        x, g, _raw = teacher_inputs(boards[sl], sides[sl], plies[sl], a_half[sl])
        with torch.no_grad():
            out = net(x.to(device), g.to(device))
        t_score[sl] = out[2].cpu().numpy() * 30.0
        t_win[sl] = out[1].cpu().numpy()
        done += len(x)
        if done % (args.batch * 20) == 0 or done == take:
            rate = done / max(1e-6, time.time() - start)
            print(f"  {done}/{take} ({rate:.0f}/s, {time.time() - start:.0f}s)", flush=True)

    # The teacher's score head predicts the raw terminal score P (its target was
    # the shard's `score` field, which carries no komi).  The student's target is
    # the total P + A from the mover's point of view, and A is added to Red only,
    # so the teacher's number needs the same sign term the corpus applies.
    side_sign = np.where(sides == 0, 1.0, -1.0).astype(np.float32)
    a_value = a_half * 0.5
    t_total = t_score + side_sign * a_value
    score = np.clip(args.blend * t_total + (1.0 - args.blend) * final, -40.0, 40.0)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = dict(
        boards=boards, sides=sides, plies=plies, raw=raw, games=games,
        a_half=a_half, score=score.astype(np.float32),
        win=win, score_teacher=t_total.astype(np.float32),
        score_teacher_raw=t_score, win_teacher=t_win,
        score_final=final,
    )
    if sparse:
        fields["policy_idx"] = p_idx
        fields["policy_prob"] = p_prob
    np.savez_compressed(out_path, **fields)
    resid = float(np.sqrt(np.mean((score - t_total) ** 2)))
    print(f"wrote {out_path} ({out_path.stat().st_size / 1e6:.0f} MB): {take} positions, "
          f"blend {args.blend}, |blend - teacher| rms {resid:.2f} pts, "
          f"final-vs-teacher rms {float(np.sqrt(np.mean((final - t_total) ** 2))):.2f} pts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
