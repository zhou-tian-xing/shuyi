#!/usr/bin/env python3
"""Turn the project's own selfplay shards into a compact NNUE distillation corpus.

The shards (`SYSELF7`) are the training data the MCTS-NN pipeline produces: one
row per position with the root visit distribution as the policy target, the
search's win value, the game's final raw score and the A it was played at.  That
is already everything the student needs -- no teacher forward pass is required,
which is why this is the cheap path in docs/PLAN_TRAINING.zh-CN.md.

What this script does is *compress* the rows for a wide-and-shallow consumer:

  * policy: only the top-K actions are kept, renormalised.  A 256-visit search
    over 729 moves puts mass on a few dozen of them, so storing 729 float32 per
    row would be 3 KB of mostly zeros -- and it compresses 30x, which is how the
    shard is shipped anyway.
  * score target: `finalScore + aHalf/2` -- the terminal total from the side to
    move, exactly what alpha-beta maximises.
  * win target: the shard's searched value.
  * hands, globals and legal masks are *not* stored: they follow from the board.

    python shuyi_nnue/python/tools/shards_to_corpus.py --out corpus.npz \
        shard_a.bin shard_b.bin shard_c.bin
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "training"))
sys.path.insert(0, str(REPO / "shuyi_nnue" / "python"))

import train_model  # noqa: E402
from shuyi_nnue.board import raw_scores  # noqa: E402

POLICY = 729


def load_shard(path: Path):
    data, version, ruleset = train_model._read_shard(str(path))
    return data, version, ruleset


def sparse_topk(policy: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Top-k actions per row, renormalised.  Rows with no mass fall back to uniform."""
    k = min(k, policy.shape[1])
    idx = np.argpartition(-policy, k - 1, axis=1)[:, :k]
    prob = np.take_along_axis(policy, idx, axis=1)
    total = prob.sum(axis=1, keepdims=True)
    empty = (total <= 0).ravel()
    prob = np.divide(prob, total, out=np.full_like(prob, 1.0 / k), where=total > 0)
    if empty.any():
        prob[empty] = 1.0 / k
    order = np.argsort(-prob, axis=1)
    idx = np.take_along_axis(idx, order, axis=1)
    prob = np.take_along_axis(prob, order, axis=1)
    return idx.astype(np.uint16), prob.astype(np.float16)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("shards", nargs="+")
    parser.add_argument("--out", required=True)
    parser.add_argument("--topk", type=int, default=48)
    parser.add_argument("--ruleset", type=int, default=2, help="2 = nopass")
    parser.add_argument("--max-positions", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    boards, sides, plies = [], [], []
    policy_idx, policy_prob = [], []
    win, score, games, a_halfs = [], [], [], []
    game_offset = 0
    for shard_path in args.shards:
        path = Path(shard_path)
        data, version, ruleset = load_shard(path)
        if ruleset != args.ruleset:
            raise SystemExit(f"{path}: ruleset {ruleset} != {args.ruleset}")
        keep = np.ones(len(data), dtype=bool)
        if args.max_positions and len(data) > args.max_positions:
            # Keep whole games: cutting mid-game would lose the final score.
            unique = np.unique(data["game"])
            allowed = set(unique[: args.max_positions // max(1, len(data) // len(unique))].tolist())
            keep = np.isin(data["game"], list(allowed))
        data = data[keep]
        n = len(data)
        # Chunked: a full shard's 729-float policy column is 1.5 GB and the sort
        # would need a second copy of it.
        chunk = 65536
        for begin in range(0, n, chunk):
            part = data[begin : begin + chunk]
            policy = part["policy"].astype(np.float32)
            policy /= np.maximum(policy.sum(axis=1, keepdims=True), 1e-9)
            idx, prob = sparse_topk(policy, args.topk)
            boards.append(part["board"].astype(np.int8))
            sides.append(part["side"].astype(np.uint8))
            plies.append(part["ply"].astype(np.uint8))
            policy_idx.append(idx)
            policy_prob.append(prob)
            win.append(part["rootValue"].astype(np.float16))
            a_half = (part["aHalf"].astype(np.float32) if "aHalf" in part.dtype.names
                      else np.full(len(part), 1.0))
            # `score` is the final raw score P from the *mover's* perspective, and
            # A is added to Red's total only: Red's terminal total is P + A, Black's
            # is -(P + A) = (-P) - A.  Getting this sign wrong puts half the corpus
            # A points off in the wrong direction, which then teaches the network a
            # wrong response to the A input.
            sign = np.where(part["side"] == 0, 1.0, -1.0)
            score.append((part["score"].astype(np.float32) + sign * a_half * 0.5)
                         .astype(np.float16))
            a_halfs.append(part["aHalf"].astype(np.int8))
            games.append(part["game"].astype(np.uint32) + np.uint32(game_offset))
        game_offset += int(data["game"].max()) + 1
        print(f"{path.name}: v{version} {n} positions, {len(np.unique(data['game']))} games", flush=True)

    boards_np = np.concatenate(boards)
    raw = np.empty(len(boards_np), dtype=np.int16)
    for begin in range(0, len(boards_np), 65536):
        raw[begin : begin + 65536] = raw_scores(boards_np[begin : begin + 65536])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        boards=boards_np,
        sides=np.concatenate(sides),
        plies=np.concatenate(plies),
        raw=raw,
        policy_idx=np.concatenate(policy_idx),
        policy_prob=np.concatenate(policy_prob),
        win=np.concatenate(win),
        score=np.concatenate(score),
        games=np.concatenate(games),
        a_half=np.concatenate(a_halfs),
    )
    print(f"wrote {out}: {len(boards_np)} positions, {game_offset} games, "
          f"{out.stat().st_size / 1e6:.0f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
