#!/usr/bin/env python3
"""Generate distillation data: positions plus the teacher's opinion of them.

The teacher is the project's v5/v6 trunk (`.bin`, read by `training/arch_nbtft`).
Each position is stored with the teacher's raw policy logits, its win probability
and its score prediction, plus the game's actual final total (the 75/25 blend
Rapfi uses for the value target).

Two policies decide how positions are produced:

  --policy random    random legal moves, then one batched teacher pass over the
                     whole game.  Much faster than per-move labelling and the
                     right choice for a first pipeline check: the positions are
                     off-distribution, but the labels are the teacher's.
  --policy teacher   the teacher plays both sides (sampled at --temperature),
                     one forward per move.  Slower, but the positions are the
                     ones the student will actually meet after training.

Production data does not come from this script: the real recipe uses the
project's selfplay shards (millions of positions whose policy targets are root
visit distributions at 512+ visits) and labels them with the teacher in batches
-- see docs/PLAN_TRAINING.zh-CN.md.  This script exists so the pipeline can be
exercised end to end on one machine without a shard corpus.

    python shuyi_nnue/python/tools/distill_data.py --teacher <teacher.bin> \
        --games 400 --policy random --out build/shuyi_nnue/runs/corpus.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "training"))
sys.path.insert(0, str(REPO / "shuyi_nnue" / "python"))

import torch  # noqa: E402

import arch_nbtft  # noqa: E402
import train_model  # noqa: E402
from shuyi_nnue.board import Board  # noqa: E402

ILLEGAL = -60000.0


def make_data(positions: list[Board], a_value: float):
    """Teacher inputs for a batch of positions (the V2 shard layout)."""
    n = len(positions)
    data = np.zeros(n, dtype=train_model.V2_DTYPE)
    for i, p in enumerate(positions):
        data["board"][i] = p.flat
        data["side"][i] = p.side
        data["ply"][i] = p.ply
        hands = np.zeros(18, dtype=np.uint8)
        hands[0:9] = p.remaining[0, 1:10]
        hands[9:18] = p.remaining[1, 1:10]
        data["hand"][i] = hands
    return train_model.make_inputs(
        data, input_planes=arch_nbtft.PLANES,
        a_values=np.full(n, a_value, dtype=np.float32),
        globals_width=arch_nbtft.GLOBALS,
    )


def student_globals(position: Board, a_value: float) -> np.ndarray:
    g = np.zeros(24, dtype=np.float32)
    g[0:9] = position.remaining[0, 1:10] / 3.0
    g[9:18] = position.remaining[1, 1:10] / 3.0
    g[18] = 1.0 if position.side == 0 else -1.0
    g[19] = position.ply / 54.0
    g[20] = float((position.stones == 0).sum()) / 81.0
    g[21] = position.raw_score() / 30.0
    g[22] = np.clip(a_value / 10.0, -2.0, 2.0)
    g[23] = np.clip(abs(a_value) / 10.0, 0.0, 2.0)
    return g


def label(net, device, positions: list[Board], a_value: float, batch: int = 64):
    """Masked teacher logits, win probability and score (points) per position."""
    n = len(positions)
    logits_out = np.zeros((n, 729), dtype=np.float32)
    win_out = np.zeros(n, dtype=np.float32)
    score_out = np.zeros(n, dtype=np.float32)
    for start in range(0, n, batch):
        chunk = positions[start : start + batch]
        x, g, _raw = make_data(chunk, a_value)
        with torch.no_grad():
            logits, value, score = net(x.to(device), g.to(device))[:3]
        logits = logits.cpu().numpy()
        win_out[start : start + len(chunk)] = value.cpu().numpy()
        score_out[start : start + len(chunk)] = score.cpu().numpy() * 30.0
        for i, p in enumerate(chunk):
            mask = p.legal_mask().reshape(-1)
            logits_out[start + i] = np.where(mask, logits[i], ILLEGAL)
    return logits_out, win_out, score_out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--a", type=float, default=0.5)
    parser.add_argument("--ruleset", default="nopass")
    parser.add_argument("--policy", choices=("random", "teacher"), default="random")
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--opening-plies", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=20261213)
    args = parser.parse_args()

    device = torch.device(args.device)
    net = arch_nbtft.load_v5(args.teacher).to(device).eval()
    rng = np.random.default_rng(args.seed)

    names = ("boards", "sides", "plies", "hands", "globals", "teacher_logits",
             "teacher_win", "teacher_score", "raw")
    columns: dict[str, list[np.ndarray]] = {name: [] for name in names}
    finals: list[float] = []
    game_ids: list[np.ndarray] = []

    for game in range(args.games):
        board = Board(args.ruleset)
        for _ in range(args.opening_plies):
            moves = board.legal_moves()
            if not moves:
                break
            board.play(*moves[int(rng.integers(len(moves)))])

        positions: list[Board] = []
        while not board.game_over():
            moves = board.legal_moves()
            if not moves:
                board.pass_turn()
                continue
            positions.append(board.clone())
            if args.policy == "teacher":
                x, g, _raw = make_data([board], args.a)
                with torch.no_grad():
                    logits = net(x.to(device), g.to(device))[0][0].cpu().numpy()
                mask = board.legal_mask().reshape(-1)
                z = np.where(mask, logits, ILLEGAL)
                z = z / max(1e-3, args.temperature)
                z -= z.max()
                p = np.exp(z)
                p /= p.sum()
                pick = int(rng.choice(len(p), p=p))
                cell, number = divmod(pick, 9)
                number += 1
                if not board.play(cell, number):
                    board.play(*moves[int(rng.integers(len(moves)))])
            else:
                board.play(*moves[int(rng.integers(len(moves)))])

        if not positions:
            continue
        logits, win, score = label(net, device, positions, args.a)
        final_raw = board.raw_score()
        n = len(positions)
        boards = np.stack([p.flat for p in positions])
        hands = np.zeros((n, 18), dtype=np.uint8)
        for i, p in enumerate(positions):
            hands[i, 0:9] = p.remaining[0, 1:10]
            hands[i, 9:18] = p.remaining[1, 1:10]
        columns["boards"].append(boards)
        columns["sides"].append(np.array([p.side for p in positions], dtype=np.uint8))
        columns["plies"].append(np.array([p.ply for p in positions], dtype=np.uint8))
        columns["hands"].append(hands)
        columns["globals"].append(np.stack([student_globals(p, args.a) for p in positions]))
        columns["teacher_logits"].append(logits.astype(np.float16))
        columns["teacher_win"].append(win)
        columns["teacher_score"].append(score)
        columns["raw"].append(np.array([p.raw_score() for p in positions], dtype=np.float32))
        for p in positions:
            sign = 1.0 if p.side == 0 else -1.0
            finals.append(sign * (final_raw + args.a))
        game_ids.append(np.full(n, game, dtype=np.uint32))
        if (game + 1) % 50 == 0:
            total = sum(len(c) for c in columns["boards"])
            print(f"  {game + 1}/{args.games} games, {total} positions", flush=True)

    if not columns["boards"]:
        print("no positions generated", file=sys.stderr)
        return 1
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays = {name: np.concatenate(values) for name, values in columns.items()}
    np.savez_compressed(
        out,
        **arrays,
        final_res=np.array(finals, dtype=np.float32),
        games=np.concatenate(game_ids),
        a=np.float32(args.a),
    )
    print(f"wrote {out}: {len(arrays['boards'])} positions, {args.games} games, A={args.a}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
