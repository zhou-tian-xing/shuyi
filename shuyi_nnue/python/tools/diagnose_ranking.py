#!/usr/bin/env python3
"""Which ranker finds the teacher's move: the policy head, a one-ply eval, or the search?

Three candidate causes for the 0-5 result:

  1. the policy shortlist misses the good move (breadth problem),
  2. the value head ranks moves badly (eval problem),
  3. the search shape wastes the budget.

The experiment is direct: for random positions, ask the v5 teacher for its top
move, then see which of three cheap rankers puts that move first, and how far
down the list it lands.  A one-ply ranking costs 81x9 evaluations (~1 ms), so if
it beats the policy it is a free fix for the root shortlist.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "training"))
sys.path.insert(0, str(REPO / "shuyi_nnue" / "python"))

import torch  # noqa: E402

import arch_nbtft  # noqa: E402
import train_model  # noqa: E402
from shuyi_nnue.board import Board, legal_masks  # noqa: E402
from shuyi_nnue import export, patterns  # noqa: E402

TEACHER = REPO / "runs/training/tf2-b12c336nbt2-nopass-20261208/gen_019/models/tf2-b12c336nbt2-s1181419-d22463501.bin"
MODEL = REPO / "build/shuyi_nnue/runs/nnue_v2a.bin"
NNUE_MOVE = REPO / "build/shuyi_nnue/nnue_move.exe"


def teacher_top(board: Board, net, device):
    data = np.zeros(1, dtype=train_model.V2_DTYPE)
    data["board"][0] = board.flat
    data["side"][0] = board.side
    data["ply"][0] = board.ply
    hands = np.zeros(18, dtype=np.uint8)
    hands[0:9] = board.remaining[0, 1:10]
    hands[9:18] = board.remaining[1, 1:10]
    data["hand"][0] = hands
    x, g, _ = train_model.make_inputs(data, input_planes=arch_nbtft.PLANES,
                                      a_values=np.array([0.5], dtype=np.float32),
                                      globals_width=arch_nbtft.GLOBALS)
    with torch.no_grad():
        logits = net(x.to(device), g.to(device))[0][0].cpu().numpy()
    mask = board.legal_mask().reshape(-1)
    logits = np.where(mask, logits, -1e9)
    order = np.argsort(-logits)
    return order, logits


def net_scores(board: Board) -> tuple[np.ndarray, np.ndarray]:
    arrays = export.read_model(MODEL)
    idx = patterns.cross_indices(board.flat[None, :])
    g = np.zeros((1, 24), dtype=np.float32)
    g[0, 0:9] = board.remaining[0, 1:10] / 3
    g[0, 9:18] = board.remaining[1, 1:10] / 3
    g[0, 18] = 1.0 if board.side == 0 else -1.0
    g[0, 19] = board.ply / 54
    g[0, 20] = float((board.stones == 0).sum()) / 81
    g[0, 21] = board.raw_score() / 30
    g[0, 22] = 0.05
    g[0, 23] = 0.05
    out = export.numpy_forward(arrays, idx, g)
    return out["cell"][0].reshape(-1), out["num"][0].reshape(-1)


def one_ply_ranking(board: Board, arrays: export.Arrays) -> np.ndarray:
    """Rank legal moves by the net's evaluation of the resulting position."""
    moves = board.legal_moves()
    masked = np.zeros(729, dtype=np.float32) + 1e6
    boards = np.zeros((len(moves), 81), dtype=np.int8)
    for i, (cell, number) in enumerate(moves):
        child = board.clone()
        child.play(cell, number)
        boards[i] = child.flat
    idx = patterns.cross_indices(boards)
    g = np.zeros((len(moves), 24), dtype=np.float32)
    for i, (cell, number) in enumerate(moves):
        child = board.clone()
        child.play(cell, number)
        g[i, 0:9] = child.remaining[0, 1:10] / 3
        g[i, 9:18] = child.remaining[1, 1:10] / 3
        g[i, 18] = 1.0 if child.side == 0 else -1.0
        g[i, 19] = child.ply / 54
        g[i, 20] = float((child.stones == 0).sum()) / 81
        g[i, 21] = child.raw_score() / 30
        g[i, 22] = 0.05
        g[i, 23] = 0.05
    out = export.numpy_forward(arrays, idx, g)
    # Child value is from the child's side to move, so negate for the parent.
    scores = -out["score"]
    for i, (cell, number) in enumerate(moves):
        masked[cell * 9 + (number - 1)] = scores[i]
    return np.argsort(masked)


def search_move(history: list[tuple[int, int]], nodes: int) -> int | None:
    text = " ".join(f"{chr(ord('a') + c % 9)}{c // 9 + 1}-{n}" for c, n in history)
    proc = subprocess.run([str(NNUE_MOVE), "--model", str(MODEL), "--moves", text,
                           "--depth", "64", "--nodes", str(nodes)],
                          capture_output=True, text=True)
    for token in proc.stdout.split():
        pass
    if "best " not in proc.stdout:
        return None
    best = proc.stdout.split("best ")[1].split()[0]
    cell_txt, num_txt = best.split("-")
    cell = (ord(cell_txt[0]) - ord("a")) + (int(cell_txt[1:]) - 1) * 9
    return cell * 9 + (int(num_txt) - 1)


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = arch_nbtft.load_v5(str(TEACHER)).to(device).eval()
    arrays = export.read_model(MODEL)
    rng = np.random.default_rng(11)

    rows = []
    for game in range(6):
        board = Board("nopass")
        history: list[tuple[int, int]] = []
        target_ply = 8 + game * 7
        while board.ply < target_ply:
            moves = board.legal_moves()
            cell, number = moves[int(rng.integers(len(moves)))]
            board.play(cell, number)
            history.append((cell, number))
        order, _ = teacher_top(board, net, device)
        top = int(order[0])
        top5 = set(int(x) for x in order[:5])
        _, num_logits = net_scores(board)
        policy_order = np.argsort(-num_logits)
        try:
            ply_order = one_ply_ranking(board, arrays)
        except Exception as exc:  # noqa: BLE001
            print("one-ply failed:", exc)
            return 1
        found = search_move(history, 40000)
        rows.append((top, top5, policy_order, ply_order, found))
        print(f"ply {board.ply:2d}: policy rank of teacher top1 = "
              f"{int(np.nonzero(policy_order == top)[0][0]):4d}, one-ply = "
              f"{int(np.nonzero(ply_order == top)[0][0]):4d}, search={'hit' if found == top else ('miss(' + str(found) + ')' if found is not None else 'fail')}",
              flush=True)

    n = len(rows)
    print()
    for name, pick in (("policy", lambda r: r[2]), ("one-ply", lambda r: r[3])):
        top1 = sum(1 for r in rows if int(pick(r)[0]) == r[0])
        top5 = sum(1 for r in rows if int(pick(r)[0]) in r[1])
        ranks = [int(np.nonzero(pick(r) == r[0])[0][0]) for r in rows]
        print(f"{name:8s}: teacher top1 at rank1 {top1}/{n}, in teacher top5 {top5}/{n}, "
              f"median rank of teacher top1 = {int(np.median(ranks))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
