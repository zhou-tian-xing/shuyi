#!/usr/bin/env python3
"""How finely do the value heads separate the moves that matter?

The 0-5 match and the ranking diagnostic (`diagnose_ranking.py`) both point at the
value function, but "the value is noisy" is not actionable until it is measured in
the right units.  The search does not need the absolute score of a position; it
needs to order the *siblings* at one node.  So the quantity that decides strength
is:

    among the moves the teacher likes, how much does our own head vary?

If that spread is small compared with the head's error, the search is flipping a
coin.  This script measures, for a handful of random positions:

  * the one-ply spread of the student's score head and win head over the teacher's
    best 20 moves (the "signal" the search must resolve),
  * the same spread over the student's own best 20 (for reference),
  * the spread over all legal moves (context),
  * how well the student orders moves the teacher's one-ply score orders
    (Spearman), which says whether the student's value is aligned at all.

The teacher is the v5 trunk; "one-ply" means the head is evaluated on the position
after the move and the sign is flipped, which is exactly what a depth-1 leaf does.

    python shuyi_nnue/python/tools/diagnose_value.py --positions 8 --model \
        build/shuyi_nnue/runs/nnue_v2a.bin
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
from shuyi_nnue import export, patterns  # noqa: E402

TEACHER = REPO / "runs/training/tf2-b12c336nbt2-nopass-20261208/gen_019/models/tf2-b12c336nbt2-s1181419-d22463501.bin"


def student_inputs(boards: list[Board]):
    flat = np.stack([b.flat for b in boards])
    idx = patterns.cross_indices(flat)
    g = np.zeros((len(boards), 24), dtype=np.float32)
    for i, b in enumerate(boards):
        g[i, 0:9] = b.remaining[0, 1:10] / 3.0
        g[i, 9:18] = b.remaining[1, 1:10] / 3.0
        g[i, 18] = 1.0 if b.side == 0 else -1.0
        g[i, 19] = b.ply / 54.0
        g[i, 20] = float((b.stones == 0).sum()) / 81.0
        g[i, 21] = b.raw_score() / 30.0
        g[i, 22] = 0.05
        g[i, 23] = 0.05
    return idx, g


def teacher_inputs(boards: list[Board], a_value: float = 0.5):
    n = len(boards)
    data = np.zeros(n, dtype=train_model.V2_DTYPE)
    for i, p in enumerate(boards):
        data["board"][i] = p.flat
        data["side"][i] = p.side
        data["ply"][i] = p.ply
        hands = np.zeros(18, dtype=np.uint8)
        hands[0:9] = p.remaining[0, 1:10]
        hands[9:18] = p.remaining[1, 1:10]
        data["hand"][i] = hands
    return train_model.make_inputs(data, input_planes=arch_nbtft.PLANES,
                                   a_values=np.full(n, a_value, dtype=np.float32),
                                   globals_width=arch_nbtft.GLOBALS)


def teacher_pass(net, device, boards: list[Board]):
    """Policy logits, win and score (points), all from each board's own side."""
    x, g, _ = teacher_inputs(boards)
    with torch.no_grad():
        logits, win, score = net(x.to(device), g.to(device))[:3]
    return logits.cpu().numpy(), win.cpu().numpy(), score.cpu().numpy() * 30.0


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return float("nan")
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denom = np.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / denom) if denom > 0 else float("nan")


def spread(values: np.ndarray, k: int) -> float:
    """max-min over the k largest values."""
    top = np.sort(values)[-k:] if len(values) >= k else values
    return float(top.max() - top.min())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--positions", type=int, default=8)
    parser.add_argument("--model", default=str(REPO / "build/shuyi_nnue/runs/nnue_v2a.bin"))
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--root-cells", type=int, default=40,
                        help="root cell shortlist the C++ search uses")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    teacher = arch_nbtft.load_v5(str(TEACHER)).to(device).eval()
    arrays = export.read_model(args.model)
    rng = np.random.default_rng(args.seed)

    rows = []
    for game in range(args.positions):
        board = Board("nopass")
        target_ply = 8 + game * 7
        while board.ply < target_ply:
            moves = board.legal_moves()
            if not moves:
                board.pass_turn()
                continue
            board.play(*moves[int(rng.integers(len(moves)))])

        moves = board.legal_moves()
        if not moves:
            continue
        children = []
        for cell, number in moves:
            child = board.clone()
            child.play(cell, number)
            children.append(child)

        _, t_win, t_score = teacher_pass(teacher, device, children)
        s_idx, s_g = student_inputs(children)
        flat = np.stack([b.flat for b in children])
        s_contest = export.contest_from_boards(flat)
        out = export.numpy_forward(arrays, s_idx, s_g,
                                   s_contest if arrays.spatial else None)
        s_score = -out["score"]
        s_win = -out["win"]
        # teacher heads are from the child's side to move: negate for the parent
        t_score = -t_score
        t_win = -t_win

        n = len(moves)
        k = min(args.top, n)
        t_top = np.argsort(-t_score)[:k]
        s_top = np.argsort(-s_score)[:k]
        w_top = np.argsort(-s_win)[:k]

        # Root recall: the C++ root keeps `rootCells` best cells from the policy,
        # so a move whose cell is outside that set is never searched.
        p_idx, p_g = student_inputs([board])
        p_contest = export.contest_from_boards(board.flat[None, :])
        p_cell = export.numpy_forward(arrays, p_idx, p_g,
                                      p_contest if arrays.spatial else None)["cell"][0]
        keep = set(np.argsort(-p_cell)[: args.root_cells].tolist())
        move_cells = np.array([c for c, _ in moves])
        t1_cell = int(move_cells[t_top[0]])
        t5_cells = move_cells[t_top[:5]]

        rows.append(dict(
            ply=board.ply, moves=n,
            t_score_spread=spread(t_score, args.top),
            s_score_spread=spread(s_score, args.top),
            w_win_spread=spread(s_win, args.top),
            s_score_on_t=t_score[t_top].max() - t_score[t_top].min(),
            s_on_t=s_score[t_top].max() - s_score[t_top].min(),
            w_on_t=s_win[t_top].max() - s_win[t_top].min(),
            s_w_on_s=s_win[s_top].max() - s_win[s_top].min(),
            s_score_all=spread(t_score, n),
            s_all=spread(s_score, n),
            rho_score=spearman(t_score, s_score),
            rho_win=spearman(t_win, s_win),
            t_rho_sw=spearman(t_score, t_win),
            s_rho_sw=spearman(s_score, s_win),
            t1_in_root=1.0 if t1_cell in keep else 0.0,
            t5_in_root=float(sum(1 for c in t5_cells if c in keep)) / len(t5_cells),
        ))
        r = rows[-1]
        print(f"ply {r['ply']:2d} ({n:3d} moves): teacher-score top{k} spread "
              f"{r['t_score_spread']:.2f} | our-score over teacher top{k} "
              f"{r['s_on_t']:.2f} | our-win over teacher top{k} {r['w_on_t']:.3f} "
              f"| rho(score) {r['rho_score']:+.2f}", flush=True)

    def mean(key: str) -> float:
        return float(np.nanmean([r[key] for r in rows]))

    print()
    print(f"{len(rows)} positions, mean over positions:")
    print(f"  teacher score spread over its top20   {mean('t_score_spread'):6.2f} pts")
    print(f"  our score spread over its own top20   {mean('s_score_spread'):6.2f} pts")
    print(f"  our win   spread over its own top20   {mean('w_win_spread'):6.3f}")
    print(f"  --- over the teacher's top20 (the moves that matter) ---")
    print(f"  teacher score                         {mean('s_score_on_t'):6.2f} pts")
    print(f"  our score                             {mean('s_on_t'):6.2f} pts")
    print(f"  our win                               {mean('w_on_t'):6.3f}")
    print(f"  our win over our own top20 score      {mean('s_w_on_s'):6.3f}")
    print(f"  all-move spread: teacher {mean('s_score_all'):5.2f} / ours {mean('s_all'):5.2f} pts")
    print(f"  rho(teacher score, our score) {mean('rho_score'):+.3f}   "
          f"rho(teacher win, our win) {mean('rho_win'):+.3f}")
    print(f"  rho(score, win) within teacher {mean('t_rho_sw'):+.3f} / ours {mean('s_rho_sw'):+.3f}")
    print(f"  root recall: teacher top1 in our top-{args.root_cells} cells "
          f"{mean('t1_in_root'):.2f}, teacher top5 {mean('t5_in_root'):.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
