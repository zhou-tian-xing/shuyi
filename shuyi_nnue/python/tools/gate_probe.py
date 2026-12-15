#!/usr/bin/env python3
"""Score the NNUE's heads on the positions of the 300 ms gate match.

The validation split answers "how well does the head fit the teacher's self-play
targets".  The gate asks a different question: on the positions a real game
against V0 actually reaches, does the head tell the winner from the loser, and
does the policy put the teacher's move first.  Those are the two quantities the
alpha-beta search consumes, so every accuracy change should be read here too.

For each position before a move it reports, against the terminal total from the
side to move:

  * win head: correlation and BCE against "the mover won", split by margin size;
  * score head: MAE and correlation against the terminal total;
  * the same for the teacher net (a reference for what a strong spatial network
    says on the *same* board), and for V0's hand eval `E0 = P + 0.55 H + A`;
  * policy: does the student's top-1 match the teacher's top-1 and the move the
    engine actually played.

The match file records the exact moves, so this is deterministic and reusable.

    python shuyi_nnue/python/tools/gate_probe.py \
        --match build/shuyi_nnue/runs/match_gate_v2m32b_v0.json \
        --model build/shuyi_nnue/runs/nnue_v2m32b_best.bin
"""

from __future__ import annotations

import argparse
import json
import re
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
from shuyi_nnue import export, patterns  # noqa: E402
from shuyi_nnue.board import Board, raw_scores  # noqa: E402
from shuyi_nnue.model import ShuyiNnue  # noqa: E402

TEACHER = (REPO / "runs/training/tf2-b12c336nbt2-nopass-20261208/gen_021/models"
                  / "tf2-b12c336nbt2-s1212587-d23511651.bin")
PROB_MOVE = REPO / "build/shuyi_prob/prob_move.exe"
POLICY = 729
CELLS = 81


def parse_move(token: str) -> tuple[int, int]:
    """'g3 4' -> (cell, number) in the engine's coordinate system."""
    cell_name, number = token.split()
    x = ord(cell_name[0].lower()) - ord("a")
    y = int(cell_name[1]) - 1
    return y * 9 + x, int(number)


def move_token(cell: int, number: int) -> str:
    return f"{chr(ord('a') + cell % 9)}{cell // 9 + 1}:{number}"


def replay(game: dict, komi: float):
    """(positions, final_total_from_red).  Each position is a dict of the board
    before one move: flat, side, ply, hand, and the move that was played."""
    board = Board("nopass")
    positions = []
    played = []
    for colour, token in game["moves"]:
        cell, number = parse_move(token)
        assert (colour == "red") == (board.side == 0), (colour, board.side)
        positions.append({
            "flat": board.flat.copy(),
            "side": board.side,
            "ply": board.ply,
            "hand": np.concatenate([board.remaining[0, 1:10], board.remaining[1, 1:10]]),
            "move": cell * 9 + number - 1,
        })
        played.append((cell, number))
        assert board.play(cell, number), token
    final_red = float(board.raw_score()) + komi
    return positions, played, final_red


def student_batch(positions: list[dict], a2: float):
    boards = np.stack([p["flat"] for p in positions])
    sides = np.array([p["side"] for p in positions], dtype=np.uint8)
    plies = np.array([p["ply"] for p in positions], dtype=np.uint8)
    raw = raw_scores(boards).astype(np.float32)
    a_half = np.full(len(positions), a2, dtype=np.float32)  # a_half = 2 * A
    idx = patterns.cross_indices(boards)
    from train_distill import globals_batch
    g = globals_batch(boards, sides, plies, raw, a_half)
    return idx, g, sides


def teacher_pass(net, device, positions: list[dict], komi: float, batch: int = 16):
    n = len(positions)
    data = np.zeros(n, dtype=train_model.V2_DTYPE)
    for i, p in enumerate(positions):
        data["board"][i] = p["flat"]
        data["side"][i] = p["side"]
        data["ply"][i] = p["ply"]
        data["hand"][i] = p["hand"]
    x, g, _ = train_model.make_inputs(
        data, input_planes=arch_nbtft.PLANES,
        a_values=np.full(n, komi, dtype=np.float32), globals_width=arch_nbtft.GLOBALS)
    logits = np.empty((n, POLICY), dtype=np.float32)
    win = np.empty(n, dtype=np.float32)
    score = np.empty(n, dtype=np.float32)
    with torch.no_grad():
        for begin in range(0, n, batch):
            end = min(begin + batch, n)
            out = net(x[begin:end].to(device), g[begin:end].to(device))
            logits[begin:end] = out[0].cpu().numpy()
            win[begin:end] = out[1].cpu().numpy()
            score[begin:end] = out[2].cpu().numpy() * 30.0
    return logits, win, score


_E0 = re.compile(r"total_stm=([-+]?[0-9]*\.?[0-9]+)")


def e0_scores(tokens_by_game: list[list[str]], plies_by_game: list[list[int]],
              komi: float) -> np.ndarray:
    """V0's static eval on the given prefix plies of every game, via prob_move."""
    values = []
    for tokens, plies in zip(tokens_by_game, plies_by_game):
        for ply in plies:
            moves = " ".join(tokens[:ply])
            out = subprocess.run(
                [str(PROB_MOVE), "--moves", moves, "--eval-only", "--gamma", "0",
                 "--a", str(komi)], capture_output=True, text=True, check=True).stdout
            m = _E0.search(out)
            values.append(float(m.group(1)) if m else float("nan"))
    return np.asarray(values, dtype=np.float32)


def top_cells(logits: np.ndarray, legal: np.ndarray) -> np.ndarray:
    """Cell marginal of masked action logits; argmax over cells."""
    masked = np.where(legal, logits, -1e9)
    cell = masked.reshape(-1, CELLS, 9)
    best = cell.max(axis=2)
    return best.argmax(axis=1)


def top_actions(logits: np.ndarray, legal: np.ndarray) -> np.ndarray:
    masked = np.where(legal, logits, -1e9)
    return masked.argmax(axis=1)


def binary_metrics(pred: np.ndarray, won: np.ndarray) -> str:
    bce = float(np.mean(-(won * np.log(np.clip(pred, 1e-6, 1))
                          + (1 - won) * np.log(np.clip(1 - pred, 1e-6, 1)))))
    corr = float(np.corrcoef(pred, won)[0, 1]) if pred.std() > 0 and won.std() > 0 else float("nan")
    wrong = (pred > 0.5) != (won > 0.5)
    confident_wrong = wrong & (np.abs(pred - 0.5) > 0.2)
    return (f"BCE {bce:.3f} corr {corr:+.3f} mean {pred.mean():.3f} "
            f"sign-wrong {wrong.mean():.2f} confident-wrong {confident_wrong.mean():.2f}")


def within_side_corr(pred: np.ndarray, target: np.ndarray, sides: np.ndarray) -> float:
    """Correlation after removing each side's mean.

    The alpha-beta search orders siblings, which all have the same side to move,
    so a constant "side-to-move" bias is harmless; what matters is whether the
    head ranks positions of one side correctly.  The plain correlation mixes the
    two and is dominated by how well the colour prior transfers.
    """
    a = pred.astype(np.float64).copy()
    b = target.astype(np.float64).copy()
    for sd in (0, 1):
        m = sides == sd
        if m.any():
            a[m] -= a[m].mean()
            b[m] -= b[m].mean()
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--match", default=str(REPO / "build/shuyi_nnue/runs/match_gate_v2m32b_v0.json"))
    parser.add_argument("--model", default=str(REPO / "build/shuyi_nnue/runs/nnue_v2m32b_best.bin"))
    parser.add_argument("--torch-model", default="",
                        help="torch checkpoint from a --trunk-blocks training run "
                             "(takes precedence over --model)")
    parser.add_argument("--teacher", default=str(TEACHER))
    parser.add_argument("--komi", type=float, default=1.0)
    parser.add_argument("--stride", type=int, default=1, help="evaluate every Nth ply")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-teacher", action="store_true")
    parser.add_argument("--no-e0", action="store_true")
    parser.add_argument("--json", default="")
    args = parser.parse_args()

    games = json.loads(Path(args.match).read_text(encoding="utf-8"))
    positions, tokens_by_game, finals, plies_by_game = [], [], [], []
    game_of = []
    for g, game in enumerate(games):
        pos, played, final_red = replay(game, args.komi)
        assert abs(final_red - float(game["total"])) < 1e-6, (final_red, game["total"])
        plies = list(range(0, len(pos), args.stride))
        for ply in plies:
            positions.append(pos[ply])
            game_of.append(g)
        tokens_by_game.append([move_token(c, n) for c, n in played])
        plies_by_game.append(plies)
        finals.append(final_red)
    sides = np.array([p["side"] for p in positions])
    plies = np.array([p["ply"] for p in positions])
    final_mover = np.array([
        finals[g] if p["side"] == 0 else -finals[g]
        for p, g in zip(positions, game_of)], dtype=np.float32)
    won = (final_mover > 0).astype(np.float32)
    print(f"{len(games)} games, {len(positions)} positions (stride {args.stride}), "
          f"A={args.komi}; final mover margin std {final_mover.std():.2f} "
          f"|m|>=8: {(np.abs(final_mover) >= 8).mean():.2f}")

    # Student.
    idx, g, _ = student_batch(positions, 2.0 * args.komi)
    if args.torch_model:
        model = ShuyiNnue.from_checkpoint(args.torch_model)
        contest = None
        if model.spatial:
            boards = np.stack([p["flat"] for p in positions])
            contest = export.contest_from_boards(boards)
        with torch.no_grad():
            out = model(torch.from_numpy(idx.astype(np.int64)), torch.from_numpy(g),
                        None if contest is None else torch.from_numpy(contest))
        # ShuyiNnue.forward returns the win *logit* (the loss is BCE-with-logits);
        # the exported numpy_forward already applies the sigmoid.  Normalise here.
        s_win = torch.sigmoid(out["win"]).numpy()
        s_score = out["score"].numpy()
        s_num = out["num"].reshape(-1, POLICY).numpy()
    else:
        arrays = export.read_model(args.model)
        contest = None
        if arrays.spatial:
            boards = np.stack([p["flat"] for p in positions])
            contest = export.contest_from_boards(boards)
        out = export.numpy_forward(arrays, idx, g, contest)
        s_win, s_score, s_num = out["win"], out["score"], out["num"].reshape(-1, POLICY)
    # Legal mask.
    legal = np.zeros((len(positions), POLICY), dtype=bool)
    for i, p in enumerate(positions):
        board = Board("nopass", p["flat"].reshape(9, 9).astype(np.int8))
        board.side = int(p["side"])
        board.ply = int(p["ply"])
        legal[i] = board.legal_mask().reshape(POLICY)

    # Teacher.
    t_win = t_score = t_logits = None
    if not args.no_teacher:
        device = torch.device(args.device)
        teacher = arch_nbtft.load_v5(args.teacher).to(device).eval()
        t_logits, t_win, t_score = teacher_pass(teacher, device, positions, args.komi)

    # V0 baseline E0.
    e0 = None
    if not args.no_e0 and PROB_MOVE.exists():
        e0 = e0_scores(tokens_by_game, plies_by_game, args.komi)

    def section(name: str, mask: np.ndarray):
        n = int(mask.sum())
        if n == 0:
            return
        print(f"\n== {name} (n={n}) ==")
        w = won[mask]
        fm = final_mover[mask]
        print(f"  final mover mean {fm.mean():+.2f} std {fm.std():.2f}  mover-win {w.mean():.2f}")
        print(f"  student win : {binary_metrics(s_win[mask], w)}")
        print(f"  student within-side: win corr {within_side_corr(s_win[mask], w, sides[mask]):+.3f} "
              f"score corr {within_side_corr(s_score[mask], fm, sides[mask]):+.3f}")
        print(f"  student score: MAE {np.abs(s_score[mask] - fm).mean():.2f} "
              f"corr {np.corrcoef(s_score[mask], fm)[0, 1]:+.3f} "
              f"mean {s_score[mask].mean():+.2f} std {s_score[mask].std():.2f}")
        if t_win is not None:
            print(f"  teacher win : {binary_metrics(t_win[mask], w)}")
            print(f"  teacher within-side: win corr {within_side_corr(t_win[mask], w, sides[mask]):+.3f} "
                  f"score corr {within_side_corr(t_score[mask], fm, sides[mask]):+.3f}")
            print(f"  teacher score: MAE {np.abs(t_score[mask] - fm).mean():.2f} "
                  f"corr {np.corrcoef(t_score[mask], fm)[0, 1]:+.3f} "
                  f"mean {t_score[mask].mean():+.2f} std {t_score[mask].std():.2f}")
            print(f"  student vs teacher win: corr {np.corrcoef(s_win[mask], t_win[mask])[0, 1]:+.3f} "
                  f"mean|diff| {np.abs(s_win[mask] - t_win[mask]).mean():.3f}")
        if e0 is not None:
            print(f"  E0 (V0 eval) : MAE {np.abs(e0[mask] - fm).mean():.2f} "
                  f"corr {np.corrcoef(e0[mask], fm)[0, 1]:+.3f} "
                  f"mean {e0[mask].mean():+.2f} std {e0[mask].std():.2f}")

    print(f"\nstudent win: {binary_metrics(s_win, won)}")
    section("all positions", np.ones(len(positions), dtype=bool))
    section("decisive |final| >= 8", np.abs(final_mover) >= 8)
    section("close |final| < 8", np.abs(final_mover) < 8)
    section("mover lost", won < 0.5)
    section("mover won", won > 0.5)
    section("early plies < 20", plies < 20)
    section("late plies >= 40", plies >= 40)

    # Policy: the move the engine played is the alpha-beta choice, the teacher's
    # top-1 is what a strong spatial policy would order first.
    print("\n== policy on gate positions ==")
    played_idx = []
    for gidx, game in enumerate(games):
        for ply, (colour, token) in enumerate(game["moves"]):
            if ply % args.stride == 0:
                cell, number = parse_move(token)
                played_idx.append(cell * 9 + number - 1)
    played_idx = np.array(played_idx, dtype=np.int64)
    s_top = top_actions(s_num, legal)
    s_cell = top_cells(s_num, legal)
    played_cell = played_idx // 9
    t_top = t_cell = None
    print(f"  student top-1 == played move: {(s_top == played_idx).mean():.3f} "
          f"| cell: {(s_cell == played_cell).mean():.3f}")
    if t_logits is not None:
        t_top = top_actions(t_logits, legal)
        t_cell = top_cells(t_logits, legal)
        print(f"  teacher top-1 == played move: {(t_top == played_idx).mean():.3f} "
              f"| cell: {(t_cell == played_cell).mean():.3f}")
        print(f"  student top-1 == teacher top-1: {(s_top == t_top).mean():.3f} "
              f"| cell: {(s_cell == t_cell).mean():.3f}")
        print(f"  teacher top-1 == student top-5: "
              f"{np.mean([t_top[i] in np.argsort(-np.where(legal[i], s_num[i], -1e9))[:5] for i in range(len(played_idx))]):.3f}")

    # Worst value misses, for the record.
    print("\n== largest student win misses (pred > 0.7, mover lost) ==")
    bad = np.where((s_win > 0.7) & (won < 0.5))[0]
    bad = bad[np.argsort(-(s_win[bad] - 0.5))][:6]
    for i in bad:
        gidx = game_of[i]
        extra = ""
        if t_win is not None:
            extra += f" teacher win {t_win[i]:.2f}"
        if e0 is not None:
            extra += f" E0 {e0[i]:+.1f}"
        print(f"  game {gidx + 1} ply {plies[i]:2d} side {'red' if sides[i] == 0 else 'black'}: "
              f"student win {s_win[i]:.2f} score {s_score[i]:+.1f} final {final_mover[i]:+.1f}{extra}")

    if args.json:
        np.savez(args.json, s_win=s_win, s_score=s_score, t_win=t_win,
                 t_score=t_score, e0=e0, final_mover=final_mover,
                 played=played_idx, s_top=s_top, t_top=t_top, s_cell=s_cell, t_cell=t_cell)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
