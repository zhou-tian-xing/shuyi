#!/usr/bin/env python3
"""Play the isolated ONNX score engine against the strongest mainline model.

Two conditions, both with the same setting on both sides:

  visits  N   -- both engines get exactly N simulations per move
  time    MS  -- both engines get the same wall-clock budget per move

The script owns the game (Python implements the nopass blocking rules), asks
the side to move for a move over the engine protocol, and mirrors every move
into both engines.  Colours are swapped across the chosen opening set.

    python numerith_onnx/tools/match_mainline.py --mode both --games 20 \
        --a 1 --main-config runs/.../mixed11.cfg --opening-set diverse

Results are written under runs/onnx_match/ (git-ignored) and printed at the
end.
"""
import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "protocol" / "tests"))

from engine_client import EngineProcess  # noqa: E402

RED, BLACK = 0, 1
SIDE_NAME = ("red", "black")
A_VALUE = 0.5

FILES = "abcdefghi"


def cell_of(square):
    return (int(square[1]) - 1) * 9 + (ord(square[0]) - ord("a"))


NEIGHBOURS = []
for cell in range(81):
    x, y = cell % 9, cell // 9
    near = [cell]
    if x > 0:
        near.append(cell - 1)
    if x < 8:
        near.append(cell + 1)
    if y > 0:
        near.append(cell - 9)
    if y < 8:
        near.append(cell + 9)
    NEIGHBOURS.append(near)


@dataclass
class State:
    board: list = field(default_factory=lambda: [None] * 81)
    remaining: list = field(default_factory=lambda: [[3] * 10, [3] * 10])
    side: int = RED
    stones: int = 0
    history: list = field(default_factory=list)

    def reach(self, cell):
        best = 0
        for near in NEIGHBOURS[cell]:
            stone = self.board[near]
            if stone is not None and stone[0] != self.side:
                best = max(best, stone[1])
        return best

    def legal(self, cell, number):
        if not (0 <= cell < 81) or not (1 <= number <= 9):
            return False
        if self.board[cell] is not None:
            return False
        if self.remaining[self.side][number] <= 0:
            return False
        return number > self.reach(cell)

    def legal_moves(self):
        moves = []
        for cell in range(81):
            if self.board[cell] is not None:
                continue
            for number in range(1, 10):
                if self.remaining[self.side][number] > 0 and number > self.reach(cell):
                    moves.append((cell, number))
                    break  # one number per cell is enough for "any legal move"
        return moves

    def play(self, cell, number):
        if not self.legal(cell, number):
            return False
        self.board[cell] = (self.side, number)
        self.remaining[self.side][number] -= 1
        self.history.append((self.side, cell, number))
        self.stones += 1
        self.side ^= 1
        return True

    def game_over(self):
        return self.stones >= 54 or not self.legal_moves()

    def raw_score(self):
        total = 0
        for cell in range(81):
            red = black = 0
            for near in NEIGHBOURS[cell]:
                stone = self.board[near]
                if stone is None:
                    continue
                if stone[0] == RED:
                    red = max(red, stone[1])
                else:
                    black = max(black, stone[1])
            total += (red > black) - (red < black)
        return total

    def result(self, a_value):
        total = self.raw_score() + a_value
        winner = "red" if total > 0 else ("black" if total < 0 else "draw")
        return total, winner


def square_name(cell):
    return FILES[cell % 9] + str(cell // 9 + 1)


def parse_move(text):
    if text.strip() == "pass":
        return None
    parts = text.split()
    if len(parts) != 2:
        raise ValueError(f"bad move reply: {text!r}")
    square, number = parts
    return cell_of(square), int(number)


def command_ok(engine, command, what):
    reply = engine.command(command)
    if not reply.ok:
        raise RuntimeError(f"{what}: `{command}` -> {reply}")
    return reply.text


def configure(engine, model, visits, time_ms, backend, a_value):
    command_ok(engine, "ruleset nopass", "ruleset")
    reply = engine.command(f"set_model {model}")
    if not reply.ok:
        raise RuntimeError(f"set_model {model}: {reply}")
    command_ok(engine, "set_engine mcts_nn", "engine")
    command_ok(engine, f"set_backend {backend}", "backend")
    command_ok(engine, f"set_a {a_value}", "A")
    command_ok(engine, "set_visits " + (str(visits) if visits else "0"), "visits")
    command_ok(engine, f"set_time {time_ms}", "time")


def run_condition(main, onnx, main_model, onnx_model, main_backend, b_backend, a_extra,
                  b_extra, condition, games, openings, visits, time_ms, out_dir, seed,
                  a_value, main_visits=None):
    main_budget = visits if main_visits is None else main_visits
    # A previous condition left stones on the board; `ruleset` is only legal
    # before the first move of a game.
    for engine in (main, onnx):
        command_ok(engine, "clear_board", "clear")
    configure(main, main_model, main_budget, time_ms, main_backend, a_value)
    configure(onnx, onnx_model, visits, time_ms, b_backend, a_value)
    for command in (part.strip() for part in a_extra.split(";")):
        if command:
            command_ok(main, command, "A extra")
    for command in (part.strip() for part in b_extra.split(";")):
        if command:
            command_ok(onnx, command, "B extra")

    records = []

    def avg_visits(values):
        known = [v for v in values if isinstance(v, int)]
        return sum(known) / len(known) if known else 0.0

    for game_index in range(games):
        opening = openings[(game_index // 2) % len(openings)]
        onnx_is_red = game_index % 2 == 0
        state = State()
        for engine in (main, onnx):
            command_ok(engine, "clear_board", "clear")
        for cell, number in opening:
            side = state.side
            if not state.play(cell, number):
                raise RuntimeError(f"opening move illegal in Python: {square_name(cell)}:{number}")
            token = f"play {SIDE_NAME[side]} {square_name(cell)} {number}"
            command_ok(main, token, "opening")
            command_ok(onnx, token, "opening")

        times = {"main": [], "onnx": []}
        visit_counts = {"main": [], "onnx": []}
        moves = []
        while not state.game_over():
            side = state.side
            onnx_to_move = (side == RED) == onnx_is_red
            engine = onnx if onnx_to_move else main
            tag = "onnx" if onnx_to_move else "main"
            if condition == "visits":
                side_visits = main_budget if tag == "main" else visits
                command = f"genmove {SIDE_NAME[side]} {side_visits}"
            else:
                command = f"genmove {SIDE_NAME[side]} 0"
            started = time.time()
            reply = engine.command(command, timeout=180)
            elapsed = time.time() - started
            if not reply.ok:
                raise RuntimeError(
                    f"game {game_index + 1}: {tag} genmove failed at ply {state.stones}: {reply}")
            # The final info line is the completed search.  Record its visit count
            # so a time-limit match can be checked against the clock, not inferred
            # from the wall time.
            final_info = reply.infos[-1] if reply.infos else {}
            reported_visits = final_info.get("visits")
            if isinstance(reported_visits, int) and reported_visits >= 0:
                visit_counts[tag].append(reported_visits)
            else:
                visit_counts[tag].append(None)
            move = parse_move(reply.text)
            if move is None:
                raise RuntimeError(f"game {game_index + 1}: nopass engine returned pass")
            cell, number = move
            if not state.play(cell, number):
                raise RuntimeError(
                    f"game {game_index}: {tag} returned illegal {square_name(cell)}:{number}")
            token = f"play {SIDE_NAME[side]} {square_name(cell)} {number}"
            command_ok(main, token, "mirror")
            command_ok(onnx, token, "mirror")
            times[tag].append(elapsed)
            moves.append((tag, square_name(cell), number))

        # A terminal position must look terminal to the engines too.
        side = state.side
        probe = (onnx if (side == RED) == onnx_is_red else main).command(
            f"genmove {SIDE_NAME[side]} 1")
        if probe.ok:
            raise RuntimeError(
                f"game {game_index}: Python says terminal, engine still plays: {probe}")

        total, winner = state.result(a_value)
        onnx_score = total if onnx_is_red else -total
        record = {
            "game": game_index,
            "a_value": a_value,
            "opening": [[square_name(cell), number] for cell, number in opening],
            "onnx": "red" if onnx_is_red else "black",
            "opponent": "black" if onnx_is_red else "red",
            "winner": winner,
            "total_score_red": total,
            "onnx_margin": onnx_score,
            "plies": state.stones,
            "onnx_moves": sum(1 for tag, _, _ in moves if tag == "onnx"),
            "main_moves": sum(1 for tag, _, _ in moves if tag == "main"),
            "onnx_time_avg_ms": 1000.0 * sum(times["onnx"]) / max(1, len(times["onnx"])),
            "main_time_avg_ms": 1000.0 * sum(times["main"]) / max(1, len(times["main"])),
            "onnx_visit_counts": visit_counts["onnx"],
            "main_visit_counts": visit_counts["main"],
            "moves": moves,
        }
        records.append(record)
        print(
            f"[{condition}] game {game_index + 1}/{games}: "
            f"ONNX {'red' if onnx_is_red else 'black'} {winner} "
            f"P+{a_value}={total:+.1f} (ONNX {onnx_score:+.1f}) "
            f"plies={state.stones} "
            f"t={record['onnx_time_avg_ms']:.0f}/{record['main_time_avg_ms']:.0f}ms "
            f"rootv={avg_visits(visit_counts['onnx']):.0f}/{avg_visits(visit_counts['main']):.0f}",            flush=True,
        )

    onnx_wins = sum(1 for r in records if r["winner"] == ("red" if r["onnx"] == "red" else "black"))
    losses = sum(1 for r in records if r["winner"] not in ("draw", ("red" if r["onnx"] == "red" else "black")))
    draws = len(records) - onnx_wins - losses
    score = (onnx_wins + 0.5 * draws) / len(records)
    summary = {
        "condition": condition,
        "a_value": a_value,
        "visits": visits if condition == "visits" else 0,
        "main_visits": main_budget if condition == "visits" else 0,
        "time_ms": time_ms if condition == "time" else 0,
        "games": len(records),
        "onnx_wins": onnx_wins,
        "draws": draws,
        "losses": losses,
        "onnx_score": score,
        "onnx_avg_margin": sum(r["onnx_margin"] for r in records) / len(records),
        "onnx_avg_ms": sum(r["onnx_time_avg_ms"] for r in records) / len(records),
        "main_avg_ms": sum(r["main_time_avg_ms"] for r in records) / len(records),
        "onnx_avg_visits": avg_visits([v for r in records for v in r["onnx_visit_counts"]]),
        "main_avg_visits": avg_visits([v for r in records for v in r["main_visit_counts"]]),
        "records": records,
        "seed": seed,
    }
    path = out_dir / f"match_{condition}.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[{condition}] ONNX {onnx_wins}-{draws}-{losses}, score {score:.3f}, "
        f"avg margin {summary['onnx_avg_margin']:+.2f}, "
        f"avg time {summary['onnx_avg_ms']:.0f}/{summary['main_avg_ms']:.0f} ms, "
        f"avg visits {summary['onnx_avg_visits']:.0f}/{summary['main_avg_visits']:.0f} -> {path}",
        flush=True,
    )
    return summary


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-engine", default="build-cuda/shuyi_engine.exe")
    parser.add_argument("--onnx-engine", default="numerith_onnx/build/numerith_onnx_engine.exe")
    parser.add_argument(
        "--main-model",
        default="runs/training/b10c128-nopass-20261128b/models/b10c128-s403675-d4343942.bin",
    )
    parser.add_argument("--onnx-model", default="numerith_onnx/model/numerith_fp32.onnx")
    parser.add_argument("--main-backend", choices=("cuda", "cpu"), default="cuda")
    # Generic B-side overrides, used for a mainline-vs-mainline control.
    parser.add_argument("--b-engine", default=None)
    parser.add_argument("--b-model", default=None)
    parser.add_argument("--b-backend", choices=("onnx", "cuda", "cpu"), default="onnx")
    parser.add_argument("--a-extra", default="", help="';'-separated protocol commands for A")
    parser.add_argument("--b-extra", default="", help="';'-separated protocol commands for B")
    parser.add_argument("--a", type=float, default=A_VALUE,
                        help=f"A value for both sides (default {A_VALUE})")
    parser.add_argument("--main-config", default=None,
                        help="startup --config for the mainline engine (utility weights)")
    parser.add_argument("--games", type=int, default=6)
    parser.add_argument("--visits", type=int, default=64)
    parser.add_argument("--main-visits", type=int, default=None,
                        help="override the mainline visit budget (B/ONNX keeps --visits)")
    parser.add_argument("--time", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--mode", choices=("visits", "time", "both"), default="both")
    parser.add_argument("--opening-set", choices=("small", "diverse"), default="small")
    parser.add_argument("--out-dir", default="runs/onnx_match")
    args = parser.parse_args(argv[1:])
    if args.games % 2:
        parser.error("--games must be even so colours are balanced")

    small_openings = [
        [],
        [(cell_of("e5"), 5), (cell_of("a5"), 1)],
        [(cell_of("a1"), 1), (cell_of("i9"), 1)],
    ]
    # Ten fixed openings; 20 games give each one both colours.  They are all
    # legal under nopass (a second move either has no enemy neighbour or exceeds
    # the neighbour's number).
    diverse_openings = [
        [],
        [(cell_of("e5"), 5)],
        [(cell_of("e5"), 5), (cell_of("a5"), 1)],
        [(cell_of("a1"), 1), (cell_of("i9"), 1)],
        [(cell_of("c3"), 2), (cell_of("g7"), 2)],
        [(cell_of("e5"), 5), (cell_of("e6"), 6)],
        [(cell_of("a5"), 1), (cell_of("e5"), 5)],
        [(cell_of("c7"), 3), (cell_of("g3"), 3)],
        [(cell_of("b2"), 1), (cell_of("h8"), 1)],
        [(cell_of("d4"), 2), (cell_of("f6"), 2)],
    ]
    openings = small_openings if args.opening_set == "small" else diverse_openings
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = REPO / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    b_engine_path = args.b_engine or args.onnx_engine
    b_model = args.b_model or args.onnx_model
    main_config = None
    if args.main_config:
        main_config = Path(args.main_config)
        if not main_config.is_absolute():
            main_config = REPO / main_config
        if not main_config.is_file():
            parser.error(f"main config not found: {main_config}")
    main_args = ("--config", str(main_config)) if main_config else ()
    main_engine = EngineProcess(REPO / args.main_engine, cwd=str(REPO), args=main_args)
    onnx_engine = EngineProcess(REPO / b_engine_path, cwd=str(REPO))
    try:
        print("main capabilities:", main_engine.command("capabilities").text, flush=True)
        print("onnx capabilities:", onnx_engine.command("capabilities").text, flush=True)
        summaries = []
        if args.mode in ("visits", "both"):
            summaries.append(
                run_condition(main_engine, onnx_engine, args.main_model, b_model,
                              args.main_backend, args.b_backend, args.a_extra, args.b_extra,
                              "visits", args.games, openings, args.visits, 0, out_dir,
                              args.seed, args.a, args.main_visits))
        if args.mode in ("time", "both"):
            summaries.append(
                run_condition(main_engine, onnx_engine, args.main_model, b_model,
                              args.main_backend, args.b_backend, args.a_extra, args.b_extra,
                              "time", args.games, openings, 0, args.time, out_dir, args.seed,
                              args.a))
        combined = {
            "main_model": args.main_model,
            "main_backend": args.main_backend,
            "main_config": str(main_config) if main_config else None,
            "onnx_model": b_model,
            "b_backend": args.b_backend,
            "b_engine": b_engine_path,
            "a_value": args.a,
            "opening_set": args.opening_set,
            "openings": [[[square_name(cell), number] for cell, number in opening] for opening in openings],
            "conditions": summaries,
        }
        (out_dir / "match_summary.json").write_text(
            json.dumps(combined, indent=2), encoding="utf-8")
    finally:
        main_engine.close()
        onnx_engine.close()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
