#!/usr/bin/env python3
"""Check that the engine's terminal score agrees with the reference rule.

Plays short games through the protocol, then asks `analyze` for the side to move
and compares the engine's score with training/rule_probe.py recomputing it from
the moves.  The match harness reads the engine number, so this is the end-to-end
check that the number matches the rules.

    python tools/research/terminal_score_probe.py
    python tools/research/terminal_score_probe.py --model data/test_models/classic-v2.bin \
        --ruleset classic --games 3 --visits 16
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "protocol" / "tests"))
sys.path.insert(0, str(ROOT / "training"))
from engine_client import EngineProcess  # noqa: E402
from rule_probe import raw_score  # noqa: E402

COLUMNS = "abcdefghi"


def cell_index(name):
    return (int(name[1:]) - 1) * 9 + COLUMNS.index(name[0])


def play(engine, visits, a):
    engine.command("clear_board")
    engine.command(f"set_a {a}")
    engine.command(f"set_visits {visits}")
    turn, moves = "red", []
    for _ in range(54):
        reply = engine.command(f"genmove {turn}", timeout=300)
        if not reply.ok:
            break
        move = reply.text.strip()
        if move == "pass":
            turn = "black" if turn == "red" else "red"
            continue
        cell, _, number = move.partition(" ")
        moves.append((turn, cell, int(number)))
        engine.command(f"play {turn} {move}")
        turn = "black" if turn == "red" else "red"
    return moves, turn


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", default=str(ROOT / "build" / "shuyi_engine.exe"))
    parser.add_argument("--model", default=str(ROOT / "data" / "test_models" / "classic-v2.bin"))
    parser.add_argument("--ruleset", default="classic",
                        choices=("classic", "blocking", "nopass"))
    parser.add_argument("--games", type=int, default=3)
    parser.add_argument("--visits", type=int, default=16)
    parser.add_argument("--a", type=float, default=1.0)
    args = parser.parse_args(argv)

    mismatches = 0
    with EngineProcess(args.engine, cwd=str(ROOT)) as engine:
        engine.command(f"ruleset {args.ruleset}")
        engine.command(f"set_model {args.model}")
        for game in range(args.games):
            moves, turn = play(engine, args.visits, args.a)
            board = [0] * 81
            for side, cell, number in moves:
                board[cell_index(cell)] = number if side == "red" else -number
            raw = raw_score(board)
            expect_red = raw + args.a
            reply = engine.command(f"analyze {turn} 1", timeout=300)
            info = [i for i in reply.infos if isinstance(i, dict)]
            info = info[-1] if info else {}
            score = info.get("score")
            red_view = None if score is None else (
                float(score) if turn == "red" else -float(score))
            agree = score is not None and abs(red_view - expect_red) < 1e-6
            if not agree:
                mismatches += 1
            print(f"game {game + 1}: plies={len(moves)} turn={turn} "
                  f"engine_score({turn})={score} rule_raw={raw} "
                  f"rule_red_view={expect_red:+.1f} agree={agree}", flush=True)
    return 1 if mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())
