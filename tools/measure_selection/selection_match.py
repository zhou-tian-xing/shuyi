"""Head-to-head between two ways of picking a move from the same search.

Both sides run the same engine binary, model, config and visit budget; the only
difference is which root child they play:

    genmove   the engine's own pick: solved-and-not-worse first, otherwise the
              most visited child (mcts.cpp, edgeOutranks)
    analysis  the panel's pick: rankAnalysisCells from ui/src/engine_protocol.cpp

Both rules are supposed to be the same one, so this is a regression harness: any
disagreement is a place where the panel tells the user something the AI would not
do.  (It used to measure a different panel rule -- ranking estimates by the Wilson
95% lower bound -- and that measurement is what retired the bound; see README.)

The rules (nopass), scoring and A come from the ONNX match harness, so the two
measurements share one definition of "who won".

    python selection_match.py --model <net.bin> --games 12 --visits 512
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]  # 仓库根：tools/measure_selection/ → 上两级
sys.path.insert(0, str(REPO / "protocol" / "tests"))
sys.path.insert(0, str(REPO / "numerith_onnx" / "tools"))
from engine_client import EngineProcess  # noqa: E402
from match_mainline import State, cell_of, parse_move, square_name  # noqa: E402

A_VALUE = 0.5
SIDE = ("red", "black")


def panel_rank(cells: list[dict], best, state: State) -> list[dict]:
    """`rankAnalysisCells` from ui/src/engine_protocol.cpp, in Python."""
    kept = []
    for cell in cells:
        if not state.legal(cell_of(cell["cell"]), cell["number"]):
            continue
        if not cell["proven"] and cell["visits"] <= 0:
            continue
        kept.append(cell)

    # The same three tiers as the engine: solved and at least as good as the best
    # estimate, the estimates by visits, then solved moves that are worse.
    best_estimate = max((c["winrate"] for c in kept if not c["proven"]), default=-1.0)

    def tier(cell: dict) -> int:
        if not cell["proven"]:
            return 1
        return 0 if cell["winrate"] + 1e-9 >= best_estimate else 2

    def key(cell: dict):
        if tier(cell) != 1:
            # Solved: the exact result decides, then the margin.
            return (tier(cell), -cell["winrate"], 0 if cell["has_score"] else 1, -cell["score"])
        is_best = 0 if (cell_of(cell["cell"]), cell["number"]) == best else 1
        # Estimates are ordered by attention, then the engine's own pick: the panel
        # follows the move the AI would make.
        return (1, -cell["visits"], is_best, -cell["winrate"])

    return sorted(kept, key=key)


def parse_best(text: str):
    if not text or text in ("none", "pass"):
        return None
    return parse_move(text.replace(":", " "))


def ok(engine: EngineProcess, command: str) -> str:
    reply = engine.command(command)
    if not reply.ok:
        raise RuntimeError(f"{command}: {reply.text}")
    return reply.text


def configure(engine: EngineProcess, model: str, visits: int, backend: str) -> None:
    ok(engine, "ruleset nopass")
    ok(engine, f"set_model {model}")
    ok(engine, "set_engine mcts_nn")
    ok(engine, f"set_backend {backend}")
    ok(engine, f"set_a {A_VALUE}")
    ok(engine, f"set_visits {visits}")


def replay(engine: EngineProcess, moves) -> None:
    for index, (cell, number) in enumerate(moves):
        ok(engine, f"play {SIDE[index % 2]} {square_name(cell)} {number}")


def play_move(engines, side: int, move) -> None:
    for engine in engines:
        ok(engine, f"play {SIDE[side]} {square_name(move[0])} {move[1]}")


def play_game(gen, ana, opening, gen_is_red, visits, log):
    state = State()
    engines = (gen, ana)
    replay(gen, opening)
    replay(ana, opening)
    for cell, number in opening:
        state.play(cell, number)

    disagreements = []
    while not state.game_over():
        side = state.side
        gen_to_move = (side == 0) == gen_is_red
        if gen_to_move:
            move = parse_move(ok(gen, f"genmove {SIDE[side]} {visits}"))
        else:
            reply = ana.command(f"analyze {SIDE[side]} {visits}")
            if not reply.ok or not reply.infos:
                raise RuntimeError(f"analyze: {reply.text}")
            info = reply.infos[-1]
            best = parse_best(info.get("best", ""))
            ranked = panel_rank(info["cells"], best, state)
            move = (cell_of(ranked[0]["cell"]), ranked[0]["number"])
            if best is not None and best != move:
                by_move = {(cell_of(c["cell"]), c["number"]): c for c in info["cells"]}
                disagreements.append({
                    "ply": len(state.history),
                    "panel": {"move": list(move), "cell": by_move.get(move)},
                    "engine": {"move": list(best), "cell": by_move.get(best)},
                })
        if not state.play(*move):
            raise RuntimeError(f"illegal move chosen: {move}")
        play_move(engines, side, move)

    total, winner = state.result(A_VALUE)
    log(f"  {len(state.history)} plies, {winner} ({total:+.1f}), "
        f"picks disagreed at {len(disagreements)} positions")
    return {
        "winner": winner,
        "total": total,
        "moves": [f"{SIDE[s]} {square_name(c)} {n}" for s, c, n in state.history],
        "disagreements": disagreements,
    }


OPENINGS = [
    [],
    [("a1", 1), ("i9", 9)],
    [("e5", 5), ("a9", 4), ("i1", 9)],
    [("e5", 9), ("e1", 1), ("a5", 5), ("i5", 1)],
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", default=str(REPO / "build-cuda" / "shuyi_engine.exe"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--visits", type=int, default=512)
    parser.add_argument("--games", type=int, default=12)
    parser.add_argument("--backend", default="cuda")
    parser.add_argument("--out", default="results.jsonl")
    args = parser.parse_args()

    out = Path(__file__).with_name(args.out)
    out.write_text("", encoding="utf-8")
    gen_wins = ana_wins = draws = 0
    started = time.time()
    for game_index in range(1, args.games + 1):
        opener = OPENINGS[(game_index - 1) // 2 % len(OPENINGS)]
        opening = [(cell_of(pos), number) for pos, number in opener]
        gen_is_red = (game_index - 1) % 2 == 0
        gen = EngineProcess(args.binary)
        ana = EngineProcess(args.binary)
        try:
            configure(gen, args.model, args.visits, args.backend)
            configure(ana, args.model, args.visits, args.backend)
            print(f"game {game_index}/{args.games}: opening {opener or 'empty'}, "
                  f"genmove plays {'red' if gen_is_red else 'black'}", flush=True)
            result = play_game(gen, ana, opening, gen_is_red, args.visits, print)
        finally:
            gen.close()
            ana.close()
        result.update({"opening": opener, "gen_is_red": gen_is_red})
        with out.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
        if result["winner"] == "draw":
            draws += 1
        elif (result["winner"] == "red") == gen_is_red:
            gen_wins += 1
        else:
            ana_wins += 1
        print(f"  score: genmove {gen_wins} - analysis {ana_wins} - draw {draws} "
              f"({(time.time() - started) / 60:.1f} min)", flush=True)
    print(f"\ngenmove {gen_wins} - analysis {ana_wins} - draw {draws}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
