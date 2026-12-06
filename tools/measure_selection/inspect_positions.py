"""Sample positions from a played game and show what each rule would play.

For every sampled position the engine runs one `analyze` at the same visit
budget; the panel's pick is then computed from that same analysis with the UI's
ranking (`rankAnalysisCells`), so the two columns differ only in the rule.

    python inspect_positions.py --results results512.jsonl --every 4 --visits 512
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).with_name("selection_match.py")))
from selection_match import (  # noqa: E402
    A_VALUE, EngineProcess, SIDE, cell_of, configure, display_rate, ok,
    panel_rank, parse_best, parse_move, replay, square_name,
)
from match_mainline import State  # noqa: E402


def move_text(move) -> str:
    return f"{square_name(move[0])}:{move[1]}"


def describe(cell: dict | None, state: State) -> str:
    if cell is None:
        return "     (not a cell)"
    return (f"{cell['cell']}:{cell['number']}"
            f" wr={cell['winrate']:.3f} n={cell['visits']:4d} "
            f"lb={display_rate(cell):.3f} sc={cell['score']:+.2f}"
            f"{' solved' if cell['proven'] else ''}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results512.jsonl")
    parser.add_argument("--game", type=int, default=1)
    parser.add_argument("--every", type=int, default=4)
    parser.add_argument("--visits", type=int, default=512)
    parser.add_argument("--model", required=True)
    parser.add_argument("--binary", default=str(Path(__file__).resolve().parents[2] / "build-cuda" / "shuyi_engine.exe"))
    parser.add_argument("--from-ply", type=int, default=2)
    args = parser.parse_args()

    games = [json.loads(line) for line in
             Path(__file__).with_name(args.results).read_text(encoding="utf-8").splitlines()]
    game = games[args.game - 1]
    moves = []
    for text in game["moves"]:
        side, square, number = text.split()
        moves.append((cell_of(square), int(number)))

    engine = EngineProcess(args.binary)
    try:
        configure(engine, args.model, args.visits, "cuda")
        state = State()
        rows = []
        for ply, move in enumerate(moves):
            if ply >= args.from_ply and (ply - args.from_ply) % args.every == 0:
                reply = engine.command(f"analyze {SIDE[state.side]} {args.visits}")
                if not reply.ok or not reply.infos:
                    raise RuntimeError(f"analyze at ply {ply}: {reply.text}")
                info = reply.infos[-1]
                best = parse_best(info.get("best", ""))
                ranked = panel_rank(info["cells"], best, state)
                panel = (cell_of(ranked[0]["cell"]), ranked[0]["number"]) if ranked else None
                by_move = {(cell_of(c["cell"]), c["number"]): c for c in info["cells"]}
                rows.append({
                    "ply": ply,
                    "side": SIDE[state.side],
                    "best": best,
                    "panel": panel,
                    "best_cell": by_move.get(best),
                    "panel_cell": by_move.get(panel),
                    "rows": [by_move[(cell_of(c["cell"]), c["number"])] for c in ranked[:5]],
                    "visits": info.get("visits"),
                })
                same = "same " if best == panel else "DIFF "
                print(f"ply {ply:2d} {SIDE[state.side]:5s} {same} "
                      f"engine {move_text(best) if best else '--':8s} "
                      f"panel {move_text(panel) if panel else '--':8s}", flush=True)
                print(f"        engine pick: {describe(by_move.get(best), state)}")
                print(f"        panel  pick: {describe(by_move.get(panel), state)}")
                if best != panel:
                    print("        panel top-5:")
                    for cell in rows[-1]["rows"]:
                        print(f"          {cell['cell']}:{cell['number']} wr={cell['winrate']:.3f} "
                              f"n={cell['visits']:4d} lb={display_rate(cell):.3f}")
            # The engine has to follow the game whatever we sampled.
            ok(engine, f"play {SIDE[state.side]} {square_name(move[0])} {move[1]}")
            state.play(*move)
        differing = sum(1 for row in rows if row["best"] != row["panel"])
        print(f"\n{len(rows)} sampled positions, engine and panel disagreed at {differing}")
    finally:
        engine.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
