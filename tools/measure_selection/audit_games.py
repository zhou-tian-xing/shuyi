"""Audit a selection_match results file without running the engine.

Three questions:

  1. are the recorded games legal and correctly scored (the rules layer agrees),
  2. is the *sample* what it claims (openings, plies, where the rules disagree),
  3. do the stored disagreements obey the stated rules: the panel's pick has the
     higher confidence bound, the engine's pick has the higher visit count.
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).with_name("selection_match.py")))
from selection_match import display_rate, panel_rank  # noqa: E402
from match_mainline import State, cell_of  # noqa: E402


def replay(moves):
    state = State()
    for index, text in enumerate(moves):
        side, square, number = text.split()
        cell = cell_of(square)
        if not state.legal(cell, int(number)):
            return None, f"illegal move {index + 1}: {text} in {state.history[-1] if state.history else 'start'}"
        if side != ("red", "black")[state.side]:
            return None, f"ply {index + 1}: {side} does not match side to move"
        state.play(cell, int(number))
        if state.game_over() and index + 1 < len(moves):
            return None, f"game ended at ply {index + 1} but {len(moves)} moves recorded"
    return state, None


def main() -> int:
    path = Path(__file__).with_name(sys.argv[1] if len(sys.argv) > 1 else "results512.jsonl")
    games = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    print(f"{path.name}: {len(games)} games\n")

    print("1) rules")
    bad = 0
    for number, game in enumerate(games, 1):
        state, error = replay(game["moves"])
        if error:
            bad += 1
            print(f"  game {number}: {error}")
            continue
        total, winner = state.result(0.5)
        if winner != game["winner"] or abs(total - game["total"]) > 1e-6:
            bad += 1
            print(f"  game {number}: score mismatch: replay {winner} {total:+.1f} "
                  f"vs recorded {game['winner']} {game['total']:+.1f}")
        elif len(game["moves"]) != 54:
            print(f"  game {number}: only {len(game['moves'])} plies (nopass ended early)")
    print(f"  {len(games) - bad}/{len(games)} games replay cleanly and score identically\n")

    print("2) sample")
    plies = Counter(len(g["moves"]) for g in games)
    openings = Counter((g["opening"][0][0] if g["opening"] else "empty",
                        len(g["opening"])) for g in games)
    print(f"  plies per game: {dict(plies)}")
    print(f"  openings       : {dict(openings)}")
    gen_as_red = sum(1 for g in games if g["gen_is_red"])
    print(f"  genmove as red : {gen_as_red}, as black: {len(games) - gen_as_red}")
    disagreements = [d for g in games for d in g["disagreements"]]
    buckets = Counter()
    for d in disagreements:
        ply = d["ply"]
        buckets["0-9" if ply < 10 else "10-19" if ply < 20 else "20-29" if ply < 30
                else "30-39" if ply < 40 else "40-53"] += 1
    per_game = Counter(len(g["disagreements"]) for g in games)
    print(f"  disagreements  : {len(disagreements)} over {sum(len(g['moves']) for g in games)} plies, "
          f"by ply bucket {dict(sorted(buckets.items()))}")
    print(f"  per game       : {dict(sorted(per_game.items()))}\n")

    print("3) disagreement rule check")
    panel_higher_lb = engine_more_visits = 0
    checked = 0
    wr_gap = []
    visit_gap = []
    lb_gap = []
    for d in disagreements:
        panel = d["panel"]["cell"]
        engine = d["engine"]["cell"]
        if not panel or not engine:
            continue
        checked += 1
        if display_rate(panel) >= display_rate(engine) - 1e-12:
            panel_higher_lb += 1
        if engine["visits"] > panel["visits"]:
            engine_more_visits += 1
        wr_gap.append(panel["winrate"] - engine["winrate"])
        visit_gap.append(engine["visits"] - panel["visits"])
        lb_gap.append(display_rate(panel) - display_rate(engine))
    if checked:
        def mean(values):
            return sum(values) / len(values)
        print(f"  {checked} disagreements with both cells recorded")
        print(f"  panel pick has the higher confidence bound: {panel_higher_lb}/{checked}")
        print(f"  engine pick has the higher visit count      : {engine_more_visits}/{checked}")
        print(f"  mean win-rate gap (panel - engine): {mean(wr_gap):+.4f}")
        print(f"  mean visit gap    (engine - panel): {mean(visit_gap):+.1f}")
        print(f"  mean bound gap    (panel - engine): {mean(lb_gap):+.4f}\n")

    print("4) results")
    gen = sum(1 for g in games if g["winner"] != "draw" and (g["winner"] == "red") == g["gen_is_red"])
    ana = sum(1 for g in games if g["winner"] != "draw" and (g["winner"] == "red") != g["gen_is_red"])
    margins = [abs(g["total"]) for g in games]
    print(f"  genmove {gen} - analysis {ana}")
    print(f"  |margin|: mean {sum(margins) / len(margins):.1f}, max {max(margins):.1f}, "
          f"min {min(margins):.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
