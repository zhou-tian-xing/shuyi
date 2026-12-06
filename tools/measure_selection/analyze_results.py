"""Summarise a selection_match results file: score, interval, disagreements."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path


def wilson_interval(wins: float, games: int, z: float = 1.96):
    if games == 0:
        return 0.0, 0.0
    p = wins / games
    denom = 1.0 + z * z / games
    centre = p + z * z / (2 * games)
    margin = z * math.sqrt(p * (1 - p) / games + z * z / (4 * games * games))
    return max(0.0, (centre - margin) / denom), min(1.0, (centre + margin) / denom)


def main() -> int:
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "results512.jsonl")
    games = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    gen = sum(1 for g in games if (g["winner"] == "red") == g["gen_is_red"] and g["winner"] != "draw")
    ana = sum(1 for g in games if (g["winner"] != "draw") and ((g["winner"] == "red") != g["gen_is_red"]))
    draws = sum(1 for g in games if g["winner"] == "draw")
    decided = gen + ana
    low, high = wilson_interval(gen, decided) if decided else (0, 0)
    print(f"{path.name}: {len(games)} games, genmove {gen} - analysis {ana} - draw {draws}")
    print(f"  genmove share {gen / decided:.3f} of decided games, 95% CI [{low:.3f}, {high:.3f}]"
          if decided else "  no decided games")
    if 0 < gen < decided:
        p = gen / decided
        print(f"  Elo(genmove - analysis) = {400 * math.log10(p / (1 - p)):+.0f}")
    plies = sum(len(g["moves"]) for g in games)
    disagreements = sum(len(g["disagreements"]) for g in games)
    print(f"  {plies} plies, {disagreements} positions where the two rules disagreed "
          f"({disagreements / max(1, plies / 2):.1%} of analysis-side turns)")
    wins = {"panel_better": 0, "engine_better": 0}
    for g in games:
        for d in g["disagreements"]:
            panel = d["panel"]["cell"]
            engine = d["engine"]["cell"]
            if not panel or not engine:
                continue
            if panel["visits"] > engine["visits"]:
                wins["panel_better"] += 1
            else:
                wins["engine_better"] += 1
    if disagreements:
        print(f"  of those, the panel's pick was the more visited one "
              f"{wins['panel_better']} vs {wins['engine_better']} times")
    for index, g in enumerate(games, 1):
        side = "red" if g["gen_is_red"] else "black"
        mark = "gen" if (g["winner"] == "red") == g["gen_is_red"] else "ana"
        print(f"  {index:2d}. {g['winner']:5s} {g['total']:+6.1f} "
              f"{len(g['moves']):2d} plies, genmove={side:5s} -> {mark}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
