#!/usr/bin/env python3
"""Head-to-head matches between two protocol engines, with independent budgets.

`training/arena.py` gives every player the same `--visits`, which is the right
rule for an Elo table but the wrong tool for the question this tree asks first:
what does an NNUE node buy compared with an MCTS-NN simulation?  Here each side
gets its own node/simulation budget and its own clock, and the tool reports the
result *and* the mean milliseconds per move, so a time-equalised comparison is
one flag away.

    python shuyi_nnue/python/tools/match_engines.py \
        --a nnue --a-exe build/shuyi_nnue/shuyi_nnue_engine.exe --a-model w.bin --a-nodes 200000 \
        --b mcts_nn --b-exe build/shuyi_engine.exe --b-model models/b4c32-s42012-d595499.bin --b-visits 512 \
        --games 20

Both sides always see every move; the final score is recomputed from the move
list by this tree's own rules implementation, not taken from either engine.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "shuyi_nnue" / "python"))

from shuyi_nnue.board import Board  # noqa: E402


class EngineProcess:
    def __init__(self, exe: str, kind: str, model: str | None, nodes: int, visits: int,
                 time_ms: int, ruleset: str, komi: float, name: str, objective: str = "",
                 mode: str = ""):
        self.name = name
        self.proc = subprocess.Popen(
            [str(exe)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        self.move_ms: list[float] = []
        for command in (f"ruleset {ruleset}", f"set_engine {kind}"):
            self.command(command)
        if mode:
            # Traditional engines (shuyi_prob) pick V0/V4/V4E through set_mode;
            # the NNUE engine has no modes and ignores this.
            self.command(f"set_mode {mode}")
        if model:
            self.command(f"set_model {model}")
        if kind == "mcts_nn" or kind == "mcts":
            self.command(f"set_visits {visits}")
        else:
            self.command(f"set_visits {nodes}")
        self.command(f"set_time {time_ms}")
        self.command(f"set_a {komi}")
        if objective:
            self.command(f"set_objective {objective}")

    def send(self, line: str) -> None:
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def read_result(self, need_payload: bool = False) -> str | None:
        while True:
            line = self.proc.stdout.readline()
            if not line:
                return None
            line = line.strip()
            if not line or line.startswith("info"):
                continue
            if line.startswith("?"):
                return "?"
            if line.startswith("="):
                payload = line[1:].strip()
                if payload or not need_payload:
                    return payload

    def command(self, line: str) -> str | None:
        self.send(line)
        return self.read_result()

    def genmove(self, side: str) -> str | None:
        started = time.time()
        self.send("genmove " + side)
        payload = self.read_result(need_payload=True)
        self.move_ms.append((time.time() - started) * 1000.0)
        return payload

    def play(self, side: str, move: str) -> str | None:
        self.send(f"play {side} {move}")
        return self.read_result()

    def close(self) -> None:
        try:
            self.send("quit")
            self.proc.wait(timeout=3)
        except Exception:  # noqa: BLE001
            try:
                self.proc.kill()
            except Exception:  # noqa: BLE001
                pass


def play_game(a: EngineProcess, b: EngineProcess, a_is_red: bool, ruleset: str, komi: float,
              opening: list[tuple[int, int]] | None = None):
    board = Board(ruleset)
    moves: list[tuple[str, str]] = []
    # A random opening makes the games independent samples.  Both engines are
    # deterministic, so without it every red game is the same game.
    for cell, number in (opening or []):
        side = "red" if board.side == 0 else "black"
        name = f"{chr(ord('a') + cell % 9)}{cell // 9 + 1} {number}"
        board.play(cell, number)
        moves.append((side, name))
        for player in (a, b):
            if player.play(side, name) == "?":
                raise SystemExit(f"opening move {name} rejected")
    for _ in range(60):
        if board.game_over():
            break
        side = "red" if board.side == 0 else "black"
        mover = a if (side == "red") == a_is_red else b
        payload = mover.genmove(side)
        if payload is None or payload == "?":
            break
        if payload == "pass":
            if not board.has_placement():
                board.pass_turn()
            moves.append((side, payload))
            for player in (a, b):
                player.play(side, payload)
            continue
        parts = payload.split()
        if len(parts) != 2:
            break
        cell = (ord(parts[0][0]) - ord("a")) + (int(parts[0][1:]) - 1) * 9
        number = int(parts[1])
        if board.stones.reshape(-1)[cell] != 0:
            raise SystemExit(f"{mover.name} played an occupied cell: {payload}")
        if not board.play(cell, number):
            raise SystemExit(f"{mover.name} played an illegal move: {payload}")
        moves.append((side, payload))
        for player in (a, b):
            reply = player.play(side, payload)
            if reply == "?":
                raise SystemExit(f"{player.name} rejected the move {payload}")
    total = board.raw_score() + komi
    return total, moves


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", default="nnue")
    parser.add_argument("--a-exe", required=True)
    parser.add_argument("--a-model", default=None)
    parser.add_argument("--a-nodes", type=int, default=200000)
    parser.add_argument("--b", default="mcts_nn")
    parser.add_argument("--b-exe", required=True)
    parser.add_argument("--b-model", default=None)
    parser.add_argument("--b-visits", type=int, default=512)
    parser.add_argument("--a-objective", default="", choices=("", "score", "win"))
    parser.add_argument("--b-objective", default="", choices=("", "score", "win"))
    parser.add_argument("--a-mode", default="",
                        help="set_mode for a traditional engine (v0/v4/v4e); empty for none")
    parser.add_argument("--b-mode", default="",
                        help="set_mode for a traditional engine (v0/v4/v4e); empty for none")
    parser.add_argument("--b-nodes", type=int, default=0,
                        help="NNUE node budget for B; 0 means use --b-visits, which "
                             "is what an mcts opponent expects")
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--opening-plies", type=int, default=0,
                        help="random legal opening moves before the engines take over; "
                             "needed for independent games, since both sides are deterministic")
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--ruleset", default="nopass")
    parser.add_argument("--komi", type=float, default=0.5)
    parser.add_argument("--time-ms", type=int, default=0)
    parser.add_argument("--a-time-ms", type=int, default=-1,
                        help="clock for A; -1 uses --time-ms")
    parser.add_argument("--b-time-ms", type=int, default=-1,
                        help="clock for B; -1 uses --time-ms")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    a_time = args.a_time_ms if args.a_time_ms >= 0 else args.time_ms
    b_time = args.b_time_ms if args.b_time_ms >= 0 else args.time_ms

    results = []
    scores = []
    opening_rng = np.random.default_rng(args.seed)
    started = time.time()
    for game in range(args.games):
        a_is_red = (game % 2) == 0
        a = EngineProcess(args.a_exe, args.a, args.a_model, args.a_nodes, args.a_nodes,
                          a_time, args.ruleset, args.komi, "A", args.a_objective,
                          args.a_mode)
        b_nodes = args.b_nodes if args.b_nodes > 0 else args.b_visits
        b = EngineProcess(args.b_exe, args.b, args.b_model, b_nodes,
                          b_nodes, b_time, args.ruleset, args.komi, "B", args.b_objective,
                          args.b_mode)
        try:
            opening: list[tuple[int, int]] = []
            if args.opening_plies > 0:
                probe = Board(args.ruleset)
                while len(opening) < args.opening_plies and not probe.game_over():
                    legal = probe.legal_moves()
                    if not legal:
                        probe.pass_turn()
                        continue
                    cell, number = legal[int(opening_rng.integers(len(legal)))]
                    probe.play(cell, number)
                    opening.append((cell, number))
            total, moves = play_game(a, b, a_is_red, args.ruleset, args.komi, opening)
        finally:
            a.close()
            b.close()
        red_win = 1 if total > 0 else (-1 if total < 0 else 0)
        if red_win == 0:
            # A drawn total (P + A = 0, reachable at an integer A) is half a
            # point for either side; scoring it 0.0 counted every draw as an A
            # loss and printed it under "loses".
            outcome = 0.5
        else:
            outcome = 1.0 if (red_win > 0) == a_is_red else 0.0
        scores.append(outcome)
        a_ms = float(np.mean(a.move_ms)) if a.move_ms else 0.0
        b_ms = float(np.mean(b.move_ms)) if b.move_ms else 0.0
        print(f"game {game + 1}/{args.games}: A({'red' if a_is_red else 'black'}) "
              f"{'wins' if outcome == 1.0 else ('draws' if outcome == 0.5 else 'loses')} "
              f"total={total:+.1f} plies={len(moves)} A={a_ms:.0f}ms/move B={b_ms:.0f}ms/move",
              flush=True)
        results.append({"game": game, "a_is_red": a_is_red, "outcome": outcome,
                        "total": total, "plies": len(moves), "a_ms": a_ms, "b_ms": b_ms,
                        "moves": moves})
        if args.out:
            import json
            Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=1))

    score = float(np.mean(scores)) if scores else 0.0
    print(f"\nA scores {score:.3f} over {len(scores)} games "
          f"({sum(1 for s in scores if s == 1.0)}-{sum(1 for s in scores if s == 0.5)}-"
          f"{sum(1 for s in scores if s == 0.0)})")
    print(f"A mean {np.mean([r['a_ms'] for r in results]):.0f} ms/move, "
          f"B mean {np.mean([r['b_ms'] for r in results]):.0f} ms/move, "
          f"wall {time.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
