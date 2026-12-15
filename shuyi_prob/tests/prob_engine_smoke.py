"""Protocol conformance for shuyi_prob_engine.

    python shuyi_prob/tests/prob_engine_smoke.py <shuyi_prob_engine.exe>

The engine is a separate program; this test only uses stdin/stdout and the
fields protocol/ENGINE_PROTOCOL.md defines.  It checks the one thing the UI
relies on: a traditional search publishes best move, PV, nodes, depth and score
without inventing MCTS-only fields (winrate, moves, cells).
"""

import json
import queue
import subprocess
import sys
import threading


class Engine:
    def __init__(self, path):
        self.proc = subprocess.Popen(
            [path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self.lines = queue.Queue()
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        for line in self.proc.stdout:
            self.lines.put(line.rstrip("\n"))

    def send(self, line):
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def line(self, timeout=10.0):
        return self.lines.get(timeout=timeout)

    def command(self, line, timeout=10.0):
        self.send(line)
        while True:
            got = self.line(timeout)
            if got.startswith("= ") or got.startswith("? "):
                return got

    def stop(self):
        try:
            self.send("quit")
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    engine = Engine(sys.argv[1])
    try:
        caps = engine.command("capabilities")
        check(caps.startswith("= "), caps)
        for key in (
            "engine=shuyi_prob",
            "proto=2",
            "display=search",
            "modes=v0,v4,v4e,v5",
            "mode=v5",
            "report=1",
            "visits=1",
            "stateless=1",
        ):
            check(key in caps, f"capabilities missing {key}: {caps}")

        for mode in ("v0", "v4", "v4e", "v5"):
            check(engine.command(f"set_mode {mode}") == f"= {mode}", f"set_mode {mode}")

        ident = "7"
        engine.send(f"{ident} analyze red 1500")
        info = None
        while True:
            line = engine.line()
            check(line.startswith(f"{ident} "), f"reply lost its id: {line}")
            payload = line[len(ident) + 1 :]
            if payload.startswith("info "):
                info = json.loads(payload[5:])
                continue
            check(payload.startswith("= done "), f"analyze did not finish: {payload}")
            break
        check(info is not None, "analyze sent no info line")
        for key in ("best", "pv", "nodes", "visits", "depth", "score", "elapsed_ms"):
            check(key in info, f"info missing {key}: {info}")
        for key in ("winrate", "moves", "cells"):
            check(key not in info, f"search-only info must not invent {key}: {info}")
        check(info["nodes"] >= 1500, f"node budget not reached: {info}")
        check(len(info["pv"]) > 0, f"empty principal variation: {info}")
        check(info["best"] == info["pv"][0], f"best and PV disagree: {info}")

        report = engine.command("report")
        check(report.startswith("= done visits="), report)
        check(report != "= done visits=0", f"report lost the finished search: {report}")

        # A new position has no tree to report; the engine must say zero rather
        # than hand back the previous position's numbers.
        engine.command("clear_board")
        check(engine.command("play red e5 5").startswith("= "), "play")
        check(engine.command("report") == "= done visits=0", "report after clear_board")

        move = engine.command("genmove black 600")
        check(move.startswith("= ") and move[2:3] in "abcdefghi", move)

        # stop must interrupt an unbounded analysis and answer.  The first line
        # is itself the regression: an unbounded search has no final `= done`,
        # so unless it streams a completed depth the window shows nothing while
        # it runs.
        engine.send("analyze black 0")
        got = engine.line()
        check(got.startswith("info "), f"unbounded analyze did not stream: {got}")
        check(json.loads(got[5:])["depth"] >= 1, f"streamed info has no depth: {got}")
        engine.send("stop")
        got = engine.line()
        while got.startswith("info "):
            got = engine.line()
        check(got.startswith("= stopped"), f"stop: {got}")
        print("prob engine protocol smoke passed")
        return 0
    finally:
        engine.stop()


if __name__ == "__main__":
    sys.exit(main())
