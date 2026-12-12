#!/usr/bin/env python3
"""Protocol smoke test for the isolated ONNX engine.

    python numerith_onnx/tests/protocol_smoke_onnx.py <numerith_onnx_engine>

It uses only the wire protocol, and it is deliberately separate from
protocol/tests/protocol_smoke.py: that one validates the SHUYINN model format and
rule-set checks, which this route does not have.
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "protocol" / "tests"))

from engine_client import EngineProcess  # noqa: E402


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    binary = Path(argv[1])
    with EngineProcess(binary, cwd=str(REPO)) as engine:
        reply = engine.command("protocol_version")
        check(reply.ok and reply.text == "2", f"protocol_version: {reply}")

        reply = engine.command("capabilities")
        check("engine=numerith_onnx" in reply.text, reply.text)
        check("proto=2" in reply.text, reply.text)
        check("backend=cuda" in reply.text or "backend=cpu" in reply.text, reply.text)
        check("cuda=" in reply.text, reply.text)
        check("model=1" in reply.text, reply.text)
        check("a_input=0" in reply.text, reply.text)
        check("cpuct=0.25" in reply.text, reply.text)

        check(engine.command("boardsize 9").ok, "boardsize 9")
        check(not engine.command("boardsize 19").ok, "boardsize 19 must fail")
        check(engine.command("ruleset nopass").ok, "ruleset nopass")

        reply = engine.command("analyze red 8 interval 20")
        check(reply.ok, f"analyze: {reply}")
        check(reply.text.startswith("done visits=8"), reply.text)
        check(len(reply.infos) >= 1, f"no info lines: {reply.infos}")
        last = reply.infos[-1]
        for key in ("visits", "nodes", "winrate", "best", "cells", "moves", "engine", "turn"):
            check(key in last, f"info missing {key}: {last}")
        check(0.0 <= last["winrate"] <= 1.0, last["winrate"])
        check(last["has_score"] is True, last)
        check(len(last["cells"]) > 1, "analysis should mark more than one cell")

        first_visits = last["visits"]
        reply = engine.command("analyze red 4")
        check(reply.ok and reply.infos, "second analyze")
        # The budget is a hard total at the root: a request below the visits
        # already in the tree returns that tree instead of adding more.
        check(reply.infos[-1]["visits"] == first_visits, "hard visit cap must not add")

        running = engine.send("analyze red 0 interval 20")
        time.sleep(0.3)
        reply = engine.command("stop")
        check(reply.ok, f"stop: {reply}")
        check(engine.wait_reply(running).text.startswith("stopped"), "stop must end the stream")

        reply = engine.command("genmove red 8")
        check(reply.ok and len(reply.text.split()) == 2, f"genmove: {reply.text}")
        cell, number = reply.text.split()
        check(cell[0] in "abcdefghi" and 1 <= int(number) <= 9, reply.text)
        check(engine.command(f"play red {cell} {number}").ok, "play the engine move")
        check(not engine.command("play red a1 1").ok, "wrong side to move must fail")

        reply = engine.command("set_cpuct 0.3")
        check(reply.ok and reply.text == "0.3", f"set_cpuct: {reply}")
        check("cpuct=0.3" in engine.command("capabilities").text, "cpuct not reported")

        check(not engine.command("set_model does-not-exist.onnx").ok, "bad model must fail")

        reply = engine.command("bench 4")
        check(reply.ok and "visits_per_second=" in reply.text, f"bench: {reply.text}")

    print("ONNX protocol smoke passed")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
