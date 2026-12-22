#!/usr/bin/env python3
"""Conformance test for protocol/ENGINE_PROTOCOL.md.

    python protocol/tests/protocol_smoke.py <shuyi_engine> [model.bin]

It only uses the wire protocol, so it also validates an engine written by
someone else.  A failure here means a front end cannot rely on the contract.
"""
import sys
import time
from pathlib import Path

from engine_client import EngineProcess

REPO = Path(__file__).resolve().parents[2]
# A classic-rule network: the classic/blocking mismatch is part of the contract.
MODEL = REPO / "fixtures" / "classic-v2.bin"


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    binary = Path(argv[1])
    # argv[2] is accepted for symmetry with the other test but a *classic* model
    # is required here, so the mismatch check is meaningful.
    model = MODEL
    if len(argv) > 2:
        print(f"note: using {model.name} (classic) instead of {argv[2]}")

    with EngineProcess(binary, cwd=str(REPO)) as engine:
        reply = engine.command("protocol_version")
        check(reply.ok and reply.text == "2", f"protocol_version: {reply}")

        reply = engine.command("capabilities")
        for key in ("engine=shuyi_engine", "proto=2", "cuda=", "visits=1", "stream=1", "json=1"):
            check(key in reply.text, f"capabilities missing {key}: {reply.text}")

        # A wrong board size is an error, never a silent 9x9.
        reply = engine.command("boardsize 19")
        check(not reply.ok, "boardsize 19 must fail")
        check(engine.command("boardsize 9").ok, "boardsize 9")

        # Commands that cannot be executed must say so.
        check(not engine.command("frobnicate").ok, "unknown command must fail")
        check(not engine.command("set_backend quantum").ok, "bad backend must fail")

        # Configuring the search before a model exists is legal; only *searching*
        # without one is an error.  (A front end selects the engine first and sets
        # the model right after, so refusing `set_engine` or `set_a` here would
        # make a normal start-up impossible.)
        engine.command("ruleset blocking")
        check(engine.command("set_a 1").ok, "set_a must work before a model is loaded")
        check(engine.command("set_engine mcts_nn").ok, "selecting mcts_nn without a model")
        reply = engine.command("analyze red 16")
        check(not reply.ok and "model" in reply.text,
              f"searching mcts_nn without a model must fail clearly: {reply}")

        # A model trained for the other rule set is refused before it is used.
        engine.command("ruleset blocking")
        reply = engine.command(f"set_model {model}")
        check(not reply.ok and "ruleset" in reply.text, f"classic model on blocking: {reply}")
        engine.command("ruleset classic")
        check(engine.command(f"set_model {model}").ok, "set_model classic")
        check(engine.command("set_engine mcts_nn").ok, "set_engine mcts_nn")

        # Streaming analysis: info lines, then exactly one final reply.
        reply = engine.command("analyze red 128 interval 20")
        check(reply.ok, f"analyze: {reply}")
        check(reply.text.startswith("done visits=128"), f"budget not spent: {reply.text}")
        check(len(reply.infos) >= 2, f"streaming produced {len(reply.infos)} info lines")
        last = reply.infos[-1]
        for key in ("visits", "nodes", "winrate", "best", "cells", "moves", "engine", "turn"):
            check(key in last, f"info missing {key}: {last}")
        check(len(last["cells"]) > 1, "analysis should mark more than one cell")
        check(0.0 <= last["winrate"] <= 1.0, last["winrate"])

        # Every published cell carries the whole list of legal numbers, exact or
        # estimated or not yet visited.  A front end's Ctrl-hover card reads this
        # straight from the cached analysis instead of asking about the cell.
        for cell_info in last["cells"]:
            numbers = cell_info.get("numbers")
            check(isinstance(numbers, list) and numbers,
                  f"cell has no number list: {cell_info.get('cell')}")
            check(all(isinstance(n.get("number"), int) and 1 <= n["number"] <= 9 for n in numbers),
                  f"bad number in {cell_info.get('cell')}: {numbers}")
            check(all("has_data" in n and "proven" in n for n in numbers), numbers)
            check(any(n["number"] == cell_info["number"] and n["has_data"] for n in numbers),
                  f"the recommendation is missing from its cell's numbers: {cell_info}")

        # The tree is inherited, and a budget is the total the position should
        # hold: a budget the tree has already spent answers without a simulation,
        # and a larger one runs only the difference.
        first_visits = last["visits"]
        held = engine.command("analyze red 64")
        check(held.ok and held.infos, "analyze under the tree")
        check(held.infos[-1]["visits"] == first_visits,
              f"a spent budget must not search: {held.infos[-1]['visits']} after {first_visits}")
        check(held.text.startswith(f"done visits={first_visits}"), held.text)
        reply = engine.command(f"analyze red {first_visits + 64}")
        check(reply.ok and reply.infos, "second analyze")
        check(reply.infos[-1]["visits"] == first_visits + 64,
              f"budget is a total: {reply.infos[-1]['visits']} instead of {first_visits + 64}")

        best_cell, best_number = reply.infos[-1]["best"].split(":")
        check(engine.command(f"set_hover {best_cell} {best_number}").ok, "set_hover")
        hovered = engine.command("report")
        check(hovered.ok and hovered.infos, f"hover report: {hovered}")
        hover = hovered.infos[-1]
        check(hover.get("hover") == f"{best_cell}:{best_number}", hover.get("hover"))
        details = hover.get("hover_moves")
        check(isinstance(details, list) and len(details) == 9,
              f"the initial cell must list all nine legal numbers: {details}")
        reported_cell = next((c for c in hover.get("cells", []) if c["cell"] == best_cell), None)
        check(reported_cell is not None and details == reported_cell.get("numbers"),
              "hover_moves must be the same list as the hovered cell's numbers")
        check(sum(1 for detail in details if detail["has_data"]) >= 1,
              "the hovered best number must retain its MCTS data")
        check(all(1 <= detail["number"] <= 9 for detail in details), details)
        check("hover_ownership" not in hover,
              "number details must not depend on the ownership display switch")
        check(engine.command("set_hover none").ok, "clear hover")

        # `report` publishes the tree that exists and spends nothing: the numbers
        # come back once, and asking again does not search for them.
        reported = engine.command("report")
        check(reported.ok and reported.infos, f"report: {reported}")
        visits = reported.infos[-1]["visits"]
        check(visits >= reply.infos[-1]["visits"],
              f"report lost visits: {visits} < {reply.infos[-1]['visits']}")
        again = engine.command("report")
        check(again.ok and again.infos and again.infos[-1]["visits"] == visits,
              "report must not search")

        # A rebuilt tree reports nothing rather than searching for what it lost.
        check(engine.command("clear_board").ok, "clear_board")
        empty = engine.command("report")
        check(empty.ok and empty.text.strip() == "done visits=0",
              f"report on a rebuilt tree: {empty}")

        # A hovered cell is still answerable without a tree.  The front end needs
        # the cell's legal numbers (has_data=false) to say that there is no
        # analysis, instead of waiting for an `info` that never comes.
        check(engine.command("set_hover a1 1").ok, "set_hover after clear_board")
        bare = engine.command("report")
        check(bare.ok and bare.infos, f"hover report without a tree: {bare}")
        bare_hover = bare.infos[-1]
        check(bare_hover.get("hover") == "a1:1", bare_hover.get("hover"))
        bare_details = bare_hover.get("hover_moves")
        check(isinstance(bare_details, list) and len(bare_details) == 9, bare_details)
        check(not any(detail["has_data"] for detail in bare_details),
              "a rebuilt tree has no per-number data to show")
        check(bare_hover["visits"] == 0, "a hover report must not search")
        check(engine.command("set_hover none").ok, "clear hover")

        # Unlimited analysis runs until `stop` and answers with `stopped`.
        # `analyze` is fire-and-forget: its final reply only arrives when the
        # search ends, so it must not be awaited before sending `stop`.
        running = engine.send("analyze red 0 interval 20")
        time.sleep(0.3)
        reply = engine.command("stop")
        check(reply.ok, f"stop: {reply}")
        check(engine.wait_reply(running).text.startswith("stopped"), "stop must end the stream")

        # The same stop can arrive before the first simulation, which leaves the
        # search with no number at all.  That is a cancellation, not an
        # unsearchable position: stepping through a record sends exactly this
        # pair, and a front end that scrolls must not be shown an engine error.
        quick = engine.send("analyze red 100000")
        check(engine.command("stop").ok, "stop before the first visit")
        check(engine.wait_reply(quick).text.startswith("stopped"),
              "a search stopped before its first visit must answer stopped")

        # genmove returns a legal move for the side to move.
        reply = engine.command("genmove red 64")
        check(reply.ok and len(reply.text.split()) == 2, f"genmove: {reply.text}")
        cell, number = reply.text.split()
        check(cell[0] in "abcdefghi" and 1 <= int(number) <= 9, reply.text)
        check(engine.command(f"play red {cell} {number}").ok, "play the engine move")
        check(not engine.command("play red a1 1").ok, "wrong side to move must fail")

        # bench is part of the engine product, not of a separate tool.
        reply = engine.command("bench 64")
        check(reply.ok and "visits_per_second=" in reply.text, f"bench: {reply.text}")

        # A search may still be running when the rule set changes (the rule set
        # can only change before the first stone).  The engine must join the
        # worker before rebuilding the engine, not free the engine underneath it.
        check(engine.command("clear_board").ok, "clear_board before ruleset test")
        check(engine.command("set_engine mcts").ok, "model-free engine for ruleset test")
        running = engine.send("analyze red 0 interval 20")
        time.sleep(0.2)
        reply = engine.command("ruleset nopass")
        check(reply.ok, f"ruleset during search: {reply}")
        stopped = engine.wait_reply(running, timeout=10)
        check(stopped.text.startswith("stopped"), f"ruleset must stop the search: {stopped}")
        check(engine.command("capabilities").ok, "engine must survive a rule-set change")

        # Ownership is a display switch that the UI flips during a running
        # search.  It must not disturb the search or the stream.
        check(engine.command("clear_board").ok, "clear_board before ownership test")
        check(engine.command("set_engine mcts").ok, "model-free engine for ownership test")
        running = engine.send("analyze red 0 interval 20")
        time.sleep(0.2)
        for value in (0, 1, 0, 1):
            reply = engine.command(f"set_ownership {value}")
            check(reply.ok, f"set_ownership {value} during search: {reply}")
        check(engine.command("stop").ok, "stop after ownership toggles")
        stopped = engine.wait_reply(running, timeout=10)
        check(stopped.text.startswith("stopped"), f"ownership toggles must not end the search: {stopped}")

        print("protocol smoke passed")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
