"""Tests for the round-robin pair selection: which games a table run will play.

Adding new models to an existing table means naming the pairs explicitly, and a
mistyped name would otherwise cost an hour of GPU on the wrong pair -- or, worse,
put a result in a row nobody reads.  The selection is pure arithmetic over names,
so it is tested here instead of by watching a match run.

The second half is about where a result lands: one directory holds several
budgets, and a name or a summary that ignores the budget lets a later run delete
an earlier run's evidence.
"""
import argparse
import csv
import json
import os
import sys
import tempfile
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import roundrobin  # noqa: E402


def check(condition, what):
    """Raise, do not count: a printed FAIL is a passing pytest test."""
    if not condition:
        raise AssertionError(what)


def make_files(directory: str, names, size=4):
    for name in names:
        with open(os.path.join(directory, f"{name}.bin"), "wb") as handle:
            handle.write(b"\0" * size)


def args(**overrides):
    base = dict(pair=[], ladder=None, random_only=False, random_anchor=False,
                plan=None, games=20)
    base.update(overrides)
    return argparse.Namespace(**base)


def test_duplicate_names_stop_the_run():
    with tempfile.TemporaryDirectory() as one, tempfile.TemporaryDirectory() as two:
        make_files(one, ["a", "b"])
        make_files(two, ["a"], size=8)  # same name, different file
        try:
            roundrobin.model_list([roundrobin.Path(one), roundrobin.Path(two)], "", "")
        except SystemExit as stop:
            check("both named a" in str(stop), f"message should name the clash, got {stop}")
        else:
            check(False, "two different models with one name must stop, not merge rows")
        # Same name, same size: a copy.  It must still resolve to one entry.
        make_files(two, [], size=4)
        make_files(two, ["a"], size=4)
        index = roundrobin.model_list([roundrobin.Path(one), roundrobin.Path(two)], "", "")
        check(len(index) == 2, f"a copied model is one row, got {len(index)}")


def test_pair_specs_are_resolved_and_ordered():
    with tempfile.TemporaryDirectory() as one:
        make_files(one, ["strong", "weak"])
        index = roundrobin.model_list([roundrobin.Path(one)], "", "")
        tasks = roundrobin.tasks_for(
            index, args(pair=["weak:strong", "strong:random"]))
        check([os.path.basename(str(a)) if a != "random" else a for a, _, _n in tasks]
              == ["weak.bin", "strong.bin"], f"pairs keep the order given, got {tasks}")
        check(tasks[1][1] == "random", "random is passed through to the binary")
        check(roundrobin.tasks_for(index, args(random_only=True))[0][1] == "random",
              "--random-only still plays every model against random")


def test_bad_pair_specs_are_rejected():
    with tempfile.TemporaryDirectory() as one:
        make_files(one, ["a", "b"])
        index = roundrobin.model_list([roundrobin.Path(one)], "", "")
        for spec, why in (("a-b", "separator must be a colon"),
                          ("a:", "the second name is missing"),
                          (":b", "the first name is missing"),
                          ("a:nope", "an unknown name must not be skipped")):
            try:
                roundrobin.tasks_for(index, args(pair=[spec]))
            except SystemExit:
                pass
            else:
                check(False, f"--pair {spec!r} must stop: {why}")
        try:
            roundrobin.tasks_for(index, args(pair=["a:b"], ladder="ladder.txt"))
        except SystemExit:
            pass
        else:
            check(False, "--pair together with --ladder is ambiguous and must stop")


def test_ladder_plays_adjacent_rungs_only():
    with tempfile.TemporaryDirectory() as one:
        make_files(one, ["w", "m", "s"])
        index = roundrobin.model_list([roundrobin.Path(one)], "", "")
        ladder = os.path.join(one, "ladder.txt")
        with open(ladder, "w", encoding="utf-8") as handle:
            handle.write("# weakest first\nw\nm\ns\n")
        tasks = roundrobin.tasks_for(index, args(ladder=ladder))
        got = [(os.path.basename(str(a)), os.path.basename(str(b))) for a, b, _n in tasks]
        check(got == [("w.bin", "m.bin"), ("m.bin", "s.bin")],
              f"a ladder is a chain, not a round robin, got {got}")
        anchored = roundrobin.tasks_for(index, args(ladder=ladder, random_anchor=True))
        check(len(anchored) == 3 and anchored[-1][1] == "random",
              "the random anchor hangs off the weakest rung only")


class FakeBinary:
    """Stands in for the GPU binary: writes the report the real one would.

    `play_pair` only cares that a JSON file appears at --json and a CSV at --csv,
    so the naming can be tested without a card.
    """

    def __init__(self):
        self.calls = []
        self.wins = [7, 4]

    def __call__(self, cmd, capture_output, text):  # signature of subprocess.run
        self.calls.append(list(cmd))
        wins = self.wins[len(self.calls) - 1]
        report = {"a": "a", "b": "b", "games": 10, "a_wins": wins, "b_wins": 10 - wins,
                  "draws": 0, "score_a": wins / 10.0, "seconds": 1.0, "visits": 0}
        json_path = cmd[cmd.index("--json") + 1]
        csv_path = cmd[cmd.index("--csv") + 1]
        with open(json_path, "w", encoding="utf-8") as handle:
            json.dump(report, handle)
        with open(csv_path, "w", encoding="utf-8") as handle:
            handle.write("game,a_is_red,score_a\n")
        return SimpleNamespace(returncode=0, stderr="")


def play_args(visits):
    return SimpleNamespace(games=10, ruleset="nopass", komi=0.5, visits=visits,
                           batch_games=32, chunk=1024, seed=1)


def test_pair_files_carry_the_budget():
    """The same pair at two budgets must produce two sets of files.

    The b10c128 window played one pair at 64 and then at 256 visits into a single
    --out directory.  The name was `a__b.json`, so the second run replaced the
    first one's per-game CSV and JSON and the 64-visit arm's raw data was gone.
    """
    real_run = roundrobin.subprocess.run
    with tempfile.TemporaryDirectory() as one:
        make_files(one, ["a", "b"])
        index = roundrobin.model_list([roundrobin.Path(one)], "", "")
        a, b = index["a"], index["b"]
        out = roundrobin.Path(one) / "out"
        out.mkdir()
        fake = FakeBinary()
        roundrobin.subprocess.run = fake
        try:
            first = roundrobin.play_pair(roundrobin.Path("bin"), a, b, play_args(64), out)
            second = roundrobin.play_pair(roundrobin.Path("bin"), a, b, play_args(256), out)
        finally:
            roundrobin.subprocess.run = real_run

        names = sorted(p.name for p in out.iterdir())
        check(names == ["a__b__v256.csv", "a__b__v256.json",
                        "a__b__v64.csv", "a__b__v64.json"],
              f"one file set per budget, got {names}")
        check(first["wins"] == 7 and second["wins"] == 4,
              f"each run reads back its own report, got {first['wins']}, {second['wins']}")

        # And the summary keeps both budgets instead of the last one.
        roundrobin.write_results(out / "results.csv", [first, second])
        roundrobin.write_results(out / "results.csv", [dict(second, wins=6, losses=4)])
        with (out / "results.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        check(len(rows) == 2, f"two budgets stay two rows, got {len(rows)}")
        by_visits = {row["visits"]: row for row in rows}
        check(by_visits["64"]["wins"] == "7", "the 64-visit row survives the 256-visit run")
        check(by_visits["256"]["wins"] == "6",
              f"re-running one budget replaces only its own row, got {by_visits['256']['wins']}")


def main():
    problem = False
    for function in (test_duplicate_names_stop_the_run, test_pair_specs_are_resolved_and_ordered,
                     test_bad_pair_specs_are_rejected, test_ladder_plays_adjacent_rungs_only,
                     test_pair_files_carry_the_budget):
        try:
            function()
        except AssertionError as error:
            print(f"FAIL {function.__name__}: {error}")
            problem = True
    return 1 if problem else 0


if __name__ == "__main__":
    sys.exit(main())
