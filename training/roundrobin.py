#!/usr/bin/env python3
"""Play every pair of models at one visit budget and write the pair results.

This is the data-collection half of the leaderboard: it produces one JSON per
pair (the `shuyi_selfplay_gpu --mode match` result), plus a summary CSV with the
`胜-和-负` cell for each pair.  `training/leaderboard.py` only *computes* Elo from
a table; this tool fills a table.

  python training/roundrobin.py --binary build/shuyi_selfplay_gpu \\
      --models models --visits 64 --games 20 --workers 6 --out runs/eval/v64

  # Only glue new models onto the existing table instead of re-measuring it:
  python training/roundrobin.py --binary build/shuyi_selfplay_gpu \\
      --models models runs/training/b6c96-nopass-20261125c/models \\
      --pair b6c96-s179866-d1959110:b6c96-s190747-d2064759 \\
      --visits 64 --games 300 --out runs/eval/new64

Pairs are unordered: (A,B) is played once with colour-alternating games, so the
cell already contains both colours.  Nothing is silently skipped: a pair that
fails to run is reported at the end and the exit status is non-zero.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from evalconfig import KOMI_BY_RULESET


def model_list(directories: list[Path], include: str, skip: str) -> dict[str, Path]:
    """name -> path over every directory, because models live in per-run directories.

    A table row is a *name*, so two different files sharing one name would merge
    into a single row without anyone noticing.  Same name + same size is the same
    model copied twice (for example a training run and an archived/released copy);
    anything else stops.
    """
    skipped = [name for name in skip.split(",") if name.strip()]
    index: dict[str, Path] = {}
    for directory in directories:
        if not directory.is_dir():
            raise SystemExit(f"not a directory: {directory}")
        found = [p for p in sorted(directory.glob("*.bin"))
                 if include in p.name and p.stem not in skipped]
        if not found:
            raise SystemExit(f"no *.bin under {directory}"
                             + (f" matching {include!r}" if include else ""))
        for path in found:
            previous = index.get(path.stem)
            if previous is not None:
                if previous.stat().st_size != path.stat().st_size:
                    raise SystemExit(f"two different models are both named {path.stem}: "
                                     f"{previous} and {path}")
                print(f"note: {path.stem} is in two directories; using {previous}", flush=True)
                continue
            index[path.stem] = path
    return index


def resolve(index: dict[str, Path], name: str):
    """A name from --pair/--ladder to a path (or "random", played by the binary)."""
    if name == "random":
        return "random"
    if name not in index:
        raise SystemExit(f"unknown model {name!r} (known: "
                         + ", ".join(sorted(index)) + ")")
    return index[name]


def play_pair(binary: Path, a: Path | str, b: Path | str, args, out: Path,
              games: int | None = None) -> dict:
    """One match.  `b` may be the string "random", which the binary plays itself."""
    games = args.games if games is None else games
    a_path, a_name = (a, Path(str(a)).stem)
    b_path, b_name = (b, "random") if str(b) == "random" else (b, Path(str(b)).stem)
    # The budget belongs in the file name.  One directory routinely holds the same
    # pair at 64, 256 and 512 visits, and a name made of the two models alone let
    # the second run overwrite the first run's per-game CSV and JSON: on the
    # b10c128 window the 64-visit arm's raw files were gone once the 256-visit arm
    # had run, so the number quoted in the report had no file behind it.
    target = out / f"{a_name}__{b_name}__v{args.visits}.json"
    cmd = [
        str(binary), "--mode", "match",
        "--model", str(a_path), "--name-a", a_name,
        "--model-b", str(b_path), "--name-b", b_name,
        "--ruleset", args.ruleset, "--komi", f"{args.komi}",
        "--visits", str(args.visits), "--games", str(games),
        "--batch-games", str(min(games, args.batch_games)),
        "--chunk", str(args.chunk), "--seed", str(args.seed),
        "--csv", str(target.with_suffix(".csv")), "--json", str(target),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return {"a": a_name, "b": b_name, "error": proc.stderr.strip()[-500:]}
    stat = json.loads(target.read_text(encoding="utf-8"))
    if "ruleset" not in stat:  # older GPU binary; the command above fixes these settings
        stat.update(ruleset=args.ruleset, komi=args.komi, visits_b=args.visits, seed=args.seed)
        target.write_text(json.dumps(stat) + "\n", encoding="utf-8")
    # `a_wins` counts wins for side A; the cell is from the row model's view.
    return {
        "a": a_name,
        "b": b_name,
        "visits": args.visits,
        "wins": stat["a_wins"],
        "draws": stat["draws"],
        "losses": stat["b_wins"],
        "games": stat["games"],
        "seconds": stat["seconds"],
    }


def tasks_for(index: dict[str, Path], args) -> list[tuple[Path | str, Path | str, int]]:
    if getattr(args, "plan", None):
        # A plan is "A:B" -> games, produced by pair_budget.py from the current
        # ratings: tight pairs get hundreds of games, lopsided ones a hundred.
        plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
        tasks = []
        for key, games in plan.items():
            a, _, b = key.partition("|")
            if not b:
                raise SystemExit(f"plan keys look like A|B, read {key!r}")
            tasks.append((resolve(index, a), resolve(index, b), int(games)))
        return tasks
    if args.pair:
        if args.ladder or args.random_only or args.random_anchor:
            raise SystemExit("--pair 不能和 --ladder/--random-only/--random-anchor 一起用")
        tasks = []
        for spec in args.pair:
            a, sep, b = spec.partition(":")
            if not sep or not a or not b:
                raise SystemExit(f"--pair 要写成 甲:乙，读到 {spec!r}")
            tasks.append((resolve(index, a), resolve(index, b), args.games))
        return tasks
    models = list(index.values())
    if args.random_only:
        return [(path, "random", args.games) for path in models]
    if args.ladder:
        # 只要相邻两档：实力差太远的对局只会给出 20-0 和一个没有意义的下界。
        order = [line.strip() for line in Path(args.ladder).read_text(encoding="utf-8").splitlines()
                 if line.strip() and not line.startswith("#")]
        missing = [name for name in order if name not in index]
        if missing:
            raise SystemExit("ladder names not found: " + ", ".join(missing))
        rungs = [resolve(index, name) for name in order]
        tasks = [(a, b, args.games) for a, b in zip(rungs, rungs[1:])]
        if args.random_anchor:
            # 只有最弱那一档跟随机下：它给出绝对 0 分，其余各档的分差由梯子递推，
            # 不需要每个人都去打随机（那样每场都是 40-0，什么也读不出来）。
            tasks.append((rungs[0], "random", args.games))
        return tasks
    if args.random_anchor:
        raise SystemExit("--random-anchor 要配合 --ladder：随机锚只挂在最弱那一档上")
    return [(a, b, args.games) for a, b in itertools.combinations(models, 2)]


RESULT_FIELDS = ["a", "b", "visits", "wins", "draws", "losses", "games", "seconds"]


def _visits_of(row) -> int:
    try:
        return int(row["visits"])
    except (KeyError, TypeError, ValueError):
        return -1


def write_results(path: Path, rows: list[dict]) -> None:
    """Merge this run's rows into `results.csv` instead of replacing the file.

    The summary describes a directory, and a directory outlives a single run: the
    same `--out` was used for a 64-visit and a 256-visit sweep of one pair, and the
    second run's table silently became the only record of the first.  Rows are
    keyed by (pair, visits), so re-running one budget replaces its own rows and
    leaves the other budgets alone.
    """
    previous = []
    if path.exists():
        with path.open(newline="", encoding="utf-8") as handle:
            previous = list(csv.DictReader(handle))
    merged = {}
    for row in previous:
        merged[(row.get("a"), row.get("b"), str(row.get("visits")))] = row
    for row in rows:
        merged[(row["a"], row["b"], str(row["visits"]))] = row
    ordered = sorted(merged.values(),
                     key=lambda row: (str(row.get("a")), str(row.get("b")), _visits_of(row)))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(ordered)


def main() -> int:
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter,
                                 description=__doc__)
    ap.add_argument("--binary", type=Path, default=Path("build/shuyi_selfplay_gpu"))
    ap.add_argument("--models", type=Path, nargs="+", default=[Path("models")],
                    help="directories of *.bin (repeatable); models live next to the run "
                         "that produced them, so one directory is rarely enough")
    ap.add_argument("--pair", action="append", default=[],
                    help="play only this pair, written A:B (repeatable).  Use it to glue new "
                         "models into an existing table without re-measuring what is already "
                         "there.  Names must be in --models; 'random' is also accepted.")
    ap.add_argument("--plan", type=Path,
                    help="JSON of \"A|B\" -> games; overrides --pair and sets the counts")
    ap.add_argument("--include", default="", help="only model names containing this")
    ap.add_argument("--skip", default="", help="comma separated model names to leave out")
    ap.add_argument("--ruleset", choices=["classic", "blocking", "nopass"], default="nopass")
    ap.add_argument("--komi", type=float)
    ap.add_argument("--visits", type=int, required=True)
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--batch-games", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel matches; each process already saturates every "
                         "core, so more than one only pays off with OMP_NUM_THREADS=1")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--random-anchor", action="store_true",
                    help="every model (or the bottom of the ladder) also plays uniform random, "
                         "which is Elo 0 at every budget")
    ap.add_argument("--random-only", action="store_true",
                    help="only play model vs random (the absolute anchor), no model pairs")
    ap.add_argument("--ladder", type=Path, default=None,
                    help="file with one model name per line, weakest first: play only the "
                         "adjacent pairs instead of the full round robin")
    args = ap.parse_args()
    if args.komi is None:
        args.komi = KOMI_BY_RULESET[args.ruleset]

    models = model_list(args.models, args.include, args.skip)
    args.out.mkdir(parents=True, exist_ok=True)
    pairs = tasks_for(models, args)
    print(f"{len(models)} models, {len(pairs)} matches, {args.games} games each, "
          f"visits={args.visits}, workers={args.workers}", flush=True)

    started = time.time()
    rows: list[dict] = []
    failed: list[dict] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(play_pair, args.binary, a, b, args, args.out, n)
                   for a, b, n in pairs]
        for i, future in enumerate(futures, 1):
            result = future.result()
            elapsed = time.time() - started
            if "error" in result:
                failed.append(result)
                print(f"  !! {result['a']} vs {result['b']}: {result['error']}", flush=True)
                continue
            rows.append(result)
            games = sum(r["games"] for r in rows)
            # One line per pair, because a pair is minutes of GPU: waiting for a
            # round number of pairs means watching nothing for a quarter of an hour.
            print(f"  {i}/{len(futures)} {result['a']} vs {result['b']}: "
                  f"{result['wins']}-{result['draws']}-{result['losses']}  "
                  f"{games} games {games / max(elapsed, 1e-9):.2f} games/s {elapsed:.0f}s",
                  flush=True)

    table = args.out / "results.csv"
    write_results(table, rows)

    total = sum(r["games"] for r in rows)
    print(f"\n{len(rows)} pairs, {total} games, {time.time() - started:.0f}s -> {table}")
    if failed:
        print(f"FAILED {len(failed)} pairs:", file=sys.stderr)
        for row in failed:
            print(f"  {row['a']} vs {row['b']}: {row['error']}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
