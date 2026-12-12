#!/usr/bin/env python3
"""Rename a model across the evaluation reports and the leaderboard table.

The counters in a model name are bookkeeping: they say how many optimizer steps
and how many self-play positions the whole chain has seen.  When a name is wrong
(a new architecture reset them, which the naming rule forbids) the files and the
references have to move together, or the leaderboard ends up with two names for
one file.

    python training/rename_model_refs.py --old tf2-b12c336nbt2-s56688-d636064 \
        --new tf2-b12c336nbt2-s983163-d16213665

It rewrites the `a` field of every runs/eval/**/*.json that mentions --old,
renames those files, and replaces the name in runs/leaderboard/matches_*.csv.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--old", required=True)
    parser.add_argument("--new", required=True)
    args = parser.parse_args(argv)
    old, new = args.old, args.new
    if old == new:
        raise SystemExit("old and new are the same")

    changed = 0
    for path in sorted((REPO / "runs" / "eval").rglob("*.json")):
        text = path.read_text(encoding="utf-8")
        if old not in text and old not in path.name:
            continue
        data = json.loads(text)
        for key in ("a", "b"):
            if data.get(key) == old:
                data[key] = new
        path.write_text(json.dumps(data), encoding="utf-8")
        target = path.with_name(path.name.replace(old, new))
        if target != path:
            path.rename(target)
        print(f"report {path.name} -> {target.name}")
        changed += 1

    for path in sorted((REPO / "runs" / "leaderboard").glob("matches_*.csv")):
        text = path.read_text(encoding="utf-8")
        hits = text.count(old)
        if hits:
            path.write_text(text.replace(old, new), encoding="utf-8")
            print(f"table  {path.name}: {hits} cell(s)")
            changed += hits

    print(f"{changed} change(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
