#!/usr/bin/env python3
"""Replay a chain generation's training command with a search Value head."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from evalconfig import match_config
from leaderboard_import import atomic_write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("generation", help="completed baseline generation, such as gen_002")
    args = parser.parse_args()
    baseline = args.run / args.generation
    trial = baseline.with_name(baseline.name + "a")
    records = [json.loads(line) for line in (args.run / "generations.jsonl").read_text().splitlines()]
    record, = (row for row in records if row["gen"] == baseline.name)
    baseline_model = baseline / "models" / (record["model"] + ".bin")
    prefix, counts = record["model"].rsplit("-s", 1)
    name = f"{prefix}-uncertainty-s{counts}"
    model = trial / "models" / (name + ".bin")
    model.parent.mkdir(parents=True, exist_ok=True)

    if not model.is_file():
        command = json.loads((baseline / "train_command.json").read_text())
        if command[1] != "training/train_model.py" or "--resume" in command:
            raise ValueError("expected the original trainer command without --resume")
        parent = Path(command[command.index("--init-model") + 1])
        if parent.stem != record["parent"]:
            raise ValueError("baseline command and generation record disagree on the parent")
        staged_model = trial / "candidate.bin"
        checkpoint = trial / "candidate_last.pt"
        for flag, path in (("--out", staged_model), ("--checkpoint", checkpoint),
                           ("--log-csv", trial / "train_metrics.csv")):
            command[command.index(flag) + 1] = str(path)
        command += ["--search-value-weight", "0.25", "--search-error-weight", "0.25"]
        atomic_write(trial / "train_command.json", json.dumps(command) + "\n")
        if checkpoint.is_file():
            command += ["--resume", str(checkpoint)]
        with (trial / "train.log").open("a") as log:
            subprocess.run([sys.executable, *command[1:]], stdout=log,
                           stderr=subprocess.STDOUT, check=True)
        staged_model.replace(model)

    config = json.loads((baseline / "arena_vs_parent.json").read_text())
    ruleset, komi, visits = match_config(config)
    if config.get("partial"):
        raise ValueError("expected a completed baseline evaluation")
    report = trial / f"arena_vs_{baseline.name}.json"
    if not report.is_file():
        staged = report.with_suffix(".tmp")
        staged.unlink(missing_ok=True)
        command = ["./build/shuyi_selfplay_search_value", "--mode", "match",
                   "--model", str(model), "--model-b", str(baseline_model),
                   "--name-a", name, "--name-b", record["model"], "--json", str(staged),
                   "--batch-games", "64", "--chunk", "1024", "--uncertainty-weight",
                   "--no-dynamic-cpuct", "--no-dynamic-cpuct-b"]
        flags = {"games": config["games"], "visits": visits, "ruleset": ruleset,
                 "komi": komi, "seed": config["seed"], "opening": config["opening"],
                 "utility": config["utility"], "utility-b": config["utility_b"],
                 "utility-score": config["utility_score"], "utility-score-b": config["utility_score_b"],
                 "cpuct": config["cpuct"], "cpuct-b": config["cpuct_b"],
                 "root-k": config["root_k"], "root-k-b": config["root_k_b"],
                 "top-k": config["top_k"], "top-k-b": config["top_k_b"], "noise": config["root_noise"]}
        for flag, value in flags.items():
            command.extend((f"--{flag}", str(value)))
        if config["no_forced_first"]:
            command.append("--no-forced-first")
        if config["no_forced_first_b"]:
            command.append("--no-forced-first-b")
        if not config["tree_reuse"]:
            command.append("--no-reuse")
        with (trial / "arena.log").open("a") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        result = json.loads(staged.read_text())
        if (result["a"], result["b"], result["games"]) != (name, record["model"], config["games"]):
            raise ValueError("unexpected match report")
        if (not result["uncertainty_weight"] or result["uncertainty_weight_b"]
                or result["dynamic_cpuct"] or result["dynamic_cpuct_b"]):
            raise ValueError("unexpected uncertainty weighting in match report")
        staged.replace(report)

    published = Path("runs/eval") / f"v{visits}" / f"{name}__{record['model']}.json"
    published.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(published, report.read_text())
    subprocess.run([sys.executable, "training/leaderboard_import.py", "--root", "runs/eval",
                    "--into", f"runs/leaderboard/matches_{visits}.csv"], check=True)
    subprocess.run([sys.executable, "training/leaderboard.py", "--visits", str(visits)], check=True)
    print(report.read_text().strip(), flush=True)


if __name__ == "__main__":
    main()
