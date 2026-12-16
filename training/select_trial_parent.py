"""Choose the parent for the generation immediately following an arena trial."""

import json
import sys
from pathlib import Path


def main():
    run, generation, parent = sys.argv[1:]
    previous = f"gen_{int(generation.removeprefix('gen_')) - 1:03d}"
    trial = Path(run) / f"{previous}a"
    report = trial / f"arena_vs_{previous}.json"
    if not report.is_file():
        print(parent)
        return
    result = json.loads(report.read_text())
    wins, draws, losses = (result[key] for key in ("a_wins", "draws", "b_wins"))
    if (result["b"] != Path(parent).stem or result["games"] != 400
            or wins + draws + losses != 400 or min(wins, draws, losses) < 0
            or result["visits"] != 512 or result["visits_b"] != 512
            or not result["uncertainty_weight"] or result["uncertainty_weight_b"]
            or result["dynamic_cpuct"] or result["dynamic_cpuct_b"]):
        raise ValueError(f"unexpected comparison in {report}")
    candidate = trial / "models" / f"{result['a']}.bin"
    if wins >= losses:
        if not candidate.is_file():
            raise FileNotFoundError(candidate)
        print(candidate)
    else:
        print(parent)


if __name__ == "__main__":
    main()
