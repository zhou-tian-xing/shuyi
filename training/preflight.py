#!/usr/bin/env python3
"""Pick the learning rate before spending the window, not after.

Why this exists: the 2026-12-01 3080 trial ran a whole 1.6 h window at lr 2e-4
and came back 53 Elo *below* the model it started from.  The cause was found
afterwards, by two arms of ten minutes each: the same data, same epochs, same
parent, at lr 2e-5 gained +17 Elo instead.  A four-minute check before the run
would have caught it:

    the warm start, scored on the new shard's held-out positions, beats every
    candidate the trainer produces at that rate -> the rate is wrong.

How it measures the warm start: one epoch at `--lr 0`.  That is the real training
code path with the weights frozen (the LR schedule scales the update, and Adam's
decay is coupled to it), so the number it reports is directly comparable with
every candidate row.  Calling the evaluator directly inside the trainer instead
was tried and reads a few hundredths worse than the same measurement taken one
epoch later, with identical weights -- not a difference worth trusting a gate to.

The arena still decides Elo.  This only screens out recipes that already lose on
the trainer's own held-out set, which is what the mis-set rate did.

  python training/preflight.py --model runs/training/b6c96-nopass-20261129a/models/b6c96-s457407-d4852674.bin \
      --data runs/training/<run>/gen_000/selfplay/shard_000.bin \
      --lrs 1e-5,2e-5,5e-5,2e-4

Exit status 0 when at least one rate beat the warm start.
"""
import argparse
import json
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EPOCH_LINE = re.compile(r"^epoch (\d+)/\d+ train=([0-9.]+) val=([0-9.]+) "
                        r"policy=([0-9.]+) value=([0-9.]+) top1=([0-9.]+)")


def run(cmd):
    print("$ " + " ".join(shlex.quote(str(part)) for part in cmd), flush=True)
    process = subprocess.run([str(part) for part in cmd], text=True,
                             capture_output=True, cwd=str(REPO))
    if process.returncode != 0:
        tail = (process.stdout + process.stderr).strip().splitlines()[-12:]
        print("\n".join(tail), file=sys.stderr)
        raise SystemExit(f"training failed ({process.returncode})")
    return process.stdout


def epochs_of(output):
    rows = []
    for line in output.splitlines():
        match = EPOCH_LINE.match(line)
        if match:
            rows.append({
                "epoch": int(match.group(1)),
                "train": float(match.group(2)),
                "val": float(match.group(3)),
                "policy": float(match.group(4)),
                "value": float(match.group(5)),
                "top1": float(match.group(6)),
            })
    return rows


def train_once(args, lr, tag, epochs=None):
    summary = Path(tempfile.gettempdir()) / f"preflight_{tag}.json"
    if summary.exists():
        summary.unlink()
    command = [
        sys.executable, REPO / "training" / "train_model.py",
        "--data", args.data,
        "--out", Path(tempfile.gettempdir()) / f"preflight_{tag}.bin",
        "--summary", summary,
        "--channels", args.channels, "--blocks", args.blocks,
        "--input-planes", args.input_planes, "--ruleset", args.ruleset,
        "--epochs", epochs if epochs is not None else args.epochs,
        "--batch", args.batch, "--lr", lr,
        "--value-weight", args.value_weight, "--score-weight", args.score_weight,
        "--val", args.val, "--seed", args.seed, "--device", args.device,
        "--init-model", args.model,
    ]
    if args.a_cond:
        command += ["--a-cond", "--a-anchor", str(args.a_anchor),
                    "--a-anchor-fraction", str(args.a_anchor_fraction),
                    "--a-values", args.a_values]
    if args.amp:
        command += ["--amp"]
    output = run(command)
    return epochs_of(output), summary


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="warm-start weights")
    parser.add_argument("--data", required=True, help="one shard from the next generation")
    parser.add_argument("--lrs", default="1e-5,2e-5,5e-5,2e-4")
    parser.add_argument("--epochs", type=int, default=8,
                        help="must match the recipe you are about to run: the LR "
                             "schedule is spread over --epochs, so a short probe "
                             "decays the rate before it does the damage the real "
                             "schedule does, and every rate then looks harmless")
    parser.add_argument("--channels", type=int, default=96)
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--input-planes", type=int, default=37)
    parser.add_argument("--ruleset", default="nopass")
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--val", type=float, default=0.06)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--value-weight", type=float, default=1.0)
    parser.add_argument("--score-weight", type=float, default=0.5)
    parser.add_argument("--amp", action="store_true", default=True)
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--a-cond", action="store_true", default=True)
    parser.add_argument("--a-anchor", type=float, default=0.5)
    parser.add_argument("--a-anchor-fraction", type=float, default=0.7)
    parser.add_argument("--a-values", default="0.5,1.5,-0.5")
    parser.add_argument("--out-json", default="")
    args = parser.parse_args(argv)

    base_rows, _ = train_once(args, 0.0, "0", epochs=1)
    if not base_rows:
        raise SystemExit("the frozen-weight epoch printed no metrics")
    baseline = base_rows[0]
    print(f"warm start: val={baseline['val']:.4f} policy={baseline['policy']:.4f} "
          f"value={baseline['value']:.4f} top1={baseline['top1']:.3f}", flush=True)

    rows = []
    for lr in [float(part) for part in args.lrs.split(",") if part.strip()]:
        history, summary = train_once(args, lr, f"{lr:g}")
        if not history:
            raise SystemExit(f"lr {lr:g} printed no metrics")
        best = min(history, key=lambda row: row["val"])
        rows.append({
            "lr": lr,
            "baseline": baseline["val"],
            "best_val": best["val"],
            "best_epoch": best["epoch"],
            "last_val": history[-1]["val"],
            "last_value": history[-1]["value"],
            "last_top1": history[-1]["top1"],
            "improved": best["val"] < baseline["val"],
            "summary": summary.read_text(encoding="utf-8") if summary.exists() else "",
        })

    print()
    print("| lr | warm start val | best val | best epoch | last val | last val_value | "
          "last top1 | beats warm start |")
    print("|---|---:|---:|---:|---:|---:|---:|---|")
    for row in rows:
        print(f"| {row['lr']:g} | {row['baseline']:.4f} | {row['best_val']:.4f} | "
              f"{row['best_epoch']} | {row['last_val']:.4f} | {row['last_value']:.4f} | "
              f"{row['last_top1']:.3f} | {'yes' if row['improved'] else 'NO'} |")
    winners = [row for row in rows if row["improved"]]
    if winners:
        best = min(winners, key=lambda row: row["best_val"])
        print(f"\nrecommended lr: {best['lr']:g} "
              f"(best val {best['best_val']:.4f} at epoch {best['best_epoch']}, "
              f"warm start {baseline['val']:.4f})")
        if best["best_epoch"] < args.epochs:
            print(f"note: best epoch is {best['best_epoch']} of {args.epochs}; the run "
                  f"exports the last epoch, so consider --epochs {best['best_epoch']}")
    else:
        print("\nNO rate beat the warm start on this data.  Do not start the window: "
              "either the data is wrong or the parent is the wrong starting point.")
    if args.out_json:
        Path(args.out_json).write_text(json.dumps({"baseline": baseline, "rows": rows},
                                                  indent=2), encoding="utf-8")
    return 0 if winners else 1


if __name__ == "__main__":
    sys.exit(main())
