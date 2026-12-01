#!/usr/bin/env python3
"""One iteration of the vendored-KataGo training loop, timed.

    shards -> npz dataset (train/val split by game) -> train.py -> ONNX export

Every stage prints its wall time so a window can be sized from measurements
instead of guesses.  Nothing here reimplements training: stage 2 is upstream
`train.py` verbatim, stage 3 is our export wrapper.
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
KATAGO_ROOT = os.path.abspath(os.path.join(HERE, ".."))       # training/katago
REPO = os.path.abspath(os.path.join(KATAGO_ROOT, "..", ".."))  # repo root
TRAIN_PY = os.path.join(KATAGO_ROOT, "train.py")


def _run(cmd, env=None, **kwargs):
    merged = dict(os.environ)
    merged["PYTHONPATH"] = KATAGO_ROOT + (
        os.pathsep + merged["PYTHONPATH"] if merged.get("PYTHONPATH") else ""
    )
    if env:
        merged.update(env)
    print("+ " + " ".join(cmd), flush=True)
    started = time.time()
    result = subprocess.run(cmd, env=merged, **kwargs)
    elapsed = time.time() - started
    if result.returncode != 0:
        raise SystemExit(f"command failed ({result.returncode}) after {elapsed:.1f}s: {' '.join(cmd)}")
    return elapsed


def main(argv=None):
    parser = argparse.ArgumentParser(description="one timed pass of the training loop")
    parser.add_argument("--shards", nargs="+", required=True, help="SYSELF4 .dat shards")
    parser.add_argument("--workdir", required=True, help="where dataset/, run/ and model.onnx go")
    parser.add_argument("--a", type=float, default=0.5)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--rows-per-file", type=int, default=16384)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--model-kind", default="b6c96-9num")
    parser.add_argument("--samples-per-epoch", type=int, default=0,
                        help="default: the whole training split, one pass")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--extra-train-args", default="", help="forwarded verbatim to train.py")
    parser.add_argument("--no-compile", action="store_true", help="pass -no-compile to train.py")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-export", action="store_true")
    args = parser.parse_args(argv)

    workdir = os.path.abspath(args.workdir)
    dataset = os.path.join(workdir, "dataset")
    rundir = os.path.join(workdir, "run")
    os.makedirs(workdir, exist_ok=True)

    print("=== stage 1: shards -> npz dataset", flush=True)
    convert = [
        sys.executable, "-m", "numerith.to_npz",
        "--data", *args.shards,
        "--dataset-dir", dataset,
        "--rows-per-file", str(args.rows_per_file),
        "--val-fraction", str(args.val_fraction),
        "--a", str(args.a),
    ]
    convert_time = _run(convert)

    with open(os.path.join(dataset, "train.json"), encoding="utf-8") as f:
        train_rows = json.load(f)["range"][1]
    samples = args.samples_per_epoch or train_rows
    print(f"dataset: {train_rows} train rows, val in {dataset}/val", flush=True)

    train_time = 0.0
    if not args.skip_train:
        print("=== stage 2: train.py", flush=True)
        cmd = [
            sys.executable, TRAIN_PY,
            "-traindir", rundir,
            "-datadir", dataset,
            "-pos-len", "9",
            "-batch-size", str(args.batch_size),
            "-model-kind", args.model_kind,
            "-samples-per-epoch", str(samples),
        ]
        if args.epochs:
            cmd += ["-max-epochs-this-instance", str(args.epochs)]
        if args.no_compile:
            cmd.append("-no-compile")
        if args.extra_train_args:
            cmd += args.extra_train_args.split()
        train_time = _run(cmd)

    export_time = 0.0
    onnx_path = os.path.join(rundir, "model.onnx")
    checkpoint = os.path.join(rundir, "checkpoint.ckpt")
    if not args.skip_export and os.path.exists(checkpoint):
        print("=== stage 3: checkpoint -> ONNX", flush=True)
        export_time = _run([
            sys.executable, "-m", "numerith.export_onnx",
            "--checkpoint", checkpoint, "--out", onnx_path, "--check",
        ])

    print("\n=== summary")
    rows_per_s = train_rows / convert_time if convert_time else 0.0
    print(f"convert  {convert_time:7.1f}s  ({rows_per_s:.0f} rows/s)")
    if train_time:
        steps = max(1, samples // args.batch_size) * args.epochs
        print(f"train    {train_time:7.1f}s  ({steps / train_time:.2f} steps/s, "
              f"{samples * args.epochs / train_time:.0f} samples/s)")
    if export_time:
        print(f"export   {export_time:7.1f}s  ({onnx_path})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
