#!/usr/bin/env python3
"""The engine must load a v5 model and actually play with it.

The parity test proves the v5 forward pass computes the same numbers as PyTorch.
This one proves the other half: that a SHUYINN5 file survives `set_model` and
that the MCTS reaches it.  Both halves failed independently before -- the format
reader was fine while `set_model` rejected every v5 file as "bad model magic",
because the protocol validated models with PolicyValueNet and a v5 file has no
PolicyValueNet behind it.

    python training/v5_engine_smoke.py --engine build/shuyi_engine
"""
import argparse
import os
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "protocol" / "tests"))

import arch_nbtft as arch  # noqa: E402
from engine_client import EngineProcess  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", required=True)
    parser.add_argument("--workdir", default=None)
    parser.add_argument("--visits", type=int, default=32)
    args = parser.parse_args(argv)

    workdir = Path(args.workdir) if args.workdir else Path(tempfile.mkdtemp(prefix="v5_smoke_"))
    workdir.mkdir(parents=True, exist_ok=True)
    model = workdir / "v5_smoke.bin"
    torch.manual_seed(5)
    arch.save_v5(arch.fixed_scale_init(arch.NbtftNet()), model, ruleset=2)

    engine_binary = Path(args.engine).resolve()
    cwd = str(Path(__file__).resolve().parents[1])
    with EngineProcess(str(engine_binary), cwd=cwd) as engine:
        reply = engine.command(f"set_model {model}")
        if not reply.ok:
            print(f"FAIL set_model refused the v5 model: {reply.text}", file=sys.stderr)
            return 1
        engine.command(f"set_visits {args.visits}")
        reply = engine.command("genmove red")
        if not reply.ok:
            print(f"FAIL genmove failed with a v5 model loaded: {reply.text}", file=sys.stderr)
            return 1
        move = reply.text.split()
        if len(move) != 2:
            print(f"FAIL genmove returned {reply.text!r}, expected '<cell> <number>'", file=sys.stderr)
            return 1
        print(f"ok: v5 model loaded, engine played {reply.text}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
