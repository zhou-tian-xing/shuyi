#!/usr/bin/env python3
"""The engine must load a v5 model and actually play with it.

The parity test proves the v5 forward pass computes the same numbers as PyTorch.
This one proves the other half: that a SHUYINN5 file survives `set_model` and
that the MCTS reaches it.  Both halves failed independently before -- the format
reader was fine while `set_model` rejected every v5 file as "bad model magic",
because the protocol validated models with PolicyValueNet and a v5 file has no
PolicyValueNet behind it.

It also checks per-cell ownership: `set_ownership 1` must put an 81-number
`ownership` array in the analysis, a file without the 3-class head must report
`ownership=0` and send nothing, and a 19-class file must stay silent too -- that
head predicted the final board, which is not the same thing.

    python training/v5_engine_smoke.py --engine build/shuyi_engine
"""
import argparse
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "protocol" / "tests"))

import arch_nbtft as arch  # noqa: E402
from engine_client import EngineProcess  # noqa: E402


def capability(reply, key):
    for token in reply.text.split():
        if token.startswith(key + "="):
            return token.split("=", 1)[1]
    return None


def check_ownership(engine, workdir):
    """Ownership is a switch, and the field is a map of 81 cells or nothing."""
    reply = engine.command("capabilities")
    head = capability(reply, "ownership")
    if head != "1":
        print(f"FAIL a 3-class model did not advertise ownership=1: {reply.text}", file=sys.stderr)
        return False
    reply = engine.command("set_ownership 1")
    if reply.text != "on":
        print(f"FAIL set_ownership 1 answered {reply.text!r}", file=sys.stderr)
        return False
    reply = engine.command("analyze red 8")
    if not reply.ok or not reply.infos:
        print(f"FAIL analyze with ownership on returned no info: {reply.text}", file=sys.stderr)
        return False
    cells = reply.infos[-1].get("ownership")
    if cells is None or len(cells) != 81:
        print(f"FAIL ownership on an analysis is {None if cells is None else len(cells)} values",
              file=sys.stderr)
        return False
    if any(not -1.0 <= value <= 1.0 for value in cells):
        print("FAIL ownership left [-1, 1]", file=sys.stderr)
        return False
    reply = engine.command("set_ownership 0")
    if reply.text != "off":
        print(f"FAIL set_ownership 0 answered {reply.text!r}", file=sys.stderr)
        return False
    reply = engine.command("analyze red 8")
    if any("ownership" in info for info in reply.infos):
        print("FAIL ownership was sent with the switch off", file=sys.stderr)
        return False
    # A file from before ownership became terminal control: no head the engine
    # can use, so the capability says so and nothing is published.
    legacy_path = workdir / "v5_legacy.bin"
    torch.manual_seed(6)
    legacy = arch.fixed_scale_init(
        arch.NbtftNet(ownership_classes=arch.LEGACY_OWN_CLASSES))
    arch.save_v5(legacy, legacy_path, ruleset=2)
    reply = engine.command(f"set_model {legacy_path}")
    if not reply.ok:
        print(f"FAIL set_model refused a legacy v5 model: {reply.text}", file=sys.stderr)
        return False
    reply = engine.command("capabilities")
    if capability(reply, "ownership") != "0":
        print(f"FAIL a 19-class model advertised ownership: {reply.text}", file=sys.stderr)
        return False
    reply = engine.command("analyze red 8")
    if any("ownership" in info for info in reply.infos):
        print("FAIL a 19-class model published ownership", file=sys.stderr)
        return False
    return True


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
        if not check_ownership(engine, workdir):
            return 1
        print("ok: ownership published on request, silent without the head")
    return 0


if __name__ == "__main__":
    sys.exit(main())
