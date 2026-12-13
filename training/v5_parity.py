#!/usr/bin/env python3
"""Byte-level parity between the PyTorch v5 trunk and the engine's C++ forward.

The engine is the thing that has to play with these weights, and its forward pass
is a second implementation of the same graph: 1x1 and 3x3 convolutions at two
widths, Mish, LayerNorm, 8-head attention with a relative bias, three value
pools.  A transposed weight or a swapped axis produces a network that still
outputs plausible numbers -- the policy stays a distribution, the value stays in
[0,1] -- so nothing short of comparing values catches it.

What is compared: the same SHUYINN file read twice, once by PyTorch (arch_nbtft
load_v5) and once by the engine dump binary.  Features are written into the
fixture, so a disagreement can only come from the network, not from the rules.

    python training/v5_parity.py --runner build/shuyi_nn_v5_dump
    python training/v5_parity.py --runner ... --positions 8 --tol 2e-4

Exit code 1 on any mismatch; the tolerance is a float32 round-off budget, not a
quality threshold.
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import arch_nbtft as arch  # noqa: E402


def write_positions(path, count, planes, globals_, seed=1234):
    generator = torch.Generator().manual_seed(seed)
    features = torch.randn(count, planes, 9, 9, generator=generator)
    globals_value = torch.randn(count, globals_, generator=generator)
    with open(path, "w", encoding="ascii") as handle:
        handle.write(f"{count}\n")
        for index in range(count):
            handle.write(" ".join(f"{value:.8f}" for value in features[index].flatten().tolist()))
            handle.write(" ")
            handle.write(" ".join(f"{value:.8f}" for value in globals_value[index].tolist()))
            handle.write("\n")
    return features, globals_value


def run_engine(runner, model, positions):
    result = subprocess.run([str(runner), str(model), str(positions)],
                            capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"engine dump failed ({result.returncode}): {result.stderr.strip()}")
    rows = []
    for line in result.stdout.strip().splitlines():
        values = [float(item) for item in line.split()]
        rows.append((values[0], values[1], values[2:2 + arch.POLICY],
                     values[2 + arch.POLICY:]))
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True, help="shuyi_nn_v5_dump binary")
    parser.add_argument("--positions", type=int, default=4)
    parser.add_argument("--tol", type=float, default=2e-4,
                        help="max absolute difference; float32 summation order, not a quality bar")
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--workdir", default=None)
    # Bisecting a failure: a mismatch is almost always one block kind, so being
    # able to run the parity of "stem + heads" and of a single block kind is the
    # difference between a five-minute fix and an afternoon of printf.
    parser.add_argument("--trunk", default=None,
                        help="override the block sequence, e.g. 'nbt' or 'tf' or '' for none")
    parser.add_argument("--channels", type=int, default=arch.CHANNELS)
    parser.add_argument("--mid", type=int, default=arch.MID)
    parser.add_argument("--heads", type=int, default=arch.HEADS)
    # Check an exported model instead of a fresh fixture: the file a generation
    # actually ships has to agree with the engine, and a random net does not
    # prove that (a weight-order bug cancels in some fixtures).
    parser.add_argument("--model", default="", help="compare this .bin instead of a fixture")
    args = parser.parse_args(argv)

    workdir = Path(args.workdir) if args.workdir else Path(tempfile.mkdtemp(prefix="v5_parity_"))
    workdir.mkdir(parents=True, exist_ok=True)
    model_path = workdir / "v5_parity.bin"
    positions_path = workdir / "positions.txt"

    torch.manual_seed(args.seed)
    if args.model:
        model_path = Path(args.model)
    else:
        trunk = arch.TRUNK if args.trunk is None else tuple(args.trunk.split(",")) if args.trunk else ()
        net = arch.fixed_scale_init(
            arch.NbtftNet(channels=args.channels, mid=args.mid, trunk=trunk, heads=args.heads))
        arch.save_v5(net, model_path)
    # Compare against what the file means, not what the object in memory means:
    # load_v5 reconstructs the BatchNorms from their folded affine, which is the
    # same information the engine gets.
    net = arch.load_v5(model_path)

    features, globals_value = write_positions(positions_path, args.positions,
                                              net.stem_conv.in_channels, net.stem_global.in_features)
    with torch.no_grad():
        logits, value, score, own_logits = net(features, globals_value)[:4]
    # The engine reports ownership as p(mover controls) - p(opponent controls),
    # the three classes the head was trained on.  A file without that head prints
    # zeros and is not compared.
    has_ownership = own_logits.shape[1] == arch.OWN_CLASSES
    if has_ownership:
        probabilities = torch.softmax(own_logits, dim=1)
        expected = (probabilities[:, 2] - probabilities[:, 0]).reshape(args.positions, -1)

    rows = run_engine(args.runner, model_path, positions_path)
    if len(rows) != args.positions:
        raise SystemExit(f"engine printed {len(rows)} positions, expected {args.positions}")

    worst_policy = 0.0
    worst_value = 0.0
    worst_score = 0.0
    worst_ownership = 0.0
    for index, (engine_value, engine_score, engine_policy, engine_ownership) in enumerate(rows):
        policy = torch.tensor(engine_policy, dtype=torch.float32)
        if policy.numel() != arch.POLICY:
            raise SystemExit(f"position {index}: {policy.numel()} logits, expected {arch.POLICY}")
        worst_policy = max(worst_policy, float((policy - logits[index]).abs().max()))
        worst_value = max(worst_value, abs(engine_value - float(value[index])))
        worst_score = max(worst_score, abs(engine_score - float(score[index]) * 30.0))
        if has_ownership:
            if len(engine_ownership) != arch.CELLS:
                raise SystemExit(f"position {index}: {len(engine_ownership)} ownership values, "
                                 f"expected {arch.CELLS}")
            mine = torch.tensor(engine_ownership, dtype=torch.float32)
            worst_ownership = max(worst_ownership, float((mine - expected[index]).abs().max()))

    print(f"model   {model_path} ({model_path.stat().st_size} bytes, "
          f"{arch.layer_count(net)} layers)")
    print(f"runner  {args.runner}")
    print(f"{'positions':>10s} {'policy':>12s} {'value':>12s} {'score(points)':>14s} "
          f"{'ownership':>12s}")
    print(f"{args.positions:10d} {worst_policy:12.3e} {worst_value:12.3e} {worst_score:14.3e} "
          f"{worst_ownership:12.3e}")
    over = [name for name, worst in (("policy", worst_policy), ("value", worst_value),
                                     ("score", worst_score), ("ownership", worst_ownership))
            if worst > args.tol]
    if over:
        print(f"FAIL: {', '.join(over)} over {args.tol:g}", file=sys.stderr)
        return 1
    print(f"ok: every output within {args.tol:g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
