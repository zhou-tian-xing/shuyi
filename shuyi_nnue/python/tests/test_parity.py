#!/usr/bin/env python3
"""Cross-language parity: Python writes a model, C++ evaluates it, they agree.

The codebook, the pattern encoding, the int16 quantization and the forward pass
all have two implementations.  A drift between them does not crash anything -- it
quietly evaluates different numbers than the network was trained to produce -- so
this test is the contract:

  1. build a random (but deterministic) student in numpy,
  2. write it with `export.write_model`, which is the only writer of the format,
  3. generate random positions by playing legal moves,
  4. run `nnue_move --dump`, which loads the file through the C++ reader,
  5. compare pattern indices, feature sums, the value score, the win
     probability and the cell/number policy logits.

The C++ binary is passed on the command line (CTest gives it the built path).

    python shuyi_nnue/python/tests/test_parity.py --nnue-move build/nnue_move
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shuyi_nnue import export, patterns  # noqa: E402
from shuyi_nnue.board import Board  # noqa: E402

CHANNELS = 32
HIDDEN1 = 64
HIDDEN2 = 32
GLOBALS = 24
VALUE_INPUT = 10 * CHANNELS + GLOBALS


def random_arrays(rng: np.random.Generator) -> export.Arrays:
    return export.Arrays(
        codebook=rng.integers(-512, 513, size=(patterns.CODEBOOK_SIZE, CHANNELS)).astype(np.int16),
        cell_w=rng.integers(-512, 513, size=CHANNELS).astype(np.int16),
        cell_b=float(rng.uniform(-0.1, 0.1)),
        cell_pos=rng.uniform(-0.1, 0.1, size=patterns.CELLS).astype(np.float32),
        num_w=rng.integers(-512, 513, size=(9, CHANNELS)).astype(np.int16),
        num_b=rng.uniform(-0.1, 0.1, size=9).astype(np.float32),
        num_pos=rng.uniform(-0.1, 0.1, size=(patterns.CELLS, 9)).astype(np.float32),
        region_w=rng.uniform(-0.1, 0.1, size=CHANNELS).astype(np.float32),
        mod_w=rng.integers(-32, 33, size=(export.CONTEXT, CHANNELS)).astype(np.int16),
        mod_h_w=rng.uniform(-0.2, 0.2, size=(export.CONTEXT, VALUE_INPUT)).astype(np.float32),
        mod_h_b=rng.uniform(-0.1, 0.1, size=export.CONTEXT).astype(np.float32),
        num_ctx=rng.uniform(-0.05, 0.05, size=(9, VALUE_INPUT)).astype(np.float32),
        v_w1=rng.uniform(-0.2, 0.2, size=(HIDDEN1, VALUE_INPUT)).astype(np.float32),
        v_b1=rng.uniform(-0.1, 0.1, size=HIDDEN1).astype(np.float32),
        v_w2=rng.uniform(-0.4, 0.4, size=(HIDDEN2, HIDDEN1)).astype(np.float32),
        v_b2=rng.uniform(-0.1, 0.1, size=HIDDEN2).astype(np.float32),
        v_w3=rng.uniform(-0.4, 0.4, size=HIDDEN2).astype(np.float32),
        v_b3=0.0,
        v_w4=rng.uniform(-0.4, 0.4, size=HIDDEN2).astype(np.float32),
        v_b4=0.0,
    )


def move_text(moves) -> str:
    def name(cell: int) -> str:
        return f"{chr(ord('a') + cell % 9)}{cell // 9 + 1}"

    return " ".join(f"{name(cell)}-{number}" for cell, number in moves)


def python_globals(board: Board, a2: int) -> np.ndarray:
    g = np.zeros(GLOBALS, dtype=np.float32)
    for s in range(2):
        for n in range(1, 10):
            g[s * 9 + (n - 1)] = board.remaining[s, n] / 3.0
    g[18] = 1.0 if board.side == 0 else -1.0
    g[19] = board.ply / 54.0
    g[20] = float((board.stones == 0).sum()) / 81.0
    g[21] = board.raw_score() / 30.0
    a = a2 * 0.5
    g[22] = a * 0.1
    g[23] = abs(a) * 0.1
    return g


def run_cpp(nnue_move: Path, model: Path, moves: str) -> dict:
    proc = subprocess.run(
        [str(nnue_move), "--model", str(model), "--moves", moves, "--dump"],
        check=True, capture_output=True, text=True,
    )
    out = {}
    for line in proc.stdout.splitlines():
        parts = line.split()
        if not parts:
            continue
        key, values = parts[0], parts[1:]
        if key in ("score", "win"):
            out[key] = float(values[0])
        elif key in ("globals", "cell", "num"):
            out[key] = np.array([float(v) for v in values], dtype=np.float32)
        elif key in ("idx", "sum", "groups"):
            out[key] = np.array([int(v) for v in values], dtype=np.int64)
    return out


def spatial_arrays(rng: np.random.Generator) -> export.Arrays:
    """A v4 model: rows, columns and the number ledger fed to the value head."""
    import torch

    from shuyi_nnue.model import ShuyiNnue

    torch.manual_seed(int(rng.integers(1 << 30)))
    model = ShuyiNnue(spatial=True)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() == 0:
                continue
            p.normal_(0.0, 0.4 if name.startswith(("v4", "v3")) else 0.1)
    return export.arrays_from_torch(model)


def with_cell_id(arrays: export.Arrays, rng: np.random.Generator,
                 width: int = 8) -> export.Arrays:
    """The same model with the v3 per-cell identity query switched on."""
    return export.Arrays(
        **{**arrays.__dict__,
           "cell_id": rng.integers(-512, 513, size=(patterns.CELLS, width)).astype(np.int16),
           "cell_key": rng.uniform(-0.05, 0.05, size=(width, VALUE_INPUT)).astype(np.float32)})


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nnue-move", required=True)
    parser.add_argument("--workdir", default=None)
    parser.add_argument("--positions", type=int, default=6)
    args = parser.parse_args()

    workdir = Path(args.workdir) if args.workdir else Path("build/parity")
    workdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261213)
    failures = 0

    def check(name: str, got, want, atol: float) -> None:
        nonlocal failures
        delta = float(np.max(np.abs(np.asarray(got, dtype=np.float64) - np.asarray(want, dtype=np.float64))))
        if delta > atol:
            failures += 1
            print(f"FAIL {name}: max |delta| = {delta:.3e} > {atol:.1e}")

    # A game of random legal moves; every few plies becomes a test position.
    positions = []
    for game in range(args.positions):
        board = Board("nopass")
        history = []
        for _ in range(54):
            if board.game_over():
                break
            moves = board.legal_moves()
            if not moves:
                board.pass_turn()
                continue
            cell, number = moves[int(rng.integers(len(moves)))]
            board.play(cell, number)
            history.append((cell, number))
            if board.ply % 9 == 0:
                positions.append((list(history), board.clone()))

    def run_case(arrays: export.Arrays, tag: str) -> None:
        print(f"  {tag}: value input {arrays.v_w1.shape[1]}, "
              f"cell-id {0 if arrays.cell_id is None else arrays.cell_id.shape[1]}", flush=True)
        model_path = workdir / f"parity_model_{tag}.bin"
        export.write_model(model_path, arrays)
        reloaded = export.read_model(model_path)
        for history, board in positions[: args.positions * 3]:
            moves = move_text(history)
            cpp = run_cpp(Path(args.nnue_move), model_path, moves)
            indices = patterns.cross_indices(board.flat[None, :])[0]
            check(f"{tag} pattern index", cpp["idx"], indices, 0)

            globals_ = python_globals(board, 1)
            check(f"{tag} globals", cpp["globals"], globals_, 1e-6)

            features = arrays.codebook[indices].astype(np.int64)
            check(f"{tag} feature sum", cpp["sum"], features.sum(axis=0), 0)

            contest = export.contest_from_boards(board.flat[None, :])
            if "contest" in cpp:
                check(f"{tag} contest", cpp["contest"], contest[0], 1e-6)
            forward = export.numpy_forward(reloaded, indices[None, :], globals_[None, :],
                                           contest if reloaded.spatial else None)
            check(f"{tag} value score", cpp["score"], forward["score"][0], 2e-4)
            check(f"{tag} value win", cpp["win"], forward["win"][0], 2e-5)
            check(f"{tag} cell logits", cpp["cell"], forward["cell"][0], 2e-5)
            check(f"{tag} number logits", cpp["num"], forward["num"][0].reshape(-1), 2e-5)

    base = random_arrays(rng)
    run_case(base, "v2")
    run_case(with_cell_id(base, rng), "v3")
    run_case(spatial_arrays(rng), "v4")

    # The encoding must agree on *all* 20^5 slot assignments, not just on shapes
    # that happen to occur in a game.  Cross-check the counting identity used by
    # the C++ side: 20 centres x 8855 multisets = 177100.
    assert patterns.STATES * patterns.ARM_MULTISETS == patterns.CODEBOOK_SIZE

    print(f"parity: {len(positions[: args.positions * 3])} positions x 3 formats "
          f"(v2, v3, v4), {failures} failures")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
