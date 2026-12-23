#!/usr/bin/env python3
"""Export a spatial-trunk prototype to SHUYINUE v5/v6/v7 and compare the two forwards.

`nnue_move --dump` prints score, win, the 81 cell logits and the 729 number
logits for one position.  The v5 engine forward is compared against the torch
model it was exported from; anything above float noise means the file layout or
the trunk state disagrees with the prototype.

    python shuyi_nnue/python/tools/check_trunk.py \
        --checkpoint runs/nnue/checkpoints/spatial4_best.pt \
        --bin runs/nnue/models/nnue_v5.bin --positions 8
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "shuyi_nnue" / "python"))
sys.path.insert(0, str(REPO / "shuyi_nnue" / "python" / "tools"))

import torch  # noqa: E402

from shuyi_nnue import export, patterns  # noqa: E402
from shuyi_nnue.board import Board, raw_scores  # noqa: E402
from shuyi_nnue.model import ShuyiNnue  # noqa: E402
from train_distill import globals_batch  # noqa: E402

MOVE_EXE = REPO / "build/shuyi_nnue/nnue_move.exe"


def parse_dump(text: str) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        out[parts[0]] = np.asarray([float(x) for x in parts[1:]], dtype=np.float64)
    return out


def move_token(cell: int, number: int) -> str:
    return f"{chr(ord('a') + cell % 9)}{cell // 9 + 1}-{number}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--bin", default=str(REPO / "runs/nnue/models/nnue_v5.bin"))
    parser.add_argument("--positions", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--ply", type=int, default=20)
    args = parser.parse_args()

    model = ShuyiNnue.from_checkpoint(args.checkpoint)
    if model.trunk_blocks == 0:
        raise SystemExit("this checkpoint has no spatial trunk")
    export.write_trunk_model(args.bin, model)
    print(f"exported {args.bin} ({Path(args.bin).stat().st_size / 1e6:.1f} MB, "
          f"trunk {model.trunk_blocks} blocks, film {model.trunk_film}, "
          f"hidden {model.hidden1}/{model.hidden2})")

    # The engine reads the int16 codebook (unit 1/32), so compare against a torch
    # model that looks the same quantised table up.  The difference between the
    # float and quantised forwards is reported separately as the export cost.
    with torch.no_grad():
        table = (model.codebook.weight if hasattr(model.codebook, "weight")
                 else model.codebook.table()).detach().cpu().numpy()
    quantised = (export.quantize_codebook(table, export.V5_FEATURE_SCALE).astype(np.float32)
                 / export.V5_FEATURE_SCALE)

    class QuantisedTable(torch.nn.Module):
        def __init__(self, values):
            super().__init__()
            self.register_buffer("values", torch.from_numpy(values))

        def forward(self, index):
            return self.values[index.long()]

    float_model = model
    model = ShuyiNnue.from_checkpoint(args.checkpoint)
    model.codebook = QuantisedTable(quantised)

    rng = np.random.default_rng(args.seed)
    boards, moves_list = [], []
    for _ in range(args.positions):
        b = Board("nopass")
        tokens = []
        while b.ply < args.ply:
            legal = b.legal_moves()
            if not legal:
                break
            cell, number = legal[int(rng.integers(len(legal)))]
            tokens.append(move_token(cell, number))
            b.play(cell, number)
        boards.append(b)
        moves_list.append(tokens)

    flat = np.stack([b.flat for b in boards])
    sides = np.array([b.side for b in boards], dtype=np.uint8)
    plies = np.array([b.ply for b in boards], dtype=np.uint8)
    # nnue_move --dump calls buildGlobals(board, 1, ...) => a_half = 1, A = 0.5.
    a_half = np.ones(len(boards), dtype=np.float32)
    raw = raw_scores(flat).astype(np.float32)
    idx = patterns.cross_indices(flat)
    g = globals_batch(flat, sides, plies, raw, a_half)
    with torch.no_grad():
        float_out = float_model(torch.from_numpy(idx.astype(np.int64)), torch.from_numpy(g))
        out = model(torch.from_numpy(idx.astype(np.int64)), torch.from_numpy(g))
    t_score = out["score"].numpy()
    t_win = torch.sigmoid(out["win"]).numpy()
    t_cell = out["cell"].numpy()
    t_num = out["num"].reshape(len(boards), -1).numpy()

    worst = {"score": 0.0, "win": 0.0, "cell": 0.0, "num": 0.0}
    for i, tokens in enumerate(moves_list):
        run = subprocess.run(
            [str(MOVE_EXE), "--model", args.bin, "--moves", " ".join(tokens), "--dump"],
            capture_output=True, text=True, check=True)
        dump = parse_dump(run.stdout)
        diffs = {
            "score": abs(float(dump["score"][0]) - float(t_score[i])),
            "win": abs(float(dump["win"][0]) - float(t_win[i])),
            "cell": float(np.abs(dump["cell"] - t_cell[i]).max()),
            "num": float(np.abs(dump["num"] - t_num[i]).max()),
        }
        for key, value in diffs.items():
            worst[key] = max(worst[key], value)
        print(f"  position {i}: score {diffs['score']:.2e} win {diffs['win']:.2e} "
              f"cell {diffs['cell']:.2e} num {diffs['num']:.2e}")

    print("worst differences:", {k: f"{v:.2e}" for k, v in worst.items()})
    print(f"export cost (float codebook vs int16/32): score "
          f"{float(np.abs(float_out['score'].numpy() - t_score).max()):.2e} win "
          f"{float(np.abs(torch.sigmoid(float_out['win']).numpy() - t_win).max()):.2e} "
          f"cell {float(np.abs(float_out['cell'].numpy() - t_cell).max()):.2e} "
          f"num {float(np.abs(float_out['num'].reshape(len(boards), -1).numpy() - t_num).max()):.2e}")
    if max(worst.values()) > 2e-3:
        print("FAIL: the engine and the torch prototype disagree")
        return 1
    print("OK: exported model matches the torch forward")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
