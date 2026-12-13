#!/usr/bin/env python3
"""Does the exported (int16) model still behave like the torch model that was trained?

Training optimises float32 weights; the file stores an int16 codebook and int16
policy weights.  If that quantisation moves the logits by more than the gaps
between moves, then every training metric is measured on a model that is not the
one the engine runs -- and the engine's play would be much worse than the curves
suggest, with no error anywhere.

`numpy_forward` is bit-exact with the C++ (`test_parity`), so comparing it with
the torch forward measures exactly what the export costs.

    python shuyi_nnue/python/tools/check_export.py --model build/shuyi_nnue/runs/nnue_v2a.bin
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "training"))
sys.path.insert(0, str(REPO / "shuyi_nnue" / "python"))
sys.path.insert(0, str(REPO / "shuyi_nnue" / "python" / "tools"))

import torch  # noqa: E402

from shuyi_nnue import export, patterns  # noqa: E402
from shuyi_nnue.board import legal_masks  # noqa: E402
from shuyi_nnue.model import ShuyiNnue  # noqa: E402
from train_distill import globals_batch, load_weights_into  # noqa: E402

POLICY = 729


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(REPO / "build/shuyi_nnue/runs/corpus_gen020.npz"))
    parser.add_argument("--model", default=str(REPO / "build/shuyi_nnue/runs/nnue_v2a.bin"))
    parser.add_argument("--positions", type=int, default=2048)
    args = parser.parse_args()

    blob = np.load(args.data)
    n_all = len(blob["boards"])
    pick = np.linspace(0, n_all - 1, args.positions).astype(np.int64)
    boards = np.asarray(blob["boards"])[pick]
    sides = blob["sides"][pick]
    plies = blob["plies"][pick]
    raw = blob["raw"][pick].astype(np.float32)
    a_half = (blob["a_half"][pick].astype(np.float32) if "a_half" in blob
              else np.full(len(pick), 1.0, dtype=np.float32))
    idx = patterns.cross_indices(boards)
    g = globals_batch(boards, sides, plies, raw, a_half)
    legal = legal_masks(boards, sides).reshape(len(pick), POLICY)
    target = blob["policy_idx"][pick][:, 0].astype(np.int64)
    target_prob = blob["policy_prob"][pick][:, 0].astype(np.float32)
    score_t = blob["score"][pick].astype(np.float32)

    model = ShuyiNnue()
    load_weights_into(model, args.model)
    model.eval()
    with torch.no_grad():
        out = model(torch.from_numpy(idx.astype(np.int64)),
                    torch.from_numpy(g))
    num_t = out["num"].reshape(-1, POLICY).numpy()
    num_t = np.where(legal, num_t, -1e9)
    score_torch = out["score"].numpy()

    arrays = export.arrays_from_torch(model)
    out_n = export.numpy_forward(arrays, idx, g)
    num_n = out_n["num"].reshape(-1, POLICY)
    num_n = np.where(legal, num_n, -1e9)
    score_np = out_n["score"]

    def report(name: str, logits: np.ndarray, score: np.ndarray) -> None:
        logp = logits - np.log(np.exp(logits - logits.max(1, keepdims=True)).sum(1, keepdims=True)) \
            - logits.max(1, keepdims=True)
        ce = float(-logp[np.arange(len(target)), target].mean())
        top1 = float((logits.argmax(1) == target).mean())
        top5 = float(np.mean([
            target[i] in np.argsort(-logits[i])[:5] for i in range(len(target))]))
        print(f"  {name:8s}: top1 {top1:.3f} top5 {top5:.3f} CE {ce:.3f} "
              f"scoreMAE {float(np.abs(score - score_t).mean()):.3f}")

    print(f"{len(pick)} positions, target top1 prob {float(target_prob.mean()):.3f}, "
          f"target CE floor {float(-np.log(target_prob).mean()):.3f}")
    report("torch", num_t, score_torch)
    report("exported", num_n, score_np)
    print(f"  logit rms diff (exported - torch): "
          f"{float(np.sqrt(np.mean((num_n - num_t) ** 2))):.3f}")
    print(f"  top1 agreement torch vs exported: "
          f"{float((num_t.argmax(1) == num_n.argmax(1)).mean()):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
