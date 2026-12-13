#!/usr/bin/env python3
"""Train the NNUE student on a distillation corpus and export a model file.

    python shuyi_nnue/python/tools/train_distill.py \
        --data shuyi_nnue/runs/corpus.npz --out shuyi_nnue/runs/student.bin --epochs 12

Losses, following the Rapfi recipe (arXiv:2503.13178, sec. 3.5 / A.2):

  * policy: cross entropy against the teacher's masked distribution over the 729
    (cell, number) actions -- the student's whole reason to exist is to reproduce
    that ordering quickly;
  * value: 0.75 * teacher score + 0.25 * the game's real final total.  The score
    head predicts the final total (P + A) in points, which is what alpha-beta
    maximises in this game;
  * win: binary cross entropy against the teacher's win probability, kept as a
    second output for MCTS and for reading the number as a win rate.

The codebook is an embedding table with one row per canonical cross pattern.  Its
gradient is sparse (81 rows per position), which is why it trains from a few
million positions at all; weight decay on it is the main regulariser.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from shuyi_nnue import export, patterns  # noqa: E402
from shuyi_nnue.model import ShuyiNnue  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--codebook-lr", type=float, default=4e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--codebook-decay", type=float, default=2e-6)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--val-fraction", type=float, default=0.08)
    parser.add_argument("--teacher-weight", type=float, default=0.75)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--log-every", type=int, default=50)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    blob = np.load(args.data)
    boards = blob["boards"]
    if args.limit and args.limit < len(boards):
        boards = boards[: args.limit]
    n = len(boards)
    indices = patterns.cross_indices(boards)  # (N, 81) int32
    globals_ = torch.from_numpy(blob["globals"][:n].astype(np.float32))
    teacher_logits = torch.from_numpy(blob["teacher_logits"][:n].astype(np.float32))
    teacher_win = torch.from_numpy(blob["teacher_win"][:n].astype(np.float32))
    teacher_score = torch.from_numpy(blob["teacher_score"][:n].astype(np.float32))
    final_res = torch.from_numpy(blob["final_res"][:n].astype(np.float32))
    games = blob["games"][:n]
    pos = torch.from_numpy(indices.astype(np.int64))
    # Batch indices are used to index `pos` on the device, so it moves with them.

    # Split by game, not by position: consecutive plies of one game are almost
    # identical positions and would leak the validation set into the training set.
    unique_games = np.unique(games)
    rng = np.random.default_rng(args.seed)
    rng.shuffle(unique_games)
    val_games = set(unique_games[: max(1, int(len(unique_games) * args.val_fraction))].tolist())
    is_val = np.isin(games, list(val_games))
    train_idx = torch.from_numpy(np.nonzero(~is_val)[0])
    val_idx = torch.from_numpy(np.nonzero(is_val)[0])
    print(f"{n} positions, {len(unique_games)} games, {len(train_idx)} train / {len(val_idx)} val")

    model = ShuyiNnue().to(device)
    optimiser = torch.optim.AdamW(
        [
            {"params": [model.codebook.weight], "lr": args.codebook_lr,
             "weight_decay": args.codebook_decay},
            {"params": [p for name, p in model.named_parameters() if name != "codebook.weight"],
             "lr": args.lr, "weight_decay": args.weight_decay},
        ]
    )

    value_target = torch.clamp(
        args.teacher_weight * teacher_score + (1.0 - args.teacher_weight) * final_res, -40.0, 40.0
    )
    teacher_prob = torch.softmax(teacher_logits, dim=1)
    pos_gpu = pos.to(device)
    globals_gpu = globals_.to(device)
    teacher_prob_gpu = teacher_prob.to(device)
    teacher_win_gpu = teacher_win.to(device)
    value_target_gpu = value_target.to(device)

    def batch_loss(batch_idx: torch.Tensor):
        idx = batch_idx.to(device)
        out = model(pos_gpu[idx], globals_gpu[idx])
        logits = out["num"].reshape(-1, 729)
        logp = torch.log_softmax(logits, dim=1)
        policy = -(teacher_prob_gpu[idx] * logp).sum(dim=1).mean()
        value = F.mse_loss(out["score"], value_target_gpu[idx])
        win = F.binary_cross_entropy_with_logits(out["win"], teacher_win_gpu[idx])
        return policy + 0.02 * value + 0.02 * win, policy, value, win, out

    start = time.time()
    for epoch in range(args.epochs):
        model.train()
        order = train_idx[torch.randperm(len(train_idx))]
        total = 0.0
        steps = 0
        for begin in range(0, len(order), args.batch):
            batch = order[begin : begin + args.batch]
            loss, policy, value, win, _ = batch_loss(batch)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimiser.step()
            total += float(loss)
            steps += 1
            if args.log_every and steps % args.log_every == 0:
                print(f"  epoch {epoch} step {steps}: loss {total / steps:.4f} "
                      f"(policy {float(policy):.3f} value {float(value):.3f} win {float(win):.4f})",
                      flush=True)
        model.eval()
        with torch.no_grad():
            if len(val_idx):
                chunk = val_idx[: min(4096, len(val_idx))]
                _, policy, value, win, out = batch_loss(chunk)
                logits = out["num"].reshape(-1, 729)
                mask = teacher_logits[chunk] > -1e4
                pred = torch.argmax(torch.where(mask, logits.cpu(), torch.tensor(-1e9)), dim=1)
                target = torch.argmax(torch.where(mask, teacher_logits[chunk], torch.tensor(-1e9)), dim=1)
                agree = float((pred == target).float().mean())
                top5 = torch.topk(torch.where(mask, logits.cpu(), torch.tensor(-1e9)), 5, dim=1).indices
                hit5 = float((top5 == target[:, None]).any(dim=1).float().mean())
                print(f"epoch {epoch}: val policy {float(policy):.4f} value {float(value):.4f} "
                      f"top1 {agree:.3f} top5 {hit5:.3f} ({time.time() - start:.0f}s)", flush=True)

    model.eval()
    arrays = export.arrays_from_torch(model)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    export.write_model(out_path, arrays)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"wrote {out_path} ({size_mb:.1f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
