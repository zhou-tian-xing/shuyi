#!/usr/bin/env python3
"""Train the NNUE student and export a SHUYINUE model.

Two corpus formats are accepted, both produced by this tree:

  * sparse (preferred): `shards_to_corpus.py` output -- top-K policy targets from
    the project's own selfplay shards, plus the game's final score and the
    search's win value.  No teacher forward pass is involved: the policy target
    *is* the searched root distribution at 256 visits.
  * dense: `distill_data.py` output -- full 729-way teacher logits.  Kept for the
    teacher-relabelling experiments described in the training plan.

    python shuyi_nnue/python/tools/train_distill.py --data corpus.npz \
        --out student.bin --epochs 16

Losses:

  * policy: cross entropy against the target distribution, masked to legal
    actions.  With sparse targets only the kept actions contribute, which is
    exactly the truncated distribution.
  * score: MSE against the terminal total (P + A) in points -- the quantity the
    alpha-beta search maximises.
  * win: BCE against the searched win value (or the teacher's), kept for display
    and for MCTS.

The checkpoint is written after every epoch, so a long run can be interrupted
(`--resume`) without losing the work.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "shuyi_nnue" / "python"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from shuyi_nnue import export, patterns  # noqa: E402
from shuyi_nnue.board import legal_masks  # noqa: E402
from shuyi_nnue.model import ShuyiNnue  # noqa: E402

GLOBALS = 24
POLICY = 729
CELLS = 81


def load_corpus(paths: list[str]) -> dict:
    """Concatenate one or more corpora; `a` is taken from the first file.

    Every generation numbers its games from zero, so the ids are shifted per
    file: without that the validation split would put game 5 of *every*
    generation on the same side instead of drawing from each generation.
    """
    pieces: dict[str, list[np.ndarray]] = {}
    a_value = 0.5
    offset = 0
    for path in paths:
        blob = np.load(path)
        if "a" in blob.files:
            a_value = float(blob["a"])
        for name in blob.files:
            if name == "a":
                continue
            array = blob[name]
            if name == "games" and offset:
                array = array + offset
            pieces.setdefault(name, []).append(array)
        if "games" in blob.files:
            offset += int(blob["games"].max()) + 1
    corpus = {name: np.concatenate(values) if len(values) > 1 else values[0]
              for name, values in pieces.items()}
    corpus["a"] = a_value
    return corpus


def globals_batch(boards: np.ndarray, sides: np.ndarray, plies: np.ndarray, raw: np.ndarray,
                  a_half: np.ndarray) -> np.ndarray:
    """(B, 24) global features in the order of `buildGlobals` in net.h."""
    n = boards.shape[0]
    b = boards.reshape(n, 9, 9).astype(np.int16)
    g = np.zeros((n, GLOBALS), dtype=np.float32)
    for side, sign in ((0, 1), (1, -1)):
        own = b * sign
        for number in range(1, 10):
            placed = (own == number).sum(axis=(1, 2))
            g[:, side * 9 + number - 1] = (3 - placed) / 3.0
    g[:, 18] = np.where(sides == 0, 1.0, -1.0)
    g[:, 19] = plies / 54.0
    g[:, 20] = (boards == 0).sum(axis=1) / 81.0
    g[:, 21] = raw / 30.0
    a_value = a_half * 0.5
    g[:, 22] = np.clip(a_value / 10.0, -2.0, 2.0)
    g[:, 23] = np.clip(np.abs(a_value) / 10.0, 0.0, 2.0)
    return g


def load_weights_into(model, path: str) -> None:
    """Load a SHUYINUE file back into the torch model -- every tensor, in the
    same units the exporter used (int16 / scale), so `--resume` continues from
    exactly the file the engine would load."""
    arrays = export.read_model(path)
    cells = arrays.cell_pos.reshape(-1).shape[0]
    with torch.no_grad():
        if hasattr(model.codebook, "weight"):
            model.codebook.weight.copy_(
                torch.from_numpy(arrays.codebook.astype(np.float32) / export.FEATURE_SCALE))
        else:
            raise SystemExit("a mapping codebook cannot be resumed from a table; "
                             "train it from scratch")
        model.cell_w.copy_(torch.from_numpy(arrays.cell_w.astype(np.float32) / export.POLICY_SCALE))
        model.cell_b.copy_(torch.tensor([arrays.cell_b]))
        model.cell_pos.copy_(torch.from_numpy(arrays.cell_pos.astype(np.float32)).reshape(-1))
        model.num_w.copy_(torch.from_numpy(arrays.num_w.astype(np.float32) / export.POLICY_SCALE))
        model.num_b.copy_(torch.from_numpy(arrays.num_b.astype(np.float32)).reshape(-1))
        model.num_pos.copy_(
            torch.from_numpy(arrays.num_pos.astype(np.float32)).reshape(cells, 9))
        model.reg_w.copy_(torch.from_numpy(arrays.region_w.astype(np.float32)).reshape(-1))
        model.mod_w.copy_(torch.from_numpy(
            arrays.mod_w.astype(np.float32) / export.POLICY_SCALE).reshape(model.context, -1))
        model.mod_h.weight.copy_(
            torch.from_numpy(arrays.mod_h_w.astype(np.float32)).reshape(model.context, -1))
        model.mod_h.bias.copy_(torch.from_numpy(arrays.mod_h_b.astype(np.float32)).reshape(-1))
        model.num_ctx.copy_(
            torch.from_numpy(arrays.num_ctx.astype(np.float32)).reshape(9, -1))
        model.v1.weight.copy_(torch.from_numpy(arrays.v_w1))
        model.v1.bias.copy_(torch.from_numpy(arrays.v_b1))
        model.v2.weight.copy_(torch.from_numpy(arrays.v_w2))
        model.v2.bias.copy_(torch.from_numpy(arrays.v_b2))
        model.v3.weight.copy_(torch.from_numpy(arrays.v_w3).reshape(1, -1))
        model.v3.bias.copy_(torch.tensor([arrays.v_b3]))
        model.v4.weight.copy_(torch.from_numpy(arrays.v_w4).reshape(1, -1))
        model.v4.bias.copy_(torch.tensor([arrays.v_b4]))
        if getattr(model, "cell_id_dim", 0) and arrays.cell_id is not None:
            model.cell_id.copy_(torch.from_numpy(
                arrays.cell_id.astype(np.float32) / export.POLICY_SCALE))
            model.cell_key.weight.copy_(torch.from_numpy(arrays.cell_key.astype(np.float32)))
            model.cell_key.bias.copy_(torch.zeros(model.cell_id_dim))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--codebook-lr", type=float, default=4e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--codebook-decay", type=float, default=2e-6)
    parser.add_argument("--value-weight", type=float, default=0.05)
    parser.add_argument("--policy-weight", type=float, default=1.0,
                        help="0 trains the value/win heads alone, leaving the policy "
                             "where it is (used when only the score target changed)")
    parser.add_argument("--score-field", default="score",
                        help="corpus field holding the score target in points "
                             "('score', or 'score_teacher' from relabel_teacher.py)")
    parser.add_argument("--win-weight", type=float, default=0.02)
    parser.add_argument("--context", type=int, default=8,
                        help="width of the policy head's global modulation (the "
                             "rank of the cell-weight shift); 8 in the original model")
    parser.add_argument("--attn", type=int, default=0,
                        help="width of the per-move query/key term; 0 keeps the "
                             "original head, whose board dependence low-rank")
    parser.add_argument("--target", choices=("move", "cell"), default="move",
                        help="'cell' marginalises the target over the nine numbers, "
                             "training only 'where to play' (diagnostic)")
    parser.add_argument("--cell-mlp", type=int, default=0,
                        help="hidden width of a per-cell readout on [E[c], ctx]; 0 "
                             "keeps the cell score linear in E[c]")
    parser.add_argument("--cell-id", type=int, default=0,
                        help="width of the per-cell identity query <P[c], key(ctx)>; "
                             "breaks the aliasing of equal-looking crosses")
    parser.add_argument("--spatial", type=int, default=1, choices=(0, 1),
                        help="1 feeds rows, columns and the number ledger to the "
                             "value head (format v4); 0 keeps the v2/v3 pooled input")
    parser.add_argument("--codebook", choices=("table", "mapping"), default="table",
                        help="'table' is the free 177,100-row embedding; 'mapping' "
                             "grows a tiny shared-parameter network over the cross "
                             "and exports its table (Rapfi §3.3)")
    parser.add_argument("--codebook-state", type=int, default=16,
                        help="mapping codebook: width of the per-state embedding")
    parser.add_argument("--codebook-hidden", type=int, default=64,
                        help="mapping codebook: hidden width of the MLP")
    parser.add_argument("--no-export", action="store_true",
                        help="train without writing SHUYINUE files (prototypes that "
                             "the exporter cannot represent yet)")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--val-fraction", type=float, default=0.03)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--resume", default="")
    parser.add_argument("--eval-only", action="store_true",
                        help="load --resume and report the held-out metrics without "
                             "training, so checkpoints trained on different corpora can "
                             "be compared on one corpus")
    parser.add_argument("--val-limit", type=int, default=8192,
                        help="positions of the validation split to score; 0 scores all")
    parser.add_argument("--min-codebook-count", type=int, default=1,
                        help="zero codebook rows that fewer than this many positions touch")
    parser.add_argument("--trunk-blocks", type=int, default=0,
                        help="depthwise-separable 3x3 blocks over the 9x9 pattern grid; "
                             "0 keeps the pooled-only student (the exported formats)")
    parser.add_argument("--hidden1", type=int, default=64,
                        help="value head hidden width (prototypes only; the exported "
                             "formats fix it at 64)")
    parser.add_argument("--hidden2", type=int, default=32,
                        help="value head second hidden width (prototypes only)")
    parser.add_argument("--trunk-film", choices=("pre", "post", "none"), default="pre",
                        help="where the global gain/shift acts: on the pattern grid before "
                             "the convolutions, on their output (cheap to keep incremental), "
                             "or not at all")
    parser.add_argument("--win-target", choices=("rootvalue", "outcome", "blend"),
                        default="rootvalue",
                        help="target for the win head: the shard's searched rootValue, "
                             "the terminal outcome derived from the final score, or their mean")
    parser.add_argument("--torch-in", default="",
                        help="torch checkpoint (.pt) from a --trunk-blocks run; use with "
                             "--eval-only or to initialise a prototype")
    parser.add_argument("--hand-shuffle", type=float, default=0.0,
                        help="fraction of training rows whose 18 hand counts are "
                             "replaced by another row's.  The hands follow from the "
                             "board, so the value target is untouched; the network "
                             "just cannot lean on the self-play hand style, which is "
                             "what failed to transfer to V0 games")
    parser.add_argument("--value-no-hands", action="store_true",
                        help="drop the 18 hand counts from the value path (film "
                             "input and value head); the policy head still reads "
                             "the true hands.  Needs --trunk-blocks > 0.")
    parser.add_argument("--value-film", choices=("shared", "none"), default="shared",
                        help="'none' keeps all 24 globals in the value MLP but stops "
                             "the shared global gain/shift from rescaling the value's "
                             "spatial features.  Needs --trunk-blocks > 0 --trunk-film post.")
    parser.add_argument("--value-pool", type=int, default=0,
                        help="number of learned content-weighted board averages appended "
                             "to the value head input; 0 keeps the old readout")
    parser.add_argument("--value-a", type=float, default=None,
                        help="only rows whose A equals this value contribute the "
                             "score/win loss; every row still contributes the "
                             "policy loss.")
    args = parser.parse_args()
    if args.value_no_hands and not args.trunk_blocks:
        raise SystemExit("--value-no-hands needs --trunk-blocks > 0")
    if args.value_no_hands and (args.value_film != "shared" or args.value_pool):
        raise SystemExit("--value-no-hands cannot be combined with --value-film/--value-pool")
    if (args.value_film != "shared" or args.value_pool) and not args.trunk_blocks:
        raise SystemExit("--value-film/--value-pool need --trunk-blocks > 0")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    corpus = load_corpus(args.data)
    boards = np.asarray(corpus["boards"])
    if args.limit and args.limit < len(boards):
        boards = boards[: args.limit]
    n_all = len(boards)
    sides = corpus["sides"][:n_all]
    plies = corpus["plies"][:n_all]
    raw = corpus["raw"][:n_all].astype(np.float32)
    games = corpus["games"][:n_all]
    a_half = (corpus["a_half"][:n_all].astype(np.float32) if "a_half" in corpus
              else np.full(n_all, round(float(corpus["a"]) * 2), dtype=np.float32))
    sparse = "policy_idx" in corpus
    print(f"{n_all} positions from {len(args.data)} file(s), "
          f"A={sorted(set(np.round(a_half * 0.5, 2).tolist()))[:6]}, "
          f"targets={'sparse top-%d' % corpus['policy_idx'].shape[1] if sparse else 'dense'}",
          flush=True)

    unique_games = np.unique(games)
    rng = np.random.default_rng(args.seed)
    rng.shuffle(unique_games)
    n_val_games = int(round(len(unique_games) * args.val_fraction))
    val_games = set(unique_games[:n_val_games].tolist())
    is_val = np.isin(games, list(val_games))
    train_idx = np.nonzero(~is_val)[0]
    val_idx = np.nonzero(is_val)[0]
    print(f"{len(unique_games)} games: {len(train_idx)} train / {len(val_idx)} val positions",
          flush=True)

    indices = patterns.cross_indices(boards).astype(np.int32)
    print(f"features: {indices.nbytes / 1e6:.0f} MB of codebook indices", flush=True)

    score_target = torch.from_numpy(np.clip(
        corpus[args.score_field][:n_all].astype(np.float32), -40, 40))
    root_target = torch.from_numpy(corpus["win"][:n_all].astype(np.float32))
    # The final total is P + A from the mover's perspective and A is a half
    # point, so it is never exactly zero in this corpus; keep 0.5 for the
    # symmetric case anyway (a gate match at an integer A can draw).
    outcome_target = torch.where(
        score_target > 0.5, torch.ones_like(score_target),
        torch.where(score_target < -0.5, torch.zeros_like(score_target),
                    torch.full_like(score_target, 0.5)))
    if args.win_target == "rootvalue":
        win_target = root_target
    elif args.win_target == "outcome":
        win_target = outcome_target
    else:
        win_target = 0.5 * (root_target + outcome_target)
    value_mask_np = np.ones(n_all, dtype=np.float32)
    if args.value_a is not None:
        value_mask_np = (np.abs(a_half * 0.5 - args.value_a) < 1e-3).astype(np.float32)
        print(f"value/win loss rows with A={args.value_a:g}: "
              f"{int(value_mask_np.sum())}/{n_all}", flush=True)
    if sparse:
        # int32 keeps the top-48 table at 8 bytes per entry per position;
        # gather wants int64, and that cast is cheaper per batch than for
        # four million rows at once.
        p_idx = torch.from_numpy(corpus["policy_idx"][:n_all].astype(np.int32))
        p_prob = torch.from_numpy(corpus["policy_prob"][:n_all].astype(np.float32))
    else:
        dense_logits = corpus["teacher_logits"][:n_all].astype(np.float32)
        dense_prob_np = torch.softmax(torch.from_numpy(dense_logits), dim=1).numpy()
        p_idx = torch.from_numpy(np.argmax(dense_logits, axis=1).astype(np.int64))[:, None]
        p_prob = None

    # Cell-level variant of the target: the search's preference for "which cell"
    # with the number choice marginalised out.  If the head can fit this but not
    # the move target, the missing capacity is in the cell x number interaction.
    cell_prob_t = cell_top_t = None
    if args.target == "cell":
        probs_np = (p_prob.numpy() if p_prob is not None else dense_prob_np)
        cell_prob = np.zeros((n_all, CELLS), dtype=np.float32)
        cells = p_idx.numpy() // 9
        np.add.at(cell_prob, (np.repeat(np.arange(n_all), cells.shape[1]), cells.ravel()),
                  probs_np.ravel())
        cell_prob_t = torch.from_numpy(cell_prob)
        cell_top_t = torch.from_numpy(cell_prob.argmax(1).astype(np.int64))
        entropy = -(cell_prob * np.log(np.maximum(cell_prob, 1e-12))).sum(1)
        print(f"cell target entropy: mean {entropy.mean():.3f} "
              f"median {np.median(entropy):.3f}", flush=True)

    model = ShuyiNnue(context=args.context, attn=args.attn,
                      cell_mlp=args.cell_mlp, cell_id=args.cell_id,
                      spatial=bool(args.spatial) and not args.trunk_blocks,
                      codebook=args.codebook,
                      codebook_state=args.codebook_state,
                      codebook_hidden=args.codebook_hidden,
                      trunk_blocks=args.trunk_blocks,
                      trunk_film=args.trunk_film,
                      value_no_hands=args.value_no_hands, value_film=args.value_film,
                      value_pool=args.value_pool,
                      hidden1=args.hidden1, hidden2=args.hidden2)
    if not args.trunk_blocks and (args.hidden1 != 64 or args.hidden2 != 32):
        raise SystemExit("--hidden1/--hidden2 only apply to --trunk-blocks prototypes; "
                         "the SHUYINUE formats fix the value head at 64/32")
    if args.torch_in:
        blob = torch.load(args.torch_in, map_location="cpu", weights_only=False)
        model = ShuyiNnue(**blob["config"])
        model.load_state_dict(blob["state"])
        # The checkpoint knows which codebook it trained; keep the optimiser
        # branch (table vs mapping) consistent with it.
        args.codebook = model.codebook_mode
        print(f"loaded torch checkpoint {args.torch_in}", flush=True)
    elif args.resume:
        load_weights_into(model, args.resume)
        print(f"resumed from {args.resume}", flush=True)
    model = model.to(device)

    if args.codebook == "mapping":
        # The mapping network is small: it takes the ordinary learning rate and
        # decay, and the codebook rate would be far too hot for it.
        optimiser = torch.optim.AdamW(
            [{"params": list(model.parameters()), "lr": args.lr,
              "weight_decay": args.weight_decay}]
        )
    else:
        optimiser = torch.optim.AdamW(
            [
                {"params": [model.codebook.weight], "lr": args.codebook_lr,
                 "weight_decay": args.codebook_decay},
                {"params": [p for name, p in model.named_parameters() if name != "codebook.weight"],
                 "lr": args.lr, "weight_decay": args.weight_decay},
            ]
        )
    steps_per_epoch = max(1, math.ceil(len(train_idx) / args.batch))
    total_steps = steps_per_epoch * args.epochs
    warmed = 0

    def batch_inputs(batch: np.ndarray, shuffle: bool = True):
        b = boards[batch]
        idx_t = torch.from_numpy(indices[batch].astype(np.int64)).to(device)
        g_np = globals_batch(b, sides[batch], plies[batch], raw[batch], a_half[batch])
        if shuffle and args.hand_shuffle > 0.0 and len(batch) > 1:
            # Extra rows, not replacements: the board still explains the target.
            # Done on the host: a device-side `mask.any()` would sync the GPU
            # every step, and this was a third of the step time.  With
            # --value-no-hands this only reaches the policy head; the value
            # path drops these columns in ShuyiNnue.forward.
            mask = np.random.random(len(batch)) < args.hand_shuffle
            if mask.any():
                perm = np.random.permutation(len(batch))
                g_np[mask, :18] = g_np[perm[mask], :18]
        g = torch.from_numpy(g_np).to(device)
        legal = torch.from_numpy(legal_masks(b, sides[batch]).reshape(len(batch), POLICY)).to(device)
        if args.spatial:
            contest = torch.from_numpy(export.contest_from_boards(b)).to(device)
            return idx_t, g, contest, legal
        return idx_t, g, None, legal

    def loss_and_stats(batch: np.ndarray, shuffle: bool = True):
        idx_t, g, contest, legal = batch_inputs(batch, shuffle)
        out = model(idx_t, g, contest)
        if args.target == "cell":
            legal = legal.reshape(len(batch), CELLS, 9).any(dim=2)
            masked = out["cell"].masked_fill(~legal, -1e9)
        else:
            masked = out["num"].reshape(-1, POLICY).masked_fill(~legal, -1e9)
        logp = torch.log_softmax(masked, dim=1)
        if args.target == "cell":
            tp = cell_prob_t[batch].to(device)
            policy = -(tp * logp).sum(dim=1).mean()
            target_top = cell_top_t[batch].to(device)
        elif sparse:
            ti = p_idx[batch].to(device).long()
            tp = p_prob[batch].to(device)
            policy = -(tp * logp.gather(1, ti)).sum(dim=1).mean()
            target_top = ti[:, 0]
        else:
            tp = torch.from_numpy(dense_prob_np[batch]).to(device)
            ti = p_idx[batch].to(device).long()
            policy = -(tp * logp).sum(dim=1).mean()
            target_top = ti[:, 0]
        score_t = score_target[batch].to(device)
        win_t = win_target[batch].to(device)
        value_mask = torch.from_numpy(value_mask_np[batch]).to(device)
        denom = value_mask.sum().clamp(min=1.0)
        value = (((out["score"] - score_t) ** 2) * value_mask).sum() / denom
        bce = F.binary_cross_entropy_with_logits(out["win"], win_t, reduction="none")
        win = (bce * value_mask).sum() / denom
        total = args.policy_weight * policy + args.value_weight * value + args.win_weight * win
        with torch.no_grad():
            top5 = torch.topk(masked, 5, dim=1).indices
            top1_hit = (torch.argmax(masked, dim=1) == target_top).float().mean()
            top5_hit = (top5 == target_top[:, None]).any(dim=1).float().mean()
            score_mae = (((out["score"] - score_t).abs() * value_mask).sum()
                         / denom)
        with torch.no_grad():
            win_root = (
                F.binary_cross_entropy_with_logits(
                    out["win"], root_target[batch].to(device), reduction="none")
                * value_mask).sum() / denom
            win_outcome = (
                F.binary_cross_entropy_with_logits(
                    out["win"], outcome_target[batch].to(device), reduction="none")
                * value_mask).sum() / denom
        return total, policy, value, win, top1_hit, top5_hit, score_mae, win_root, win_outcome

    def evaluate(sample: np.ndarray) -> list[float]:
        model.eval()
        with torch.no_grad():
            totals = [0.0] * 9
            chunks = 0
            for begin in range(0, len(sample), args.batch):
                batch = sample[begin : begin + args.batch]
                # Validation must not shuffle hands: the metric has to be the
                # one the exported net sees on a real board.
                for i, v in enumerate(loss_and_stats(batch, shuffle=False)):
                    totals[i] += float(v)
                chunks += 1
        return [v / max(1, chunks) for v in totals]

    def report(tag: str, totals: list[float]) -> None:
        print(f"{tag}: val loss {totals[0]:.4f} policy {totals[1]:.4f} "
              f"value {totals[2]:.4f} win {totals[3]:.4f} | top1 {totals[4]:.3f} "
              f"top5 {totals[5]:.3f} scoreMAE {totals[6]:.2f} | "
              f"BCE(root) {totals[7]:.4f} BCE(outcome) {totals[8]:.4f}", flush=True)

    if args.eval_only:
        # One yardstick for every checkpoint: the same held-out games, whether
        # or not the model was trained on this corpus.
        sample = val_idx if args.val_limit <= 0 else val_idx[: args.val_limit]
        report(f"eval {args.torch_in or args.resume or 'scratch'}", evaluate(sample))
        return 0

    start = time.time()
    smoothed = None
    best_loss = None
    for epoch in range(args.epochs):
        model.train()
        order = train_idx[rng.permutation(len(train_idx))]
        running = 0.0
        steps = 0
        for begin in range(0, len(order), args.batch):
            batch = order[begin : begin + args.batch]
            total, policy, value, win, t1, t5, mae, _, _ = loss_and_stats(batch)
            lr_scale = max(0.05, 0.5 * (1.0 + math.cos(math.pi * warmed / max(1, total_steps))))
            bases = ((args.lr,) if args.codebook == "mapping"
                     else (args.codebook_lr, args.lr))
            for group, base in zip(optimiser.param_groups, bases):
                group["lr"] = base * lr_scale
            optimiser.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimiser.step()
            warmed += 1
            loss_value = float(total.detach())
            # A cumulative average is what hid a still-falling loss behind a
            # flat-looking print, so show the recent batch level too.
            smoothed = loss_value if smoothed is None else 0.9 * smoothed + 0.1 * loss_value
            running += loss_value
            steps += 1
            if args.log_every and steps % args.log_every == 0:
                print(f"  epoch {epoch} step {steps}/{steps_per_epoch}: "
                      f"loss {smoothed:.4f} (mean {running / steps:.4f}, "
                      f"policy {float(policy):.3f} value {float(value):.3f} "
                      f"win {float(win):.4f}) | train top1 {float(t1):.3f} "
                      f"top5 {float(t5):.3f} scoreMAE {float(mae):.2f} "
                      f"lr×{lr_scale:.2f} {time.time() - start:.0f}s",
                      flush=True)

        sample = val_idx if args.val_limit <= 0 else val_idx[: args.val_limit]
        totals = evaluate(sample)
        report(f"epoch {epoch} ({time.time() - start:.0f}s)", totals)

        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if args.trunk_blocks:
            # A spatial trunk has no SHUYINUE file format yet; keep torch
            # checkpoints so the prototype can be probed before any C++ work.
            def save_ckpt(path: Path) -> None:
                torch.save({"config": model.config_dict(), "state": model.state_dict(),
                            "epoch": epoch}, path)
            save_ckpt(out_path)
            save_ckpt(out_path.with_name(f"{out_path.stem}_e{epoch}{out_path.suffix}"))
            if best_loss is None or totals[0] < best_loss:
                best_loss = totals[0]
                save_ckpt(out_path.with_name(f"{out_path.stem}_best{out_path.suffix}"))
            continue
        arrays = export.arrays_from_torch(model)
        # The end of the run is not always the best epoch (val loss turns at
        # some point), so keep every epoch and mark the best one; `--out` still
        # receives the last epoch, as before.
        export.write_model(out_path, arrays)
        export.write_model(out_path.with_name(f"{out_path.stem}_e{epoch}{out_path.suffix}"),
                           arrays)
        if best_loss is None or totals[0] < best_loss:
            best_loss = totals[0]
            export.write_model(
                out_path.with_name(f"{out_path.stem}_best{out_path.suffix}"), arrays)

    final = Path(args.out)
    if args.trunk_blocks:
        print(f"wrote {final} (torch checkpoint)")
    else:
        export.write_model(final, export.arrays_from_torch(model))
        print(f"wrote {final} ({final.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
