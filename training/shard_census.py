#!/usr/bin/env python3
"""What is actually inside a v5 self-play shard, row by row.

The 3080 trial's corpus reads sharper than the 2026-11-29a corpus (policy entropy
1.99 vs 2.25, max_prob 0.46 vs 0.39) while both used 1024 visits and the same
starting weights, so something changed the *sample*, not the search.  The
suspect is the surprise weighting (2026-12-01): it reallocates a fixed per-game
row budget toward positions where the search beat the prior, which also means it
*drops* rows for quiet positions.

This prints the distribution the trainer actually sees, so the question "did the
corpus change?" is answered from the file instead of from an average:

  python training/shard_census.py shard_000.bin [more.bin ...]

Rows by multiplicity, distinct positions per game, ply histogram, policy entropy
per row, and the count of legal moves per row (the same mask the trainer uses).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_resnet  # noqa: E402  (single source of truth for the format)


def census(path):
    data, version, ruleset = train_resnet._read_shard(path)
    names = data.dtype.names or ()
    games = data["game"].astype(np.int64)
    ply = data["ply"].astype(np.int64)
    n = len(data)
    rows_per_game = n / max(1, games.max() + 1 if games.size else 1)

    keys = games * 1000 + ply
    unique, counts = np.unique(keys, return_counts=True)
    distinct_per_game = len(unique) / max(1, games.max() + 1 if games.size else 1)
    multiplicity = np.bincount(counts, minlength=8)[1:8]

    policy = data["policy"].astype(np.float64)
    total = policy.sum(axis=1)
    safe = np.where(total > 0, total, 1.0)
    p = policy / safe[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        logp = np.where(p > 0, np.log(p), 0.0)
        entropy = -(p * logp).sum(axis=1)
    support = (policy > 0).sum(axis=1)
    max_prob = p.max(axis=1)

    empty = (data["board"] == 0).sum(axis=1)
    value = data["value"].astype(np.float64)
    root = data["rootValue"].astype(np.float64) if "rootValue" in names else None

    print(f"== {path}")
    print(f"rows {n}  games {int(games.max()) + 1 if games.size else 0}  rows/game {rows_per_game:.1f}")
    print(f"distinct (game,ply) {len(unique)}  per game {distinct_per_game:.1f}"
          f"  -> rows per distinct position {n / max(1, len(unique)):.2f}")
    print("multiplicity histogram (rows written k times): "
          + "  ".join(f"{k}:{int(multiplicity[k - 1])}" for k in range(1, 8) if multiplicity[k - 1]))
    print(f"ply   mean {ply.mean():.1f}  min {ply.min()}  max {ply.max()}")
    print(f"empty cells mean {empty.mean():.1f}   (a full board is 0)")
    print(f"policy: entropy mean {entropy.mean():.3f}  support mean {support.mean():.1f}"
          f"  max_prob mean {max_prob.mean():.3f}")
    print(f"policy row sum: mean {total.mean():.4f}  min {total.min():.4f}  max {total.max():.4f}")
    print(f"value mean {value.mean():.4f}  (0.5 = balanced, 1 = mover always won)")
    if root is not None:
        print(f"rootValue mean {root.mean():.4f}  std {root.std():.3f}")
    # The trainer's own legality mask: how many moves could actually be played.
    mask = train_resnet.make_legal_mask(data, ruleset=ruleset)
    if hasattr(mask, "numpy"):
        mask = mask.numpy()
    mask = mask.astype(bool)
    legal = mask.sum(axis=1).astype(np.float64)
    print(f"legal moves mean {legal.mean():.1f}  (rows with 0 legal: {int((legal == 0).sum())})")
    # Mass the target puts on moves the mask forbids: a nonzero number here means
    # the target and the legality rule disagree, which trains noise.
    illegal_mass = (policy * (~mask)).sum(axis=1)
    print(f"policy mass on illegal moves mean {illegal_mass.mean():.5f}  max {illegal_mass.max():.3f}")
    return data


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    for path in argv:
        census(path)
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
