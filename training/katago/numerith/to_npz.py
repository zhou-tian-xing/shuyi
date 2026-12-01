"""Turn shuyi self-play shards (SYSELF4/SYSELF5) into KataGo npz training data.

This is the only piece of the data path we own: the vendored trainer consumes
`binaryInputNCHWPacked / globalInputNC / policyTargetsNCMove / globalTargetsNC /
scoreDistrN / valueTargetsNCHW` and nothing else.  Everything the trainer does
not know how to fill yet is written with an explicit zero loss weight rather
than a made-up value, so a wrong guess cannot quietly corrupt training:

    globalTargetsNC[:, 24] = 1  -> auxiliary value horizons get weight 0
    globalTargetsNC[:, 27] = 0  -> ownership weight 0
    globalTargetsNC[:, 29] = 0  -> lead weight 0
    globalTargetsNC[:, 33] = 0  -> future-position weight 0
    globalTargetsNC[:, 34] = 0  -> scoring weight 0

What we *do* fill today is what SYSELF4 already carries (SYSELF5 adds the search
root value, which this converter ignores): the final result, the
final margin, the visit-count policy and the features.  The auxiliary horizons
need per-ply MCTS values, which the C++ writer does not record yet.
"""
import json
import os

import numpy as np

from . import features as nf
from . import spec

# KataGo's short-horizon value targets: the exponentially weighted average of the
# search values of the next turns, with lambda set so the mean horizon is roughly
# 50, 16 and 6 turns on a 19x19 board, scaled down by board area here.
BOARD_AREA = spec.NUM_CELLS
HORIZON_LAMBDAS = (
    1.0 / (1.0 + BOARD_AREA * 0.176),
    1.0 / (1.0 + BOARD_AREA * 0.056),
    1.0 / (1.0 + BOARD_AREA * 0.016),
)


def _final_result(value):
    """SYSELF4 `value` is the game result from the mover's view: 0/0.5/1."""
    value = np.asarray(value, dtype=np.float32)
    win = value
    loss = 1.0 - value
    return win, loss


def fill_horizon_targets(gt, data):
    """Fill the three auxiliary value horizons from the per-turn search values.

    KataGo's target for turn t and horizon lambda is
        (1-lambda) * sum_{t' >= t} value(t') * lambda^(t'-t)
    which telescopes into the backward recursion used here: start from the final
    outcome and fold each earlier turn in with `lambda*v + (1-lambda)*acc`.
    The score channel has no per-turn source, so it gets the final margin in every
    horizon; the value channels are what these heads are for.
    """
    n = len(data)
    outcome = np.asarray(data["value"], dtype=np.float64)
    root = np.asarray(data["rootValue"], dtype=np.float64)
    score = np.asarray(data["score"], dtype=np.float64)
    games = np.asarray(data["game"])
    ply = np.asarray(data["ply"], dtype=np.int64)

    for game in np.unique(games):
        rows = np.flatnonzero(games == game)
        rows = rows[np.argsort(ply[rows], kind="stable")]
        if len(rows) == 0:
            continue
        # Policy surprise weighting writes some positions more than once.  The
        # horizon target belongs to the *position*, not the row, so fold each ply
        # once and copy the result to that ply's duplicates.
        unique_plies = []
        for row in rows:
            if not unique_plies or int(ply[row]) != unique_plies[-1]:
                unique_plies.append(int(ply[row]))
        first_row = {}
        for row in rows:
            first_row.setdefault(int(ply[row]), row)
        for slot, lam in enumerate(HORIZON_LAMBDAS):
            acc = float(outcome[rows[-1]])
            base = spec.GT_TD_START + 4 * slot
            for turn in reversed(unique_plies):
                row = first_row[turn]
                acc = lam * float(root[row]) + (1.0 - lam) * acc
                acc = min(1.0, max(0.0, acc))
                for duplicate in rows[ply[rows] == turn]:
                    gt[duplicate, base + 0] = acc
                    gt[duplicate, base + 1] = 1.0 - acc
                    gt[duplicate, base + 2] = 0.0
                    gt[duplicate, base + 3] = score[duplicate]
    return gt


def build_arrays(data, a=0.5):
    """Build every npz array from a SYSELF4 structured array.

    `data` is the numpy structured array train_resnet._read_shard returns.
    `a` is the komi-like offset the shard was generated with: it goes into the
    network as a global input and is *not* applied to the stored result, which
    already includes it.
    """
    n = len(data)
    planes, globals_ = nf.encode(data["side"], data["board"], data["hand"], a)

    policy_target = np.asarray(data["policy"], dtype=np.float32).reshape(n, spec.NUM_CELLS * spec.POLICY_PER_CELL)
    policy = np.zeros((n, 2, spec.POLICY_LEN), dtype=np.float32)
    policy[:, 0, :-1] = policy_target
    # We do not record the opponent's reply distribution yet.  Duplicating the
    # player target keeps the loss well defined (the trainer normalises by the
    # row sum and a zero row would divide by zero); the channel's weight stays
    # at the upstream default, so this is visible in the objective.
    policy[:, 1, :-1] = policy_target

    gt = np.zeros((n, spec.NUM_GLOBAL_TARGETS), dtype=np.float32)
    win, loss = _final_result(data["value"])
    gt[:, spec.GT_VALUE_MAIN + 0] = win
    gt[:, spec.GT_VALUE_MAIN + 1] = loss
    gt[:, spec.GT_VALUE_MAIN + 2] = 0.0
    gt[:, spec.GT_SCOREMEAN] = np.asarray(data["score"], dtype=np.float32)

    # Short-horizon value targets need the per-turn search value, which only v5
    # shards carry.  Without it the horizon heads stay at weight 0 rather than
    # learning from a value we never recorded.
    if "rootValue" in data.dtype.names:
        fill_horizon_targets(gt, data)
        gt[:, spec.GT_WEIGHT_TD] = 0.0      # -> auxiliary value weight 1
    else:
        gt[:, spec.GT_WEIGHT_TD] = 1.0      # -> auxiliary value weight 0
    gt[:, spec.GT_WEIGHT_GLOBAL] = 1.0
    gt[:, spec.GT_WEIGHT_POLICY_PLAYER] = 1.0
    gt[:, spec.GT_WEIGHT_OWNERSHIP] = 0.0   # -> ownership weight 0
    gt[:, spec.GT_WEIGHT_POLICY_OPPONENT] = 1.0
    gt[:, spec.GT_WEIGHT_LEAD] = 0.0
    gt[:, spec.GT_WEIGHT_FUTUREPOS] = 0.0
    gt[:, spec.GT_WEIGHT_SCORING] = 0.0
    gt[:, spec.GT_WEIGHT_VALUE] = 0.0       # -> main value weight 1

    # One-hot score belief at the final margin.  The trainer divides by
    # SCORE_DISTR_SCALE, so a one-hot of 100 is a probability of 1.
    score = np.clip(np.asarray(data["score"], dtype=np.int64), -spec.SCOREBELIEF_MID, spec.SCOREBELIEF_MID - 1)
    score_distr = np.zeros((n, spec.SCOREBELIEF_LEN), dtype=np.float32)
    score_distr[np.arange(n), score + spec.SCOREBELIEF_MID] = spec.SCORE_DISTR_SCALE

    value_targets = np.zeros((n, spec.NUM_VALUE_TARGET_CHANNELS, spec.POS_LEN, spec.POS_LEN), dtype=np.float32)

    return {
        "binaryInputNCHWPacked": nf.pack_planes(planes),
        "globalInputNC": globals_,
        "policyTargetsNCMove": policy,
        "globalTargetsNC": gt,
        "scoreDistrN": score_distr,
        "valueTargetsNCHW": value_targets,
    }


def write_npz(path, arrays):
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)
    return path


def read_shard(path):
    """Read a SYSELF4 shard with the one parser we already have.

    Reusing train_resnet._read_shard instead of duplicating the format keeps the
    old trainer working on the same data.
    """
    import sys
    training_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    if training_dir not in sys.path:
        sys.path.insert(0, training_dir)
    import train_resnet
    data, version, ruleset = train_resnet._read_shard(path)
    return data, version, ruleset


RULESET_NAMES = {0: "classic", 1: "blocking", 2: "nopass"}


def write_dir(out_dir, data, a=0.5, rows_per_file=16384):
    """Convert a large shard into a directory of npz chunks, memory-bounded.

    One npz per `rows_per_file` rows plus a directory `index.json`, which is the
    layout train.py reads without needing a per-file json.  Returns the total row
    count and the chunk names.
    """
    os.makedirs(out_dir, exist_ok=True)
    files = []
    total = len(data)
    for start in range(0, total, rows_per_file):
        stop = min(start + rows_per_file, total)
        chunk = data[start:stop]
        name = f"data_{start // rows_per_file:05d}.npz"
        write_npz(os.path.join(out_dir, name), build_arrays(chunk, a=a))
        files.append({"name": name, "num_rows": int(len(chunk))})
        print(f"  {name}: rows {start}..{stop}", flush=True)
    with open(os.path.join(out_dir, "index.json"), "w", encoding="utf-8") as f:
        json.dump({"files": files}, f)
    # the trainer's window: {"range": [first_row, total_rows]}
    with open(os.path.join(out_dir, "train.json"), "w", encoding="utf-8") as f:
        json.dump({"range": [0, int(total)]}, f)
    return total, files


def write_dataset(out_dir, data, a=0.5, rows_per_file=16384, val_fraction=0.0, seed=1):
    """Write the exact directory layout `train.py -datadir` expects.

        <out_dir>/train.json          {"range": [0, num_train_rows]}
        <out_dir>/train/index.json    per-file row counts
        <out_dir>/train/data_NNNNN.npz
        <out_dir>/val/index.json
        <out_dir>/val/data_NNNNN.npz

    The validation split is by *game*, not by row: rows of one game are highly
    correlated, so splitting rows would leak the same game into both sides and
    report a validation loss that is really training loss.
    """
    train_rows = np.arange(len(data))
    val_rows = np.zeros(0, dtype=np.int64)
    if val_fraction > 0.0:
        games = np.unique(data["game"])
        rng = np.random.default_rng(seed)
        shuffled = games.copy()
        rng.shuffle(shuffled)
        n_val = max(1, int(round(len(games) * val_fraction)))
        val_games = np.sort(shuffled[:n_val])
        is_val = np.isin(data["game"], val_games)
        val_rows = np.flatnonzero(is_val)
        train_rows = np.flatnonzero(~is_val)

    os.makedirs(os.path.join(out_dir, "train"), exist_ok=True)
    written = {}
    for split, rows in (("train", train_rows), ("val", val_rows)):
        if len(rows) == 0:
            continue
        written[split] = _write_chunks(os.path.join(out_dir, split), data[rows], a, rows_per_file)
    if "train" not in written:
        raise ValueError("the validation split took every row; lower --val-fraction")
    with open(os.path.join(out_dir, "train.json"), "w", encoding="utf-8") as f:
        json.dump({"range": [0, int(len(train_rows))]}, f)
    return written


def _write_chunks(out_dir, data, a, rows_per_file):
    os.makedirs(out_dir, exist_ok=True)
    files = []
    for start in range(0, len(data), rows_per_file):
        stop = min(start + rows_per_file, len(data))
        name = f"data_{start // rows_per_file:05d}.npz"
        write_npz(os.path.join(out_dir, name), build_arrays(data[start:stop], a=a))
        files.append({"name": name, "num_rows": int(stop - start)})
        print(f"  {os.path.basename(out_dir)}/{name}: rows {start}..{stop}", flush=True)
    with open(os.path.join(out_dir, "index.json"), "w", encoding="utf-8") as f:
        json.dump({"files": files}, f)
    return files


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description="SYSELF4 shard -> KataGo npz")
    parser.add_argument("--data", nargs="+", required=True, help="SYSELF4 shard(s)")
    parser.add_argument("--out", default="", help="output .npz (single file)")
    parser.add_argument("--out-dir", default="", help="output directory of chunked .npz files")
    parser.add_argument("--dataset-dir", default="",
                        help="output a train.py dataset (train/ val/ + train.json)")
    parser.add_argument("--rows-per-file", type=int, default=16384)
    parser.add_argument("--val-fraction", type=float, default=0.05,
                        help="fraction of *games* held out for validation")
    parser.add_argument("--a", type=float, default=0.5,
                        help="komi-like offset the shard was generated with")
    parser.add_argument("--limit", type=int, default=0, help="keep only the first N rows")
    parser.add_argument("--manifest", default="", help="write a train.json range for this many rows")
    args = parser.parse_args(argv)
    modes = sum(bool(x) for x in (args.out, args.out_dir, args.dataset_dir))
    if modes != 1:
        raise SystemExit("give exactly one of --out, --out-dir, --dataset-dir")

    chunks = []
    rulesets = set()
    for path in args.data:
        data, version, ruleset = read_shard(path)
        rulesets.add(ruleset)
        chunks.append(data)
        print(f"{path}: {len(data)} rows, format v{version}, "
              f"ruleset {RULESET_NAMES.get(ruleset, ruleset)}", flush=True)
    if len(rulesets) != 1:
        raise SystemExit(f"shards mix rule sets: {sorted(rulesets)}")
    data = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]
    if args.limit:
        data = data[:args.limit]

    if args.dataset_dir:
        written = write_dataset(args.dataset_dir, data, a=args.a,
                                rows_per_file=args.rows_per_file,
                                val_fraction=args.val_fraction)
        for split, files in written.items():
            print(f"{split}: {sum(f['num_rows'] for f in files)} rows in {len(files)} file(s)",
                  flush=True)
        print(f"wrote dataset {args.dataset_dir}", flush=True)
        return 0

    if args.out_dir:
        total, files = write_dir(args.out_dir, data, a=args.a, rows_per_file=args.rows_per_file)
        print(f"wrote {args.out_dir}: {total} rows in {len(files)} file(s), "
              f"index.json + train.json", flush=True)
        return 0

    arrays = build_arrays(data, a=args.a)
    path = write_npz(args.out, arrays)
    # train.py needs the row count next to every shard (or a directory index.json)
    sidecar = os.path.splitext(path)[0] + ".json"
    with open(sidecar, "w", encoding="utf-8") as f:
        json.dump({"num_rows": int(len(data))}, f)
    if args.manifest:
        # the window the trainer believes it has: {"range": [first_row, total_rows]}
        with open(args.manifest, "w", encoding="utf-8") as f:
            json.dump({"range": [0, int(len(data))]}, f)
        print(f"wrote manifest {args.manifest} range=0..{len(data)}", flush=True)
    print(f"wrote {path}: {len(data)} rows", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
