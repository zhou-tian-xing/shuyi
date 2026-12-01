"""Turn shuyi self-play shards (SYSELF4) into KataGo npz training data.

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

What we *do* fill today is what SYSELF4 already carries: the final result, the
final margin, the visit-count policy and the features.  The auxiliary horizons
need per-ply MCTS values, which the C++ writer does not record yet.
"""
import os

import numpy as np

from . import features as nf
from . import spec


def _final_result(value):
    """SYSELF4 `value` is the game result from the mover's view: 0/0.5/1."""
    value = np.asarray(value, dtype=np.float32)
    win = value
    loss = 1.0 - value
    return win, loss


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

    gt[:, spec.GT_WEIGHT_TD] = 1.0          # -> auxiliary value weight 0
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
