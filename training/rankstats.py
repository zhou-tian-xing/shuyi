"""Rank statistics for the training probes -- numpy only, no torch.

`auc` here is the Mann-Whitney one: the probability that a position the model
calls a win scores above a position it calls a loss, with a tied pair counting
half.  The "half" is not a detail.  `np.argsort` gives equal values consecutive
ranks in *input order*, so a plain rank-sum AUC answers a different question
depending on which way round the file happened to be.  Two samples with the same
score, one a win and one a loss, then read 0.0 or 1.0 instead of 0.5 -- and the
same data reordered gives a different number.  `probe_value_head.py` had exactly
that bug (2026-11-29).
"""
import numpy as np


def average_ranks(values):
    """1-based ranks; every run of equal values gets the mean rank it occupies."""
    values = np.asarray(values, dtype=np.float64)
    count = values.size
    if count == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(values, kind="stable")
    ranks = np.empty(count, dtype=np.float64)
    ranks[order] = np.arange(1, count + 1, dtype=np.float64)
    ordered = values[order]
    start = 0
    while start < count:
        stop = start + 1
        while stop < count and ordered[stop] == ordered[start]:
            stop += 1
        if stop - start > 1:
            # Positions start..stop-1 hold ranks start+1..stop; their mean is the
            # rank each of them would have had if the tie had been broken fairly.
            ranks[order[start:stop]] = (start + 1 + stop) / 2.0
        start = stop
    return ranks


def auc(scores, labels):
    """P(a win scores above a loss), ties counting half; NaN when one side is empty."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    if scores.shape != labels.shape:
        raise ValueError(f"scores and labels differ in shape: {scores.shape} vs {labels.shape}")
    wins = labels > 0.5
    losses = labels < 0.5
    nw, nl = int(wins.sum()), int(losses.sum())
    if not nw or not nl:
        return float("nan")
    ranks = average_ranks(scores)
    return float((ranks[wins].sum() - nw * (nw + 1) / 2.0) / (nw * nl))
