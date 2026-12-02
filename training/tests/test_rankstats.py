"""Tests for the rank statistics the probes use.

`auc` is the Mann-Whitney one: P(a win scores above a loss), a tied pair counting
half.  The "half" is the whole point -- `np.argsort` hands equal values consecutive
ranks in input order, so an AUC without average ranks answers a different question
depending on the order of the file.  Two positions with the same prediction, one a
win and one a loss, read 0.0 or 1.0 instead of 0.5; that is what
`probe_value_head.py` did before 2026-11-29.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from rankstats import auc, average_ranks  # noqa: E402

def check(condition, what):
    """Raise, do not count: a printed FAIL is a passing pytest test."""
    if not condition:
        raise AssertionError(what)


def test_average_ranks():
    check(np.allclose(average_ranks([1.0, 1.0, 2.0]), [1.5, 1.5, 3.0]),
          f"a pair of ties shares ranks 1 and 2, got {average_ranks([1.0, 1.0, 2.0])}")
    check(np.allclose(average_ranks([3.0, 1.0, 2.0]), [3.0, 1.0, 2.0]),
          "distinct values keep their plain ranks")
    check(np.allclose(average_ranks([2.0, 2.0, 2.0, 2.0]), [2.5, 2.5, 2.5, 2.5]),
          "four equal values all get the middle rank")
    check(average_ranks([]).size == 0, "an empty input has no ranks")


def test_tied_pair_counts_half():
    check(auc([0.5, 0.5], [1.0, 0.0]) == 0.5,
          f"a tie between a win and a loss is 0.5, got {auc([0.5, 0.5], [1.0, 0.0])}")
    check(auc([0.5, 0.5], [0.0, 1.0]) == 0.5,
          f"and it does not depend on the order, got {auc([0.5, 0.5], [0.0, 1.0])}")


def test_order_does_not_matter():
    rng = np.random.default_rng(0)
    scores = np.repeat([0.1, 0.5, 0.9], 4)
    labels = np.tile([1.0, 0.0], 6)
    values = set()
    for _ in range(200):
        order = rng.permutation(len(scores))
        values.add(round(auc(scores[order], labels[order]), 12))
    check(len(values) == 1, f"one batch, one number, whatever the order: got {sorted(values)}")


def test_separation_endpoints():
    check(auc([0.9, 0.1], [1.0, 0.0]) == 1.0, "perfect ordering is 1.0")
    check(auc([0.1, 0.9], [1.0, 0.0]) == 0.0, "reversed ordering is 0.0")
    check(abs(auc([0.9, 0.8, 0.2, 0.1], [1.0, 1.0, 0.0, 0.0]) - 1.0) < 1e-12,
          "a clean split over four samples is 1.0")


def test_undefined_cases():
    value = auc([0.1, 0.2], [1.0, 1.0])
    check(value != value, "one class only has no AUC (NaN, not 0.5)")
    try:
        auc([0.1, 0.2, 0.3], [1.0, 0.0])
    except ValueError:
        pass
    else:
        check(False, "mismatched shapes must raise, not silently truncate")


if __name__ == "__main__":
    problem = False
    for function in (test_average_ranks, test_tied_pair_counts_half, test_order_does_not_matter,
                     test_separation_endpoints, test_undefined_cases):
        try:
            function()
        except AssertionError as error:
            print(f"FAIL {function.__name__}: {error}")
            problem = True
    sys.exit(1 if problem else 0)
