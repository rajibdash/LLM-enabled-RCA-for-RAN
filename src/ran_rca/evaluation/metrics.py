# Author: Rajib Dash
"""Evaluation measures used in the paper's case study (Section 5).

Covers accuracy, macro-F1, accuracy per root cause, decision-path
consistency, 95% confidence intervals over repeated runs, and the paired
significance tests. Uses only the standard library.
"""
from __future__ import annotations

import math
import random
from collections.abc import Sequence
from statistics import NormalDist, mean, stdev

#: Two-sided 95% critical values of Student's t for 1 to 30 degrees of freedom.
_T_95 = (
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
    2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
    2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
)


def _require_paired(*columns: Sequence) -> int:
    """Check that all inputs have the same non-zero length and return it."""
    sizes = {len(column) for column in columns}
    if len(sizes) != 1:
        raise ValueError("inputs must have the same length")
    size = sizes.pop()
    if size == 0:
        raise ValueError("inputs must not be empty")
    return size


def accuracy(labels: Sequence[str], predictions: Sequence[str]) -> float:
    """Share of predictions that match the label."""
    size = _require_paired(labels, predictions)
    return sum(a == b for a, b in zip(labels, predictions, strict=True)) / size


def macro_f1(labels: Sequence[str], predictions: Sequence[str]) -> float:
    """Unweighted mean F1 over every class seen in labels or predictions."""
    _require_paired(labels, predictions)
    scores = []
    for cls in set(labels) | set(predictions):
        hits = sum(a == cls and b == cls for a, b in zip(labels, predictions, strict=True))
        total = sum(a == cls for a in labels) + sum(b == cls for b in predictions)
        scores.append(2 * hits / total)
    return mean(scores)


def accuracy_by_cause(labels: Sequence[str], predictions: Sequence[str]) -> dict[str, float]:
    """Accuracy for each true root cause, as in Fig. 5e."""
    _require_paired(labels, predictions)
    result = {}
    for cls in sorted(set(labels)):
        rows = [b == cls for a, b in zip(labels, predictions, strict=True) if a == cls]
        result[cls] = sum(rows) / len(rows)
    return result


def path_consistency(
    expected: Sequence[dict[str, bool]], predicted: Sequence[dict[str, bool]]
) -> dict[str, float]:
    """For each diagnostic check, the share of cases where the predicted
    result equals the expected one, as in Fig. 5d. Missing checks count as
    wrong."""
    size = _require_paired(expected, predicted)
    names = sorted({name for checks in expected for name in checks})
    pairs = list(zip(expected, predicted, strict=True))
    return {
        name: sum(name in guess and guess[name] == truth.get(name) for truth, guess in pairs) / size
        for name in names
    }


def confidence_interval_95(scores: Sequence[float]) -> tuple[float, float]:
    """Return ``(mean, half_width)`` of a Student's t interval over runs.

    Above 30 degrees of freedom the normal value is used instead.
    """
    if len(scores) < 2:
        raise ValueError("at least two runs are needed")
    freedom = len(scores) - 1
    critical = _T_95[freedom - 1] if freedom <= len(_T_95) else NormalDist().inv_cdf(0.975)
    return mean(scores), critical * stdev(scores) / math.sqrt(len(scores))


def mcnemar_exact(
    labels: Sequence[str], first: Sequence[str], second: Sequence[str]
) -> float:
    """Exact two-sided McNemar p-value for the accuracy of two models."""
    _require_paired(labels, first, second)
    # Only cases where exactly one model is right carry information.
    only_first = sum(a == y != b for y, a, b in zip(labels, first, second, strict=True))
    only_second = sum(b == y != a for y, a, b in zip(labels, first, second, strict=True))
    total = only_first + only_second
    if total == 0:
        return 1.0
    tail = sum(math.comb(total, k) for k in range(min(only_first, only_second) + 1))
    return min(1.0, 2 * tail / 2**total)


def permutation_test_macro_f1(
    labels: Sequence[str],
    first: Sequence[str],
    second: Sequence[str],
    rounds: int = 2000,
    seed: int = 0,
) -> float:
    """Two-sided paired permutation p-value for a macro-F1 difference."""
    _require_paired(labels, first, second)
    observed = abs(macro_f1(labels, first) - macro_f1(labels, second))
    # A fixed seed makes the p-value repeatable.
    rng = random.Random(seed)
    extreme = 0
    for _ in range(rounds):
        pairs = [(b, a) if rng.random() < 0.5 else (a, b) for a, b in zip(first, second, strict=True)]
        left, right = zip(*pairs, strict=True)
        if abs(macro_f1(labels, left) - macro_f1(labels, right)) >= observed - 1e-12:
            extreme += 1
    # Counting the observed result itself avoids a p-value of zero.
    return (extreme + 1) / (rounds + 1)


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the original order."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted
