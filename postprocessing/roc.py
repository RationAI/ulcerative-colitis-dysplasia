"""The ROC points of a score, counted exactly.

Shared by the threshold choice (``thresholds``) and the metrics: both compare
operating points, and on counts a comparison is exact, a tie a true tie.
"""

import numpy as np


def roc_counts(
    target: np.ndarray, score: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every distinct score, highest first, with the exact tp and fp at ``score >= t``.

    Ties stay together: a threshold is a distinct value, never one tile of a
    group of equal scores. The counts are integers, so comparisons on them
    are exact. ``target`` is 1/0.
    """
    order = np.argsort(-score, kind="mergesort")
    ordered = score[order]
    ends = np.flatnonzero(np.r_[ordered[1:] != ordered[:-1], True])
    true_pos = np.cumsum(target[order] == 1)[ends]
    false_pos = np.cumsum(target[order] == 0)[ends]
    return ordered[ends], true_pos, false_pos
