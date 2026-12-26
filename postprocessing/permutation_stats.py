"""Statistics of HunCRC's shuffled-label check (protocol §9, PR 5 plan §15).

Pure functions over values the stage computes; no MLflow, nothing downloaded.
Both tests use the same 19 shuffled 5-fold cross-validations (CVs), shuffle
seeds 0..18, fixed in advance:

- A, the untrained-heads test: one value per shuffled CV and one per
  untrained head, each the mean over the folds of the tile AUROC on the true
  labels. Two-sided Mann-Whitney between the two samples, and the median of
  the shuffled values against the heads' 5-95 % interval.
- B, the permutation test: the real model's value against the 19 shuffled
  ones, p = (k + 1) / (19 + 1), k the shuffled values at least as good as the
  real one (a tie counts against the real model).

A value that is not finite (NaN, inf) or a sample of the wrong size is an
error, never dropped.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from ml.data.datasets.labels import NEGATIVE, POSITIVE


#: the shuffled 5-fold CVs of both tests, seeds 0..18, fixed in advance
N_SHUFFLED = 19
#: the article: a null from at least 50 untrained heads
MIN_HEADS = 50
ALPHA = 0.05


@dataclass(frozen=True)
class PermutationTest:
    """B on one statistic: ``k`` of the 19 shuffled values are >= ``real``."""

    real: float
    k: int
    p: float
    passed: bool  # p <= ALPHA


@dataclass(frozen=True)
class HeadsTest:
    """A: the shuffled CVs against the untrained heads."""

    p: float  # two-sided Mann-Whitney
    median: float  # of the shuffled values
    low: float  # 5 % point of the heads
    high: float  # 95 % point of the heads
    inside: bool  # low <= median <= high
    passed: bool  # p >= ALPHA and inside


def _values(values: Sequence[float], what: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or not np.isfinite(array).all():
        raise ValueError(f"{what}: one finite value each, got {values!r}")
    return array


def _shuffled(values: Sequence[float]) -> np.ndarray:
    array = _values(values, "shuffled CVs")
    if len(array) != N_SHUFFLED:
        raise ValueError(f"{N_SHUFFLED} shuffled CVs, got {len(array)}")
    return array


def fold_means(per_fold: pd.DataFrame) -> pd.Series:
    """One value per run (row): the mean of its folds (columns).

    For the untrained heads a row is head k in every fold, so the heads are
    paired across the folds. A missing or infinite fold is an error, not a
    smaller or infinite mean.
    """
    if per_fold.empty or not np.isfinite(per_fold.to_numpy(np.float64)).all():
        raise ValueError(f"one finite value for every run and fold, got\n{per_fold}")
    return per_fold.mean(axis=1)


def permutation_test(real: float, shuffled: Sequence[float]) -> PermutationTest:
    """B: p = (k + 1) / (19 + 1), pass at p <= 0.05, so only at k = 0."""
    values = _shuffled(shuffled)
    if not np.isfinite(real):
        raise ValueError(f"the real model: one finite value, got {real!r}")
    k = int((values >= real).sum())
    p = (k + 1) / (N_SHUFFLED + 1)
    return PermutationTest(real=float(real), k=k, p=p, passed=p <= ALPHA)


def untrained_heads_test(
    shuffled: Sequence[float], heads: Sequence[float]
) -> HeadsTest:
    """A: pass if Mann-Whitney p >= 0.05 and the shuffled median is in the interval.

    ``method="asymptotic"`` is explicit because "auto" switches to "exact" for
    a sample of at most 8 values without ties, and "exact" does not correct for
    the ties that fold means of AUROC can have (a constant score gives 0.5).
    The 5 and 95 % points are numpy's default (linear); the interval includes
    its ends.
    """
    values = _shuffled(shuffled)
    null = _values(heads, "untrained heads")
    if len(null) < MIN_HEADS:
        raise ValueError(f"at least {MIN_HEADS} untrained heads, got {len(null)}")
    p = float(
        mannwhitneyu(
            values,
            null,
            use_continuity=True,
            alternative="two-sided",
            method="asymptotic",
        ).pvalue
    )
    median = float(np.median(values))
    low, high = (float(v) for v in np.percentile(null, [5, 95]))
    inside = low <= median <= high
    return HeadsTest(
        p=p,
        median=median,
        low=low,
        high=high,
        inside=inside,
        passed=p >= ALPHA and inside,
    )


def overlap_fraction(original: pd.DataFrame, shuffled: pd.DataFrame) -> float:
    """The fraction of slides whose number of positive tiles the shuffle kept.

    Both tables hold ``slide_id`` and ``label`` of the same tiles; rows are
    never paired by position. The slides are those with a labelled tile; a
    pure slide keeps its count only if it drew its own class (plan §16).
    """

    def positives(tiles: pd.DataFrame) -> pd.DataFrame:
        labelled = tiles[tiles["label"].isin([POSITIVE, NEGATIVE])]
        is_positive = labelled["label"] == POSITIVE
        return is_positive.groupby(labelled["slide_id"]).agg(["size", "sum"])

    before, after = positives(original), positives(shuffled)
    if not before.index.equals(after.index) or not before["size"].equals(after["size"]):
        raise ValueError("the shuffle must keep every slide's labelled tiles")
    if before.empty:
        raise ValueError("no slide has a labelled tile")
    return float((before["sum"] == after["sum"]).mean())
