"""Statistics of the shuffled-label check -- hand-computed cases only."""

import math
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from postprocessing import permutation_stats
from postprocessing.permutation_stats import (
    fold_means,
    overlap_fraction,
    permutation_test,
    untrained_heads_test,
)


#: 50 distinct heads, 0.20 .. 0.69
HEADS = (0.2 + np.arange(50) / 100).tolist()


# --- B: the permutation test -------------------------------------------------------


def test_k_0_gives_p_exactly_0_05_and_passes() -> None:
    result = permutation_test(0.9, [0.5 + i / 100 for i in range(19)])
    assert result.k == 0
    assert result.p == 0.05  # (0 + 1) / (19 + 1), exactly
    assert result.passed


def test_k_1_gives_p_0_1_and_fails() -> None:
    result = permutation_test(0.9, [0.95] + [0.5] * 18)
    assert (result.k, result.p, result.passed) == (1, 0.1, False)


def test_a_tie_with_the_real_model_counts_against_it() -> None:
    result = permutation_test(0.9, [0.9] + [0.5] * 18)
    assert (result.k, result.p, result.passed) == (1, 0.1, False)


@pytest.mark.parametrize("n", [5, 18, 20])
def test_b_needs_exactly_19_shuffled_cvs(n: int) -> None:
    with pytest.raises(ValueError, match=f"19 shuffled CVs, got {n}"):
        permutation_test(0.9, [0.5] * n)


def test_a_nan_is_an_error_not_a_dropped_cv() -> None:
    with pytest.raises(ValueError, match="shuffled CVs"):
        permutation_test(0.9, [float("nan")] + [0.5] * 18)
    with pytest.raises(ValueError, match="real model"):
        permutation_test(float("nan"), [0.5] * 19)


# --- A: the untrained-heads test ---------------------------------------------------


def test_mann_whitney_is_two_sided_asymptotic_with_continuity() -> None:
    shuffled = (0.8 + np.arange(19) / 100).tolist()  # all above every head
    result = untrained_heads_test(shuffled, HEADS)
    # U = 19 * 50 = 950, mean 475; no ties: s = sqrt(19 * 50 / 12 * (69 + 1))
    s = math.sqrt(19 * 50 / 12 * 70)
    assert result.p == pytest.approx(math.erfc((950 - 475 - 0.5) / s / math.sqrt(2)))
    assert not result.passed


def test_mann_whitney_corrects_for_ties() -> None:
    # U = 19 * 40 + 19 * 10 / 2 = 855; tied groups of 40 (0.5) and 29 (0.7)
    result = untrained_heads_test([0.7] * 19, [0.5] * 40 + [0.7] * 10)
    s = math.sqrt(19 * 50 / 12 * (70 - ((40**3 - 40) + (29**3 - 29)) / (69 * 68)))
    assert result.p == pytest.approx(math.erfc((855 - 475 - 0.5) / s / math.sqrt(2)))


def test_the_interval_is_numpys_default_5_and_95_percent() -> None:
    heads = (np.arange(50) / 49).tolist()  # linear: 2.45 / 49 and 46.55 / 49
    result = untrained_heads_test([0.5] * 19, heads)
    assert result.low == pytest.approx(0.05)
    assert result.high == pytest.approx(0.95)


@pytest.mark.parametrize("edge", ["low", "high"])
def test_a_median_exactly_on_an_end_of_the_interval_is_inside(edge: str) -> None:
    # heads 2 and 3 tie at 0.45, 46 and 47 at 0.75: the linear points are exact
    heads = sorted(
        [0.1, 0.2, 0.45, 0.45, *np.linspace(0.5, 0.7, 42), 0.75, 0.75, 0.8, 0.9]
    )
    value = 0.45 if edge == "low" else 0.75
    result = untrained_heads_test([value] * 19, heads)
    assert (result.low, result.high) == (0.45, 0.75)
    assert result.median == value
    assert result.inside
    step = 0.0 if edge == "low" else 1.0
    outside = np.nextafter(value, step)  # the next float beyond the end
    assert not untrained_heads_test([outside] * 19, heads).inside


@pytest.mark.parametrize(
    ("p", "passed"), [(0.05, True), (np.nextafter(0.05, 0), False)]
)
def test_a_passes_at_p_exactly_0_05(
    p: float, passed: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        permutation_stats, "mannwhitneyu", lambda *a, **k: SimpleNamespace(pvalue=p)
    )
    result = untrained_heads_test([0.45] * 19, HEADS)  # inside 0.2245 .. 0.6655
    assert result.inside
    assert result.passed is passed


def test_a_fails_with_the_median_outside_even_if_mann_whitney_passes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        permutation_stats, "mannwhitneyu", lambda *a, **k: SimpleNamespace(pvalue=0.5)
    )
    result = untrained_heads_test([0.95] * 19, HEADS)  # above 0.2245 .. 0.6655
    assert result.p >= permutation_stats.ALPHA
    assert not result.inside
    assert not result.passed


def test_a_uses_all_19_cvs_and_their_median() -> None:
    # seeds 0..4 alone sit inside the heads; with the other 14 the median is out
    shuffled = [0.45] * 5 + [0.95] * 14
    result = untrained_heads_test(shuffled, HEADS)
    assert result.median == 0.95  # the mean would be 0.82
    assert not result.inside
    assert not result.passed


@pytest.mark.parametrize("n", [5, 18, 20])
def test_a_needs_exactly_19_shuffled_cvs(n: int) -> None:
    with pytest.raises(ValueError, match=f"19 shuffled CVs, got {n}"):
        untrained_heads_test([0.5] * n, HEADS)


def test_a_needs_at_least_50_heads_and_no_nan() -> None:
    with pytest.raises(ValueError, match="at least 50 untrained heads, got 49"):
        untrained_heads_test([0.5] * 19, HEADS[:49])
    assert untrained_heads_test([0.5] * 19, [*HEADS, 0.7]).low > 0  # 51 is fine
    with pytest.raises(ValueError, match="untrained heads"):
        untrained_heads_test([0.5] * 19, [float("nan"), *HEADS[1:]])
    with pytest.raises(ValueError, match="shuffled CVs"):
        untrained_heads_test([float("nan")] + [0.5] * 18, HEADS)


#: 2-D inputs, against the type on purpose
COLUMN: Any = [[0.5]] * 19
HEADS_COLUMN: Any = [[h] for h in HEADS]


@pytest.mark.parametrize(
    "call",
    [
        lambda: permutation_test(0.9, COLUMN),
        lambda: untrained_heads_test(COLUMN, HEADS),
        lambda: untrained_heads_test([0.5] * 19, HEADS_COLUMN),
    ],
    ids=["B shuffled", "A shuffled", "A heads"],
)
def test_a_2d_input_is_an_error(call: Callable[[], object]) -> None:
    with pytest.raises(ValueError, match="one finite value each"):
        call()


@pytest.mark.parametrize("bad", [math.inf, -math.inf])
def test_an_infinite_value_is_an_error_at_every_check(bad: float) -> None:
    with pytest.raises(ValueError, match="shuffled CVs: one finite value each"):
        permutation_test(0.9, [bad] + [0.5] * 18)
    with pytest.raises(ValueError, match="untrained heads: one finite value each"):
        untrained_heads_test([0.5] * 19, [bad, *HEADS[1:]])
    with pytest.raises(ValueError, match="the real model: one finite value"):
        permutation_test(bad, [0.5] * 19)
    per_fold = pd.DataFrame([[0.5, bad, 0.7, 0.8, 0.9]], columns=range(5))
    with pytest.raises(ValueError, match="one finite value for every run and fold"):
        fold_means(per_fold)


# --- the values per run -------------------------------------------------------------


def test_one_value_per_run_is_the_mean_of_its_folds() -> None:
    per_fold = pd.DataFrame(
        [[0.5, 0.6, 0.7, 0.8, 0.9], [0.1, 0.2, 0.3, 0.4, 0.5]],
        index=["head_0", "head_1"],
        columns=range(5),
    )
    means = fold_means(per_fold)
    assert means.to_dict() == pytest.approx({"head_0": 0.7, "head_1": 0.3})


def test_a_missing_fold_is_an_error_not_a_smaller_mean() -> None:
    per_fold = pd.DataFrame([[0.5, np.nan, 0.7, 0.8, 0.9]], columns=range(5))
    with pytest.raises(ValueError, match="every run and fold"):
        fold_means(per_fold)
    with pytest.raises(ValueError, match="every run and fold"):
        fold_means(pd.DataFrame(columns=range(5)))


# --- the overlap fraction -----------------------------------------------------------


def _labels(slides: dict[str, list[int]]) -> pd.DataFrame:
    return pd.DataFrame(
        [(s, label) for s, labels in slides.items() for label in labels],
        columns=["slide_id", "label"],
    )


def test_the_overlap_is_the_fraction_of_slides_that_kept_their_positive_count() -> None:
    original = _labels({"a": [1, 1], "b": [0, 0], "c": [1, 0, 0, -1], "u": [-1]})
    # a and b swapped; c (mixed) kept one positive, on another tile; u takes no part
    shuffled = _labels({"a": [0, 0], "b": [1, 1], "c": [0, 0, 1, -1], "u": [-1]})
    assert overlap_fraction(original, shuffled) == pytest.approx(1 / 3)
    assert overlap_fraction(original, original) == 1.0


def test_the_overlap_needs_the_same_labelled_tiles() -> None:
    original = _labels({"a": [1, 1], "b": [0, 0]})
    with pytest.raises(ValueError, match="labelled tiles"):
        overlap_fraction(original, _labels({"a": [1, -1], "b": [0, 0]}))
    with pytest.raises(ValueError, match="no slide"):
        overlap_fraction(_labels({"u": [-1]}), _labels({"u": [-1]}))
