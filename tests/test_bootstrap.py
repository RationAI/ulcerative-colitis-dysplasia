"""The slide bootstrap -- synthetic data only."""

import numpy as np
import pandas as pd
import pytest

from postprocessing.aggregations import SCORES
from postprocessing.bootstrap import CI_PERCENTILES, bootstrap, repeat_slides
from postprocessing.metrics import slide_metrics


STRATA = pd.Series(
    {"p1": "positive", "p2": "positive", "p3": "positive", "s1": "safe", "s2": "safe"}
)


def _drawn(counts: pd.Series) -> dict[str, float]:
    return {
        "positive": float(counts[STRATA == "positive"].sum()),
        "safe": float(counts[STRATA == "safe"].sum()),
        "p1": float(counts["p1"]),
    }


def test_every_replicate_draws_each_stratum_to_its_own_size() -> None:
    result = bootstrap(STRATA, _drawn, n_resamples=200, seed=0)
    assert result.loc["positive", ["estimate", "low", "high"]].tolist() == [3, 3, 3]
    assert result.loc["safe", ["estimate", "low", "high"]].tolist() == [2, 2, 2]
    # a single slide is drawn 0 to 3 times, not always once
    assert result.loc["p1", "low"] == 0 and result.loc["p1", "high"] >= 2
    assert (result["n_positive"] == 3).all() and (result["n_safe"] == 2).all()
    assert (result["n_resamples"] == 200).all() and (result["n_valid"] == 200).all()


def test_the_ci_is_the_percentile_interval_of_the_replicates() -> None:
    values = pd.Series({"p1": 0.9, "p2": 0.5, "p3": 0.7, "s1": 0.2, "s2": 0.4})
    replicates: list[float] = []

    def mean(counts: pd.Series) -> dict[str, float]:
        value = float((values * counts).sum() / counts.sum())
        replicates.append(value)
        return {"mean": value}

    result = bootstrap(STRATA, mean, n_resamples=300, seed=1)
    estimate, *draws = replicates
    assert result.loc["mean", "estimate"] == pytest.approx(values.mean())
    assert estimate == pytest.approx(values.mean())
    assert result.loc["mean", "low"] == np.percentile(draws, CI_PERCENTILES[0])
    assert result.loc["mean", "high"] == np.percentile(draws, CI_PERCENTILES[1])
    assert CI_PERCENTILES == (2.5, 97.5)


VALUES = pd.Series({"p1": 0.9, "p2": 0.5, "p3": 0.7, "s1": 0.2, "s2": 0.4})


def _mean(counts: pd.Series) -> dict[str, float]:
    return {"mean": float((VALUES * counts).sum() / counts.sum())}


def test_the_draw_depends_on_the_seed_not_on_the_row_order() -> None:
    # the order within each stratum changes too: p3, p1, p2 and s2, s1
    shuffled = STRATA[["p3", "s2", "p1", "s1", "p2"]]
    a = bootstrap(STRATA, _mean, n_resamples=100, seed=7)
    b = bootstrap(shuffled, _mean, n_resamples=100, seed=7)
    pd.testing.assert_frame_equal(a, b)
    c = bootstrap(STRATA, _mean, n_resamples=100, seed=8)
    assert not a.equals(c)


def _slide_draws(strata: pd.Series, n_resamples: int, seed: int) -> list[pd.Series]:
    """The multiplicities of the slide bootstrap, written out on their own."""
    slides = sorted(strata.index)
    rng = np.random.default_rng(seed)
    draws = [pd.Series(1, index=slides)]
    for _ in range(n_resamples):
        drawn: list[str] = []
        for stratum in sorted(set(strata)):
            group = [s for s in slides if strata[s] == stratum]
            drawn += [group[i] for i in rng.choice(len(group), len(group))]
        draws.append(pd.Series([drawn.count(s) for s in slides], index=slides))
    return draws


def test_the_slide_bootstrap_matches_a_written_out_draw_exactly() -> None:
    draws = _slide_draws(STRATA, 200, seed=5)
    seen: list[pd.Series] = []

    def mean(counts: pd.Series) -> dict[str, float]:
        seen.append(counts)
        return _mean(counts)

    result = bootstrap(STRATA, mean, n_resamples=200, seed=5)
    assert len(seen) == len(draws) == 201
    for got, expected in zip(seen, draws, strict=True):
        pd.testing.assert_series_equal(got, expected)
    values = [_mean(counts)["mean"] for counts in draws]
    expected_table = pd.DataFrame(
        {
            "estimate": values[0],
            "low": float(np.percentile(values[1:], 2.5)),
            "high": float(np.percentile(values[1:], 97.5)),
            "n_valid": 200,
            "n_resamples": 200,
            "n_positive": 3,
            "n_safe": 2,
        },
        index=["mean"],
    )
    pd.testing.assert_frame_equal(result, expected_table, check_exact=True)


def test_replicates_without_a_value_are_left_out_and_counted() -> None:
    def only_with_p1(counts: pd.Series) -> dict[str, float]:
        return {"p1": float(counts["p1"]) if counts["p1"] else np.nan}

    result = bootstrap(STRATA, only_with_p1, n_resamples=300, seed=2)
    # p1 is missed with probability (2/3)^3 = 8/27 per replicate
    assert 0 < result.loc["p1", "n_valid"] < 300
    assert result.loc["p1", "low"] >= 1


def test_a_metric_never_computable_has_no_interval() -> None:
    result = bootstrap(STRATA, lambda counts: {"x": np.nan}, n_resamples=20, seed=0)
    assert result.loc["x", "n_valid"] == 0
    assert np.isnan(result.loc["x", "low"]) and np.isnan(result.loc["x", "high"])


def test_a_slide_twice_in_the_strata_is_refused() -> None:
    strata = pd.Series(["positive", "safe"], index=["p1", "p1"])
    with pytest.raises(ValueError, match=r"repeated in the strata: \['p1'\]"):
        bootstrap(strata, _drawn, n_resamples=1, seed=0)


def test_all_tiles_of_a_slide_are_repeated_together() -> None:
    tiles = pd.DataFrame({"slide": ["a", "a", "b", "c"], "x": [0, 1, 0, 0]})
    counts = pd.Series({"a": 2, "b": 0, "c": 1})
    repeated = repeat_slides(tiles, counts)
    assert repeated["slide"].tolist() == ["a", "a", "a", "a", "c"]
    assert repeated["x"].tolist() == [0, 0, 1, 1, 0]
    # a slide missing from the counts is not drawn
    assert repeat_slides(tiles, pd.Series({"a": 1}))["slide"].tolist() == ["a", "a"]


def test_slide_metrics_bootstrap_over_resampled_slides() -> None:
    scores = pd.DataFrame(
        {
            "slide": ["p1", "p2", "p3", "s1", "s2"],
            "n_tiles": 1,
            **{name: [0.9, 0.5, 0.7, 0.2, 0.6] for name in SCORES},
        }
    )
    classes = STRATA.rename("slide_class")

    def auroc(counts: pd.Series) -> dict[str, float]:
        metrics = slide_metrics(repeat_slides(scores, counts), classes, (0.9,))
        return {"mean_all": float(metrics.loc["mean_all", "auroc"])}

    result = bootstrap(classes, auroc, n_resamples=200, seed=0)
    full = slide_metrics(scores, classes, (0.9,)).loc["mean_all", "auroc"]
    assert result.loc["mean_all", "estimate"] == full == pytest.approx(5 / 6)
    assert result.loc["mean_all", "low"] <= full <= result.loc["mean_all", "high"]
    assert result.loc["mean_all", "high"] == 1.0
