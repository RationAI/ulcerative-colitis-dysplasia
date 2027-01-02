"""The bootstrap over slides and cases -- synthetic data and made-up names only."""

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
    # the first slide is not in the first stratum: the strata are drawn by name
    strata = pd.concat([pd.Series({"a1": "safe"}), STRATA])
    values_of = pd.concat([pd.Series({"a1": 0.3}), VALUES])
    draws = _slide_draws(strata, 200, seed=5)
    seen: list[pd.Series] = []

    def value(counts: pd.Series) -> float:
        return float((values_of * counts).sum() / counts.sum())

    def mean(counts: pd.Series) -> dict[str, float]:
        seen.append(counts)
        return {"mean": value(counts)}

    result = bootstrap(strata, mean, n_resamples=200, seed=5)
    assert len(seen) == len(draws) == 201
    for got, expected in zip(seen, draws, strict=True):
        pd.testing.assert_series_equal(got, expected)
    values = [value(counts) for counts in draws]
    expected_table = pd.DataFrame(
        {
            "estimate": values[0],
            "low": float(np.percentile(values[1:], 2.5)),
            "high": float(np.percentile(values[1:], 97.5)),
            "n_valid": 200,
            "n_resamples": 200,
            "n_positive": 3,
            "n_safe": 3,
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


#: slide -> (case, stratum): two cases of each kind, and one with "other" alone
CASE_SLIDES = {
    "s01": ("kim", "negative"),
    "s02": ("eva", "positive"),
    "s03": ("kim", "negative"),
    "s04": ("dan", "positive"),
    "s05": ("bob", "negative"),
    "s06": ("ann", "negative"),
    "s07": ("ann", "positive"),
    "s08": ("ann", "positive"),
    "s09": ("leo", "positive"),
    "s10": ("leo", "negative"),
    "s11": ("max", "other"),
    "s12": ("max", "other"),
}
CASES = pd.Series({slide: case for slide, (case, _) in CASE_SLIDES.items()})
CASE_STRATA = pd.Series({slide: stratum for slide, (_, stratum) in CASE_SLIDES.items()})


def _case_replicates(
    strata: pd.Series, cases: pd.Series, n_resamples: int = 100
) -> tuple[pd.DataFrame, list[pd.Series]]:
    """The table, and the multiplicities of the slides in every replicate."""
    seen: list[pd.Series] = []

    def positives(counts: pd.Series) -> dict[str, float]:
        seen.append(counts)
        return {"positives": float(counts[strata[counts.index] == "positive"].sum())}

    table = bootstrap(strata, positives, n_resamples=n_resamples, seed=3, cases=cases)
    assert (seen[0] == 1).all()
    return table, seen[1:]


def test_all_slides_of_a_case_are_drawn_together() -> None:
    _, replicates = _case_replicates(CASE_STRATA, CASES)
    assert len(replicates) == 100
    for counts in replicates:
        assert counts.index.tolist() == sorted(CASE_SLIDES)
        assert (counts.groupby(CASES).nunique() == 1).all()
    # cases are drawn, not kept: one is missed, one comes twice
    assert {0, 1, 2} == set(pd.concat(replicates))


def test_cases_are_drawn_within_the_strata_they_contain() -> None:
    _, replicates = _case_replicates(CASE_STRATA, CASES)
    for counts in replicates:
        drawn = counts.groupby(CASES).first()
        assert drawn["kim"] + drawn["bob"] == 2  # negative slides only
        assert drawn["eva"] + drawn["dan"] == 2  # positive slides only
        assert drawn["ann"] + drawn["leo"] == 2  # both, in different numbers
        assert drawn["max"] == 1


def test_the_table_counts_the_cases_and_slides_of_every_stratum() -> None:
    table, _ = _case_replicates(CASE_STRATA, CASES)
    assert table.loc["positives"].drop(["estimate", "low", "high"]).to_dict() == {
        "n_valid": 100,
        "n_resamples": 100,
        "n_negative": 5,
        "n_other": 2,
        "n_positive": 5,
        "n_cases": 7,
        "n_slides": 12,
        "n_cases_negative": 2,
        "n_slides_negative": 3,
        "n_cases_negative+positive": 2,
        "n_slides_negative+positive": 5,
        "n_cases_other": 1,
        "n_slides_other": 2,
        "n_cases_positive": 2,
        "n_slides_positive": 2,
    }


def test_the_strata_of_a_mixed_case_are_named_in_order() -> None:
    # six of them: the order of a set of strings changes from run to run
    slides = ["s1", "s2", "s3", "s4", "s5", "s6"]
    table, _ = _case_replicates(
        pd.Series(list("fbdace"), index=slides), pd.Series("ann", index=slides)
    )
    assert table.loc["positives", "n_cases_a+b+c+d+e+f"] == 1


def test_a_stratum_with_one_case_has_no_spread_and_shows_its_count() -> None:
    cases = pd.Series({"s1": "ann", "s2": "ann", "s3": "bob", "s4": "kim"})
    strata = pd.Series(
        {"s1": "positive", "s2": "positive", "s3": "negative", "s4": "negative"}
    )
    table, replicates = _case_replicates(strata, cases)
    row = table.loc["positives"]
    assert row["estimate"] == row["low"] == row["high"] == 2
    assert row["n_cases_positive"] == 1 and row["n_slides_positive"] == 2
    assert row["n_cases_negative"] == 2
    assert {0, 1, 2} == {counts["s3"] for counts in replicates}


def test_one_slide_per_case_is_exactly_the_slide_bootstrap() -> None:
    # the names of the cases sort the other way round than their slides
    cases = pd.Series({"p1": "e", "p2": "d", "p3": "c", "s1": "b", "s2": "a"})
    seen: dict[bool, list[pd.Series]] = {False: [], True: []}

    def table(by_case: bool) -> pd.DataFrame:
        def statistic(counts: pd.Series) -> dict[str, float]:
            seen[by_case].append(counts)
            p1 = float(counts["p1"]) if counts["p1"] else np.nan
            return {**_mean(counts), "p1": p1}

        return bootstrap(
            STRATA,
            statistic,
            n_resamples=200,
            seed=5,
            cases=cases if by_case else None,
        )

    slides, by_case = table(False), table(True)
    pd.testing.assert_frame_equal(
        by_case[slides.columns.tolist()], slides, check_exact=True
    )
    assert len(seen[True]) == len(seen[False]) == 201
    for got, expected in zip(seen[True], seen[False], strict=True):
        pd.testing.assert_series_equal(got, expected)
    # without cases the table has no column about them
    assert by_case.columns.difference(slides.columns).tolist() == [
        "n_cases",
        "n_cases_positive",
        "n_cases_safe",
        "n_slides",
        "n_slides_positive",
        "n_slides_safe",
    ]


def test_the_case_draw_does_not_depend_on_the_row_order() -> None:
    table, replicates = _case_replicates(CASE_STRATA, CASES)
    other, shuffled = _case_replicates(
        CASE_STRATA.sample(frac=1, random_state=0), CASES.sample(frac=1, random_state=1)
    )
    pd.testing.assert_frame_equal(table, other)
    for got, expected in zip(shuffled, replicates, strict=True):
        pd.testing.assert_series_equal(got, expected)


def test_a_slide_outside_the_strata_is_not_drawn() -> None:
    # s13 is outside too, and its case is not known
    cases = pd.concat([CASES, pd.Series({"s13": None})])
    table, replicates = _case_replicates(CASE_STRATA.drop("s07"), cases)
    assert all(counts.index.equals(replicates[0].index) for counts in replicates)
    assert not {"s07", "s13"} & set(replicates[0].index)
    # its case stays with the other two slides
    assert table.loc["positives", "n_cases"] == 7
    assert table.loc["positives", "n_slides"] == 11
    assert table.loc["positives", "n_slides_negative+positive"] == 4


@pytest.mark.parametrize(
    ("strata", "cases", "message"),
    [
        (CASE_STRATA, CASES.drop(["s01", "s09"]), "2 of 12 slides have no case"),
        (
            CASE_STRATA,
            CASES.where(CASES.index != "s01"),
            "1 of 12 slides have no case",
        ),
        (
            CASE_STRATA.drop(["s11", "s12"]),
            CASES,
            "1 cases have no slide in the strata",
        ),
        (
            CASE_STRATA,
            pd.concat([CASES, CASES[["s01", "s02", "s02"]]]),
            "2 slides repeated in the cases",
        ),
        (
            pd.concat([CASE_STRATA, CASE_STRATA[["s01", "s02", "s02"]]]),
            CASES,
            "2 slides repeated in the strata",
        ),
    ],
)
def test_wrong_cases_are_refused_without_naming_them(
    strata: pd.Series, cases: pd.Series, message: str
) -> None:
    # the whole message: it has counts only, no slide or case name
    with pytest.raises(ValueError, match=rf"^{message}$"):
        bootstrap(strata, lambda counts: {"x": 0.0}, n_resamples=1, seed=0, cases=cases)
