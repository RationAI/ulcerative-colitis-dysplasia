"""Slide scores from tile probabilities -- synthetic data only."""

import numpy as np
import pandas as pd
import pytest

from postprocessing.aggregations import slide_scores, tied_slides, top_count


def _joined(slides: dict[str, list[tuple[int, float]]]) -> pd.DataFrame:
    """Tiles of each slide as (label, prediction), predictions in float32."""
    rows = [
        (slide, label, prediction)
        for slide, tiles in slides.items()
        for label, prediction in tiles
    ]
    joined = pd.DataFrame(rows, columns=["slide", "label", "prediction"])
    return joined.astype({"label": "int64", "prediction": "float32"})


def _f32(*values: float) -> np.ndarray:
    """The float32 values, widened exactly to float64."""
    return np.array(values, dtype=np.float32).astype(np.float64)


def _row(scores: pd.DataFrame, slide: str) -> pd.Series:
    return scores.set_index("slide").loc[slide]


def test_the_four_scores_of_a_slide_count_every_tile() -> None:
    joined = _joined({"a": [(0, 0.1), (1, 0.2), (-1, 0.9), (0, 0.4)]})
    row = _row(slide_scores(joined, ["a"], 0.4, include_excluded=True), "a")
    assert row["n_tiles"] == 4
    assert row["mean_all"] == pytest.approx(_f32(0.1, 0.2, 0.9, 0.4).mean())
    assert row["top1pct_mean"] == _f32(0.9)[0]
    assert row["frac_above_thr"] == 0.5
    assert row["max"] == np.float32(0.9)


def test_excluded_tiles_are_left_out_of_the_scores_and_of_n() -> None:
    joined = _joined({"a": [(0, 0.1), (1, 0.2), (-1, 0.9), (0, 0.4)]})
    row = _row(slide_scores(joined, ["a"], 0.4, include_excluded=False), "a")
    assert row["n_tiles"] == 3
    assert row["mean_all"] == pytest.approx(_f32(0.1, 0.2, 0.4).mean())
    assert row["top1pct_mean"] == _f32(0.4)[0]
    assert row["frac_above_thr"] == pytest.approx(1 / 3)
    assert row["max"] == np.float32(0.4)


def test_the_top_one_percent_of_a_single_tile_is_that_tile() -> None:
    row = _row(
        slide_scores(_joined({"a": [(1, 0.3)]}), ["a"], 0.5, include_excluded=True),
        "a",
    )
    assert row["n_tiles"] == 1
    assert row["top1pct_mean"] == _f32(0.3)[0]
    assert row["mean_all"] == row["max"] == np.float32(0.3)
    assert row["frac_above_thr"] == 0.0


@pytest.mark.parametrize(
    ("n", "k"), [(1, 1), (99, 1), (100, 1), (101, 2), (200, 2), (201, 3), (700, 7)]
)
def test_the_top_one_percent_is_the_ceiling_of_a_hundredth_but_at_least_one(
    n: int, k: int
) -> None:
    assert top_count(n) == k


def test_the_top_one_percent_mean_averages_exactly_the_highest_tiles() -> None:
    # 201 tiles -> the 3 highest: 0.99, 0.98, 0.97
    predictions = [0.01] * 198 + [0.97, 0.99, 0.98]
    joined = _joined({"a": [(0, p) for p in predictions]})
    row = _row(slide_scores(joined, ["a"], 0.5, include_excluded=True), "a")
    assert row["top1pct_mean"] == pytest.approx(_f32(0.97, 0.98, 0.99).mean())


def test_a_slide_of_equal_tiles_scores_that_value_everywhere() -> None:
    joined = _joined({"a": [(0, 0.6)] * 5})
    for threshold, fraction in ((0.6, 1.0), (0.61, 0.0)):
        row = _row(slide_scores(joined, ["a"], threshold, include_excluded=True), "a")
        assert row["mean_all"] == pytest.approx(_f32(0.6)[0])
        assert row["top1pct_mean"] == pytest.approx(_f32(0.6)[0])
        assert row["max"] == np.float32(0.6)
        assert row["frac_above_thr"] == fraction


@pytest.mark.parametrize("threshold", [0.7, np.float64(0.7), np.float32(0.7)])
def test_a_tile_exactly_at_the_threshold_is_above_it(threshold: float) -> None:
    # >= as in B-E, compared in float32 whatever the type of the threshold
    joined = _joined({"a": [(0, 0.7), (0, 0.5)]})
    row = _row(slide_scores(joined, ["a"], threshold, include_excluded=True), "a")
    assert row["frac_above_thr"] == 0.5


def test_a_slide_without_tiles_gets_no_score_not_zero() -> None:
    joined = _joined({"a": [(0, 0.2)], "b": [(-1, 0.9)]})
    scores = slide_scores(joined, ["a", "b", "c"], 0.5, include_excluded=False)
    assert scores["slide"].tolist() == ["a", "b", "c"]
    assert scores["n_tiles"].tolist() == [1, 0, 0]
    empty = scores.set_index("slide").loc[["b", "c"]]
    assert empty.drop(columns=["n_tiles", "prediction_dtype"]).isna().all().all()


def test_the_output_is_one_row_per_slide_with_the_counts_and_four_scores() -> None:
    joined = _joined({"b": [(0, 0.2)], "a": [(1, 0.8), (0, 0.1)]})
    scores = slide_scores(joined, ["a", "b"], 0.5, include_excluded=True)
    assert scores.columns.tolist() == [
        "slide",
        "n_tiles",
        "mean_all",
        "top1pct_mean",
        "frac_above_thr",
        "max",
        "prediction_dtype",
    ]
    assert scores["slide"].tolist() == ["a", "b"]
    assert scores["prediction_dtype"].tolist() == ["float32", "float32"]
    assert scores["n_tiles"].dtype == np.int64
    assert scores["max"].dtype == np.float32
    assert scores["mean_all"].dtype == np.float64


def test_tiles_of_a_slide_not_asked_for_are_refused() -> None:
    joined = _joined({"a": [(0, 0.2)], "z": [(0, 0.3)]})
    with pytest.raises(ValueError, match=r"not asked for: \['z'\]"):
        slide_scores(joined, ["a"], 0.5, include_excluded=True)


def test_tied_slides_counts_every_slide_that_shares_its_maximum() -> None:
    maxima = pd.Series([1.0, 1.0, 0.99, 0.99, 0.99, 0.5, np.nan], dtype="float32")
    assert tied_slides(maxima) == 5


def test_tied_slides_compares_in_the_stored_dtype() -> None:
    # distinct in float64, one value in float32: saturation at 1.0
    values = [1.0, 1.0 - 1e-9]
    assert tied_slides(pd.Series(values, dtype="float64")) == 0
    assert tied_slides(pd.Series(values, dtype="float32")) == 2


def test_tied_slides_of_distinct_maxima_is_zero() -> None:
    assert tied_slides(pd.Series([0.1, 0.2, 0.3], dtype="float32")) == 0


def test_slides_without_a_score_are_not_ties_of_each_other() -> None:
    assert tied_slides(pd.Series([0.4, np.nan, np.nan], dtype="float32")) == 0


def test_the_threshold_is_cast_to_the_dtype_actually_stored() -> None:
    # float64 predictions hold float32(0.7) = 0.69999998...; in float64 it is
    # below 0.7, cast to float32 the threshold would be equal and count it
    joined = _joined({"a": [(0, 0.7)]}).astype({"prediction": "float64"})
    scores = slide_scores(joined, ["a"], 0.7, include_excluded=True)
    assert scores["prediction_dtype"].tolist() == ["float64"]
    assert scores["frac_above_thr"].tolist() == [0.0]
