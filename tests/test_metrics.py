"""Tile metrics and slide classes -- synthetic data only."""

import inspect
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    recall_score,
    roc_auc_score,
)

from ml.data.datasets.labels import REASONS
from postprocessing.aggregations import SCORES
from postprocessing.metrics import (
    EXCLUDED_SLIDE,
    beats_baselines,
    binary_metrics,
    constant_baselines,
    fold_summary,
    grade_metrics,
    slide_classes,
    slide_metrics,
    tile_metrics,
    tiles_in_several_grades,
)


SPECS = (0.9, 0.95)
#: 10 negatives and 4 positives; the top tiles are p 0.99, p 0.97, n 0.95, p 0.92
NEG = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]
POS = [0.5, 0.92, 0.97, 0.99]


def _target_score(
    pos: list[float], neg: list[float], dtype: str = "float32"
) -> tuple[np.ndarray, np.ndarray]:
    target = np.array([1] * len(pos) + [0] * len(neg))
    return target, np.array(pos + neg, dtype=dtype)


def test_auroc_and_auprc_are_sklearns_with_the_prevalence_next_to_auprc() -> None:
    target, score = _target_score(POS, NEG)
    metrics = binary_metrics(target, score, SPECS, threshold=0.5)
    assert metrics["auroc"] == roc_auc_score(target, score)
    assert metrics["auprc"] == average_precision_score(target, score)
    assert metrics["prevalence"] == 4 / 14
    assert (metrics["n_pos"], metrics["n_neg"]) == (4, 10)
    assert metrics["score_dtype"] == "float32"


def test_sensitivity_at_a_specificity_takes_the_lowest_threshold_that_keeps_it() -> (
    None
):
    metrics = binary_metrics(*_target_score(POS, NEG), SPECS, threshold=0.5)
    # 0.92: one false positive of ten negatives, specificity exactly 0.9
    assert metrics["sensitivity_at_spec_0.9"] == 0.75
    assert metrics["threshold_at_spec_0.9"] == np.float32(0.92)
    # 0.95 allows no false positive: 0.97
    assert metrics["sensitivity_at_spec_0.95"] == 0.5
    assert metrics["threshold_at_spec_0.95"] == np.float32(0.97)


def test_the_threshold_at_a_specificity_keeps_the_dtype_of_the_scores() -> None:
    metrics = binary_metrics(*_target_score(POS, NEG), SPECS, threshold=0.5)
    threshold = metrics["threshold_at_spec_0.9"]
    assert isinstance(threshold, np.float32)


def test_tied_scores_are_never_split_by_a_threshold() -> None:
    # a positive tied with a negative at 0.9: both are above it or neither
    metrics = binary_metrics(
        *_target_score([0.9], [0.9] + [0.1] * 9), SPECS, threshold=0.5
    )
    assert metrics["sensitivity_at_spec_0.9"] == 1.0
    assert metrics["sensitivity_at_spec_0.95"] == 0.0


def test_no_threshold_reaching_the_specificity_gives_zero_sensitivity() -> None:
    metrics = binary_metrics(
        *_target_score([0.9], [0.9, 0.9] + [0.1] * 8), SPECS, threshold=0.5
    )
    assert metrics["sensitivity_at_spec_0.9"] == 0.0
    assert np.isnan(metrics["threshold_at_spec_0.9"])


def test_the_specificity_has_no_default() -> None:
    parameter = inspect.signature(binary_metrics).parameters["specificities"]
    assert parameter.default is inspect.Parameter.empty
    with pytest.raises(ValueError, match="at least one specificity"):
        binary_metrics(*_target_score(POS, NEG), (), threshold=0.5)


def test_a_set_with_one_class_only_cannot_be_computed_and_is_nan() -> None:
    metrics = binary_metrics(*_target_score([], [0.1, 0.2, 0.3]), SPECS, threshold=0.5)
    counts = ("n_pos", "n_neg", "prevalence", "f1_all_dysplasia")
    assert tuple(metrics[k] for k in counts) == (0, 3, 0.0, 0.0)
    computed = [k for k in metrics if k not in counts]
    every = binary_metrics(*_target_score(POS, NEG), SPECS, threshold=0.5)
    assert set(computed) == set(every) - set(counts)
    assert all(np.isnan(metrics[k]) for k in computed if k != "score_dtype")


def test_a_target_other_than_one_or_zero_is_refused() -> None:
    target, score = _target_score(POS, NEG)
    target[0] = -1
    with pytest.raises(ValueError, match=r"1 or 0, got \[-1\]"):
        binary_metrics(target, score, SPECS, threshold=0.5)


def _joined(rows: list[tuple[str, int, float]]) -> pd.DataFrame:
    joined = pd.DataFrame(rows, columns=["slide", "label", "prediction"])
    joined["reason"] = np.where(joined["label"] == -1, "unlabelled", "")
    return joined.astype({"prediction": "float32"}).assign(threshold=0.5)


def test_tile_metrics_score_the_labelled_tiles_and_count_the_excluded() -> None:
    labelled = [("a", 1, 0.8), ("a", 0, 0.3), ("b", 0, 0.6), ("b", 1, 0.4)]
    excluded = [("a", -1, 0.99), ("b", -1, 0.01)]
    metrics = tile_metrics(_joined(labelled + excluded), SPECS)
    assert metrics == binary_metrics(
        np.array([1, 0, 0, 1]),
        np.array([0.8, 0.3, 0.6, 0.4], dtype="float32"),
        SPECS,
        threshold=0.5,
    ) | {"n_excluded": 2}


def _slides(names: str, categories: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": [f"id{n}" for n in names],
            "path": [f"/d/{n}.mrxs" for n in names],
            "category": categories,
        }
    )


def test_every_slide_gets_one_class_and_unlabelled_slides_never_count() -> None:
    slides = _slides(
        "abcdefg",
        ["adenoma", "negative", "adenoma", "negative", "negative", "x", "negative"],
    )
    joined = _joined(
        [
            ("a", 1, 0.9),  # LG/HG tile -> positive
            ("a", 0, 0.1),
            ("b", 0, 0.2),  # safe category, labelled -> safe
            ("c", 0, 0.3),  # not a safe category -> other
            ("d", -1, 0.8),  # safe category, nothing labelled -> unlabelled
            ("e", 1, 0.7),  # positive wins over the safe category
            ("g", -1, 0.6),  # excluded by the label config -> excluded
        ]
    )
    joined.loc[joined["slide"] == "g", "reason"] = EXCLUDED_SLIDE
    # f: in the slide table, no tiles -> unlabelled
    classes = slide_classes(joined, slides, ["negative", "non_neoplastic_lesion"], [])
    assert classes.to_dict() == {
        "a": "positive",
        "b": "safe",
        "c": "other",
        "d": "unlabelled",
        "e": "positive",
        "f": "unlabelled",
        "g": "excluded",
    }


def test_excluded_is_read_from_the_reason_not_from_the_label() -> None:
    # both slides have only -1 tiles on a safe category; only the reason differs
    slides = _slides("gh", ["negative", "negative"])
    joined = _joined([("g", -1, 0.6), ("h", -1, 0.6)])
    joined.loc[joined["slide"] == "g", "reason"] = EXCLUDED_SLIDE
    classes = slide_classes(joined, slides, ["negative"], [])
    assert classes.to_dict() == {"g": "excluded", "h": "unlabelled"}
    assert EXCLUDED_SLIDE in REASONS


def _scores(rows: dict[str, tuple[float, ...]]) -> pd.DataFrame:
    scores = pd.DataFrame.from_dict(rows, orient="index", columns=list(SCORES))
    return scores.rename_axis("slide").reset_index().assign(n_tiles=1)


def test_slide_metrics_compare_positive_with_safe_slides_per_aggregation() -> None:
    scores = _scores(
        {
            "p1": (0.9, 0.95, 0.8, 0.99),
            "p2": (0.4, 0.7, 0.3, 0.9),
            "s1": (0.5, 0.6, 0.2, 0.8),
            "s2": (0.1, 0.2, 0.0, 0.3),
            "o": (0.99, 0.99, 0.99, 0.99),  # other, excluded and unlabelled
            "x": (0.0, 0.0, 0.0, 0.0),  # stay out of the metrics
            "u": (0.0, 0.0, 0.0, 0.0),
        }
    )
    classes = pd.Series(
        {
            "p1": "positive",
            "p2": "positive",
            "s1": "safe",
            "s2": "safe",
            "o": "other",
            "x": "excluded",
            "u": "unlabelled",
        }
    )
    metrics = slide_metrics(scores, classes, SPECS)
    assert metrics.index.tolist() == list(SCORES)
    assert (metrics["n_pos"] == 2).all() and (metrics["n_neg"] == 2).all()
    # mean_all: p2 (0.4) is below s1 (0.5): 3 of 4 pairs ordered
    assert metrics.loc["mean_all", "auroc"] == 0.75
    assert metrics.loc["top1pct_mean", "auroc"] == 1.0
    assert metrics.loc["frac_above_thr", "auroc"] == 1.0


def test_a_main_slide_without_a_score_or_a_class_is_refused() -> None:
    scores = _scores({"p": (0.9,) * 4, "s": (np.nan,) * 4})
    classes = pd.Series({"p": "positive", "s": "safe"})
    with pytest.raises(ValueError, match=r"without a score: \['s'\]"):
        slide_metrics(scores, classes, SPECS)
    with pytest.raises(ValueError, match=r"without a class: \['s'\]"):
        slide_metrics(scores, classes.drop("s"), SPECS)


def test_an_unlabelled_slide_without_a_score_is_left_out_silently() -> None:
    scores = _scores({"p": (0.9,) * 4, "s": (0.1,) * 4, "u": (np.nan,) * 4})
    classes = pd.Series({"p": "positive", "s": "safe", "u": "unlabelled"})
    assert (slide_metrics(scores, classes, SPECS)["n_pos"] == 1).all()


GRADES = {
    "LG": ["lowgrade_dysplasia"],
    "HG": ["highgrade_dysplasia"],
    "LG+HG": ["lowgrade_dysplasia", "highgrade_dysplasia"],
}


def _graded(rows: list[tuple[int, float, float, float]]) -> pd.DataFrame:
    """Tiles as (label, LG coverage, HG coverage, prediction)."""
    joined = pd.DataFrame(
        rows,
        columns=["label", "lowgrade_dysplasia", "highgrade_dysplasia", "prediction"],
    )
    return joined.astype({"prediction": "float32"}).assign(slide="a", threshold=0.5)


def test_a_tile_of_both_grades_is_positive_for_both_and_the_other_grade_drops() -> None:
    joined = _graded(
        [
            (1, 0.5, 0.0, 0.9),  # LG only
            (1, 0.0, 0.5, 0.8),  # HG only
            (1, 0.3, 0.2, 0.7),  # both
            (0, 0.0, 0.0, 0.1),
            (0, 0.0, 0.0, 0.85),
            (-1, 0.0, 0.0, 0.99),  # excluded: never scored
        ]
    )
    metrics = grade_metrics(joined, GRADES, SPECS, min_coverage=0.0)
    assert metrics.loc[:, ["n_pos", "n_neg", "n_dropped"]].to_dict("index") == {
        "LG": {"n_pos": 2, "n_neg": 2, "n_dropped": 1},
        "HG": {"n_pos": 2, "n_neg": 2, "n_dropped": 1},
        "LG+HG": {"n_pos": 3, "n_neg": 2, "n_dropped": 0},
    }
    # HG: positives 0.8 and 0.7 against negatives 0.1 and 0.85 -> 2 of 4 pairs
    assert metrics.loc["HG", "auroc"] == 0.5
    # LG: positives 0.9 and 0.7 -> 3 of 4 pairs; the HG tile 0.8 is not a negative
    assert metrics.loc["LG", "auroc"] == 0.75
    assert tiles_in_several_grades(joined, GRADES["LG+HG"], min_coverage=0.0) == 1


def test_a_fold_without_hg_gives_nan_hg_metrics_not_an_error() -> None:
    joined = _graded([(1, 0.5, 0.0, 0.9), (0, 0.0, 0.0, 0.1)])
    metrics = grade_metrics(joined, GRADES, SPECS, min_coverage=0.0)
    assert metrics.loc["HG", "n_pos"] == 0
    assert np.isnan(metrics.loc["HG", "auroc"])
    assert np.isnan(metrics.loc["HG", "sensitivity_at_spec_0.9"])
    assert metrics.loc["LG", "auroc"] == 1.0


def test_grades_pooled_across_folds_are_the_folds_tiles_together() -> None:
    fold_a = _graded([(1, 0.5, 0.0, 0.9), (0, 0.0, 0.0, 0.1)])
    fold_b = _graded([(1, 0.0, 0.5, 0.6), (0, 0.0, 0.0, 0.7)])
    pooled = grade_metrics(pd.concat([fold_a, fold_b]), GRADES, SPECS, min_coverage=0.0)
    assert np.isnan(
        grade_metrics(fold_a, GRADES, SPECS, min_coverage=0.0).loc["HG", "auroc"]
    )
    assert pooled.loc["HG", "n_pos"] == 1 and pooled.loc["HG", "n_neg"] == 2
    assert pooled.loc["HG", "auroc"] == 0.5


def test_a_grade_needs_the_coverage_the_positive_label_needed() -> None:
    # min_coverage 0.5: LG 0.01 does not make the tile an LG tile
    joined = _graded(
        [
            (1, 0.01, 0.9, 0.8),  # HG only
            (1, 0.6, 0.0, 0.9),  # LG only
            (1, 0.5, 0.0, 0.7),  # LG exactly at min_coverage: in, as in labelling
            (0, 0.0, 0.0, 0.1),
        ]
    )
    metrics = grade_metrics(joined, GRADES, SPECS, min_coverage=0.5)
    assert metrics.loc["LG", ["n_pos", "n_dropped"]].tolist() == [2, 1]
    assert metrics.loc["HG", ["n_pos", "n_dropped"]].tolist() == [1, 2]
    assert metrics.loc["LG+HG", ["n_pos", "n_dropped"]].tolist() == [3, 0]
    assert tiles_in_several_grades(joined, GRADES["LG+HG"], min_coverage=0.5) == 0
    assert tiles_in_several_grades(joined, GRADES["LG+HG"], min_coverage=0.0) == 1


def test_an_excluded_slide_without_tiles_is_excluded_not_unlabelled() -> None:
    slides = _slides("gk", ["negative", "negative"])
    joined = _joined([("g", 0, 0.2)])  # k: in exclude.slides, no tile at all
    classes = slide_classes(joined, slides, ["negative"], ["k"])
    assert classes.to_dict() == {"g": "safe", "k": "excluded"}


def test_auroc_and_sensitivity_are_averaged_never_auprc_or_thresholds() -> None:
    per_fold = pd.DataFrame(
        {
            "auroc": [0.8, 0.9, 0.7],
            "auprc": [0.5, 0.6, 0.7],
            "prevalence": [0.3, 0.4, 0.5],
            "sensitivity_at_spec_0.9": [0.5, 0.6, 0.7],
            "threshold_at_spec_0.9": [0.4, 0.5, 0.6],
            "n_pos": [10, 20, 30],
            "n_neg": [40, 50, 60],
        },
        index=[0, 1, 2],
    )
    summary = fold_summary(per_fold)
    assert summary.columns.tolist() == [
        "auroc",
        "sensitivity_at_spec_0.9",
        "n_pos",
        "n_neg",
    ]
    assert summary.index.tolist() == [
        0,
        1,
        2,
        "mean",
        "std",
        "n_folds",
        "missing_folds",
    ]
    assert summary.loc["mean", "auroc"] == pytest.approx(0.8)
    # sd with ddof=1, as B-E (np.nanstd(v, ddof=1))
    assert summary.loc["std", "auroc"] == pytest.approx(0.1)
    assert summary.loc["mean", "sensitivity_at_spec_0.9"] == pytest.approx(0.6)
    assert summary.loc["n_folds", "auroc"] == 3
    assert summary.loc["missing_folds", "auroc"] == ()
    # n per fold next to the mean, never averaged
    assert summary.loc[[0, 1, 2], "n_pos"].tolist() == [10, 20, 30]
    assert summary.loc[["mean", "std"], ["n_pos", "n_neg"]].isna().all().all()


def test_a_fold_without_a_value_is_left_out_and_named_next_to_the_mean() -> None:
    per_fold = pd.DataFrame(
        {"auroc": [0.8, np.nan, 0.6], "n_pos": [5, 0, 4], "n_neg": [9, 9, 9]},
        index=[0, 1, 2],
    )
    summary = fold_summary(per_fold)
    assert summary.loc["mean", "auroc"] == pytest.approx(0.7)
    assert summary.loc["std", "auroc"] == pytest.approx(np.std([0.8, 0.6], ddof=1))
    assert summary.loc["n_folds", "auroc"] == 2
    assert summary.loc["missing_folds", "auroc"] == (1,)


# --- F1 and its trivial baseline --------------------------------------------------


def test_f1_is_sklearns_at_the_threshold_with_the_all_dysplasia_baseline() -> None:
    target, score = _target_score(POS, NEG)
    metrics = binary_metrics(target, score, SPECS, threshold=0.6)
    assert metrics["f1"] == pytest.approx(f1_score(target, score >= 0.6), abs=0)
    p = 4 / 14
    assert metrics["f1_all_dysplasia"] == 2 * p / (1 + p)


@pytest.mark.parametrize(
    ("n_pos", "n_neg", "baseline"),
    # p = 0.534, 0.582, 0.659, 0.796 (the PR 1 fold range and the old labels).
    # The protocol's 0.794 is p = 0.659 under the old labels: never copied
    [(534, 466, 0.6962), (582, 418, 0.7358), (659, 341, 0.7945), (796, 204, 0.8864)],
)
def test_the_all_dysplasia_baseline_follows_the_prevalence_of_the_set(
    n_pos: int, n_neg: int, baseline: float
) -> None:
    metrics = binary_metrics(
        *_target_score([0.9] * n_pos, [0.1] * n_neg), SPECS, threshold=0.5
    )
    # calling all dysplasia: tp = n_pos, fp = n_neg, so F1 = 2 n_pos / (2 n_pos + n_neg)
    exact = Fraction(2 * n_pos, 2 * n_pos + n_neg)
    assert metrics["f1_all_dysplasia"] == pytest.approx(float(exact), abs=1e-15)
    assert round(float(exact), 4) == baseline
    assert metrics["f1"] == 1.0


def test_calling_every_tile_dysplasia_scores_the_baseline() -> None:
    target, score = _target_score(POS, NEG)
    metrics = binary_metrics(target, score, SPECS, threshold=0.0)
    assert metrics["f1"] == pytest.approx(metrics["f1_all_dysplasia"], abs=1e-15)


def test_a_tile_exactly_at_the_float32_threshold_is_called_dysplasia() -> None:
    # 0.7 is not a float32: compared in float64 the 0.7 tile would fall below
    target, score = _target_score([0.7], [0.1])
    assert binary_metrics(target, score, SPECS, threshold=0.7)["f1"] == 1.0
    metrics = binary_metrics(*_target_score([0.7], [0.7]), SPECS, threshold=0.7)
    assert metrics["sensitivity_at_threshold"] == 1.0
    assert metrics["specificity_at_threshold"] == 0.0  # the negative is called too


def test_sensitivity_and_specificity_at_the_threshold_are_sklearns() -> None:
    # protocol §6; at 0.6: positives 0.92, 0.97, 0.99 and negatives from 0.65 up
    target, score = _target_score(POS, NEG)
    metrics = binary_metrics(target, score, SPECS, threshold=0.6)
    called = score >= np.float32(0.6)
    assert metrics["sensitivity_at_threshold"] == recall_score(target, called) == 3 / 4
    assert metrics["specificity_at_threshold"] == 6 / 10
    assert metrics["specificity_at_threshold"] == recall_score(1 - target, ~called)


def test_pooled_tiles_are_called_at_the_threshold_of_their_own_fold() -> None:
    fold_a = _graded([(1, 1.0, 0.0, 0.6), (0, 0.0, 0.0, 0.4)]).assign(threshold=0.5)
    fold_b = _graded([(1, 1.0, 0.0, 0.8), (0, 0.0, 0.0, 0.7)]).assign(threshold=0.75)
    pooled = grade_metrics(
        pd.concat([fold_a, fold_b]),
        {"LG": ["lowgrade_dysplasia"]},
        SPECS,
        min_coverage=0.0,
    )
    assert pooled.loc["LG", "f1"] == 1.0  # one threshold for both would miss a tile
    assert pooled.loc["LG", "sensitivity_at_threshold"] == 1.0
    assert pooled.loc["LG", "specificity_at_threshold"] == 1.0


def test_a_set_without_a_threshold_has_no_f1_and_no_baseline() -> None:
    for pos in (POS, []):  # also when one class is missing
        metrics = binary_metrics(*_target_score(pos, NEG), SPECS, threshold=None)
        assert not {
            "f1",
            "f1_all_dysplasia",
            "sensitivity_at_threshold",
            "specificity_at_threshold",
        } & set(metrics)


def test_the_threshold_has_no_default() -> None:
    parameter = inspect.signature(binary_metrics).parameters["threshold"]
    assert parameter.default is inspect.Parameter.empty
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY


def test_f1_and_its_baseline_are_never_averaged_across_folds() -> None:
    per_fold = pd.DataFrame(
        [binary_metrics(*_target_score(POS, NEG), SPECS, threshold=0.6)] * 2,
        index=[0, 1],
    )
    assert not {"f1", "f1_all_dysplasia"} & set(fold_summary(per_fold).columns)


def test_slide_metrics_have_no_f1_at_all() -> None:
    # protocol §7: AUROC and sensitivity at a fixed specificity, no F1
    scores = _scores({"p": (0.9,) * 4, "s1": (0.1,) * 4, "s2": (0.2,) * 4})
    classes = pd.Series({"p": "positive", "s1": "safe", "s2": "safe"})
    metrics = slide_metrics(scores, classes, SPECS)
    assert not {"f1", "f1_all_dysplasia"} & set(metrics.columns)


def _tile_row(
    n_pos: int, n_neg: int, auprc: float, f1: float = 0.9
) -> dict[str, float | int | str]:
    """The tile metrics of a fold: its counts are real, AUPRC and F1 are set."""
    target = np.array([1] * n_pos + [0] * n_neg)
    metrics = binary_metrics(
        target, np.ones(len(target), "float32"), SPECS, threshold=0.5
    )
    return metrics | {"auprc": auprc, "f1": f1}


def _baselines(
    folds: list[dict[str, float | int | str]], low: float = 0.6, within_low: float = 0.6
) -> pd.DataFrame:
    aurocs = pd.DataFrame(
        {"estimate": [0.8, 0.7], "low": [low, within_low]},
        index=["tile/auroc", "within_slide/normal/auroc"],
    )
    table = constant_baselines(pd.DataFrame(folds), aurocs)
    return table.set_index(["metric", "fold"])


@pytest.mark.parametrize(
    ("n_pos", "n_neg", "majority"),
    [(7, 3, "dysplasia"), (3, 7, "normal"), (5, 5, "tie")],
)
def test_the_constant_baselines_are_what_constant_scores_get(
    n_pos: int, n_neg: int, majority: str
) -> None:
    target = np.array([1] * n_pos + [0] * n_neg)
    dysplasia, normal = (
        binary_metrics(target, np.full(10, c, "float32"), SPECS, threshold=0.5)
        for c in (1.0, 0.0)
    )
    table = _baselines([_tile_row(n_pos, n_neg, auprc=0.95)])
    auroc, auprc = table.loc[("tile/auroc", "mean")], table.loc[("tile/auprc", 0)]
    f1 = table.loc[("tile/f1", 0)]
    for constant in (dysplasia, normal):  # one opponent on AUROC and AUPRC
        assert auroc["all_dysplasia"] == auroc["majority"] == constant["auroc"]
        assert auprc["all_dysplasia"] == auprc["majority"] == constant["auprc"]
    assert f1["all_dysplasia"] == pytest.approx(dysplasia["f1"], abs=1e-15)
    assert f1["majority_class"] == auprc["majority_class"] == majority
    expected = {"dysplasia": dysplasia["f1"], "normal": normal["f1"], "tie": np.nan}
    assert f1["majority"] == pytest.approx(expected[majority], abs=1e-15, nan_ok=True)


def test_the_auroc_beats_a_constant_only_by_its_lower_bound_above_a_half() -> None:
    folds = [_tile_row(6, 4, auprc=0.9)]
    for low, beats in ((0.501, True), (0.5, False), (0.499, False)):
        row = _baselines(folds, low=low).loc[("tile/auroc", "mean")]
        assert row["value"] == 0.8 and row["ci_low"] == low
        assert row["beats"] is beats and row["decides"]


def test_the_auprc_of_every_fold_is_held_against_its_own_prevalence() -> None:
    # 0.65 beats the prevalence 0.6 of fold 0, not the 0.7 of fold 1; fold 2 ties
    folds = [_tile_row(6, 4, 0.65), _tile_row(7, 3, 0.65), _tile_row(6, 4, 0.6)]
    rows = _baselines(folds).loc["tile/auprc"]
    assert rows["all_dysplasia"].tolist() == [0.6, 0.7, 0.6]
    assert rows["beats"].tolist() == [True, False, False]
    assert rows["decides"].all()


def test_f1_and_the_within_slide_auroc_are_reported_and_never_decide() -> None:
    table = _baselines([_tile_row(7, 3, auprc=0.9, f1=0.1)], within_low=0.4)
    assert table.loc[("tile/f1", 0), "value"] == 0.1
    assert table.loc[("tile/f1", 0), "beats"] is None
    assert table.loc[("within_slide/normal/auroc", "mean"), "beats"] is False
    decides = table.index[table["decides"].astype(bool)]
    assert decides.tolist() == [("tile/auroc", "mean"), ("tile/auprc", 0)]


def test_a_value_that_cannot_be_computed_beats_nothing_and_is_no_error() -> None:
    one_class = binary_metrics(np.ones(3), np.ones(3, "float32"), SPECS, threshold=0.5)
    empty = binary_metrics(np.ones(0), np.ones(0, "float32"), SPECS, threshold=0.5)
    table = _baselines([one_class, empty], low=np.nan)
    assert table.loc[("tile/auroc", "mean"), "beats"] is None
    assert table.loc["tile/auprc", "beats"].tolist() == [None, None]
    assert table.loc["tile/auprc", "majority_class"].tolist() == ["dysplasia", ""]


@pytest.mark.parametrize(
    ("low", "auprcs", "f1", "within_low", "expected"),
    [
        (0.6, (0.9, 0.9), 0.9, 0.6, (1, 1, 2, 2)),
        (0.5, (0.9, 0.9), 0.9, 0.6, (0, 0, 2, 2)),  # the AUROC alone fails
        (0.6, (0.9, 0.5), 0.9, 0.6, (0, 1, 1, 2)),  # one fold's AUPRC alone fails
        (0.6, (0.9, 0.9), 0.1, 0.4, (1, 1, 2, 2)),  # F1 and within-slide: no say
        (np.nan, (0.9, 0.9), 0.9, 0.6, (0, 0, 2, 2)),
        (0.6, (0.9, np.nan), 0.9, 0.6, (0, 1, 1, 1)),
    ],
)
def test_the_model_passes_only_if_every_deciding_row_beats_its_baseline(
    low: float,
    auprcs: tuple[float, float],
    f1: float,
    within_low: float,
    expected: tuple[int, int, int, int],
) -> None:
    folds = [_tile_row(6, 4, auprc, f1) for auprc in auprcs]
    table = _baselines(folds, low=low, within_low=within_low).reset_index()
    keys = ("passed", "tile_auroc_beats", "n_folds_auprc_above_prevalence", "n_folds")
    assert beats_baselines(table) == dict(zip(keys, expected, strict=True))
