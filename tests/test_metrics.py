"""Tile metrics and slide classes -- synthetic data only."""

import inspect

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from postprocessing.metrics import (
    binary_metrics,
    fold_summary,
    slide_classes,
    tile_metrics,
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
    metrics = binary_metrics(target, score, SPECS)
    assert metrics["auroc"] == roc_auc_score(target, score)
    assert metrics["auprc"] == average_precision_score(target, score)
    assert metrics["prevalence"] == 4 / 14
    assert (metrics["n_pos"], metrics["n_neg"]) == (4, 10)
    assert metrics["score_dtype"] == "float32"


def test_sensitivity_at_a_specificity_takes_the_lowest_threshold_that_keeps_it() -> (
    None
):
    metrics = binary_metrics(*_target_score(POS, NEG), SPECS)
    # 0.92: one false positive of ten negatives, specificity exactly 0.9
    assert metrics["sensitivity_at_spec_0.9"] == 0.75
    assert metrics["threshold_at_spec_0.9"] == np.float32(0.92)
    # 0.95 allows no false positive: 0.97
    assert metrics["sensitivity_at_spec_0.95"] == 0.5
    assert metrics["threshold_at_spec_0.95"] == np.float32(0.97)


def test_the_threshold_at_a_specificity_keeps_the_dtype_of_the_scores() -> None:
    metrics = binary_metrics(*_target_score(POS, NEG), SPECS)
    threshold = metrics["threshold_at_spec_0.9"]
    assert isinstance(threshold, np.float32)


def test_tied_scores_are_never_split_by_a_threshold() -> None:
    # a positive tied with a negative at 0.9: both are above it or neither
    metrics = binary_metrics(*_target_score([0.9], [0.9] + [0.1] * 9), SPECS)
    assert metrics["sensitivity_at_spec_0.9"] == 1.0
    assert metrics["sensitivity_at_spec_0.95"] == 0.0


def test_no_threshold_reaching_the_specificity_gives_zero_sensitivity() -> None:
    metrics = binary_metrics(*_target_score([0.9], [0.9, 0.9] + [0.1] * 8), SPECS)
    assert metrics["sensitivity_at_spec_0.9"] == 0.0
    assert np.isnan(metrics["threshold_at_spec_0.9"])


def test_the_specificity_has_no_default() -> None:
    parameter = inspect.signature(binary_metrics).parameters["specificities"]
    assert parameter.default is inspect.Parameter.empty
    with pytest.raises(ValueError, match="at least one specificity"):
        binary_metrics(*_target_score(POS, NEG), ())


def test_a_set_with_one_class_only_is_refused() -> None:
    with pytest.raises(ValueError, match="0 pos, 3 neg"):
        binary_metrics(*_target_score([], [0.1, 0.2, 0.3]), SPECS)


def test_a_target_other_than_one_or_zero_is_refused() -> None:
    target, score = _target_score(POS, NEG)
    target[0] = -1
    with pytest.raises(ValueError, match=r"1 or 0, got \[-1\]"):
        binary_metrics(target, score, SPECS)


def _joined(rows: list[tuple[str, int, float]]) -> pd.DataFrame:
    joined = pd.DataFrame(rows, columns=["slide", "label", "prediction"])
    return joined.astype({"prediction": "float32"})


def test_tile_metrics_score_the_labelled_tiles_and_count_the_excluded() -> None:
    labelled = [("a", 1, 0.8), ("a", 0, 0.3), ("b", 0, 0.6), ("b", 1, 0.4)]
    excluded = [("a", -1, 0.99), ("b", -1, 0.01)]
    metrics = tile_metrics(_joined(labelled + excluded), SPECS)
    assert metrics == binary_metrics(
        np.array([1, 0, 0, 1]),
        np.array([0.8, 0.3, 0.6, 0.4], dtype="float32"),
        SPECS,
    ) | {"n_excluded": 2}


def test_every_slide_gets_one_class_and_unlabelled_slides_never_count() -> None:
    slides = pd.DataFrame(
        {
            "id": [f"id{n}" for n in "abcdef"],
            "path": [f"/d/{n}.mrxs" for n in "abcdef"],
            "category": ["adenoma", "negative", "adenoma", "negative", "negative", "x"],
        }
    )
    joined = _joined(
        [
            ("a", 1, 0.9),  # LG/HG tile -> positive
            ("a", 0, 0.1),
            ("b", 0, 0.2),  # safe category, labelled -> safe
            ("c", 0, 0.3),  # not a safe category -> other
            ("d", -1, 0.8),  # safe category, nothing labelled -> unlabelled
            ("e", 1, 0.7),  # positive wins over the safe category
        ]
    )
    # f: in the slide table, no tiles -> unlabelled
    classes = slide_classes(joined, slides, ["negative", "non_neoplastic_lesion"])
    assert classes.to_dict() == {
        "a": "positive",
        "b": "safe",
        "c": "other",
        "d": "unlabelled",
        "e": "positive",
        "f": "unlabelled",
    }


def test_only_auroc_is_averaged_across_folds() -> None:
    per_fold = pd.DataFrame(
        {
            "auroc": [0.8, 0.9, 0.7],
            "auprc": [0.5, 0.6, 0.7],
            "prevalence": [0.3, 0.4, 0.5],
        }
    )
    summary = fold_summary(per_fold)
    assert summary.columns.tolist() == ["auroc"]
    assert summary.loc["mean", "auroc"] == pytest.approx(0.8)
    # sd with ddof=1, as B-E (np.nanstd(v, ddof=1))
    assert summary.loc["std", "auroc"] == pytest.approx(0.1)
