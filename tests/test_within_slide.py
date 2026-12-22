"""Within-slide metrics (protocol §4) -- synthetic data only."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from postprocessing.bootstrap import repeat_slides
from postprocessing.metrics import fold_summary
from postprocessing.within_slide import median_auroc, pooled_metrics, slide_aurocs


CLASSES = pd.Series(
    {
        "p1": "positive",
        "p2": "positive",
        "p3": "positive",
        "s1": "safe",
        "x1": "excluded",
    }
)
D, N, O = "dysplasia", "normal", "other"  # label 1; normal; -1 and not normal


def _joined(slides: dict[str, list[tuple[str, float]]]) -> pd.DataFrame:
    rows = [
        {
            "slide": slide,
            "label": {D: 1, N: -1, O: -1}[kind],
            "normal": kind == N,
            "prediction": score,
            "threshold": 0.5,
        }
        for slide, tiles in slides.items()
        for kind, score in tiles
    ]
    return pd.DataFrame(rows)


JOINED = _joined(
    {
        "p1": [(D, 0.9), (D, 0.4), (N, 0.6), (N, 0.1), (O, 0.99)],
        "p2": [(D, 0.2), (D, 0.3)],  # no normal tile: adds no dysplasia
        "p3": [(D, 0.8), (N, 0.7), (N, 0.2), (N, 0.3)],
        "s1": [(N, 0.95), (N, 0.9)],  # safe: the shortcut test, not here
        "x1": [(D, 0.1), (N, 0.99)],  # excluded: never
    }
)


def test_only_positive_slides_with_normal_tiles_count() -> None:
    metrics = pooled_metrics(JOINED, "normal", CLASSES)
    target = [1, 1, 0, 0, 1, 0, 0, 0]
    score = [0.9, 0.4, 0.6, 0.1, 0.8, 0.7, 0.2, 0.3]
    assert metrics == {
        "n_slides": 2,
        "n_pos": 3,
        "n_neg": 5,
        "prevalence": 3 / 8,
        "auroc": roc_auc_score(target, score),
        "auprc": average_precision_score(target, score),
        "specificity_at_threshold": 3 / 5,  # 0.6 and 0.7 are called
    }


def test_specificity_uses_each_fold_threshold_in_the_score_dtype() -> None:
    tiles = _joined({"p1": [(D, 0.9), (N, 0.7), (N, 0.7), (N, 0.4)]})
    tiles["prediction"] = tiles["prediction"].astype(np.float32)
    tiles["threshold"] = [0.5, 0.7, 0.8, 0.3]
    metrics = pooled_metrics(tiles, "normal", CLASSES)
    # float32(0.7) < 0.7, but the threshold is cast too, so it is called
    assert metrics["specificity_at_threshold"] == 1 / 3


def test_a_set_without_both_classes_gives_nan_not_an_error() -> None:
    only_dysplasia = _joined({"p2": [(D, 0.2)]})
    metrics = pooled_metrics(only_dysplasia, "normal", CLASSES)
    assert metrics["n_slides"] == metrics["n_pos"] == metrics["n_neg"] == 0
    assert np.isnan([metrics[k] for k in ("auroc", "auprc", "prevalence")]).all()
    assert np.isnan(metrics["specificity_at_threshold"])
    only_normal = _joined({"p1": [(N, 0.2)]})
    metrics = pooled_metrics(only_normal, "normal", CLASSES)
    assert (
        metrics["n_pos"],
        metrics["n_neg"],
        metrics["specificity_at_threshold"],
    ) == (
        0,
        1,
        1.0,
    )
    # sklearn would give AUPRC 0.0 here, not NaN
    assert np.isnan(metrics["auroc"]) and np.isnan(metrics["auprc"])


def test_every_positive_slide_is_listed_with_why_it_is_left_out() -> None:
    table = slide_aurocs(JOINED, "normal", CLASSES, min_tiles=2)
    assert table.index.tolist() == ["p1", "p2", "p3"]
    assert table[["n_pos", "n_neg", "in_median", "left_out"]].to_dict("index") == {
        "p1": {"n_pos": 2, "n_neg": 2, "in_median": True, "left_out": ""},
        "p2": {
            "n_pos": 2,
            "n_neg": 0,
            "in_median": False,
            "left_out": "fewer than 2 normal tiles",
        },
        "p3": {
            "n_pos": 1,
            "n_neg": 3,
            "in_median": False,
            "left_out": "fewer than 2 dysplasia tiles",
        },
    }
    assert table.loc["p1", "auroc"] == roc_auc_score([1, 1, 0, 0], [0.9, 0.4, 0.6, 0.1])
    assert table.loc["p3", "auroc"] == 1.0  # computed, only not in the median
    assert np.isnan(table.loc["p2", "auroc"])
    both = slide_aurocs(JOINED, "normal", CLASSES, min_tiles=4)
    assert both.loc["p1", "left_out"] == (
        "fewer than 4 dysplasia tiles; fewer than 4 normal tiles"
    )


def test_the_median_weights_each_slide_by_its_draws() -> None:
    aurocs = pd.DataFrame(
        {
            "auroc": [0.6, 0.7, 0.9, 0.1],
            "in_median": [True, True, True, False],
        },
        index=pd.Index(["a", "b", "c", "d"], name="slide"),
    )
    assert median_auroc(aurocs) == {"auroc_slide_median": 0.7, "n_slides_in_median": 3}
    # a twice, b missing (not drawn), c once, d is out whatever its draws
    drawn = median_auroc(aurocs, pd.Series({"a": 2, "c": 1, "d": 5}))
    assert drawn == {"auroc_slide_median": 0.6, "n_slides_in_median": 2}
    assert median_auroc(aurocs, {"d": 3}) == {
        "auroc_slide_median": pytest.approx(np.nan, nan_ok=True),
        "n_slides_in_median": 0,
    }


def test_a_slide_drawn_twice_does_not_pass_the_tile_limit() -> None:
    tiles = _joined({"p1": [(D, 0.9), (N, 0.1)]})
    counts = pd.Series({"p1": 2})
    once = slide_aurocs(tiles, "normal", CLASSES, min_tiles=2)
    assert np.isnan(median_auroc(once, counts)["auroc_slide_median"])
    # the trap the module avoids: on repeated tiles it would pass with 2 + 2
    repeated = slide_aurocs(
        repeat_slides(tiles, counts), "normal", CLASSES, min_tiles=2
    )
    assert repeated.loc["p1", "in_median"]


def test_no_positive_slide_gives_an_empty_table_and_no_median() -> None:
    table = slide_aurocs(JOINED, "normal", pd.Series(dtype=str), min_tiles=2)
    assert table.empty
    assert list(table) == ["n_pos", "n_neg", "auroc", "in_median", "left_out"]
    assert table["in_median"].dtype == bool
    assert median_auroc(table)["n_slides_in_median"] == 0


def test_the_median_and_the_specificity_may_be_averaged_over_folds() -> None:
    per_fold = pd.DataFrame(
        {
            "auroc": [0.8, 0.9],
            "auprc": [0.5, 0.7],
            "specificity_at_threshold": [0.6, 0.8],
            "auroc_slide_median": [0.7, 0.9],
            "n_pos": [3, 4],
            "n_neg": [5, 6],
        },
        index=pd.Index([0, 1], name="fold"),
    )
    summary = fold_summary(per_fold)
    assert "auprc" not in summary
    assert summary.loc["mean", "specificity_at_threshold"] == pytest.approx(0.7)
    assert summary.loc["mean", "auroc_slide_median"] == pytest.approx(0.8)
