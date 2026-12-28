"""Which metric may be averaged over folds, pinned name by name -- synthetic data only.

``AVERAGEABLE_PREFIXES`` decides by the start of a name, so a new metric
whose name happens to start like an averageable one would be averaged
silently. This test lists every metric the evaluation stage produces and
says for each whether it may be averaged. A new metric fails it until
someone decides. ``test_evaluate`` holds every table, bootstrap key and
averaged MLflow metric of a real run against the same lists, so a name the
stage makes up itself fails too.
"""

import re

import numpy as np
import pandas as pd

from postprocessing.aggregations import slide_scores
from postprocessing.breakdowns import group_rates, slide_rates
from postprocessing.metrics import (
    AVERAGEABLE_PREFIXES,
    binary_metrics,
    grade_metrics,
    slide_metrics,
    tile_metrics,
)
from postprocessing.within_slide import median_auroc, pooled_metrics, slide_aurocs


#: every metric of the stage: True if it may be averaged over folds
AVERAGEABLE = {
    # prevalence-free
    "auroc": True,
    "sensitivity_at_spec_<s>": True,
    "sensitivity_at_threshold": True,
    "specificity_at_threshold": True,
    "auroc_slide_median": True,
    "fraction_above_threshold": True,
    # depend on the prevalence (protocol §6)
    "auprc": False,
    "prevalence": False,
    "f1": False,
    "f1_all_dysplasia": False,
    # belong to their fold and its dtype
    "threshold_at_spec_<s>": False,
    "score_dtype": False,
    "prediction_dtype": False,
    # the fold models' scores are on no common scale
    "median_score": False,
    # counts and flags
    "n_pos": False,
    "n_neg": False,
    "n_excluded": False,
    "n_dropped": False,
    "n_slides": False,
    "n_slides_in_median": False,
    "n_tiles": False,
    "in_median": False,
    "left_out": False,
    # slide scores: per slide, never a fold metric
    "slide": False,
    "mean_all": False,
    "top1pct_mean": False,
    "frac_above_thr": False,
    "max": False,
}


#: the columns the stage writes that are no metric: names, bookkeeping, and
#: the one count the stage computes itself; none of them is ever averaged
STAGE_COLUMNS = {
    *("Unnamed: 0", "Unnamed: 1", "fold", "definition", "group", "category"),
    *("tissue", "grade", "aggregation", "slide_class", "rule"),
    *("topic", "note", "uri", "file", "sha256", "threshold", "applied", "dtype"),
    *("estimate", "low", "high", "n_valid", "n_resamples"),
    *("n_positive", "n_safe", "n_other", "n_unlabelled"),
    "n_tiles_in_several_grades",
    *("metric", "value", "ci_low", "all_dysplasia", "majority", "majority_class"),
    *("beats", "decides"),
}
#: MLflow names that show a metric under another name
ALIASES = {"auroc_vs_safe_negatives": "auroc"}


def canonical(key: str) -> str:
    """``key`` with its specificity replaced by ``<s>``, as AVERAGEABLE spells it."""
    return re.sub(r"_at_spec_.+$", "_at_spec_<s>", key)


def _joined() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "slide": ["p", "p", "p", "s", "s"],
            "label": [1, 1, -1, 0, 0],
            "reason": ["", "", "unlabelled", "", ""],
            "normal": [False, False, True, False, False],
            "lowgrade_dysplasia": [1.0, 0.0, 0.0, 0.0, 0.0],
            "highgrade_dysplasia": [0.0, 1.0, 0.0, 0.0, 0.0],
            "prediction": [0.9, 0.8, 0.3, 0.2, 0.6],
            "threshold": 0.5,
        }
    )


def _produced() -> set[str]:
    joined = _joined()
    classes = pd.Series({"p": "positive", "s": "safe"})
    scores = slide_scores(joined, ["p", "s"], 0.5, include_excluded=False)
    grades = {"LG": ["lowgrade_dysplasia"], "HG": ["highgrade_dysplasia"]}
    aurocs = slide_aurocs(joined, "normal", classes, min_tiles=1)
    keys = [
        binary_metrics(np.array([1, 0]), np.array([0.9, 0.1]), [0.9], threshold=0.5),
        tile_metrics(joined, [0.9]),
        pooled_metrics(joined, "normal", classes),
        median_auroc(aurocs),
        *grade_metrics(joined, grades, [0.9], min_coverage=0.0)
        .to_dict("index")
        .values(),
        *slide_metrics(scores, classes, [0.9]).to_dict("index").values(),
        dict.fromkeys(aurocs),
        dict.fromkeys(scores),
        dict.fromkeys(group_rates(joined, joined[["normal"]])),
        dict.fromkeys(slide_rates(joined, joined[["normal"]])),
    ]
    return {canonical(key) for metrics in keys for key in metrics}


def test_every_metric_of_the_stage_has_a_decision() -> None:
    produced = _produced()
    assert produced - AVERAGEABLE.keys() == set(), "new metric: may it be averaged?"
    assert AVERAGEABLE.keys() - produced == set(), "metric gone: drop it here too"


def test_the_prefixes_average_exactly_the_metrics_decided_so() -> None:
    wrong = {
        key: expected
        for key, expected in AVERAGEABLE.items()
        if key.startswith(AVERAGEABLE_PREFIXES) != expected
    }
    assert wrong == {}


def test_no_stage_column_is_a_metric_or_averaged() -> None:
    assert STAGE_COLUMNS & AVERAGEABLE.keys() == set()
    assert {c for c in STAGE_COLUMNS if c.startswith(AVERAGEABLE_PREFIXES)} == set()
