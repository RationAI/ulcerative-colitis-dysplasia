"""Tile and slide metrics, and the slide classes, as in runs B-E.

Tile metrics read the labelled tiles only (``label`` 1 or 0). AUPRC depends
on the prevalence, so every AUPRC carries the prevalence of its own set and
is never averaged across folds; AUROC and the sensitivity at a specificity
are prevalence-free and may be (``fold_summary``).

F1 is not a main metric (protocol §6): predicting every tile as dysplasia
already scores ``2p / (1 + p)``, high at the prevalences here. So F1 comes
only with that baseline, ``f1_all_dysplasia``, computed from the prevalence
of the same set, never copied from elsewhere (the protocol's 0.794 is from
the old labels, p = 0.659). Like AUPRC, it depends on the prevalence and is
never averaged across folds. Tiles carry the threshold of their fold in a
``threshold`` column, so a set pooled across folds applies each fold's own.
At the same threshold come the sensitivity and the specificity (§6); both
are prevalence-free, so they may be averaged across folds, each fold at its
own threshold.

Per grade (``grade_metrics``; the user's judgement, not the protocol): a
positive tile is in the positive set of every grade whose coverage passes
the positive label rule, so a tile with LG and HG is in both. The negatives are the same label-0 tiles for
every grade, so the AUROCs compare. A positive tile without coverage of the
evaluated grade is neither positive nor negative: it drops out of that
evaluation. A set without one of the classes (e.g. a fold without HG) gives
NaN metrics, not an error.

Slides fall into one class each, in this order:

- ``excluded``: excluded by the label config (``exclude.slides`` and the
  excluded polyp types), read from ``reason == "excluded_slide"`` or from
  the list of excluded slides (a slide without tiles), never from
  ``label == -1``. B-E put them in ``other``.
- ``unlabelled``: no tile labelled 0 or 1 (e.g. 096, 144, 153, 165), a
  property of the data. They get slide scores (``slide_scores`` counts every
  tile) but never enter the main slide metrics; both classes are reported on
  their own.
- ``positive``: a tile labelled 1 (LG/HG), as B-E's ``has_lghg``;
- ``safe``: a category of the safe groups (``negative.categories``);
- ``other``: everything else, left out of the slide metrics as in B-E.
"""

from collections.abc import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from ml.data.datasets.labels import NEGATIVE, POSITIVE
from postprocessing.aggregations import SCORES
from postprocessing.predictions import slide_names
from postprocessing.roc import roc_counts


#: the ``reason`` of every tile of a slide excluded by the label config
EXCLUDED_SLIDE = "excluded_slide"
#: the metrics that may be averaged across folds (prevalence-free); never a
#: threshold, which belongs to its fold and dtype; ``auroc`` also covers the
#: median per-slide AUROC of ``within_slide``. A group's fraction above the
#: threshold may be averaged, as each fold applies its own threshold; its
#: median score may not, as the fold models' scores are on no common scale.
#: tests/test_averageable.py pins every metric by name.
AVERAGEABLE_PREFIXES = (
    "auroc",
    "sensitivity_at_spec_",
    "sensitivity_at_threshold",
    "specificity_at_threshold",
    "fraction_above_threshold",
)


def binary_metrics(
    target: np.ndarray,
    score: np.ndarray,
    specificities: Sequence[float],
    *,
    threshold: float | np.ndarray | None,
) -> dict[str, float | int | str]:
    """AUROC, AUPRC, sensitivity at each specificity; at the threshold F1 and more.

    ``target`` is 1/0 and ``score`` the stored probabilities. The sensitivity
    at specificity ``s`` is the highest one over the thresholds ``t`` (tile
    values, ``score >= t``) whose specificity is at least ``s``; that ``t``
    is reported in the dtype of ``score``, which is reported too. The
    specificity has no default: the protocol leaves its value open. With one
    class missing every metric is NaN, as it cannot be computed.

    F1, ``sensitivity_at_threshold`` and ``specificity_at_threshold`` are at
    ``score >= threshold``, the threshold cast to the dtype of ``score``;
    ``threshold`` is one value or one per sample. Next to F1 always
    ``f1_all_dysplasia`` = ``2p / (1 + p)`` (module docstring). With
    ``threshold=None`` none of them is computed: the set has no F1 at all.

    Raises:
        ValueError: If ``target`` is not 1/0 only or no specificity is asked for.
    """
    target = np.asarray(target)
    score = np.asarray(score)
    other = set(np.unique(target).tolist()) - {0, 1}
    if other:
        raise ValueError(f"target must be 1 or 0, got {sorted(other)}")
    if not specificities:
        raise ValueError("ask for at least one specificity")
    n_pos = int((target == 1).sum())
    n_neg = int((target == 0).sum())
    prevalence = n_pos / (n_pos + n_neg) if n_pos + n_neg else np.nan
    metrics: dict[str, float | int | str] = {
        "n_pos": n_pos,
        "n_neg": n_neg,
        "prevalence": prevalence,
        "score_dtype": str(score.dtype),
    }
    if threshold is not None:
        metrics["f1_all_dysplasia"] = 2 * prevalence / (1 + prevalence)
    keys = [f"{s:g}" for s in specificities]
    if not n_pos or not n_neg:
        return metrics | dict.fromkeys(
            [
                "auroc",
                "auprc",
                *(
                    ["f1", "sensitivity_at_threshold", "specificity_at_threshold"]
                    if threshold is not None
                    else []
                ),
                *(
                    f"{m}_at_spec_{k}"
                    for k in keys
                    for m in ("sensitivity", "threshold")
                ),
            ],
            np.nan,
        )
    metrics["auroc"] = float(roc_auc_score(target, score))
    metrics["auprc"] = float(average_precision_score(target, score))
    if threshold is not None:
        called = score >= np.asarray(threshold, dtype=score.dtype)
        hits = int((called & (target == 1)).sum())
        # 2tp / (2tp + fp + fn), and 2tp + fp + fn = called + n_pos
        metrics["f1"] = 2 * hits / (int(called.sum()) + n_pos)
        metrics["sensitivity_at_threshold"] = hits / n_pos
        metrics["specificity_at_threshold"] = (
            int((~called & (target == 0)).sum()) / n_neg
        )
    thresholds, true_pos, false_pos = roc_counts(target, score)
    true_neg = n_neg - false_pos
    for s, key in zip(specificities, keys, strict=True):
        # one correctly rounded division of counts, not 1 - fpr (two roundings)
        allowed = np.flatnonzero(true_neg / n_neg >= s)
        if len(allowed):
            best = allowed[-1]  # lowest allowed threshold, highest sensitivity
            metrics[f"sensitivity_at_spec_{key}"] = true_pos[best] / n_pos
            metrics[f"threshold_at_spec_{key}"] = thresholds[best]
        else:
            metrics[f"sensitivity_at_spec_{key}"] = 0.0
            metrics[f"threshold_at_spec_{key}"] = np.nan
    return metrics


def tile_metrics(
    joined: pd.DataFrame, specificities: Sequence[float]
) -> dict[str, float | int | str]:
    """``binary_metrics`` of the labelled tiles of ``joined``, plus ``n_excluded``.

    ``joined`` is the output of ``join_predictions`` with the fold's
    ``threshold`` on every tile; tiles labelled -1 are counted but never scored.
    """
    labelled = joined[joined["label"].isin([POSITIVE, NEGATIVE])]
    metrics = binary_metrics(
        labelled["label"].to_numpy(),
        labelled["prediction"].to_numpy(),
        specificities,
        threshold=labelled["threshold"].to_numpy(),
    )
    return metrics | {"n_excluded": len(joined) - len(labelled)}


def _has_grade(
    joined: pd.DataFrame, columns: Sequence[str], min_coverage: float
) -> pd.DataFrame:
    """Per column, whether a tile's coverage passes the positive label rule."""
    coverage = joined[list(columns)]
    return (coverage > 0) & (coverage >= min_coverage)


def grade_metrics(
    joined: pd.DataFrame,
    grades: Mapping[str, Sequence[str]],
    specificities: Sequence[float],
    *,
    min_coverage: float,
) -> pd.DataFrame:
    """``binary_metrics`` per grade (module docstring), one row per grade.

    ``grades`` maps a name to its coverage columns, e.g. ``{"LG":
    ["lowgrade_dysplasia"], "HG": ["highgrade_dysplasia"], "LG+HG": [both]}``.
    A positive tile is in grade ``g`` when its coverage of ``g`` passes the
    rule that labelled it, ``> 0`` and ``>= min_coverage`` (pass
    ``positive.min_coverage`` of the label config), so the LG metrics never
    measure a tile that is positive for its HG. ``n_dropped`` counts the
    positive tiles left out of a grade. Pooled across folds: pass the folds'
    tiles concatenated, each with its fold's ``threshold``.
    """
    positive = joined["label"] == POSITIVE
    negative = joined["label"] == NEGATIVE
    rows = {}
    for name, columns in grades.items():
        in_grade = positive & _has_grade(joined, columns, min_coverage).any(axis=1)
        tiles = joined[in_grade | negative]
        rows[name] = binary_metrics(
            (tiles["label"] == POSITIVE).astype(int).to_numpy(),
            tiles["prediction"].to_numpy(),
            specificities,
            threshold=tiles["threshold"].to_numpy(),
        ) | {"n_dropped": int((positive & ~in_grade).sum())}
    return pd.DataFrame.from_dict(rows, orient="index")


def tiles_in_several_grades(
    joined: pd.DataFrame, columns: Sequence[str], *, min_coverage: float
) -> int:
    """How many positive tiles are in more than one grade of ``columns``."""
    positive = joined["label"] == POSITIVE
    several = _has_grade(joined, columns, min_coverage).sum(axis=1) > 1
    return int((positive & several).sum())


def slide_classes(
    joined: pd.DataFrame,
    slides: pd.DataFrame,
    safe_categories: Iterable[str],
    excluded_slides: Iterable[str],
) -> pd.Series:
    """The class of every slide of ``slides`` (module docstring), by slide name.

    ``joined`` holds ``slide``, ``label`` and ``reason``; ``slides`` is the
    slide table (``id``, ``path``, ``category``). ``safe_categories`` is
    ``negative.categories`` of the label config and ``excluded_slides`` the
    names of the slides it excludes (``exclude.slides`` and the slides of
    the excluded polyp types). A slide is excluded when its tiles say so
    (``reason``) or when it is in ``excluded_slides``, so an excluded slide
    without a single tile is still excluded, not unlabelled.
    """
    names = pd.Index(slide_names(slides), name="slide")
    tiles = joined.groupby("slide")

    def any_tile(column: str, values: Iterable[object]) -> pd.Series:
        found = tiles[column].agg(lambda x: x.isin(list(values)).any())
        return found.reindex(names, fill_value=False).astype(bool)

    excluded = any_tile("reason", [EXCLUDED_SLIDE]) | names.isin(list(excluded_slides))
    labelled = any_tile("label", [POSITIVE, NEGATIVE])
    positive = any_tile("label", [POSITIVE])
    safe = slides["category"].isin(list(safe_categories)).to_numpy()
    classes = np.select(
        [excluded, ~labelled, positive, safe],
        ["excluded", "unlabelled", "positive", "safe"],
        default="other",
    )
    return pd.Series(classes, index=names, name="slide_class")


def slide_metrics(
    scores: pd.DataFrame, classes: pd.Series, specificities: Sequence[float]
) -> pd.DataFrame:
    """``binary_metrics`` of positive vs safe slides, one row per aggregation.

    ``scores`` is the output of ``slide_scores``, ``classes`` that of
    ``slide_classes``. Every other class stays out. There is no F1 here:
    protocol §7 asks for AUROC and the sensitivity at a fixed specificity at
    the slide level, not F1, and no slide threshold is chosen.

    Raises:
        ValueError: If a positive or safe slide has no class or no score.
    """
    by_slide = scores.set_index("slide")
    missing = sorted(set(by_slide.index) - set(classes.index))
    if missing:
        raise ValueError(f"slides without a class: {missing}")
    main = by_slide[classes.reindex(by_slide.index).isin(["positive", "safe"])]
    unscored = sorted(main.index[main[list(SCORES)].isna().any(axis=1)])
    if unscored:
        raise ValueError(f"positive or safe slides without a score: {unscored}")
    target = (classes.reindex(main.index) == "positive").astype(int).to_numpy()
    rows = {
        name: binary_metrics(
            target, main[name].to_numpy(), specificities, threshold=None
        )
        for name in SCORES
    }
    return pd.DataFrame.from_dict(rows, orient="index")


def fold_summary(per_fold: pd.DataFrame) -> pd.DataFrame:
    """The prevalence-free metrics of each fold, their mean and sd, and n.

    ``per_fold`` has one row per fold (its index names the fold). The result
    keeps the averageable columns (``AVERAGEABLE_PREFIXES``) and
    ``n_pos``/``n_neg`` of every fold, and adds four rows for the averageable
    ones: ``mean`` and ``std`` (ddof=1, as B-E) over the folds that have a
    value, ``n_folds`` behind them and ``missing_folds``, the folds without
    a value (NaN, e.g. a fold without HG). Protocol §12 asks for the number
    behind every value; which folds are missing shows whether the mean of
    the rest is biased (a fold drops out for having the least HG). AUPRC and
    the thresholds stay per fold.
    """
    averageable = [c for c in per_fold if c.startswith(AVERAGEABLE_PREFIXES)]
    table = per_fold[[*averageable, "n_pos", "n_neg"]].astype(object)
    values = per_fold[averageable].astype(float)
    summary = pd.DataFrame(
        {
            "mean": values.mean(),
            "std": values.std(),
            "n_folds": values.notna().sum(),
            "missing_folds": [tuple(values.index[values[c].isna()]) for c in values],
        }
    ).T
    return pd.concat([table, summary])


def _beats(value: float, baseline: float) -> bool | None:
    """Strictly above the baseline; None when either cannot be computed."""
    return None if np.isnan(value) or np.isnan(baseline) else bool(value > baseline)


def _majority(prevalence: float) -> str:
    """The larger class of a set by its prevalence; "" for a set without tiles."""
    if np.isnan(prevalence):
        return ""
    if prevalence == 0.5:
        return "tie"
    return "dysplasia" if prevalence > 0.5 else "normal"


def constant_baselines(per_fold: pd.DataFrame, aurocs: pd.DataFrame) -> pd.DataFrame:
    """The model against "predict all dysplasia" and the majority class (§9).

    Both are constant scores, so no prediction of them is needed: AUROC 0.5 and
    AUPRC = the prevalence for either. They differ only in F1, ``2p / (1 + p)``
    for all dysplasia and 0 for all normal. The majority class is that of the
    evaluated labelled tiles of the fold.

    ``per_fold`` has the ``tile_metrics`` of one fold per row, so a baseline
    comes from the prevalence of the very tiles the model is scored on.
    ``aurocs`` holds ``estimate`` and ``low`` (the bootstrap's) of fold-mean
    AUROCs; the row ``tile/auroc`` decides, any other is only reported.

    The protocol says a model must beat both, not on what; the rule is ours:
    the lower CI bound of the tile AUROC above 0.5 and the tile AUPRC above
    the prevalence in every fold. F1 has no ``beats``: the threshold is not
    chosen for it, and the trivial F1 is high at a high prevalence. ``beats``
    is None where a value cannot be computed (``beats_baselines``).
    """
    rows: list[dict[str, object]] = [
        {
            "metric": name,
            "fold": "mean",
            "value": row["estimate"],
            "ci_low": row["low"],
            "all_dysplasia": 0.5,
            "majority": 0.5,
            "majority_class": "",
            "beats": _beats(row["low"], 0.5),
            "decides": name == "tile/auroc",
        }
        for name, row in aurocs.iterrows()
    ]
    for fold, row in per_fold.iterrows():
        p = row["prevalence"]
        majority = _majority(p)
        f1 = {"dysplasia": row["f1_all_dysplasia"], "normal": 0.0}
        common = {"fold": fold, "ci_low": np.nan, "majority_class": majority}
        rows += [
            common
            | {
                "metric": "tile/auprc",
                "value": row["auprc"],
                "all_dysplasia": p,
                "majority": p,
                "beats": _beats(row["auprc"], p),
                "decides": True,
            },
            common
            | {
                "metric": "tile/f1",
                "value": row["f1"],
                "all_dysplasia": row["f1_all_dysplasia"],
                "majority": f1.get(majority, np.nan),
                "beats": None,
                "decides": False,
            },
        ]
    return pd.DataFrame(rows).astype({"beats": object})


def beats_baselines(baselines: pd.DataFrame) -> dict[str, int]:
    """Whether the model beats the constant baselines, from their table.

    ``passed`` is 1 when ``beats`` is True in every row that ``decides``, so a
    value that cannot be computed does not pass. ``n_folds`` counts the folds
    whose AUPRC could be compared.
    """
    beats = baselines[baselines["decides"]].set_index("metric")["beats"]
    auprc = beats.loc[["tile/auprc"]]
    return {
        "passed": int(beats.eq(True).all()),
        "tile_auroc_beats": int(beats["tile/auroc"] is True),
        "n_folds_auprc_above_prevalence": int(auprc.eq(True).sum()),
        "n_folds": int(auprc.notna().sum()),
    }
