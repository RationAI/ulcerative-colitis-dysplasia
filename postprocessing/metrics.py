"""Tile metrics and the slide classes of the slide metrics, as in runs B-E.

Tile metrics read the labelled tiles only (``label`` 1 or 0). AUPRC depends
on the prevalence, so every AUPRC carries the prevalence of its own set and
is never averaged across folds; AUROC may be (``fold_summary``).

Slides fall into one class each, in this order:

- ``unlabelled``: no tile labelled 0 or 1 (e.g. 096, 144, 153, 165). They
  get slide scores (``slide_scores`` counts every tile) but never enter the
  main slide metrics; they are reported on their own.
- ``positive``: a tile labelled 1 (LG/HG), as B-E's ``has_lghg``;
- ``safe``: a category of the safe groups (``negative.categories``);
- ``other``: everything else, left out of the slide metrics as in B-E.
"""

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from ml.data.datasets.labels import NEGATIVE, POSITIVE
from postprocessing.predictions import slide_names


#: the metrics that may be averaged across folds (prevalence-free)
AVERAGEABLE = ("auroc",)


def binary_metrics(
    target: np.ndarray, score: np.ndarray, specificities: Sequence[float]
) -> dict[str, float | int | str]:
    """AUROC, AUPRC with its prevalence, and the sensitivity at each specificity.

    ``target`` is 1/0 and ``score`` the stored probabilities. The sensitivity
    at specificity ``s`` is the highest one over the thresholds ``t`` (tile
    values, ``score >= t``) whose specificity is at least ``s``; that ``t``
    is reported in the dtype of ``score``, which is reported too. The
    specificity has no default: the protocol leaves its value open.

    Raises:
        ValueError: If ``target`` is not 1/0 only, a class is missing or no
            specificity is asked for.
    """
    target = np.asarray(target)
    score = np.asarray(score)
    other = set(np.unique(target).tolist()) - {0, 1}
    if other:
        raise ValueError(f"target must be 1 or 0, got {sorted(other)}")
    n_pos = int((target == 1).sum())
    n_neg = int((target == 0).sum())
    if not n_pos or not n_neg:
        raise ValueError(f"both classes are needed, got {n_pos} pos, {n_neg} neg")
    if not specificities:
        raise ValueError("ask for at least one specificity")
    metrics: dict[str, float | int | str] = {
        "n_pos": n_pos,
        "n_neg": n_neg,
        "prevalence": n_pos / (n_pos + n_neg),
        "auroc": float(roc_auc_score(target, score)),
        "auprc": float(average_precision_score(target, score)),
        "score_dtype": str(score.dtype),
    }
    # every distinct score as a threshold, highest first; >= keeps ties together
    order = np.argsort(-score, kind="mergesort")
    ordered = score[order]
    ends = np.flatnonzero(np.r_[ordered[1:] != ordered[:-1], True])
    true_pos = np.cumsum(target[order] == 1)[ends]
    true_neg = n_neg - np.cumsum(target[order] == 0)[ends]
    for s in specificities:
        # one correctly rounded division of counts, not 1 - fpr (two roundings)
        allowed = np.flatnonzero(true_neg / n_neg >= s)
        key = f"{s:g}"
        if len(allowed):
            best = allowed[-1]  # lowest allowed threshold, highest sensitivity
            metrics[f"sensitivity_at_spec_{key}"] = true_pos[best] / n_pos
            metrics[f"threshold_at_spec_{key}"] = ordered[ends[best]]
        else:
            metrics[f"sensitivity_at_spec_{key}"] = 0.0
            metrics[f"threshold_at_spec_{key}"] = np.nan
    return metrics


def tile_metrics(
    joined: pd.DataFrame, specificities: Sequence[float]
) -> dict[str, float | int | str]:
    """``binary_metrics`` of the labelled tiles of ``joined``, plus ``n_excluded``.

    ``joined`` is the output of ``join_predictions``; tiles labelled -1 are
    counted but never scored.
    """
    labelled = joined[joined["label"].isin([POSITIVE, NEGATIVE])]
    metrics = binary_metrics(
        labelled["label"].to_numpy(), labelled["prediction"].to_numpy(), specificities
    )
    return metrics | {"n_excluded": len(joined) - len(labelled)}


def slide_classes(
    joined: pd.DataFrame, slides: pd.DataFrame, safe_categories: Iterable[str]
) -> pd.Series:
    """The class of every slide of ``slides`` (module docstring), by slide name.

    ``slides`` is the slide table (``id``, ``path``, ``category``);
    ``safe_categories`` is ``negative.categories`` of the label config.
    """
    names = pd.Index(slide_names(slides), name="slide")
    labels = joined.groupby("slide")["label"]
    labelled = labels.agg(lambda x: x.isin([POSITIVE, NEGATIVE]).any())
    positive = labels.agg(lambda x: (x == POSITIVE).any())
    labelled = labelled.reindex(names, fill_value=False).astype(bool)
    positive = positive.reindex(names, fill_value=False).astype(bool)
    safe = slides["category"].isin(list(safe_categories)).to_numpy()
    classes = np.select(
        [~labelled, positive, safe],
        ["unlabelled", "positive", "safe"],
        default="other",
    )
    return pd.Series(classes, index=names, name="slide_class")


def fold_summary(per_fold: pd.DataFrame) -> pd.DataFrame:
    """Mean and sd across folds of the metrics in ``AVERAGEABLE`` only.

    ``per_fold`` has one row per fold. AUPRC and every other metric stay per
    fold, each AUPRC next to its prevalence.
    """
    columns = [c for c in AVERAGEABLE if c in per_fold]
    return per_fold[columns].agg(["mean", "std"])
