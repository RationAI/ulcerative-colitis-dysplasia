"""Dysplasia against normal tiles of the same positive slides (protocol §4).

One normal set at a time, given as a boolean column of the joined tiles (one
of ``tile_sets.normal_sets``), so a bootstrap replicate that repeats a slide
repeats its set too. Only positive slides count (``slide_classes``): the
normal tiles of safe slides belong to the shortcut test, not here.

- Pooled: dysplasia (label 1) against the normal tiles, every slide together.
  As B-E, only slides with normal tiles of the set count, so a slide without
  them adds no dysplasia either. AUPRC carries its prevalence and is never
  averaged across folds; AUROC and the specificity may be.
- Per slide: AUROC on each positive slide, and the median over the slides
  with at least ``min_tiles`` tiles of each class. A slide drawn twice by the
  bootstrap must not pass that limit with half the tiles, so the per-slide
  AUROCs are computed once, on the original tiles, and a replicate only
  weights the median by how often each slide was drawn.
"""

from collections.abc import Mapping

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from ml.data.datasets.labels import POSITIVE


def _positive_slides(joined: pd.DataFrame, classes: pd.Series) -> pd.DataFrame:
    return joined[joined["slide"].map(classes) == "positive"]


def _auroc_auprc(target: np.ndarray, score: np.ndarray) -> tuple[float, float]:
    """AUROC and AUPRC, both NaN when a class is missing."""
    if target.all() or not target.any():
        return np.nan, np.nan
    return float(roc_auc_score(target, score)), float(
        average_precision_score(target, score)
    )


def pooled_metrics(
    joined: pd.DataFrame, normal: str, classes: pd.Series
) -> dict[str, float | int]:
    """Pooled AUROC, AUPRC with its prevalence, and the specificity at the threshold.

    ``joined`` holds ``slide``, ``label``, ``prediction``, ``threshold`` (the
    fold's) and the boolean column ``normal``; ``classes`` is the output of
    ``slide_classes``. The specificity is the fraction of the normal tiles
    below the threshold, cast to the dtype of the scores as for F1.
    """
    tiles = _positive_slides(joined, classes)
    with_normal = tiles.groupby("slide")[normal].transform("any").astype(bool)
    tiles = tiles[with_normal & (tiles[normal] | (tiles["label"] == POSITIVE))]
    target = (tiles["label"] == POSITIVE).to_numpy()
    score = tiles["prediction"].to_numpy()
    n_pos, n_neg = int(target.sum()), int((~target).sum())
    auroc, auprc = _auroc_auprc(target, score)
    threshold = tiles["threshold"].to_numpy().astype(score.dtype)
    called = score >= threshold
    return {
        "n_slides": int(tiles["slide"].nunique()),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "prevalence": n_pos / (n_pos + n_neg) if n_pos + n_neg else np.nan,
        "auroc": auroc,
        "auprc": auprc,
        "specificity_at_threshold": (
            float((~called[~target]).mean()) if n_neg else np.nan
        ),
    }


def slide_aurocs(
    joined: pd.DataFrame, normal: str, classes: pd.Series, *, min_tiles: int
) -> pd.DataFrame:
    """Every positive slide: its counts, AUROC, and whether it enters the median.

    One row per positive slide of ``joined``, also those left out of the
    median, with ``left_out`` saying why ("" when it is in).
    """
    tiles = _positive_slides(joined, classes)
    rows = {}
    for slide, group in tiles.groupby("slide"):
        target = (group["label"] == POSITIVE).to_numpy()
        keep = target | group[normal].to_numpy()
        n_pos, n_neg = int(target.sum()), int((keep & ~target).sum())
        auroc, _ = _auroc_auprc(target[keep], group["prediction"].to_numpy()[keep])
        short = [
            f"fewer than {min_tiles} {kind} tiles"
            for kind, n in (("dysplasia", n_pos), ("normal", n_neg))
            if n < min_tiles
        ]
        rows[slide] = {
            "n_pos": n_pos,
            "n_neg": n_neg,
            "auroc": auroc,
            "in_median": not short,
            "left_out": "; ".join(short),
        }
    # dtypes spelled out, so a fold without a positive slide has them too
    dtypes = {"n_pos": int, "n_neg": int, "auroc": float, "in_median": bool}
    table = pd.DataFrame.from_dict(rows, orient="index", columns=[*dtypes, "left_out"])
    return table.astype(dtypes).rename_axis("slide")


def median_auroc(
    aurocs: pd.DataFrame, counts: Mapping[str, int] | pd.Series | None = None
) -> dict[str, float | int]:
    """The median AUROC of the slides in the median, each counted as often as drawn.

    ``aurocs`` is the output of ``slide_aurocs`` on the original tiles;
    ``counts`` the multiplicity of each slide in a bootstrap replicate
    (``None``: every slide once). A slide missing from ``counts`` is not drawn.
    """
    table = aurocs[aurocs["in_median"]]
    times = (
        np.ones(len(table), dtype=int)
        if counts is None
        else pd.Series(counts, dtype=int).reindex(table.index, fill_value=0).to_numpy()
    )
    values = np.repeat(table["auroc"].to_numpy(dtype=float), times)
    return {
        "auroc_slide_median": float(np.median(values)) if len(values) else np.nan,
        "n_slides_in_median": int((times > 0).sum()),
    }
