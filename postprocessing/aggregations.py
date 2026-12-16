"""Slide scores aggregated from tile probabilities, as in runs B-E.

Every aggregation reads the sigmoid probabilities of the prediction files,
never logits. For each slide:

- ``mean_all``: the mean of its tiles;
- ``top1pct_mean``: the mean of its ``max(1, ceil(0.01 * n))`` highest tiles;
- ``frac_above_thr``: the fraction of its tiles with ``prediction >= threshold``
  (``>=``, as B-E did); the threshold is an argument, never chosen here,
  and is compared in the dtype of the predictions (see ``slide_scores``);
- ``max``: its highest tile, in the stored dtype.

The stored dtype is read from the ``prediction`` column, not assumed (the
callback writes float32 today), and is written into the output as
``prediction_dtype``, so every table says in which dtype it was computed.

``include_excluded`` decides whether tiles labelled -1 (carcinoma and the
other excluded tiles) count, in the scores and in ``n``. B-E counted them:
their evaluation cache kept every tile of the slide (``mode="all"``) and
aggregated over all of them. ``True`` reproduces that and is what the
evaluation uses; the value must be stated with every reported number.

A slide with no tiles to aggregate gets no score (NaN), never 0.
"""

import math
from collections.abc import Iterable

import numpy as np
import pandas as pd

from ml.data.datasets.labels import EXCLUDED


#: the fraction of a slide's tiles averaged by ``top1pct_mean``
TOP_FRACTION = 0.01
#: the slide score columns of ``slide_scores``
SCORES = ("mean_all", "top1pct_mean", "frac_above_thr", "max")


def top_count(n: int) -> int:
    """How many of ``n`` tiles ``top1pct_mean`` averages, as in B-E."""
    return max(1, math.ceil(TOP_FRACTION * n))


def _top_mean(predictions: pd.Series) -> float:
    top = np.sort(predictions.to_numpy())[-top_count(len(predictions)) :]
    return float(top.mean())


def slide_scores(
    joined: pd.DataFrame,
    slides: Iterable[str],
    threshold: float,
    *,
    include_excluded: bool,
) -> pd.DataFrame:
    """One row per slide of ``slides``: ``n_tiles``, the four scores, the dtype.

    ``joined`` is the output of ``join_predictions`` (``slide``, ``label``,
    ``prediction``). ``n_tiles`` counts the tiles the scores come from; a
    slide where it is 0 has NaN scores. ``max`` keeps the dtype of
    ``prediction``, the means are computed in float64.

    ``threshold`` is cast to the dtype of ``prediction`` before ``>=``:
    numpy compares float32 with a Python float in float32 but with a
    ``np.float64`` in float64, so 0.7 would count a float32 0.7 or not
    depending on its type. In the stored dtype, a threshold taken from a
    tile's own prediction always counts that tile.

    Raises:
        ValueError: If ``joined`` has a slide that is not in ``slides``.
    """
    slides = list(slides)
    unknown = set(joined["slide"]) - set(slides)
    if unknown:
        raise ValueError(f"tiles of slides not asked for: {sorted(unknown)}")
    if not include_excluded:
        joined = joined[joined["label"] != EXCLUDED]
    stored = joined.groupby("slide")["prediction"]
    exact = joined["prediction"].astype("float64").groupby(joined["slide"])
    stored_threshold = np.asarray(threshold, dtype=joined["prediction"].dtype)
    above = (joined["prediction"] >= stored_threshold).groupby(joined["slide"])
    scores = pd.DataFrame(
        {
            "n_tiles": stored.size(),
            "mean_all": exact.mean(),
            "top1pct_mean": exact.agg(_top_mean),
            "frac_above_thr": above.mean(),
            "max": stored.max(),
        }
    ).reindex(pd.Index(slides, name="slide"))
    scores["n_tiles"] = scores["n_tiles"].fillna(0).astype("int64")
    scores["prediction_dtype"] = str(joined["prediction"].dtype)
    return scores.reset_index()


def tied_slides(scores: pd.Series) -> int:
    """How many slides share their score with at least one other slide.

    Compared exactly in the dtype of ``scores``; slides without a score
    (NaN) are left out. Ties in a score lower the slide AUROC computed from
    it, and saturated probabilities tie at the maximum first.
    """
    counts = scores.dropna().value_counts()
    return int(counts[counts > 1].sum())
