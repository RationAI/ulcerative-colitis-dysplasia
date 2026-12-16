"""Percentile bootstrap over slides, stratified by slide class (protocol §10).

Slides are resampled with replacement within their stratum, never tiles: a
replicate is a multiplicity per slide, and every tile of a slide counts as
often as its slide was drawn. As B-E (``ml/huncrc_wsmetrics.py``): numpy's
``default_rng(seed)``, each stratum drawn to its own size in every
replicate, and the 2.5th and 97.5th percentiles of the replicates. A
statistic that averages the fold models on one replicate gives the CI of
the fold mean, as B-E reported it.

A replicate where a metric cannot be computed (NaN, e.g. no positive slide
drawn) is left out of that metric's CI, as B-E did, but ``n_valid`` says how
many replicates are behind it.
"""

from collections.abc import Callable, Mapping

import numpy as np
import pandas as pd


#: the percentiles of the 95 % interval, as B-E
CI_PERCENTILES = (2.5, 97.5)


def _percentile(values: pd.Series, q: float) -> float:
    valid = values.dropna()
    return float(np.percentile(valid, q)) if len(valid) else np.nan


def bootstrap(
    strata: pd.Series,
    statistic: Callable[[pd.Series], Mapping[str, float]],
    *,
    n_resamples: int,
    seed: int,
) -> pd.DataFrame:
    """The statistic on all slides and its percentile CI, one row per metric.

    ``strata`` maps every slide (index) to its stratum, e.g. its slide class.
    ``statistic`` takes the multiplicity of every slide (a Series over the
    same index, all 1 for the estimate) and returns metric values. Slides
    are sorted by name first, so the draw does not depend on row order.

    Raises:
        ValueError: If a slide appears twice in ``strata``.
    """
    repeated = strata.index[strata.index.duplicated()].unique().tolist()
    if repeated:
        raise ValueError(f"slides repeated in the strata: {repeated}")
    strata = strata.sort_index()
    slides = strata.index
    groups = [np.flatnonzero(strata.to_numpy() == s) for s in sorted(set(strata))]
    estimate = pd.Series(statistic(pd.Series(1, index=slides)), dtype=float)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_resamples):
        counts = np.zeros(len(slides), dtype=int)
        for group in groups:
            np.add.at(counts, rng.choice(group, len(group)), 1)
        draws.append(statistic(pd.Series(counts, index=slides)))
    replicates = pd.DataFrame(draws, columns=estimate.index, dtype=float)
    valid = replicates.notna().sum()
    low = replicates.apply(_percentile, q=CI_PERCENTILES[0])
    high = replicates.apply(_percentile, q=CI_PERCENTILES[1])
    sizes = {f"n_{s}": int((strata == s).sum()) for s in sorted(set(strata))}
    return pd.DataFrame(
        {
            "estimate": estimate,
            "low": low,
            "high": high,
            "n_valid": valid,
            "n_resamples": n_resamples,
        }
    ).assign(**sizes)


def repeat_slides(frame: pd.DataFrame, counts: pd.Series) -> pd.DataFrame:
    """The rows of ``frame`` repeated as often as their ``slide`` was drawn.

    Slides missing from ``counts`` are dropped (drawn 0 times).
    """
    times = frame["slide"].map(counts).fillna(0).astype(int).to_numpy()
    return frame.iloc[np.repeat(np.arange(len(frame)), times)]
