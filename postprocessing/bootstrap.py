"""Percentile bootstrap over slides or cases, stratified by class (protocol §10).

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

Where a case has several slides (IKEM), the protocol's unit is the case: whole
cases are drawn and all slides of a case get the same multiplicity. The cases
are stratified by the set of slide strata they contain, so a case with
negative and positive slides is in a stratum of its own, ``negative+positive``.
Every replicate then has as many cases of each composition as the data, but
not always as many slides. A stratum with one case draws that case once in
every replicate and adds no variance to the interval; the counts in the output
show it, no strata are merged.
"""

from collections.abc import Callable, Mapping

import numpy as np
import pandas as pd


#: the percentiles of the 95 % interval, as B-E
CI_PERCENTILES = (2.5, 97.5)


def _percentile(values: pd.Series, q: float) -> float:
    valid = values.dropna()
    return float(np.percentile(valid, q)) if len(valid) else np.nan


def _case_codes(slides: pd.Index, cases: pd.Series) -> np.ndarray:
    """The case of every slide as a number, in the order of ``slides``.

    The messages give counts only, because the names of slides and cases may be
    sensitive.
    """
    repeated = cases.index[cases.index.duplicated()].nunique()
    if repeated:
        raise ValueError(f"{repeated} slides repeated in the cases")
    of_slide = cases.reindex(slides)
    missing = int(of_slide.isna().sum())
    if missing:
        raise ValueError(f"{missing} of {len(slides)} slides have no case")
    empty = len(set(cases.dropna()) - set(of_slide))
    if empty:
        raise ValueError(f"{empty} cases have no slide in the strata")
    return pd.factorize(of_slide)[0]


def bootstrap(
    strata: pd.Series,
    statistic: Callable[[pd.Series], Mapping[str, float]],
    *,
    n_resamples: int,
    seed: int,
    cases: pd.Series | None = None,
) -> pd.DataFrame:
    """The statistic on all slides and its percentile CI, one row per metric.

    ``strata`` maps every slide (index) to its stratum, e.g. its slide class.
    ``statistic`` takes the multiplicity of every slide (a Series over the
    same index, all 1 for the estimate) and returns metric values. Slides
    are sorted by name first, so the draw does not depend on row order.

    ``cases`` maps every slide (index) to its case; whole cases are then drawn.
    A slide of ``cases`` that is not in ``strata`` is not resampled, as without
    ``cases``. ``n_<stratum>`` counts slides either way; with ``cases`` the
    table also has ``n_cases`` and ``n_slides``, in total and for each
    composition of a case (``n_cases_<composition>``).

    Raises:
        ValueError: If a slide appears twice in ``strata`` or ``cases``, a slide
            has no case, or a case has no slide in ``strata``.
    """
    repeated = strata.index[strata.index.duplicated()].unique().tolist()
    if repeated and cases is not None:
        raise ValueError(f"{len(repeated)} slides repeated in the strata")
    if repeated:
        raise ValueError(f"slides repeated in the strata: {repeated}")
    strata = strata.sort_index()
    slides = strata.index
    # the unit drawn: a slide, or its case
    unit = np.arange(len(slides)) if cases is None else _case_codes(slides, cases)
    contents: dict[int, set[str]] = {}
    for code, stratum in zip(unit, strata, strict=True):
        contents.setdefault(int(code), set()).add(stratum)
    # in the order of the first slide of each case, not of the case names: with one
    # slide per case the draw is then exactly the slide bootstrap's
    compositions = {code: tuple(sorted(content)) for code, content in contents.items()}
    groups = {
        composition: [code for code, c in compositions.items() if c == composition]
        for composition in sorted(set(compositions.values()))
    }
    estimate = pd.Series(statistic(pd.Series(1, index=slides)), dtype=float)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_resamples):
        counts = np.zeros(len(contents), dtype=int)
        for group in groups.values():
            np.add.at(counts, rng.choice(group, len(group)), 1)
        draws.append(statistic(pd.Series(counts[unit], index=slides)))
    replicates = pd.DataFrame(draws, columns=estimate.index, dtype=float)
    valid = replicates.notna().sum()
    low = replicates.apply(_percentile, q=CI_PERCENTILES[0])
    high = replicates.apply(_percentile, q=CI_PERCENTILES[1])
    sizes = {f"n_{s}": int((strata == s).sum()) for s in sorted(set(strata))}
    if cases is not None:
        sizes |= {"n_cases": len(contents), "n_slides": len(slides)}
        for composition, group in groups.items():
            name = "+".join(composition)
            sizes[f"n_cases_{name}"] = len(group)
            sizes[f"n_slides_{name}"] = int(np.isin(unit, group).sum())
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
