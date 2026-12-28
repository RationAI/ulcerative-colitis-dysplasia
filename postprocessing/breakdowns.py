"""Score of tile groups at the fold's threshold: shortcut test (§5), breakdowns (§11).

Every group is a boolean column over the joined tiles, so a bootstrap
replicate that repeats a slide repeats its groups too. A group reports its
size, the median score and the fraction of its tiles at or above the
fold's threshold: the sensitivity for dysplasia, the false-positive rate for
normal and inflammation, and only descriptive for the classes that are never
negative.

- §5 shortcut: normal tiles of positive slides against normal tiles of safe
  slides, and all label-0 tiles of safe slides (B-E's third row: the
  unannotated tiles of negative slides are negatives by the label rule but
  are not in a normal set). Then carcinoma tiles against normal tiles of
  the same slides: only slides with both, of every class but excluded, so
  an adenoma or CRC slide without LG/HG (unlabelled) counts too. A tile
  both normal and carcinoma is carcinoma only, and a slide has both only
  after that; a dysplasia tile is in neither. The same per slide, as §5
  asks for per-slide medians too; not averaged, not bootstrapped. There is
  no verdict: the pass limit is open for the pathologists (protocol §13).
- §11 breakdowns: slide category x tissue, on the slides of the main result
  only (positive and safe); excluded and unlabelled slides have their own
  tables. The category ``all`` takes every slide of the main result and the
  tissue ``all_tiles`` every tile of a category, unfiltered: so inflammation
  anywhere is one row and the tiles of non-neoplastic-lesion slides another
  (protocol §11 names both). ``all_tiles`` keeps dysplasia on purpose: a
  safe category with dysplasia is a finding, not something to filter away.
"""

from collections.abc import Iterable

import numpy as np
import pandas as pd

from ml.data.datasets.labels import NEGATIVE, POSITIVE


#: the slide classes of the main result, the only ones §11 reads
MAIN = ("positive", "safe")
#: the category of every slide of the main result together
ALL = "all"
#: the tissue of every tile of a category, unfiltered
ALL_TILES = "all_tiles"


def group_rates(joined: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    """Per column of ``groups``: n_slides, n_tiles, median score, fraction called.

    ``joined`` holds ``slide``, ``prediction`` and ``threshold`` (the fold's);
    ``groups`` has its index and one boolean column per group. A tile is
    called at ``prediction >= threshold``, the threshold cast to the dtype of
    the scores as for F1. An empty group has n 0 and NaN rates.
    """
    score = joined["prediction"].to_numpy()
    called = score >= joined["threshold"].to_numpy().astype(score.dtype)
    rows = {}
    for name in groups:
        member = groups[name].to_numpy(dtype=bool)
        n = int(member.sum())
        rows[name] = {
            "n_slides": int(joined["slide"][member].nunique()),
            "n_tiles": n,
            "median_score": float(np.median(score[member])) if n else np.nan,
            "fraction_above_threshold": float(called[member].mean()) if n else np.nan,
        }
    columns = ["n_slides", "n_tiles", "median_score", "fraction_above_threshold"]
    return pd.DataFrame.from_dict(rows, orient="index", columns=columns)


def slide_rates(joined: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    """``group_rates`` of every slide: n_tiles, median score, fraction called.

    One row per (group, slide) with a tile in the group: a slide without
    one has no row, so ``n_slides`` (always 1) is left out. The groups keep
    their order, the slides are sorted.
    """
    per_slide = {
        slide: group_rates(joined.iloc[at], groups.iloc[at])
        for slide, at in joined.groupby("slide").indices.items()
    }
    columns = ["n_tiles", "median_score", "fraction_above_threshold"]
    if not per_slide:  # a fold without tiles
        index = pd.MultiIndex.from_arrays([[], []], names=["group", "slide"])
        dtypes = dict(zip(columns, (int, float, float), strict=True))
        return pd.DataFrame(columns=columns, index=index).astype(dtypes)
    table = pd.concat(per_slide, names=["slide", "group"]).swaplevel()
    table = table.loc[table["n_tiles"] > 0, columns]
    order = table.index.get_level_values("group").map(list(groups).index)
    return table.iloc[np.argsort(order, kind="stable")]


def shortcut_groups(
    joined: pd.DataFrame, normal: str, carcinoma: str, classes: pd.Series
) -> pd.DataFrame:
    """The five §5 groups (module docstring) for the normal set in column ``normal``.

    ``carcinoma`` names the boolean column of the carcinoma tiles, ``classes``
    is the output of ``slide_classes``.
    """
    slide, slide_class = joined["slide"], joined["slide"].map(classes)
    positive, safe = slide_class == "positive", slide_class == "safe"
    kept = (slide_class != "excluded") & (joined["label"] != POSITIVE)
    cancer = joined[carcinoma] & kept
    clean = joined[normal] & ~joined[carcinoma] & kept
    both = slide.isin(slide[cancer].unique()) & slide.isin(slide[clean].unique())
    return pd.DataFrame(
        {
            "normal_in_positive": joined[normal] & positive,
            "normal_in_safe": joined[normal] & safe,
            "negative_in_safe": (joined["label"] == NEGATIVE) & safe,
            "carcinoma_with_normal": cancer & both,
            "normal_with_carcinoma": clean & both,
        }
    )


def category_groups(
    tissues: pd.DataFrame,
    slides: pd.Series,
    classes: pd.Series,
    categories: pd.Series,
) -> pd.DataFrame:
    """Every slide category x tissue of the main result, as a (category, tissue) column.

    ``tissues`` holds one boolean column per tissue over the joined tiles,
    ``slides`` the slide name of each of those tiles. ``classes`` maps a slide
    name to its class (``slide_classes``) and ``categories`` to its category.
    Only the categories that occur on a positive or safe slide get columns,
    and ``all`` takes them together; every category also gets ``all_tiles``.

    Raises:
        ValueError: If a slide category is named ``all`` or a tissue ``all_tiles``.
    """
    if ALL in set(categories):
        raise ValueError(f"a slide category cannot be named {ALL!r}")
    if ALL_TILES in tissues:
        raise ValueError(f"a tissue cannot be named {ALL_TILES!r}")
    main = slides.map(classes).isin(MAIN)
    category = slides.map(categories).where(main)
    members = {c: category == c for c in sorted(category.dropna().unique())}
    members[ALL] = main
    return pd.DataFrame(
        {
            (c, tissue): tissues[tissue] & member if tissue != ALL_TILES else member
            for c, member in members.items()
            for tissue in [*tissues, ALL_TILES]
        },
        index=tissues.index,
    )


def positive_on_safe_categories(
    slides: pd.Series,
    labels: pd.Series,
    categories: pd.Series,
    safe_categories: Iterable[str],
) -> pd.DataFrame:
    """The slides of a safe category with tiles labelled dysplasia, and how many.

    ``slides`` and ``labels`` give the slide name and label of every tile,
    ``categories`` the category of every slide name. Such a slide is a
    positive slide of the main result; it is listed because dysplasia in a
    safe category is a finding to look at, never something to filter away.
    """
    n_pos = slides[labels == POSITIVE].value_counts()
    category = n_pos.index.map(categories)
    safe = category.isin(list(safe_categories))
    return pd.DataFrame(
        {"category": category[safe], "n_pos": n_pos[safe].to_numpy()},
        index=pd.Index(n_pos.index[safe], name="slide"),
    ).sort_index()
