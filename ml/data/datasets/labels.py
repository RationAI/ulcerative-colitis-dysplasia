"""Tile labels from class coverage, slide category and distance to a lesion.

The same code serves both cohorts; every decision is in the label config
(``configs/labels/``), so each variant is its own experiment. The tile columns
are the ones preprocessing writes: one coverage column per class in
``dataset.target_groups`` and ``annotation`` (tiling) and ``dist_to_lesion_um``
(filter_tiles, IBD-45). Slide information (``category`` or another
``negative.category_column``, ``polyp_type``) comes from the slide table.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from datasets import Dataset


POSITIVE = 1
NEGATIVE = 0
EXCLUDED = -1

#: outcome of each rule in _label_batch, in the order they are tried
OUTCOMES = (
    "excluded_slide",
    "excluded_class",
    "positive",
    "ambiguous_coverage",
    "negative",
    "near_lesion",
)
#: why a tile is excluded (its ``reason``)
REASONS = (*(o for o in OUTCOMES if o not in ("positive", "negative")), "unlabelled")


@dataclass(frozen=True, kw_only=True)
class Positive:
    """A tile is positive when ``max`` of ``classes`` is > 0 and >= ``min_coverage``."""

    classes: tuple[str, ...]
    min_coverage: float = 0.0


@dataclass(frozen=True, kw_only=True)
class Negative:
    """A tile is negative when it is far enough from a lesion.

    It must also meet one of:

    * the sum of ``classes`` is >= ``min_coverage`` on a slide whose category is
      in ``categories`` (``None``: every slide, for cohorts without categories),
      or
    * it has no class other than ``classes`` (also no annotation at all) on a
      slide whose category is in ``unlabelled_on_categories``.

    A slide's category is its value in ``category_column`` of the slide table.
    """

    classes: tuple[str, ...] = ()
    min_coverage: float = 1.0
    categories: tuple[str, ...] | None = None
    unlabelled_on_categories: tuple[str, ...] = ()
    min_dist_to_lesion_um: float = 0.0
    category_column: str = "category"


@dataclass(frozen=True, kw_only=True)
class Exclude:
    """Tiles with any coverage of ``classes``, and all tiles of ``slides`` (names)
    and of slides whose ``polyp_type`` is in ``polyp_types``.
    """  # noqa: D205

    classes: tuple[str, ...] = ()
    slides: tuple[str, ...] = ()
    polyp_types: tuple[str, ...] = ()


@dataclass(frozen=True, kw_only=True)
class LabelConfig:
    """Label rules; the first that matches wins: excluded slide, excluded class,
    positive, coverage below ``positive.min_coverage``, negative, too close to a
    lesion, otherwise unlabelled.
    """  # noqa: D205

    positive: Positive
    negative: Negative
    exclude: Exclude

    def __post_init__(self) -> None:
        if not self.positive.classes:
            raise ValueError("positive.classes must not be empty")
        for name, value in (
            ("positive.min_coverage", self.positive.min_coverage),
            ("negative.min_coverage", self.negative.min_coverage),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value}")
        if self.negative.min_dist_to_lesion_um < 0:
            raise ValueError("negative.min_dist_to_lesion_um must be >= 0")
        groups = (self.positive.classes, self.negative.classes, self.exclude.classes)
        for i, a in enumerate(groups):
            for b in groups[i + 1 :]:
                if shared := set(a) & set(b):
                    raise ValueError(f"a class can have only one role: {shared}")


def _coverage(batch: Mapping[str, list[Any]], classes: Iterable[str]) -> np.ndarray:
    columns = [np.asarray(batch[c], dtype=float) for c in classes]
    if not columns:
        return np.zeros((0, len(batch["slide_id"])))
    values = np.stack(columns)
    if not ((values >= 0) & (values <= 1 + 1e-9)).all():  # also rejects NaN
        raise ValueError(f"coverage of {list(classes)} must be in [0, 1], not NaN")
    return values


def _label_batch(
    batch: Mapping[str, list[Any]],
    config: LabelConfig,
    excluded_slide_ids: set[str],
    slide_category: Mapping[str, str],
) -> dict[str, list[Any]]:
    def on_categories(categories: Iterable[str]) -> np.ndarray:
        category = [slide_category[slide_id] for slide_id in batch["slide_id"]]
        return np.isin(np.asarray(category), list(categories))

    n = len(batch["slide_id"])
    pos, neg, exc = config.positive, config.negative, config.exclude

    coverage = _coverage(batch, pos.classes).max(axis=0)
    dysplasia = coverage > 0
    excluded_slide = np.isin(np.asarray(batch["slide_id"]), list(excluded_slide_ids))
    excluded_class = (_coverage(batch, exc.classes) > 0).any(axis=0)

    negative_coverage = _coverage(batch, neg.classes).sum(axis=0)
    negative = (
        (negative_coverage >= neg.min_coverage)
        if neg.classes
        else np.zeros(n, dtype=bool)
    )
    if neg.categories is not None:
        negative &= on_categories(neg.categories)
    if neg.unlabelled_on_categories:
        annotation = np.asarray(batch["annotation"], dtype=float)
        if not (annotation >= 0).all():  # also rejects NaN
            raise ValueError("annotation must be >= 0, not NaN")
        only_negative_classes = annotation <= negative_coverage + 1e-9
        negative |= only_negative_classes & on_categories(neg.unlabelled_on_categories)
    far = np.ones(n, dtype=bool)
    if neg.min_dist_to_lesion_um > 0:
        dist = np.asarray(batch["dist_to_lesion_um"], dtype=float)
        if np.isnan(dist).any():
            raise ValueError("dist_to_lesion_um must not be NaN")
        far = dist >= neg.min_dist_to_lesion_um

    outcome = np.select(
        [
            excluded_slide,
            excluded_class,
            dysplasia & (coverage >= pos.min_coverage),
            dysplasia,
            negative & far,
            negative,
        ],
        OUTCOMES,
        default="unlabelled",
    )
    label = np.where(
        outcome == "positive",
        POSITIVE,
        np.where(outcome == "negative", NEGATIVE, EXCLUDED),
    )
    reason = ["" if r in ("positive", "negative") else str(r) for r in outcome]
    return {"label": label.tolist(), "reason": reason}


def excluded_slide_names(slides: Dataset | pd.DataFrame, exclude: Exclude) -> set[str]:
    """The names of the slides ``exclude`` drops whole.

    ``exclude.slides`` and every slide of ``slides`` whose ``polyp_type`` is
    in ``exclude.polyp_types``; names are the ``path`` stems. The rule lives
    only here: labelling and the evaluation's slide classes both read it, so
    the evaluation can never score a slide the labels excluded.
    """
    excluded = set(exclude.slides)
    if exclude.polyp_types:
        types = set(exclude.polyp_types)
        names = [Path(path).stem for path in slides["path"]]
        excluded |= {
            n for n, t in zip(names, slides["polyp_type"], strict=True) if t in types
        }
    return excluded


def assign_labels(tiles: Dataset, slides: Dataset, config: LabelConfig) -> Dataset:
    """Add ``label`` (1, 0 or -1) and ``reason`` (why -1, else "") to every tile.

    ``slides`` is the slide table (``id``, ``path``, and
    ``negative.category_column`` / ``polyp_type`` when the config uses them);
    slide names are the ``path`` stems.

    Raises:
        ValueError: If a tile's slide is not in ``slides``.
    """
    ids = list(slides["id"])
    names = [Path(path).stem for path in slides["path"]]
    excluded = excluded_slide_names(slides, config.exclude)
    excluded_slide_ids = {i for i, n in zip(ids, names, strict=True) if n in excluded}

    neg = config.negative
    uses_category = neg.categories is not None or neg.unlabelled_on_categories
    slide_category = (
        dict(zip(ids, slides[neg.category_column], strict=True))
        if uses_category
        else {}
    )

    known = set(ids)

    def check_slides(batch: Mapping[str, list[Any]]) -> None:
        if unknown := set(batch["slide_id"]) - known:
            raise ValueError(f"tiles of slides not in the slide table: {unknown}")

    def label(batch: Mapping[str, list[Any]]) -> dict[str, list[Any]]:
        check_slides(batch)
        return _label_batch(batch, config, excluded_slide_ids, slide_category)

    return tiles.map(label, batched=True)


def labelled_tiles(tiles: Dataset) -> Dataset:
    """Drop the excluded tiles; training and validation data must come from here.

    Raises:
        ValueError: If a label is not -1, 0 or 1, or an excluded tile (one with a
            ``reason``) lost its -1, e.g. through a cast to 0 or to unsigned.
    """

    def keep(batch: Mapping[str, list[Any]]) -> list[bool]:
        label = np.asarray(batch["label"])
        if not np.isin(label, [EXCLUDED, NEGATIVE, POSITIVE]).all():
            raise ValueError(f"labels must be -1, 0 or 1, got {set(label.tolist())}")
        has_reason = np.asarray(batch["reason"], dtype=object) != ""
        if ((label == EXCLUDED) != has_reason).any():
            raise ValueError(
                "label -1 and reason disagree: an excluded tile was relabelled"
            )
        return (label != EXCLUDED).tolist()

    return tiles.filter(keep, batched=True)
