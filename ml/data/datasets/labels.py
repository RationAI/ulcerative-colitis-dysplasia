"""Tile labels for HunCRC.

Tiles are loaded by ``preprocessing.huncrc_tiles``, which holds the test_final
guard; its functions are re-exported here. A tile's coverage is
``max(LG, HG)`` over its central half (the tiling's ``lowgrade_dysplasia`` and
``highgrade_dysplasia`` columns). The per-tile flags come from
``preprocessing.annotation_coverage``.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from preprocessing.huncrc_tiles import (
    HG,
    LG,
    attach_split,
    check_slide_name,
    load_slide_table,
    load_tiles,
    read_split_rows,
)


__all__ = [
    "HG",
    "LG",
    "LabelConfig",
    "assign_labels",
    "attach_split",
    "labelled_tiles",
    "load_slide_table",
    "load_tiles",
    "read_split_rows",
    "safe_slide_names",
    "summarize",
]


STRICT_NORMAL = "strict_normal"
CARCINOMA = "carcinoma"
ANNOTATED_SECTION = "annotated_section"

LABEL_POSITIVE = 1
LABEL_NEGATIVE = 0
LABEL_EXCLUDED = -1

#: (label, reason, neg_source) of each rule in assign_labels, strongest first
OUTCOMES = (
    (LABEL_EXCLUDED, "excluded_slide", None),
    (LABEL_EXCLUDED, "carcinoma", None),
    (LABEL_POSITIVE, None, None),
    (LABEL_EXCLUDED, "ambiguous_coverage", None),
    (LABEL_NEGATIVE, None, "safe_slide"),
    (LABEL_NEGATIVE, None, "positive_slide_normal"),
    (LABEL_EXCLUDED, "unannotated_section", None),
    (LABEL_EXCLUDED, "not_safe_slide", None),
)
REASONS = tuple(reason for _, reason, _ in OUTCOMES if reason)


@dataclass(frozen=True, kw_only=True)
class LabelConfig:
    """Label rules; the values used are in ``configs/labels/huncrc.yaml``.

    Attributes:
        min_coverage: Minimum required coverage. A tile is positive when its
            coverage is at least this and above zero.
        exclude_slides: Slides that are never labelled.
        exclude_serrated: Also exclude slides with a serrated polyp type.
        negative_sections: Slide categories whose zero-coverage tiles are
            negatives, and from which sections: ``all`` or ``annotated``.
        within_slide_negatives: Strict-normal tiles in the annotated section of
            positive slides are negatives.
        exclude_carcinoma: Carcinoma tiles are never labelled.
    """

    min_coverage: float = 0.0
    exclude_slides: Iterable[str] = ("043", "135", "140")
    exclude_serrated: bool = True
    negative_sections: Mapping[str, str] = field(
        default_factory=lambda: {
            "negative": "all",
            "non_neoplastic_lesion": "annotated",
        }
    )
    within_slide_negatives: bool
    exclude_carcinoma: bool

    def __post_init__(self) -> None:
        if not 0.0 <= self.min_coverage <= 1.0:
            raise ValueError(f"min_coverage must be in [0, 1], got {self.min_coverage}")
        for name in self.exclude_slides:
            check_slide_name(name)
        unknown = set(self.negative_sections.values()) - {"all", "annotated"}
        if unknown:
            raise ValueError(f"negative_sections must be all/annotated, got {unknown}")


def excluded_slide_names(slide_table: pd.DataFrame, config: LabelConfig) -> set[str]:
    excluded = set(config.exclude_slides)
    if config.exclude_serrated:
        serrated = slide_table["polyp_type"].str.contains(
            "serrated", case=False, na=False
        )
        excluded |= set(slide_table.loc[serrated, "name"])
    return excluded


def safe_slide_names(
    slide_table: pd.DataFrame, config: LabelConfig, sections: str | None = None
) -> set[str]:
    """Slides that can give zero-coverage negatives, optionally of one section rule."""
    categories = [
        category
        for category, rule in config.negative_sections.items()
        if sections in (None, rule)
    ]
    safe = slide_table.loc[slide_table["category"].isin(categories), "name"]
    return set(safe) - excluded_slide_names(slide_table, config)


def _column(tiles: pd.DataFrame, name: str) -> pd.Series:
    if name not in tiles.columns:
        raise KeyError(f"tiles is missing column {name!r}")
    return tiles[name]


def _flag(tiles: pd.DataFrame, name: str) -> pd.Series:
    # A failed join turns bool into object with NaN, and bool(NaN) is True.
    if (column := _column(tiles, name)).dtype != bool:
        raise TypeError(f"column {name!r} must be bool, got {column.dtype}")
    return column


def assign_labels(
    tiles: pd.DataFrame, slide_table: pd.DataFrame, config: LabelConfig
) -> pd.DataFrame:
    """Add ``coverage``, ``label``, ``reason`` and ``neg_source`` to whole slides.

    Every tile is kept. Excluded tiles get label -1 and a ``reason``; use
    :func:`labelled_tiles` before training or validation. The first matching
    rule wins: excluded slide, carcinoma, positive, ambiguous coverage, negative
    on a safe slide, strict normal on a positive slide, unannotated section,
    not a safe slide.
    """
    scores = pd.concat([_column(tiles, LG), _column(tiles, HG)], axis=1)
    if not ((scores >= 0) & (scores <= 1 + 1e-9)).all(axis=None):
        raise ValueError("LG/HG coverage must be in [0, 1] and not NaN")

    def on(slides: set[str]) -> pd.Series:
        return tiles["name"].isin(slides)

    none = pd.Series(False, index=tiles.index)
    coverage = scores.max(axis=1)
    dysplasia = coverage > 0
    excluded = on(excluded_slide_names(slide_table, config))

    carcinoma = _flag(tiles, CARCINOMA) if config.exclude_carcinoma else none
    strict_normal = (
        _flag(tiles, STRICT_NORMAL) if config.within_slide_negatives else none
    )
    if (strict_normal & dysplasia).any():
        raise ValueError("a strict-normal tile has LG/HG coverage")
    positive_slide = dysplasia.groupby(tiles["name"]).transform("any")

    by_section = on(safe_slide_names(slide_table, config, "annotated"))
    needs_section = config.within_slide_negatives or by_section.any()
    in_section = _flag(tiles, ANNOTATED_SECTION) if needs_section else none
    safe = on(safe_slide_names(slide_table, config, "all")) | (by_section & in_section)

    outcome = np.select(
        [
            excluded,
            carcinoma,
            dysplasia & (coverage >= config.min_coverage),
            dysplasia,
            safe,
            strict_normal & positive_slide & in_section,
            by_section,
        ],
        range(len(OUTCOMES) - 1),
        default=len(OUTCOMES) - 1,
    )
    labels, reasons, sources = (
        np.array(values, dtype=dtype)[outcome]
        for values, dtype in zip(
            zip(*OUTCOMES, strict=True), (np.int8, object, object), strict=True
        )
    )
    return tiles.assign(
        coverage=coverage, label=labels, reason=reasons, neg_source=sources
    )


def labelled_tiles(tiles: pd.DataFrame) -> pd.DataFrame:
    """Drop the excluded tiles; training and validation data must come from here.

    Raises:
        ValueError: If a label is not -1, 0 or 1, or an excluded tile (one with a
            ``reason``) lost its -1, e.g. through a cast to 0 or to unsigned.
    """
    label = tiles["label"]
    if not label.isin([LABEL_EXCLUDED, LABEL_NEGATIVE, LABEL_POSITIVE]).all():
        raise ValueError(f"labels must be -1, 0 or 1, got {set(label.unique())}")
    if ((label == LABEL_EXCLUDED) != tiles["reason"].notna()).any():
        raise ValueError(
            "label -1 and reason disagree: an excluded tile was relabelled"
        )
    return tiles[label != LABEL_EXCLUDED]


def summarize(
    labelled: pd.DataFrame, by: Iterable[str] = ("split", "fold")
) -> pd.DataFrame:
    """Labels, contributing slides and excluded tiles by reason, per group."""

    def summary(group: pd.DataFrame) -> pd.Series:
        pos = group.loc[group["label"] == LABEL_POSITIVE, "name"]
        neg = group.loc[group["label"] == LABEL_NEGATIVE, "name"]
        return pd.Series(
            {
                "pos": len(pos),
                "neg": len(neg),
                "neg_per_pos": len(neg) / len(pos) if len(pos) else np.nan,
                "pos_slides": pos.nunique(),
                "neg_slides": neg.nunique(),
                **{reason: (group["reason"] == reason).sum() for reason in REASONS},
            }
        )

    return labelled.groupby(list(by), dropna=False).apply(summary, include_groups=False)
