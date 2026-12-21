"""Which tiles count as normal, strictly normal or another tissue (protocol §4, §11).

The sets are read from the labelled tile table, not from ``label`` alone: the
normal tiles of a positive slide are labelled -1, because the label rules take
negatives from the safe slides only. Every rule comes from config, so a rule
can switch to a new preprocessing column without a code change. Which part of
the tile a coverage column measures is the column's meaning, set by
preprocessing; nothing here assumes it, and the rule texts name the columns.

- ``normal``: the normal column covers its region fully (``FULLY_INSIDE``).
- A strict normal definition is a normal tile that also meets a
  ``StrictRule``: no LG/HG in full-tile columns (a), or a distance to the
  lesion (b). A normal column at 1 cannot stand in for (a): the classes are
  covered independently and can overlap, so normal at 1 does not exclude
  LG/HG. Every strict set is a subset of ``normal``, so its smaller n is
  expected. All of them are computed and none is the primary one: that
  decision is open.
- ``dist_to_lesion_um`` (IBD-45) is the edge-to-edge distance to the nearest
  tile with a lesion: 0 on such a tile, inf on a slide without a lesion. It is
  quantised by tiles, not continuous, and shorter than the distance to the
  annotation, so a ``min`` on it errs on the safe side. inf passes every
  ``min`` and fails every ``max``; NaN is an error.
- A tissue is either the tiles whose ``reason`` the label rules set to one
  value, so it means exactly the tiles the pipeline set aside (carcinoma:
  ``excluded_class``), or the tiles that one of its coverage columns covers
  fully.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import pandas as pd

from ml.data.datasets.labels import POSITIVE, REASONS


#: "covers fully", with the tolerance of B-E for the rounding of an area ratio
FULLY_INSIDE = 1 - 1e-9
#: the name of the set every strict definition narrows
NORMAL = "normal"


@dataclass(frozen=True, kw_only=True)
class StrictRule:
    """Every one of ``columns`` must be >= ``min`` and <= ``max`` (``None``: no limit)."""

    columns: tuple[str, ...]
    min: float | None = None
    max: float | None = None

    def __post_init__(self) -> None:
        if not self.columns:
            raise ValueError("a strict normal rule needs at least one column")
        if self.min is None and self.max is None:
            raise ValueError(f"the rule on {self.columns} has neither min nor max")

    def __str__(self) -> str:
        return " and ".join(
            f"{column} {sign} {limit!r}"
            for column in self.columns
            for sign, limit in ((">=", self.min), ("<=", self.max))
            if limit is not None
        )


@dataclass(frozen=True, kw_only=True)
class TissueRule:
    """The tiles whose ``reason`` is ``reason``, or that one of ``columns`` covers fully.

    Exactly one of the two must be given.
    """

    columns: tuple[str, ...] = ()
    reason: str | None = None

    def __post_init__(self) -> None:
        if bool(self.columns) == (self.reason is not None):
            raise ValueError("a tissue rule needs either columns or a reason")
        if self.reason is not None and self.reason not in REASONS:
            raise ValueError(f"unknown reason {self.reason!r}, not one of {REASONS}")

    def __str__(self) -> str:
        if self.reason is not None:
            return f"reason == {self.reason!r}"
        return " or ".join(f"{c} >= {FULLY_INSIDE!r}" for c in self.columns)


def _values(tiles: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    """The ``columns`` of ``tiles``, which must exist and hold no NaN."""
    columns = list(columns)
    missing = [c for c in columns if c not in tiles]
    if missing:
        raise ValueError(f"the tile table has no column {missing}")
    values = tiles[columns]
    empty = [c for c in columns if values[c].isna().any()]
    if empty:
        raise ValueError(f"NaN in the tile columns {empty}")
    return values


def normal_rules(column: str, strict: Mapping[str, StrictRule]) -> dict[str, str]:
    """The rule behind every set of ``normal_sets``, in words, for the output tables."""
    normal = f"{column} >= {FULLY_INSIDE!r}"
    return {NORMAL: normal} | {n: f"{normal} and {rule}" for n, rule in strict.items()}


def normal_sets(
    tiles: pd.DataFrame, column: str, strict: Mapping[str, StrictRule]
) -> pd.DataFrame:
    """Per tile, whether it is ``normal`` and whether it meets each strict definition.

    ``column`` holds the normal coverage. The result has the index of
    ``tiles`` and one boolean column per set, on every slide.

    Raises:
        ValueError: If a column is missing or holds NaN, a definition is named
            ``normal``, or a tile is both normal and dysplasia.
    """
    if NORMAL in strict:
        raise ValueError(f"a strict definition cannot be named {NORMAL!r}")
    normal = _values(tiles, [column])[column] >= FULLY_INSIDE
    both = int((normal & (tiles["label"] == POSITIVE)).sum())
    if both:
        raise ValueError(f"{both} tiles are both normal and dysplasia")
    sets = {NORMAL: normal}
    for name, rule in strict.items():
        values = _values(tiles, rule.columns)
        meets = normal.copy()
        if rule.min is not None:
            meets &= (values >= rule.min).all(axis=1)
        if rule.max is not None:
            meets &= (values <= rule.max).all(axis=1)
        sets[name] = meets
    return pd.DataFrame(sets)


def tissue_sets(tiles: pd.DataFrame, tissues: Mapping[str, TissueRule]) -> pd.DataFrame:
    """Per tile, whether it is in each tissue of ``tissues``.

    A tile labelled as dysplasia is in no tissue, so a call on it is never a
    false positive. One tile can be in several tissues.

    Raises:
        ValueError: If a column is missing or holds NaN.
    """
    other = tiles["label"] != POSITIVE
    sets = {}
    for name, rule in tissues.items():
        if rule.reason is not None:
            inside = _values(tiles, ["reason"])["reason"] == rule.reason
        else:
            inside = (_values(tiles, rule.columns) >= FULLY_INSIDE).any(axis=1)
        sets[name] = inside & other
    return pd.DataFrame(sets)
