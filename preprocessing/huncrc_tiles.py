"""HunCRC slide table and tile loading, with the only test_final guard.

``split`` and ``fold`` come only from slides.parquet.
"""

from collections.abc import Iterable
from pathlib import Path

import pandas as pd


LG = "lowgrade_dysplasia"
HG = "highgrade_dysplasia"
SPLIT_COLUMNS = {"split", "fold"}
FORBIDDEN_SPLITS = {"test_final"}


def check_slide_name(name: object) -> None:
    if not (isinstance(name, str) and len(name) == 3 and name.isdigit()):
        raise ValueError(f"slide names are zero-padded 3-digit strings, got {name!r}")


def load_slide_table(slides: pd.DataFrame, slide_csv: pd.DataFrame) -> pd.DataFrame:
    """Join slides.parquet 1:1 with the slide-level CSV (read with ``dtype=str``)."""
    if not slide_csv["slideID"].map(lambda v: isinstance(v, str)).all():
        raise TypeError("slideID must be read as str (pd.read_csv(..., dtype=str))")

    left = slides[["id", "split", "fold"]].assign(
        name=slides["path"].map(lambda path: Path(path).stem)
    )
    right = slide_csv.rename(
        columns={"slideID": "name", "CATEGORY": "category", "Polyp type": "polyp_type"}
    )[["name", "category", "polyp_type"]]

    for names in (left["name"], right["name"]):
        names.map(check_slide_name)
        if names.duplicated().any():
            raise ValueError(f"duplicate slides: {set(names[names.duplicated()])}")
    if difference := set(left["name"]) ^ set(right["name"]):
        raise ValueError(
            f"slides.parquet and the CSV must have the same slides: {difference}"
        )

    return left.merge(right, on="name", validate="1:1")


def attach_split(tiles: pd.DataFrame, slide_table: pd.DataFrame) -> pd.DataFrame:
    """Add ``name``, ``split`` and ``fold`` from the slide table to the tiles."""
    assert not SPLIT_COLUMNS & set(tiles.columns), (
        "split/fold must come from slides.parquet, not from the tiles"
    )
    missing = set(tiles["slide_id"].unique()) - set(slide_table["id"])
    if missing:
        raise ValueError(f"slides not in the slide table: {missing}")

    slides = slide_table[["id", "name", "split", "fold"]]
    return tiles.merge(
        slides.rename(columns={"id": "slide_id"}),
        on="slide_id",
        how="left",
        validate="many_to_one",
    )


def check_splits(splits: Iterable[str]) -> None:
    """The only test_final guard; call it before any download.

    Raises:
        PermissionError: If ``splits`` contains test_final.
    """
    if FORBIDDEN_SPLITS & set(splits):
        raise PermissionError("test_final must not be read")


def split_slides(slide_table: pd.DataFrame, splits: Iterable[str]) -> pd.DataFrame:
    """Slides of ``splits``; every read of tiles or annotations starts here."""
    splits = set(splits)
    check_splits(splits)
    if unknown := splits - set(slide_table["split"]):
        raise ValueError(f"unknown splits: {unknown}")
    return slide_table[slide_table["split"].isin(splits)].sort_values("name")


def read_split_rows(
    path: Path, slide_ids: Iterable[str], columns: list[str]
) -> pd.DataFrame:
    """Read only the rows of ``slide_ids``; the filter is applied while reading."""
    return pd.read_parquet(
        path, columns=columns, filters=[("slide_id", "in", list(slide_ids))]
    )


def load_tiles(
    tile_dir: Path | None,
    slide_table: pd.DataFrame,
    splits: Iterable[str],
    columns: Iterable[str] = ("slide_id", "x", "y", LG, HG),
    files: Iterable[Path] | None = None,
) -> pd.DataFrame:
    """Load the tiles of ``splits`` with split and fold from the slide table.

    Reads either one ``<tile_dir>/<name>.parquet`` per slide, or ``files`` that
    may mix slides of several splits.
    """
    columns = list(dict.fromkeys(["slide_id", *columns]))
    assert not SPLIT_COLUMNS & set(columns), (
        "split/fold must come from slides.parquet, not from the tiles"
    )
    slides = split_slides(slide_table, splits)
    if files is None:
        assert tile_dir is not None, "give tile_dir or files"
        files = [tile_dir / f"{name}.parquet" for name in slides["name"]]

    tiles = [read_split_rows(path, slides["id"], columns) for path in files]
    return attach_split(pd.concat(tiles, ignore_index=True), slide_table)
