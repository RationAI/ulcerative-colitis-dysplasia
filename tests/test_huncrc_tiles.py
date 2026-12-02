"""Unit tests for preprocessing.huncrc_tiles -- synthetic frames only, no real data."""

from pathlib import Path

import pandas as pd
import pytest

from preprocessing.huncrc_tiles import (
    HG,
    LG,
    attach_split,
    load_slide_table,
    load_tiles,
    read_split_rows,
)


def _slides() -> pd.DataFrame:
    rows = [
        # name, split, fold
        ("001", "train", 0.0),
        ("002", "train", 0.0),
        ("003", "train", 1.0),
        ("043", "train", 1.0),
        ("135", "train", 1.0),
        ("140", "train", 0.0),
        ("010", "test_preliminary", None),
        ("020", "test_final", None),
    ]
    return pd.DataFrame(
        {
            "id": [f"h{n}" for n, *_ in rows],
            "path": [f"/data/HunCRC/{n}.mrxs" for n, *_ in rows],
            "split": [s for _, s, _ in rows],
            "fold": [f for *_, f in rows],
        }
    )


def _csv() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "slideID": ["001", "002", "003", "043", "135", "140", "010", "020"],
            "CATEGORY": [
                "adenoma",
                "negative",
                "CRC",
                "non_neoplastic_lesion",
                "adenoma",
                "non_neoplastic_lesion",
                "non_neoplastic_lesion",
                "negative",
            ],
            "Polyp type": [
                "tubular_adenoma",
                "Not_applicable",
                "Not_applicable",
                "Not_applicable",
                "sessile_serrated",
                "tubular_adenoma",
                "hyperplastic",
                "Not_applicable",
            ],
        },
        dtype=str,
    )


@pytest.fixture
def table() -> pd.DataFrame:
    return load_slide_table(_slides(), _csv())


def _tiles(rows: list[tuple[str, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "slide_id": [f"h{n}" for n, _, _ in rows],
            "x": range(len(rows)),
            "y": 0,
            LG: [lg for _, lg, _ in rows],
            HG: [hg for *_, hg in rows],
        }
    )


# --- slide table ---------------------------------------------------------


def test_slide_table_joins_one_to_one(table: pd.DataFrame) -> None:
    assert len(table) == 8
    assert table.set_index("name").loc["002", "category"] == "negative"
    assert table.set_index("name").loc["003", "split"] == "train"


def test_slide_table_rejects_int_ids() -> None:
    csv = _csv()
    csv["slideID"] = csv["slideID"].astype(int)
    with pytest.raises(TypeError):
        load_slide_table(_slides(), csv)


def test_slide_table_rejects_missing_slide() -> None:
    with pytest.raises(ValueError, match="same slides"):
        load_slide_table(_slides(), _csv().iloc[:-1])


def test_slide_table_rejects_duplicate() -> None:
    csv = pd.concat([_csv(), _csv().iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        load_slide_table(_slides(), csv)


def test_slide_table_rejects_unpadded_names() -> None:
    csv = _csv()
    csv.loc[0, "slideID"] = "1"
    with pytest.raises(ValueError, match="zero-padded"):
        load_slide_table(_slides(), csv)


# --- split / fold provenance ---------------------------------------------


def test_attach_split_uses_slide_table(table: pd.DataFrame) -> None:
    out = attach_split(_tiles([("003", 0, 0), ("010", 0, 0)]), table)
    assert out["fold"].tolist()[0] == 1.0
    assert out["split"].tolist() == ["train", "test_preliminary"]


@pytest.mark.parametrize("col", ["fold", "split"])
def test_attach_split_refuses_tile_side_split(table: pd.DataFrame, col: str) -> None:
    tiles = _tiles([("003", 0, 0)]).assign(**{col: 4.0})
    with pytest.raises(AssertionError, match=r"slides\.parquet"):
        attach_split(tiles, table)


def test_attach_split_unknown_slide(table: pd.DataFrame) -> None:
    tiles = _tiles([("003", 0, 0)]).assign(slide_id="nope")
    with pytest.raises(ValueError, match="not in the slide table"):
        attach_split(tiles, table)


def test_load_tiles_never_opens_other_splits(
    table: pd.DataFrame, tmp_path: Path
) -> None:
    for name in table["name"]:
        if name == "020":  # test_final: deliberately absent; opening it would fail
            continue
        _tiles([(name, 0.0, 0.0)]).assign(fold=9.0).to_parquet(
            tmp_path / f"{name}.parquet"
        )
    out = load_tiles(tmp_path, table, splits=("train", "test_preliminary"))
    assert set(out["split"]) == {"train", "test_preliminary"}
    assert "020" not in set(out["name"])
    # the bogus tile-side fold=9 was not read; fold comes from the slide table
    assert set(out["fold"].dropna()) == {0.0, 1.0}


def test_load_tiles_refuses_split_columns(table: pd.DataFrame, tmp_path: Path) -> None:
    with pytest.raises(AssertionError):
        load_tiles(tmp_path, table, splits=("train",), columns=("slide_id", "fold"))


# --- multi-slide shards / test_final ------------------------------------


def _shards(tmp_path: Path) -> list[Path]:
    # Shards mix train, test_preliminary and test_final slides (like tiles_0000..0003).
    a = _tiles([("001", 0.3, 0), ("020", 0.9, 0), ("002", 0, 0)])
    b = _tiles([("020", 0, 0), ("010", 0, 0), ("003", 0, 0.1)]).assign(
        split="test_final"
    )
    a.to_parquet(tmp_path / "tiles_0000.parquet")
    b.drop(columns="split").to_parquet(tmp_path / "tiles_0001.parquet")
    return [tmp_path / "tiles_0000.parquet", tmp_path / "tiles_0001.parquet"]


def test_shards_drop_test_final_rows(table: pd.DataFrame, tmp_path: Path) -> None:
    out = load_tiles(
        None, table, ("train", "test_preliminary"), files=_shards(tmp_path)
    )
    assert "h020" not in set(out["slide_id"])
    assert sorted(out["name"]) == ["001", "002", "003", "010"]


def test_read_split_rows_filters_at_read(table: pd.DataFrame, tmp_path: Path) -> None:
    path = _shards(tmp_path)[0]
    df = read_split_rows(path, ["h001"], ["slide_id", LG])
    assert df["slide_id"].tolist() == ["h001"]


def test_per_slide_file_with_foreign_rows(table: pd.DataFrame, tmp_path: Path) -> None:
    for name in table["name"]:
        if name != "020":
            _tiles([(name, 0, 0)]).to_parquet(tmp_path / f"{name}.parquet")
    # a mislabelled per-slide file that also carries a test_final row
    _tiles([("001", 0, 0), ("020", 0, 0)]).to_parquet(tmp_path / "001.parquet")
    out = load_tiles(tmp_path, table, ("train",))
    assert "h020" not in set(out["slide_id"])


@pytest.mark.parametrize("splits", [("test_final",), ("train", "test_final")])
def test_test_final_refused(
    table: pd.DataFrame, tmp_path: Path, splits: tuple[str, ...]
) -> None:
    with pytest.raises(PermissionError):
        load_tiles(tmp_path, table, splits)
