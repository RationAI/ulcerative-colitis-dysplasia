"""The join of prediction files to the tile table -- synthetic data only."""

import hashlib
from pathlib import Path

import pandas as pd
import pytest

from postprocessing.predictions import (
    SHOWN,
    JoinError,
    fetch_predictions,
    join_predictions,
    read_predictions,
)


def _slides(*names: str, ids: list[str] | None = None) -> pd.DataFrame:
    ids = ids or [f"id{name}" for name in names]
    return pd.DataFrame({"id": ids, "path": [f"/d/{name}.mrxs" for name in names]})


def _tiles(rows: dict[str, list[tuple[int, int]]]) -> pd.DataFrame:
    """Tiles of each slide id at the given positions, labelled by x parity."""
    return pd.DataFrame(
        [
            {"slide_id": id_, "x": x, "y": y, "label": x % 2, "reason": "r"}
            for id_, positions in rows.items()
            for x, y in positions
        ]
    )


def _write(directory: Path, name: str, positions: list[tuple[int, int]]) -> None:
    directory.mkdir(exist_ok=True)
    frame = pd.DataFrame(positions, columns=["x", "y"])
    frame["prediction"] = (frame["x"] * 0.1 + frame["y"] * 0.01).astype("float32")
    frame.to_parquet(directory / f"{name}.parquet")


def _join(
    tmp_path: Path,
    slides: pd.DataFrame,
    tiles: pd.DataFrame,
    files: dict[str, list[tuple[int, int]]],
) -> pd.DataFrame:
    for name, positions in files.items():
        _write(tmp_path / "predictions", name, positions)
    (tmp_path / "predictions").mkdir(exist_ok=True)
    return join_predictions(tiles, slides, read_predictions(tmp_path / "predictions"))


def test_each_tile_gets_the_prediction_of_its_own_slide_and_position(
    tmp_path: Path,
) -> None:
    # the files list the tiles in an order other than the tile table
    tiles = _tiles({"id1": [(0, 0), (1, 0), (0, 1)], "id2": [(1, 0), (0, 0)]})
    joined = _join(
        tmp_path,
        _slides("1", "2"),
        tiles,
        {"1": [(0, 1), (1, 0), (0, 0)], "2": [(0, 0), (1, 0)]},
    )
    assert len(joined) == len(tiles) == 5
    expected = joined["x"] * 0.1 + joined["y"] * 0.01
    assert joined["prediction"].tolist() == pytest.approx(expected.tolist())
    assert (joined["slide"] == joined["slide_id"].str.removeprefix("id")).all()
    assert (joined["label"] == joined["x"] % 2).all()


def test_a_slide_without_tiles_and_without_a_file_is_zero_tiles(
    tmp_path: Path,
) -> None:
    tiles = _tiles({"id1": [(0, 0)]})
    joined = _join(tmp_path, _slides("1", "2"), tiles, {"1": [(0, 0)]})
    assert joined["slide"].tolist() == ["1"]


def test_no_files_and_no_tiles_is_an_empty_join(tmp_path: Path) -> None:
    tiles = _tiles({}).reindex(columns=["slide_id", "x", "y", "label", "reason"])
    assert _join(tmp_path, _slides("1"), tiles, {}).empty


def test_two_slides_with_the_same_name_are_refused(tmp_path: Path) -> None:
    slides = pd.DataFrame({"id": ["a", "b"], "path": ["/one/1.mrxs", "/two/1.mrxs"]})
    tiles = _tiles({"a": [(0, 0)], "b": [(1, 0)]})
    with pytest.raises(JoinError, match=r"shared by several ids: 1: a, 1: b"):
        _join(tmp_path, slides, tiles, {"1": [(0, 0), (1, 0)]})


def test_a_repeated_slide_id_is_refused(tmp_path: Path) -> None:
    slides = _slides("1", "2", ids=["a", "a"])
    with pytest.raises(JoinError, match=r"repeated in the slide table: a"):
        _join(tmp_path, slides, _tiles({"a": [(0, 0)]}), {"1": [(0, 0)]})


def test_a_slide_with_tiles_but_without_a_file_is_refused(tmp_path: Path) -> None:
    tiles = _tiles({"id1": [(0, 0)], "id2": [(0, 0)]})
    with pytest.raises(JoinError, match=r"tiles but no prediction file: 2$"):
        _join(tmp_path, _slides("1", "2"), tiles, {"1": [(0, 0)]})


def test_a_file_without_a_slide_is_refused(tmp_path: Path) -> None:
    tiles = _tiles({"id1": [(0, 0)]})
    with pytest.raises(JoinError, match=r"files without a slide: 9$"):
        _join(tmp_path, _slides("1"), tiles, {"1": [(0, 0)], "9": [(0, 0)]})


def test_a_tile_of_an_unknown_slide_is_refused(tmp_path: Path) -> None:
    tiles = _tiles({"id1": [(0, 0)], "id7": [(0, 0)]})
    with pytest.raises(JoinError, match=r"not in the slide table: id7$"):
        _join(tmp_path, _slides("1"), tiles, {"1": [(0, 0)]})


def test_a_repeated_position_in_the_tile_table_is_refused(tmp_path: Path) -> None:
    tiles = _tiles({"id1": [(0, 0), (3, 4), (3, 4)]})
    with pytest.raises(JoinError, match=r"tile table: \('id1', 3, 4\)$"):
        _join(tmp_path, _slides("1"), tiles, {"1": [(0, 0), (3, 4)]})


def test_a_repeated_position_in_a_prediction_file_is_refused(tmp_path: Path) -> None:
    _write(tmp_path, "1", [(0, 0), (3, 4), (3, 4)])
    with pytest.raises(JoinError, match=r"repeated in 1.parquet: \(3, 4\)$"):
        read_predictions(tmp_path)


def test_a_repeated_prediction_passed_in_directly_is_refused(tmp_path: Path) -> None:
    predictions = pd.DataFrame(
        {"slide": ["1", "1"], "x": [0, 0], "y": [0, 0], "prediction": [0.5, 0.5]}
    )
    with pytest.raises(JoinError, match=r"2 joined rows from 1 tiles and 2"):
        join_predictions(_tiles({"id1": [(0, 0)]}), _slides("1"), predictions)


def test_a_tile_without_a_prediction_is_refused(tmp_path: Path) -> None:
    tiles = _tiles({"id1": [(0, 0), (1, 0)]})
    with pytest.raises(JoinError, match=r"only in the tile table: \('1', 1, 0\)$"):
        _join(tmp_path, _slides("1"), tiles, {"1": [(0, 0)]})


def test_a_prediction_without_a_tile_is_refused(tmp_path: Path) -> None:
    tiles = _tiles({"id1": [(0, 0)]})
    with pytest.raises(JoinError, match=r"only in the predictions: \('1', 2, 2\)$"):
        _join(tmp_path, _slides("1"), tiles, {"1": [(0, 0), (2, 2)]})


def test_an_error_names_at_most_ten_values_and_counts_the_rest(
    tmp_path: Path,
) -> None:
    names = [str(i) for i in range(SHOWN + 3)]
    tiles = _tiles({f"id{name}": [(0, 0)] for name in names})
    with pytest.raises(JoinError) as error:
        _join(tmp_path, _slides(*names), tiles, {})
    values = str(error.value).split(": ", 1)[1]
    assert values.endswith(" (+3 more)")
    assert values.removesuffix(" (+3 more)").split(", ") == sorted(names)[:SHOWN]


def test_fetched_predictions_carry_the_sha256_of_every_file_read(
    tmp_path: Path,
) -> None:
    source = tmp_path / "run"
    _write(source, "a", [(0, 0), (1, 0)])
    _write(source, "b", [(0, 1)])
    frame, inputs = fetch_predictions(str(source), tmp_path / "download")
    pd.testing.assert_frame_equal(frame, read_predictions(source))
    assert inputs == [
        {
            "uri": str(source),
            "file": f"{name}.parquet",
            "sha256": hashlib.sha256(
                (source / f"{name}.parquet").read_bytes()
            ).hexdigest(),
        }
        for name in ("a", "b")
    ]


def test_a_file_of_untrained_heads_is_not_read_as_predictions(tmp_path: Path) -> None:
    import pyarrow as pa

    heads = {f"head_{k}": pd.Series([0.1, 0.2], dtype="float32") for k in range(3)}
    pd.DataFrame({"x": [0, 1], "y": [0, 0]} | heads).to_parquet(
        tmp_path / "1.parquet", index=False
    )
    with pytest.raises(
        pa.ArrowInvalid, match=r"No match for FieldRef.Name\(prediction\)"
    ):
        read_predictions(tmp_path)
