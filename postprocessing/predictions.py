"""Tile predictions joined to the labelled tile table, on ``(slide, x, y)``.

The prediction files (``ml/callbacks/tile_predictions.py``) are named by the
slide name, the stem of ``slides.path``; the tile table keys slides by
``slide_id``, the ``id`` of the slide table. The join therefore goes through
the name <-> id mapping. That mapping has not been checked against any real
cohort, so it is not assumed: ``join_predictions`` asserts every property the
join relies on and names the offending values when one fails.

- name <-> id is a bijection: no repeated id, no two ids with one name, no
  file without a slide, no slide with tiles but without a file. A slide with
  no tiles has no file (the callback writes none) and that is legitimate.
- ``(slide, x, y)`` is unique in the tile table and ``(x, y)`` in each file.
- the joined rows are exactly the tile rows and exactly the prediction rows.

Rows are joined by key, never by position: neither table has a defined order.
"""

import hashlib
from collections.abc import Iterable
from pathlib import Path

import mlflow
import pandas as pd


#: at most this many offending values are named in an error
SHOWN = 10


class JoinError(ValueError):
    """The predictions and the tile table do not match one to one."""


def _show(values: Iterable[object]) -> str:
    values = sorted(values, key=str)
    shown = ", ".join(map(str, values[:SHOWN]))
    rest = len(values) - SHOWN
    return f"{shown} (+{rest} more)" if rest > 0 else shown


def slide_names(slides: pd.DataFrame) -> pd.Series:
    """The name of every slide, the stem of its ``path``, indexed by ``id``.

    Raises:
        JoinError: If an id repeats or two ids share one name.
    """
    ids = slides["id"]
    repeated = ids[ids.duplicated()].unique()
    if len(repeated):
        raise JoinError(f"slide ids repeated in the slide table: {_show(repeated)}")
    names = pd.Series(
        [Path(path).stem for path in slides["path"]], index=ids, name="slide"
    )
    shared = names[names.duplicated(keep=False)]
    if len(shared):
        pairs = [f"{name}: {id_}" for id_, name in shared.items()]
        raise JoinError(f"slide names shared by several ids: {_show(pairs)}")
    return names


def read_predictions(directory: Path) -> pd.DataFrame:
    """Every ``<slide>.parquet`` in ``directory`` as columns slide, x, y, prediction.

    Raises:
        JoinError: If ``(x, y)`` repeats within one file.
    """
    frames = []
    for path in sorted(directory.glob("*.parquet")):
        frame = pd.read_parquet(path, columns=["x", "y", "prediction"])
        repeated = frame[frame.duplicated(["x", "y"], keep=False)]
        if len(repeated):
            tiles = {(x, y) for x, y in zip(repeated["x"], repeated["y"], strict=True)}
            raise JoinError(f"(x, y) repeated in {path.name}: {_show(tiles)}")
        frames.append(frame.assign(slide=path.stem))
    if not frames:
        empty = {"slide": "object", "x": "int64", "y": "int64", "prediction": "float32"}
        return pd.DataFrame({c: pd.Series(dtype=t) for c, t in empty.items()})
    return pd.concat(frames, ignore_index=True)[["slide", "x", "y", "prediction"]]


def fetch_predictions(
    uri: str, directory: Path
) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    """Download the prediction files at ``uri`` into ``directory`` and read them.

    Returns the ``read_predictions`` table and the provenance of every file
    read: ``uri``, ``file`` and its ``sha256``. No upstream artifact has a
    version, so the hash of what was read is the data identifier. Every stage
    that reads predictions comes through here, so they all hash alike.
    """
    local = Path(mlflow.artifacts.download_artifacts(uri, dst_path=str(directory)))
    inputs = [
        {
            "uri": uri,
            "file": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        for path in sorted(local.glob("*.parquet"))
    ]
    return read_predictions(local), inputs


def join_predictions(
    tiles: pd.DataFrame, slides: pd.DataFrame, predictions: pd.DataFrame
) -> pd.DataFrame:
    """The tile table with the slide name and the ``prediction`` of each tile.

    ``tiles`` holds ``slide_id``, ``x``, ``y`` and any other columns (labels,
    reasons), ``slides`` holds ``id`` and ``path``, ``predictions`` is the
    output of ``read_predictions``. A slide with no tiles needs no file.

    ``tiles`` must hold exactly the slides the prediction run covered, e.g.
    only the validation fold of an out-of-fold run. The join is one to one
    on purpose: every tile must meet a prediction, so a tile table of all
    slides against the predictions of one fold fails on every other slide.
    Narrow the tile table before the join; do not relax this check.

    Raises:
        JoinError: If any property of the module docstring fails.
    """
    names = slide_names(slides)

    unknown = set(tiles["slide_id"]) - set(names.index)
    if unknown:
        raise JoinError(f"tile slide ids not in the slide table: {_show(unknown)}")
    tiles = tiles.assign(slide=tiles["slide_id"].map(names))

    repeated = tiles[tiles.duplicated(["slide", "x", "y"], keep=False)]
    if len(repeated):
        keys = set(repeated[["slide_id", "x", "y"]].itertuples(index=False, name=None))
        raise JoinError(f"(slide_id, x, y) repeated in the tile table: {_show(keys)}")

    orphans = set(predictions["slide"]) - set(names)
    if orphans:
        raise JoinError(f"prediction files without a slide: {_show(orphans)}")
    missing = set(tiles["slide"]) - set(predictions["slide"])
    if missing:
        raise JoinError(f"slides with tiles but no prediction file: {_show(missing)}")

    joined = tiles.merge(
        predictions, on=["slide", "x", "y"], how="outer", indicator=True
    )
    for side, where in (("left_only", "tile table"), ("right_only", "predictions")):
        alone = joined[joined["_merge"] == side]
        if len(alone):
            keys = set(alone[["slide", "x", "y"]].itertuples(index=False, name=None))
            raise JoinError(f"tiles only in the {where}: {_show(keys)}")
    if not len(joined) == len(tiles) == len(predictions):
        raise JoinError(
            f"{len(joined)} joined rows from {len(tiles)} tiles"
            f" and {len(predictions)} predictions"
        )
    return joined.drop(columns="_merge")
