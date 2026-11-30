"""Per-tile annotation coverage, flags and annotated sections for HunCRC.

``central_half`` is the 112 px centre of a 224 px tile, the convention of the
tiling's LG/HG columns; ``full`` is the whole tile. Coverage
columns end in ``_half`` or ``_full``; the ``annot_<class>`` columns are never read.
"""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import hydra
import mlflow.artifacts
import numpy as np
import pandas as pd
import ray
import shapely
from numpy.typing import ArrayLike, NDArray
from omegaconf import DictConfig
from rationai.masks import process_items
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from ratiopath.parsers import EMPAIAParser
from shapely import Polygon
from sklearn.cluster import DBSCAN

from preprocessing.huncrc_tiles import (
    HG,
    LG,
    check_splits,
    load_slide_table,
    load_tiles,
    split_slides,
)
from preprocessing.mlflow_status import fail_run_on_error
from preprocessing.tiling import create_full_roi, create_half_roi, generate_generators


CARCINOMA_CLASSES = ["adenocarcinoma", "suspicious_for_invasion", "tumor_necrosis"]
CLASSES = [
    LG,
    HG,
    "normal",
    *CARCINOMA_CLASSES,
    "inflammation",
    "artifact",
    "resection_edge",
]
FULLY_INSIDE = 1 - 1e-9


def check_squares(annot_path: Path) -> None:
    """Reject any annotation item that is not an axis-aligned rectangle.

    Only the coverage of rectangles is verified against the tiling. The parser
    skips items that are neither polygons nor points, so every item is checked.
    """
    parser = EMPAIAParser(annot_path)
    for item in parser.annotations["items"]:
        if item["type"] != "polygon":
            raise ValueError(
                f"{annot_path}: {item['name']} item has shape {item['type']!r}, "
                "expected an axis-aligned rectangle"
            )

    polygons = np.array(list(parser.get_polygons()), dtype=object)
    envelopes = shapely.envelope(polygons)
    same = shapely.equals_exact(
        shapely.normalize(polygons), shapely.normalize(envelopes)
    )
    for polygon in polygons[~same]:
        raise ValueError(
            f"{annot_path}: {polygon.wkt} is not an axis-aligned rectangle"
        )


def tile_roi(region: str, tile_extent: int = 224) -> Polygon:
    match region:
        case "full":
            return create_full_roi(tile_extent)
        case "central_half":
            return create_half_roi(tile_extent)
        case _:
            raise ValueError(f"unknown region {region!r}")


def tile_geometries(
    annot_path: Path,
    x: ArrayLike,
    y: ArrayLike,
    region: str,
    classes: list[str],
    tile_extent: int = 224,
    downsample: float = 4.0,
) -> NDArray[np.object_]:
    """(tiles, classes) array of the annotated geometry inside ``region``."""
    coords: list[Any] = list(np.stack([x, y], axis=1))
    generators = generate_generators(
        annot_path, tile_roi(region, tile_extent), coords, downsample, classes
    )
    return np.stack([np.array(list(g), dtype=object) for g in generators], axis=1)


def tile_coverage(
    annot_path: Path,
    x: ArrayLike,
    y: ArrayLike,
    region: str,
    tile_extent: int = 224,
    downsample: float = 4.0,
) -> dict[str, NDArray[np.float64]]:
    """Covered fraction of ``region`` of every tile, for every class."""
    check_squares(annot_path)
    geometries = tile_geometries(
        annot_path, x, y, region, CLASSES, tile_extent, downsample
    )
    coverage = shapely.area(geometries) / tile_roi(region, tile_extent).area
    return dict(zip(CLASSES, coverage.T, strict=True))


def annotation_flags(
    annot_path: Path,
    x: ArrayLike,
    y: ArrayLike,
    tile_extent: int = 224,
    downsample: float = 4.0,
) -> pd.DataFrame:
    """Coverage columns (``_half`` / ``_full``) and flags of every tile.

    - ``normal``: central half fully inside normal squares;
    - ``strict_normal``: normal, and no LG/HG anywhere in the full tile;
    - ``carcinoma``: central half fully inside the union of carcinoma squares;
    - ``carcinoma_any``: central half touches a carcinoma square;
    - ``annotated``: central half touches a square of any class.
    """
    check_squares(annot_path)
    grid = (tile_extent, downsample)
    half_area = tile_roi("central_half", tile_extent).area
    full_area = tile_roi("full", tile_extent).area

    geometries = tile_geometries(annot_path, x, y, "central_half", CLASSES, *grid)
    half = shapely.area(geometries) / half_area
    full = (
        shapely.area(tile_geometries(annot_path, x, y, "full", [LG, HG], *grid))
        / full_area
    )
    columns = [CLASSES.index(name) for name in CARCINOMA_CLASSES]
    carcinoma = shapely.area(shapely.union_all(geometries[:, columns], axis=1))

    tiles = pd.DataFrame(half, columns=[f"{name}_half" for name in CLASSES])
    normal = tiles["normal_half"] >= FULLY_INSIDE
    return tiles.assign(
        **{f"{LG}_full": full[:, 0], f"{HG}_full": full[:, 1]},
        normal=normal,
        strict_normal=normal & (full == 0).all(axis=1),
        carcinoma=carcinoma / half_area >= FULLY_INSIDE,
        carcinoma_any=carcinoma > 0,
        annotated=(half > 0).any(axis=1),
    )


def annotated_sections(
    x: ArrayLike, y: ArrayLike, annotated: ArrayLike, eps: float
) -> NDArray[np.bool_]:
    """Tiles of the connected tissue pieces that contain an annotated tile.

    Tiles at most ``eps`` apart are connected (``min_samples=1`` makes DBSCAN
    plain connected components). ``filter_tiles`` is not used because it splits
    only on x, and tissue pieces often share their x range.
    """
    pieces = DBSCAN(eps=eps, min_samples=1).fit_predict(np.stack([x, y], axis=1))
    return np.isin(pieces, pieces[np.asarray(annotated)])


def annotate_slide(
    slide: pd.Series, tiles: pd.DataFrame, annot_folder: Path, eps_strides: float
) -> pd.DataFrame:
    """Flags and annotated sections of one slide.

    Raises:
        ValueError: If the computed LG/HG coverage differs from the tiling.
    """
    tiles = tiles.reset_index(drop=True)
    flags = annotation_flags(
        annot_folder / f"{slide['name']}.json",
        tiles["x"],
        tiles["y"],
        slide["tile_extent_x"],
        slide["downsample"],
    )
    for column in (LG, HG):
        different = flags[f"{column}_half"] != tiles[column]  # also true for NaN
        if different.any():
            raise ValueError(
                f"{slide['name']}: {column} differs from the tiling "
                f"on {different.sum()} tiles"
            )

    flags["annotated_section"] = annotated_sections(
        tiles["x"], tiles["y"], flags["annotated"], eps_strides * slide["stride_x"]
    )
    return pd.concat([tiles[["slide_id", "x", "y"]], flags], axis=1)


@ray.remote
def process_slide(
    item: tuple[pd.Series, pd.DataFrame],
    annot_folder: Path,
    eps_strides: float,
    output_dir: Path,
) -> None:
    slide, tiles = item
    result = annotate_slide(slide, tiles, annot_folder, eps_strides)

    # Renamed when complete, so a partial file never counts as finished.
    partial = output_dir / f"{slide['name']}.partial"
    result.to_parquet(partial)
    os.replace(partial, output_dir / "tiles" / f"{slide['name']}.parquet")
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S} {slide['name']}: {len(result)} tiles")


def slide_items(
    tiling: Path, slide_csv: Path | str, splits: list[str], done: set[str]
) -> list[tuple[pd.Series, pd.DataFrame]]:
    """Unfinished slides of ``splits`` with their tiles; test_final is refused."""
    slides = pd.read_parquet(tiling / "slides")
    table = load_slide_table(slides, pd.read_csv(slide_csv, dtype=str))
    todo = split_slides(table, splits)
    files = sorted((tiling / "tiles").glob("*.parquet"))
    groups = load_tiles(None, table, splits, files=files).groupby("slide_id")

    grid = slides[["id", "tile_extent_x", "stride_x", "downsample"]]
    return [
        (slide, groups.get_group(slide["id"]))
        for _, slide in todo.merge(grid, on="id").iterrows()
        if slide["name"] not in done
    ]


def check_inputs(output_dir: Path, inputs: dict[str, Any]) -> None:
    """Refuse to resume in an ``output_dir`` that was started with other inputs."""
    path = output_dir / "inputs.json"
    if not path.exists():
        path.write_text(json.dumps(inputs))
    elif json.loads(path.read_text()) != inputs:
        raise ValueError(f"{output_dir} was started with other inputs, see {path}")


@with_cli_args(["+preprocessing=annotation_coverage"])
@hydra.main(config_path="../configs", config_name="preprocessing", version_base=None)
@fail_run_on_error
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    dataset = config.dataset
    check_splits(dataset.splits)
    output_dir = Path(config.output_dir)
    (output_dir / "tiles").mkdir(parents=True, exist_ok=True)
    check_inputs(
        output_dir,
        {
            "tiling": dataset.mlflow_uris.tiling,
            "annot_path": dataset.annot_path,
            "splits": list(dataset.splits),
            "section_eps_strides": config.section_eps_strides,
        },
    )

    tiling = Path(mlflow.artifacts.download_artifacts(dataset.mlflow_uris.tiling))
    done = {path.stem for path in (output_dir / "tiles").glob("*.parquet")}
    process_items(
        slide_items(tiling, dataset.slide_csv, list(dataset.splits), done),
        process_slide,
        fn_kwargs={
            "annot_folder": Path(dataset.annot_path),
            "eps_strides": config.section_eps_strides,
            "output_dir": output_dir,
        },
        max_concurrent=config.max_concurrent,
    )

    logger.log_artifacts(str(output_dir / "tiles"), config.mlflow_artifact_path)


if __name__ == "__main__":
    with ray.init(runtime_env={"excludes": [".git", ".venv"]}):  # type: ignore[call-arg]
        main()
