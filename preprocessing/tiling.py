import re
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import hydra
import mlflow.artifacts
import numpy as np
import pandas as pd
import pyvips
import ray
import shapely
from mlflow.artifacts import download_artifacts
from numpy.typing import NDArray
from omegaconf import DictConfig
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from ratiopath.parsers import EMPAIAParser
from ratiopath.ray import read_slides
from ratiopath.tiling import grid_tiles, tile_annotations, tile_overlay_overlap
from ratiopath.tiling.utils import row_hash
from ray.data.expressions import col
from shapely import Polygon, STRtree
from shapely.geometry import box
from shapely.geometry.base import BaseGeometry


QC_BLUR_MEAN_COLUMN = "mean_coverage(Piqe)"
QC_ARTIFACTS_MEAN_COLUMN = "mean_coverage(ResidualArtifactsAndCoverage)"
#: Per-pixel QC masks in the QC service's output layout (#35).
QC_SUBFOLDERS = {
    "blur": "Piqe/blur_score_per_pixel",
    "artifacts": "ResidualArtifactsAndCoverage/artifacts_per_pixel",
}


def qc_key(name: str) -> str:
    """HunCRC workaround: the QC service writes numeric slide names without their
    zero padding ("001" -> "1"), so numeric names are compared without it.
    """  # noqa: D205
    return name.lstrip("0") or "0" if name.isdigit() else name


def qc_agg(row: dict[str, Any], df: pd.DataFrame) -> dict[str, Any]:
    qc_df = cast("pd.Series", df.loc[qc_key(Path(row["path"]).stem)])

    row["blur_mean"] = qc_df[QC_BLUR_MEAN_COLUMN]
    row["artifacts_mean"] = qc_df[QC_ARTIFACTS_MEAN_COLUMN]

    return row


def add_slide_metadata(row: dict[str, Any], df: pd.DataFrame) -> dict[str, Any]:
    """Copy every column of the split CSV row (matched by slide stem) into the slide row."""
    meta = df.loc[Path(row["path"]).stem]
    clash = set(meta.index) & set(row)
    if clash:
        raise ValueError(f"split columns clash with slide columns: {sorted(clash)}")
    row.update(meta.to_dict())
    return row


def add_mask_paths(
    row: dict[str, Any],
    qc_folder: Path,
    tissue_folder: Path,
    epithelium_folder: Path,
) -> dict[str, Any]:
    stem = Path(row["path"]).stem
    row["tissue_mask_path"] = str(tissue_folder / f"{stem}.tiff")
    row["epithelium_mask_path"] = str(epithelium_folder / f"{stem}.tiff")
    for key, subfolder in QC_SUBFOLDERS.items():
        row[f"{key}_mask_path"] = str(qc_folder / subfolder / f"{stem}.tiff")

    return row


def create_half_roi(tile_extent: int) -> Polygon:
    offset = tile_extent // 4
    size = tile_extent // 2
    return box(offset, offset, offset + size, offset + size)


def create_full_roi(tile_extent: int) -> Polygon:
    return box(0, 0, tile_extent, tile_extent)


def tissue_candidates(
    mask_path: str,
    coords: NDArray[np.int64],
    tile_extent: int,
    slide_extent: tuple[int, int],
) -> NDArray[np.bool_]:
    """Tiles with any tissue-mask pixel within one tile of their box.

    Every other tile has no tissue in its central half, so the tissue filter would
    drop it anyway; it is not worth a row. A scanned slide is mostly background (a
    HunCRC grid has over a million positions and a few tens of thousands with
    tissue), so this decides how many rows the rest of the pipeline handles. The
    one-tile margin is deliberately generous: this only has to never lose a tile
    that the exact tissue filter would keep.
    """
    mask = pyvips.Image.new_from_file(mask_path)[0]
    scale_x = mask.width / slide_extent[0]
    scale_y = mask.height / slide_extent[1]

    #: Coarse grid: a cell is about half a tile of mask pixels and is True if any
    #: of them is tissue. Padded first so the reduction never drops an edge.
    block = max(1, int(tile_extent * min(scale_x, scale_y) / 2))
    padded = (mask > 0).embed(
        0, 0, -(-mask.width // block) * block, -(-mask.height // block) * block
    )
    coarse = padded.cast("float").shrink(block, block).numpy() > 0
    rows, cols = coarse.shape
    integral = np.zeros((rows + 1, cols + 1), dtype=np.int64)
    integral[1:, 1:] = coarse.cumsum(axis=0).cumsum(axis=1)

    def cells(start: NDArray[np.float64], scale: float, count: int) -> Any:
        margin = tile_extent * scale
        first = np.floor((start * scale - margin) / block)
        last = np.floor(((start + tile_extent) * scale + margin) / block)
        return (
            np.clip(first, 0, count - 1).astype(np.int64),
            np.clip(last, 0, count - 1).astype(np.int64) + 1,
        )

    col0, col1 = cells(coords[:, 0].astype(np.float64), scale_x, cols)
    row0, row1 = cells(coords[:, 1].astype(np.float64), scale_y, rows)
    tissue = (
        integral[row1, col1]
        - integral[row0, col1]
        - integral[row1, col0]
        + integral[row0, col0]
    )
    return tissue > 0


#: Tiles are matched against the annotations in chunks, so a grid of millions of
#: tiles never holds all its boxes at once.
QUERY_CHUNK = 200_000


def annotated_parts(
    annot_path: str,
    full_roi: BaseGeometry,
    coords: NDArray[np.int64],
    downsample: float,
    target_groups: list[str],
) -> dict[int, list[BaseGeometry]]:
    """Per tile that touches an annotation: the annotated part of the whole tile, per class.

    Keys index ``coords``; geometries are in tile-level coordinates. Most of a
    slide's grid is far from any annotation (a HunCRC grid has over a million
    tiles and a few thousand annotated ones), so the tile boxes are first matched
    against the annotation index and only the matches get the exact intersection.
    A tile that is not returned has no annotation.
    """
    #: full_roi is the tile box at the origin, so its upper bound is the extent.
    extent = full_roi.bounds[2] * downsample
    parts: dict[int, list[BaseGeometry]] = {}
    parser = EMPAIAParser(annot_path)
    for class_index, label in enumerate(target_groups):
        polygons = []
        for p in parser.get_polygons(name=rf"^{re.escape(label)}$"):
            if p.is_empty or p.area == 0:
                continue
            if not p.is_valid:
                p = p.buffer(0)
            if not p.is_empty and p.area > 0:
                polygons.append(p)
        if not polygons:
            continue

        tree = STRtree(polygons)
        matches = []
        for start in range(0, len(coords), QUERY_CHUNK):
            #: The same level-0 box that tile_annotations intersects with.
            xy = coords[start : start + QUERY_CHUNK] * downsample
            boxes = shapely.box(
                xy[:, 0], xy[:, 1], xy[:, 0] + extent, xy[:, 1] + extent
            )
            matches.append(
                np.unique(tree.query(boxes, predicate="intersects")[0]) + start
            )
        tile_indices = np.concatenate(matches)

        class_parts = tile_annotations(
            polygons, full_roi, coords[tile_indices], downsample
        )
        for tile_index, part in zip(tile_indices, class_parts, strict=True):
            tile_parts = parts.setdefault(
                int(tile_index), [Polygon() for _ in target_groups]
            )
            tile_parts[class_index] = part

    return parts


def class_coverages(
    coord: tuple[int, int],
    class_polys: list[BaseGeometry],
    target_groups: list[str],
    class_names: dict[str, str],
    full_tile_classes: set[str],
    full_tile_also: set[str],
    tile_extent: int,
) -> dict[str, float]:
    """Fraction of the tile covered by each class, plus ``annotation``.

    Lesion classes are measured on the central half of the tile (the region that
    decides a positive label). Classes in ``full_tile_classes`` (normal,
    inflammation) are measured on the whole tile, because a negative tile must be
    negative everywhere the model sees. Classes in ``full_tile_also`` (output names)
    additionally get a ``<name>_full`` column with their whole-tile coverage.
    ``annotation`` is the sum of the whole-tile coverages of all classes (not their
    union), so it can exceed 1 where classes overlap.
    """
    tile_area = float(tile_extent * tile_extent)
    x, y = coord
    half = create_half_roi(tile_extent)
    half = box(*(v + o for v, o in zip(half.bounds, (x, y, x, y), strict=True)))
    half_area = half.area

    coverages: dict[str, float] = {}
    for label, poly in zip(target_groups, class_polys, strict=True):
        name = class_names.get(label, label)
        if label in full_tile_classes:
            coverages[name] = poly.area / tile_area
        else:
            coverages[name] = poly.intersection(half).area / half_area
        if name in full_tile_also:
            coverages[f"{name}_full"] = poly.area / tile_area
    coverages["annotation"] = sum(p.area for p in class_polys) / tile_area
    return coverages


def tile(
    row: dict[str, Any],
    target_groups: list[str],
    class_names: dict[str, str],
    full_tile_classes: set[str],
    full_tile_also: set[str],
) -> Iterator[dict[str, Any]]:
    coords = np.asarray(
        list(
            grid_tiles(
                slide_extent=(row["extent_x"], row["extent_y"]),
                tile_extent=(row["tile_extent_x"], row["tile_extent_y"]),
                stride=(row["stride_x"], row["stride_y"]),
            )
        )
    )
    tile_extent = int(row["tile_extent_x"])
    full_roi = create_full_roi(tile_extent)
    coords = coords[
        tissue_candidates(
            row["tissue_mask_path"],
            coords,
            tile_extent,
            (row["extent_x"], row["extent_y"]),
        )
    ]
    if len(coords) == 0:
        return

    if row["annot_path"] == "NEGATIVE":
        parts: dict[int, list[BaseGeometry]] = {}
    else:
        parts = annotated_parts(
            row["annot_path"], full_roi, coords, row["downsample"], target_groups
        )

    def coverages(coord: Any, class_polys: list[BaseGeometry]) -> dict[str, float]:
        return class_coverages(
            coord,
            class_polys,
            target_groups,
            class_names,
            full_tile_classes,
            full_tile_also,
            tile_extent,
        )

    #: Every tile without annotation has the same, all-zero coverages.
    no_coverage = coverages((0, 0), [Polygon() for _ in target_groups])

    #: Yielded one by one: Ray builds the output blocks as it goes, so a slide's
    #: whole grid is never held in memory as one list.
    for index, coord in enumerate(coords):
        yield {
            "tile_x": coord[0],
            "tile_y": coord[1],
            "path": row["path"],
            "slide_id": row["id"],
            "level": row["level"],
            "tile_extent_x": row["tile_extent_x"],
            "tile_extent_y": row["tile_extent_y"],
            "mpp_x": row["mpp_x"],
            "mpp_y": row["mpp_y"],
            "clarity": row.get("clarity"),
            "fold": row.get("fold"),
            "tissue_mask_path": row["tissue_mask_path"],
            "epithelium_mask_path": row["epithelium_mask_path"],
            "blur_mask_path": row["blur_mask_path"],
            "artifacts_mask_path": row["artifacts_mask_path"],
            **(coverages(coord, parts[index]) if index in parts else no_coverage),
        }


def extract_coverages(row: dict[str, Any], *cols: str) -> dict[str, Any]:
    for c in cols:
        overlap = row[f"{c}_overlap"]
        expectation = 0.0
        for key, value in overlap.items():
            if value is None:
                continue
            expectation += int(key) * value
        row[c] = expectation / 255

    return row


def filter_tissue(row: dict[str, Any], threshold: float) -> bool:
    return row["tissue"] >= threshold


def select(row: dict[str, Any], class_columns: list[str]) -> dict[str, Any]:
    selected_row = {
        "slide_id": row["slide_id"],
        "x": row["tile_x"],
        "y": row["tile_y"],
        "tissue": row["tissue"],
        "annotation": row["annotation"],
        "epithelium": row["epithelium"],
        "blur": row["blur"],
        "artifacts": row["artifacts"],
        "clarity": row.get("clarity"),
        "fold": row.get("fold"),
    }

    for name in class_columns:
        selected_row[name] = row[name]

    return selected_row


def tiling(
    df: pd.DataFrame,
    qc_folder: Path,
    tissue_folder: Path,
    epithelium_folder: Path,
    tile_extent: int,
    stride: int,
    mpp: float,
    tissue_threshold: float,
    target_groups: list[str],
    class_names: dict[str, str],
    full_tile_classes: set[str],
    full_tile_also: set[str],
) -> tuple[ray.data.Dataset, ray.data.Dataset]:
    qc_df = pd.read_csv(
        qc_folder / "qc_metrics.csv", index_col="slide_name", dtype={"slide_name": str}
    )
    qc_df.index = qc_df.index.map(qc_key)
    class_columns = [class_names.get(label, label) for label in target_groups]
    class_columns += [f"{n}_full" for n in class_columns if n in full_tile_also]

    paths = df["slide_path"].tolist()

    slides = (
        read_slides(paths, tile_extent=tile_extent, stride=stride, mpp=mpp)
        .map(row_hash)
        .map(qc_agg, fn_args=(qc_df,))  # pyright: ignore[reportArgumentType]
        .map(add_slide_metadata, fn_args=(df,))  # pyright: ignore[reportArgumentType]
    )

    half_roi = create_half_roi(tile_extent)
    full_roi = create_full_roi(tile_extent)

    tiles = (
        slides.map(
            add_mask_paths,  # pyright: ignore[reportArgumentType]
            fn_args=(qc_folder, tissue_folder, epithelium_folder),
        )
        .flat_map(
            tile,
            fn_args=(target_groups, class_names, full_tile_classes, full_tile_also),
        )
        .repartition(target_num_rows_per_block=4096)
        .with_column(
            "tissue_overlap",
            tile_overlay_overlap(
                half_roi,
                col("tissue_mask_path"),
                col("tile_x"),
                col("tile_y"),
                col("mpp_x"),
                col("mpp_y"),
            ),  # pyright: ignore[reportCallIssue]
        )
        .map(extract_coverages, fn_args=("tissue",))  # pyright: ignore[reportArgumentType]
        .filter(filter_tissue, fn_args=(tissue_threshold,))  # pyright: ignore[reportArgumentType]
        .with_column(
            "blur_overlap",
            tile_overlay_overlap(
                full_roi,
                col("blur_mask_path"),
                col("tile_x"),
                col("tile_y"),
                col("mpp_x"),
                col("mpp_y"),
            ),  # pyright: ignore[reportCallIssue]
        )
        .with_column(
            "artifacts_overlap",
            tile_overlay_overlap(
                full_roi,
                col("artifacts_mask_path"),
                col("tile_x"),
                col("tile_y"),
                col("mpp_x"),
                col("mpp_y"),
            ),  # pyright: ignore[reportCallIssue]
        )
        .with_column(
            "epithelium_overlap",
            tile_overlay_overlap(
                half_roi,
                col("epithelium_mask_path"),
                col("tile_x"),
                col("tile_y"),
                col("mpp_x"),
                col("mpp_y"),
            ),  # pyright: ignore[reportCallIssue]
        )
        .map(extract_coverages, fn_args=("blur", "artifacts", "epithelium"))  # pyright: ignore[reportArgumentType]
        .map(select, fn_args=(class_columns,))  # pyright: ignore[reportArgumentType]
    )

    return slides, tiles


@with_cli_args(["+preprocessing=tiling"])
@hydra.main(config_path="../configs", config_name="preprocessing", version_base=None)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    qc_folder = Path(download_artifacts(config.dataset.mlflow_uris.qc))
    tissue_folder = Path(download_artifacts(config.dataset.mlflow_uris.tissue))
    epithelium_folder = Path(download_artifacts(config.dataset.mlflow_uris.epithelium))

    for name, split_uri in config.dataset.mlflow_uris.splits.items():
        split = pd.read_csv(
            download_artifacts(split_uri),
            index_col="slide_id",
            dtype={"slide_id": str, "case_id": str},
        )

        ds_slides, ds_tiles = tiling(
            split,
            qc_folder=qc_folder,
            tissue_folder=tissue_folder,
            epithelium_folder=epithelium_folder,
            tile_extent=config.tile_extent,
            stride=config.stride,
            mpp=config.mpp,
            tissue_threshold=config.tissue_threshold,
            target_groups=list(config.dataset.target_groups),
            class_names=dict(config.dataset.get("class_names") or {}),
            full_tile_classes=set(config.full_tile_classes),
            full_tile_also=set(config.full_tile_also),
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            save_dir = Path(tmpdir) / name
            save_dir.mkdir(parents=True, exist_ok=True)
            rows = config.row_per_file
            ds_slides.write_parquet(str(save_dir / "slides"), min_rows_per_file=rows)
            ds_tiles.write_parquet(str(save_dir / "tiles"), min_rows_per_file=rows)

            mlflow.log_artifacts(tmpdir, config.mlflow_artifact_path)


if __name__ == "__main__":
    ray.init(runtime_env={"excludes": [".git", ".venv"]})
    try:
        main()
    finally:
        ray.shutdown()
