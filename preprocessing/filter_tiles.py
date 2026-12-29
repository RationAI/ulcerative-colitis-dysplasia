"""Tile filtering (IBD-45).

``filter_tiles`` drops only tiles we cannot trust and adds
``dist_to_lesion_um``; training decides what the kept tiles mean (labels come
from the class coverages, the slide ``category`` and the distance).

Cohort policy (``+experiment/preprocessing/filter=<cohort>``):

- ``section_rule``: which tiles belong to the annotated section
  - ``annotated_column`` (IKEM): the x-column of tissue sections that carries
    annotations (pathologists annotate one column of serial sections)
  - ``annotated_tiles`` (HunCRC): tiles with ``annotation > 0`` (the annotated
    section is fully annotated, ``normal`` included)
- ``negative_slide_category``: slides of this ``category`` are normal
  throughout, so all their tiles are kept
- ``lesion_classes``: classes that ``dist_to_lesion_um`` is measured to
"""

import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import hydra
import mlflow
import numpy as np
import pandas as pd
import ray
from omegaconf import DictConfig
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from scipy.ndimage import binary_dilation, distance_transform_edt


@dataclass
class FilterPolicy:
    """Cohort filter policy (see the module docstring)."""

    section_rule: str = "annotated_column"
    negative_slide_category: str | None = None
    lesion_classes: list[str] = field(default_factory=list)

    @classmethod
    def from_config(cls, config: DictConfig) -> "FilterPolicy":
        policy = cls(
            section_rule=config.get("section_rule", "annotated_column"),
            negative_slide_category=config.get("negative_slide_category"),
            lesion_classes=list(config.get("lesion_classes") or []),
        )
        if policy.section_rule not in ("annotated_column", "annotated_tiles"):
            raise ValueError(f"unknown section_rule {policy.section_rule!r}")
        return policy


def filter_slide_tiles_annotated_column(group: pd.DataFrame) -> pd.DataFrame:
    """Filters tiles within a single slide to keep only the tissue section (column)
    containing annotations.

    Whole Slide Images (WSIs) in this dataset often contain a grid of multiple
    tissue sections (e.g., a 3x4 grid creating 3 distinct vertical columns).
    Pathologists typically only annotate one of these columns. Tiles from
    unannotated sections may appear negative but are actually "unknown" and
    should be discarded to prevent false negatives.

    The function identifies tissue columns by clustering tiles based on their
    x-coordinates using a dynamic gap threshold.

    Logic:
    1. If the slide has zero total annotations, all tiles are kept (treated as
       a true negative slide).
    2. Clusters are identified by finding large jumps in the x-axis (gaps > 50%
       of the maximum observed gap).
    3. If annotations exist, the function identifies which cluster(s) they fall
       into.
    4. Only tiles belonging to the annotated cluster are returned.

    Args:
        group: A Pandas DataFrame containing all tiles for a specific
            ``slide_id``. Must include ``x`` and ``annotation`` columns.

    Returns:
        A DataFrame containing only the tiles from the annotated tissue
        column, with the temporary cluster ID removed.
    """  # noqa: D205
    if group["annotation"].sum() == 0:
        return group

    sorted_group = group.sort_values("x").copy()

    unique_x = sorted_group["x"].drop_duplicates().sort_values()
    x_diffs = unique_x.diff()

    dynamic_gap_threshold = x_diffs.max() * 0.50
    clusters = (x_diffs > dynamic_gap_threshold).cumsum().fillna(0)
    x_to_cluster = dict(zip(unique_x, clusters, strict=True))

    sorted_group["_cluster"] = sorted_group["x"].map(x_to_cluster)

    valid_clusters = sorted_group.groupby("_cluster")["annotation"].sum()
    valid_ids = valid_clusters[valid_clusters > 0].index

    filtered = sorted_group[sorted_group["_cluster"].isin(valid_ids)]

    return filtered.drop(columns=["_cluster"])


def dist_to_lesion_um(
    group: pd.DataFrame,
    lesion_classes: list[str],
    tile_extent: int,
    stride: int,
    mpp: float,
) -> np.ndarray:
    """Edge-to-edge distance (um) from each tile to the nearest lesion tile.

    A lesion tile has coverage > 0 of any of ``lesion_classes``. Lesion tiles,
    and tiles overlapping or touching one, get 0; slides without a lesion get
    ``inf``.

    Exact on the tile grid: with ``k = tile_extent / stride``, the edge distance
    between two tiles ``g`` grid steps apart is ``stride * ||max(0, |g| - k)||``,
    which is the Euclidean grid distance to the lesion tiles dilated by ``k``
    steps in each direction.
    """
    cols = [c for c in lesion_classes if c in group.columns]
    lesion = (group[cols] > 0).any(axis=1).to_numpy() if cols else np.zeros(0)
    if not lesion.any():
        return np.full(len(group), np.inf)

    if tile_extent % stride:
        raise ValueError(
            f"tile_extent {tile_extent} is not a multiple of stride {stride}"
        )
    k = tile_extent // stride

    gx = (group["x"].to_numpy() // stride).astype(np.int64)
    gy = (group["y"].to_numpy() // stride).astype(np.int64)
    #: Pad by k so the dilation never clips at the border.
    ox, oy = gx.min() - k, gy.min() - k
    gx, gy = gx - ox, gy - oy
    grid = np.zeros((gy.max() + k + 1, gx.max() + k + 1), dtype=bool)
    grid[gy[lesion], gx[lesion]] = True

    near = binary_dilation(grid, structure=np.ones((2 * k + 1, 2 * k + 1), dtype=bool))
    steps = distance_transform_edt(~near)
    return steps[gy, gx] * stride * mpp


def process_slide(
    group: pd.DataFrame,
    policy: FilterPolicy,
    slides: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Apply the cohort policy to all tiles of one slide."""
    slide = slides[group["slide_id"].iloc[0]]

    group = group.copy()
    group["dist_to_lesion_um"] = dist_to_lesion_um(
        group,
        policy.lesion_classes,
        tile_extent=int(slide["tile_extent_x"]),
        stride=int(slide["stride_x"]),
        mpp=float(slide["mpp_x"]),
    )

    if policy.negative_slide_category is not None:
        is_negative = slide["category"] == policy.negative_slide_category
    else:
        is_negative = float(group["annotation"].sum()) == 0.0

    if is_negative:
        #: The slide-level diagnosis covers the whole slide (negative slides are
        #: normal throughout), so every section is trusted.
        kept = group
    elif policy.section_rule == "annotated_tiles":
        kept = group[group["annotation"] > 0]
    else:
        kept = filter_slide_tiles_annotated_column(group)

    kept = kept.copy()
    kept["from_negative_slide"] = is_negative
    return kept


@with_cli_args(["+preprocessing=filter_tiles"])
@hydra.main(config_path="../configs", config_name="preprocessing", version_base=None)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    policy = FilterPolicy.from_config(config)

    with tempfile.TemporaryDirectory() as tmpdir:
        for split, split_uri in config.dataset.mlflow_uris.tiling.items():
            local_dir = Path(mlflow.artifacts.download_artifacts(split_uri))

            slides_path = local_dir / "slides"
            tiles_path = local_dir / "tiles"

            #: One row per slide (tiling copies every dataset.csv column into it,
            #: `category` included); small enough to pass to every group.
            slides_df = ray.data.read_parquet(str(slides_path)).to_pandas()
            slides = slides_df.set_index("id").to_dict(orient="index")

            filtered = (
                ray.data.read_parquet(str(tiles_path))
                .groupby("slide_id")
                .map_groups(
                    process_slide,  # type: ignore[arg-type]
                    fn_args=(policy, slides),
                    batch_format="pandas",
                )
            )

            save_dir = Path(tmpdir) / split
            save_dir.mkdir(parents=True, exist_ok=True)

            rows = config.row_per_file
            ray.data.read_parquet(str(slides_path)).write_parquet(
                str(save_dir / "slides"), min_rows_per_file=rows
            )
            filtered.write_parquet(str(save_dir / "tiles"), min_rows_per_file=rows)

        logger.log_artifacts(tmpdir, config.mlflow_artifact_path)


if __name__ == "__main__":
    ray.init(runtime_env={"excludes": [".git", ".venv"]})
    try:
        main()
    finally:
        ray.shutdown()
