"""Tile filtering.

Cohort-generic core (all cohorts): keep only the annotated section of each
slide (``filter_slide_tiles_annotated_column``).

Cohort policy (``+experiment/preprocessing/filter=<cohort>``), IBD-45:

- ``slide_category_column``: join the per-slide category from dataset.csv
- ``negative_slide_category``: trust the whole slide (all sections normal)
  when the slide category equals it
- ``buffer_distance_um`` + ``buffer_classes``: drop tiles that carry none of
  these classes and lie within the distance of one that does
- ``group_rules``: {group: [classes]} -- the tile's group is the first
  group whose classes it contains (definitions: HunCRC Tile Selection,
  IBD-A-46; empty = no group column)
"""

import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import hydra
import mlflow
import numpy as np
import pandas as pd
import ray
from mlflow.artifacts import download_artifacts
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger


@dataclass
class FilterPolicy:
    """Cohort filter policy; unset keys keep the cohort-generic behaviour."""

    slide_category_column: str | None = None
    negative_slide_category: str | None = None
    buffer_distance_um: float | None = None
    buffer_classes: list[str] = field(default_factory=list)
    group_rules: dict[str, list[str]] = field(default_factory=dict)

    @classmethod
    def from_config(cls, config: DictConfig) -> "FilterPolicy":
        return cls(
            slide_category_column=config.get("slide_category_column"),
            negative_slide_category=config.get("negative_slide_category"),
            buffer_distance_um=config.get("buffer_distance_um"),
            buffer_classes=list(config.get("buffer_classes") or []),
            group_rules=dict(config.get("group_rules") or {}),
        )


def mark_slide_origin(group: pd.DataFrame) -> pd.DataFrame:
    """Add a ``from_negative_slide`` flag marking tiles from purely negative slides.

    A slide is treated as purely negative when its total annotation coverage is
    zero. All tiles from such a slide keep ``from_negative_slide = True``;
    tiles from slides that carry any annotation get ``from_negative_slide =
    False``.

    Args:
        group: A Pandas DataFrame containing all tiles for a specific
            ``slide_id``. Must include an ``annotation`` column.

    Returns:
        A copy of ``group`` with the new ``from_negative_slide`` boolean column.
    """
    from_negative_slide = float(group["annotation"].sum()) == 0.0
    group = group.copy()
    group["from_negative_slide"] = from_negative_slide
    return group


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
    4. If annotations span more than one cluster, a warning is logged.
    5. Only tiles belonging to the annotated cluster are returned.

    Args:
        group: A Pandas DataFrame containing all tiles for a specific
            ``slide_id``. Must include ``x``, ``annotation``, and ``slide_id``
            columns.

    Returns:
        A DataFrame containing only the tiles from the annotated tissue
        column, with the temporary cluster ID removed.
    """  # noqa: D205
    if group["annotation"].sum() == 0:
        return mark_slide_origin(group)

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

    return mark_slide_origin(filtered.drop(columns=["_cluster"]))


def drop_buffer_zone(
    group: pd.DataFrame,
    policy: FilterPolicy,
    mpp: float,
    tile_extent: int,
) -> pd.DataFrame:
    """Drop tiles that cannot be trusted around lesion / never-negative tiles.

    A tile is dropped when it carries none of ``policy.buffer_classes`` and
    lies within ``policy.buffer_distance_um`` of a tile that does. Distance is
    approximated on the tile table (Chebyshev edge distance: a tile is inside
    the zone when its origin is within ``tile_extent + distance/mpp`` pixels of
    a buffer tile's origin in both axes). Buffer tiles themselves are kept, so
    training can still exclude, use or merge them.
    """
    if policy.buffer_distance_um is None or not policy.buffer_classes:
        return group

    flag_cols = [c for c in policy.buffer_classes if c in group.columns]
    if not flag_cols:
        return group

    flagged = (group[flag_cols] > 0).any(axis=1).to_numpy()
    if not flagged.any():
        return group

    threshold = tile_extent + policy.buffer_distance_um / mpp
    x = group["x"].to_numpy(dtype=float)
    y = group["y"].to_numpy(dtype=float)
    fx, fy = x[flagged], y[flagged]

    drop = np.zeros(len(group), dtype=bool)
    for i in range(len(fx)):
        drop |= (np.abs(x - fx[i]) <= threshold) & (np.abs(y - fy[i]) <= threshold)
    drop &= ~flagged  # keep the buffer tiles themselves

    return group[~drop]


def assign_group(group: pd.DataFrame, policy: FilterPolicy) -> pd.DataFrame:
    """Add a ``group`` column from ``policy.group_rules``.

    Rules map a group name to the class columns whose presence in a tile
    (fraction > 0) assigns it there; a tile takes the FIRST matching group in
    config order. Definitions: HunCRC Tile Selection (IBD-A-46). Empty rules
    add no column.
    """
    if not policy.group_rules:
        return group

    groups = pd.Series("unassigned", index=group.index)
    for name, classes in policy.group_rules.items():
        cols = [c for c in classes if c in group.columns]
        if not cols:
            continue
        mask = (group[cols] > 0).any(axis=1) & groups.eq("unassigned")
        groups[mask] = name

    if (groups == "unassigned").any():
        raise ValueError(
            f"{int((groups == 'unassigned').sum())} tiles match no group rule "
            f"{list(policy.group_rules)}"
        )

    group = group.copy()
    group["group"] = groups
    return group


def process_slide(
    group: pd.DataFrame,
    policy: FilterPolicy,
    mpp: float | None,
    tile_extent: int | None,
) -> pd.DataFrame:
    """Apply the cohort policy to all tiles of one slide."""
    if (
        policy.negative_slide_category is not None
        and group["category"].iloc[0] == policy.negative_slide_category
    ):
        #: The slide-level diagnosis covers the whole slide (negative slides
        #: are normal throughout), so every section is trusted.
        kept = group.copy()
        kept["from_negative_slide"] = True
    else:
        kept = filter_slide_tiles_annotated_column(group)

    if policy.buffer_distance_um is not None:
        if mpp is None or tile_extent is None:
            raise ValueError("buffer_distance_um needs dataset.mpp and dataset.tile_extent")
        kept = drop_buffer_zone(kept, policy, mpp, tile_extent)

    return assign_group(kept, policy)


@with_cli_args(["+preprocessing=filter_tiles"])
@hydra.main(config_path="../configs", config_name="preprocessing", version_base=None)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    policy = FilterPolicy.from_config(config)

    category_df = None
    if policy.slide_category_column:
        #: dataset.csv slide ids re-parse as ints (HunCRC 001-200) -- keep them
        #: as zero-padded strings, same pattern as the split / tiling reads.
        ds = pd.read_csv(
            download_artifacts(config.dataset.mlflow_uris.dataset),
            index_col="slide_id",
            dtype={"slide_id": str},
        )
        ds.index = ds.index.astype(str).str.zfill(3)
        category_df = ds[[policy.slide_category_column]].rename(
            columns={policy.slide_category_column: "category"}
        )

    mpp = config.dataset.get("mpp")
    tile_extent = config.dataset.get("tile_extent")

    with tempfile.TemporaryDirectory() as tmpdir:
        for split, split_uri in config.dataset.mlflow_uris.tiling.items():
            local_dir = Path(mlflow.artifacts.download_artifacts(split_uri))

            slides = local_dir / "slides"
            tiles = local_dir / "tiles"

            ds_tiles = ray.data.read_parquet(str(tiles))
            ds_slides = ray.data.read_parquet(str(slides))

            ds_slides = ds_slides.map_batches(
                lambda df: df[["id", "path"]].rename(columns={"id": "slide_id"}),
                batch_format="pandas",
            )

            ds_tiles_with_path = ds_tiles.join(
                ds_slides, join_type="inner", num_partitions=2, on=("slide_id",)
            )
            if category_df is not None:
                ds_tiles_with_path = ds_tiles_with_path.join(
                    ray.data.from_pandas(category_df.reset_index()),
                    join_type="inner",
                    on=("slide_id",),
                )

            filtered_ds_tiles = ds_tiles_with_path.groupby("slide_id").map_groups(
                lambda df: process_slide(df, policy, mpp, tile_extent),
                batch_format="pandas",
            )

            save_dir = Path(tmpdir) / split
            save_dir.mkdir(parents=True, exist_ok=True)

            ds_slides = ray.data.read_parquet(str(slides))
            rows = config.row_per_file
            ds_slides.write_parquet(str(save_dir / "slides"), min_rows_per_file=rows)
            filtered_ds_tiles.write_parquet(
                str(save_dir / "tiles"), min_rows_per_file=rows
            )

        logger.log_artifacts(tmpdir, config.mlflow_artifact_path)


if __name__ == "__main__":
    ray.init(runtime_env={"excludes": [".git", ".venv"]})
    try:
        main()
    finally:
        ray.shutdown()
