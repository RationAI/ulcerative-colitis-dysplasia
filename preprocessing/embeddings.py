"""Tile-embedding stage: crop each tiled region and run it through the embedding model.

One stage for both cohorts; the model and its service come from the config
(``+experiment/preprocessing/embeddings=<model>``). The rationai-sdk is pinned
to the commit (same as the ulcerative-colitis repo) whose ``AsyncClient`` has
``models.embed_image`` -- it follows redirects by default and takes
``models_base_url``, so the per-model service is passed there.

    # job path
    uv run python -m preprocessing.embeddings +preprocessing=embeddings

Per-split output, like the other stages: each split is written as
``{split}/slides/`` + ``{split}/tiles/`` (the tile table with an
``embedding`` column) and logged as its own artifact
(``{mlflow_artifact_path}/{split}``). Training loads a split via
``MetaTiledSlides(uris=${dataset.mlflow_uris.embeddings.<model>.<split>})``,
so splits it does not need (e.g. test_final) are never downloaded.
"""

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import httpx
import hydra
import mlflow.artifacts
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import ray
from omegaconf import DictConfig
from rationai import AsyncClient  # type: ignore[attr-defined]
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from ratiopath.tiling.read_slide_tiles import read_slide_tiles
from ray.data.expressions import col


def to_float32(batch: pa.Table) -> pa.Table:
    """Cast the embedding column list<double> -> list<float32>."""
    i = batch.schema.get_field_index("embedding")
    return batch.set_column(
        i, "embedding", pc.cast(batch["embedding"], pa.list_(pa.float32()))
    )


class EmbedTiles:
    def __init__(self, model: str, svc: str, concurrency: int) -> None:
        self.model = model
        self.svc = svc
        self.concurrency = concurrency
        #: Lazily created on first __call__: initializing AsyncClient in the
        #: actor's synchronous __init__ risks event-loop binding issues.
        self.client: AsyncClient | None = None

    async def __call__(self, row: dict[str, Any]) -> dict[str, Any]:
        if self.client is None:
            self.client = AsyncClient(
                models_base_url=self.svc,
                limits=httpx.Limits(
                    max_connections=self.concurrency,
                    max_keepalive_connections=self.concurrency,
                ),
                timeout=200,
            )
        embedding = (
            (await self.client.models.embed_image(self.model, row["tile"]))
            .reshape(-1)
            .tolist()
        )
        del row["tile"]
        row["embedding"] = embedding
        return row


@with_cli_args(["+preprocessing=embeddings"])
@hydra.main(config_path="../configs", config_name="preprocessing", version_base=None)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    model = str(config.model)
    svc = str(config.svc)

    with TemporaryDirectory() as tmpdir:
        for name, split_uri in config.dataset.mlflow_uris.tiling_filtered.items():
            folder = Path(mlflow.artifacts.download_artifacts(split_uri))
            slides = pd.read_parquet(folder / "slides")
            tiles = pd.read_parquet(folder / "tiles")

            slide_info = slides.set_index("id")[
                ["path", "level", "tile_extent_x", "tile_extent_y"]
            ]
            tiles_enriched = tiles.join(slide_info, on="slide_id")

            ds: ray.data.Dataset = ray.data.from_arrow(
                pa.Table.from_pandas(tiles_enriched, preserve_index=False)
            )
            #: repartition takes a block count, not rows-per-block.
            num_blocks = max(1, -(-ds.count() // int(config.block_size)))
            ds = ds.repartition(num_blocks)
            ds = ds.with_column(
                "tile",
                read_slide_tiles(  # pyright: ignore[reportCallIssue]
                    col("path"),
                    col("x"),
                    col("y"),
                    col("tile_extent_x"),
                    col("tile_extent_y"),
                    col("level"),
                ),
            )
            ds = ds.drop_columns(["path", "level", "tile_extent_x", "tile_extent_y"])
            ds = ds.map(
                EmbedTiles,  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
                fn_constructor_args=(model, svc, int(config.concurrency)),
                compute=ray.data.ActorPoolStrategy(
                    max_size=4,
                    max_tasks_in_flight_per_actor=max(int(config.concurrency) // 4, 1),
                ),
            )
            #: .tolist() gives list<double>; the model returns float32, so cast
            #: once before writing (halves file size and loaded dataset size).
            ds = ds.map_batches(to_float32, batch_format="pyarrow")

            #: Same layout as the tiling / filter stages: {split}/slides/ +
            #: {split}/tiles/, one artifact per split.
            split_dir = Path(tmpdir) / name
            ds.write_parquet(
                str(split_dir / "tiles"), min_rows_per_file=config.rows_per_file
            )
            ray.data.from_pandas(slides).write_parquet(str(split_dir / "slides"))

            print(
                f"  {name}: {len(tiles)} tiles -> {config.mlflow_artifact_path}/{name}",
                flush=True,
            )
            logger.log_artifacts(
                str(split_dir), f"{config.mlflow_artifact_path}/{name}"
            )


if __name__ == "__main__":
    ctx = ray.data.DataContext.get_current()
    ctx.enable_rich_progress_bars = True
    ctx.use_ray_tqdm = False

    with ray.init(runtime_env={"excludes": [".git", ".venv"]}):  # type: ignore[call-arg]
        main()
