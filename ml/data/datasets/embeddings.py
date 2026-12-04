"""Tile embeddings of one split, labelled by the rules in ``configs/labels/``."""

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from rationai.mlkit.data.datasets import MetaTiledSlides, SlidesTilesLoader
from torch.utils.data import Dataset as TorchDataset

from ml.data.datasets.labels import (
    NEGATIVE,
    LabelConfig,
    assign_labels,
    labelled_tiles,
)
from ml.data.splits import check_splits
from ml.typing import Sample, TileMetadata


def labelled_tile_table(
    split: str, tiles: Dataset, slides: Dataset, config: LabelConfig
) -> Dataset:
    """The tiles of ``split`` with ``label`` 0 or 1; excluded tiles are dropped.

    ``tiles`` and ``slides`` are the split's tile and slide tables (see
    ``assign_labels``).

    Raises:
        PermissionError: If ``split`` is test_final, before any tile is read.
    """
    check_splits([split])
    return labelled_tiles(assign_labels(tiles, slides, config))


class SlideEmbeddings(TorchDataset[Sample]):
    """The labelled tiles of one slide, read lazily from the tile table."""

    def __init__(self, slide: str, tiles: Dataset) -> None:
        self.slide = slide
        self.tiles = tiles

    def __len__(self) -> int:
        return len(self.tiles)

    def __getitem__(self, idx: int) -> Sample:
        tile = self.tiles[idx]
        return (
            torch.tensor(tile["embedding"], dtype=torch.float32),
            torch.tensor([tile["label"]], dtype=torch.float32),
            TileMetadata(slide=self.slide, x=tile["x"], y=tile["y"]),
        )


def cap_negatives(
    slides: Iterable[SlideEmbeddings], cap: int, cap_seed: int, val_fold: int
) -> list[SlideEmbeddings]:
    """At most ``cap`` random negatives per training slide; positives are all kept.

    Called once per validation fold, before the first epoch, so every epoch
    sees the same tiles. Slides are taken in name order and a slide's negatives
    in table order, both of which decide the draw from
    ``default_rng([cap_seed, val_fold])``.
    """
    rng = np.random.default_rng([cap_seed, val_fold])
    capped = []
    for ds in sorted(slides, key=lambda d: d.slide):
        label = np.asarray(ds.tiles["label"])
        negatives = np.flatnonzero(label == NEGATIVE)
        if len(negatives) > cap:
            keep = rng.choice(negatives, cap, replace=False)
            rows = np.sort(np.concatenate([np.flatnonzero(label != NEGATIVE), keep]))
            ds = SlideEmbeddings(ds.slide, ds.tiles.select(rows))
        capped.append(ds)
    return capped


class TileEmbeddings(MetaTiledSlides[Sample]):
    """The labelled tile embeddings of one split, one dataset per slide.

    ``uri`` is the split's artifact with ``slides/`` and ``tiles/``; the tile
    table carries the coverage columns and ``embedding``.

    Raises:
        PermissionError: If ``split`` is test_final, before anything is
            downloaded.
    """

    def __init__(self, split: str, uri: str, labels: LabelConfig) -> None:
        check_splits([split])
        slides, tiles = SlidesTilesLoader.load_slides_and_tiles(
            [], [uri], {"path": "parquet", "split": "train"}
        )
        tiles = labelled_tile_table(split, tiles, slides, labels)
        # mlkit indexes slides on the underlying Arrow table, which still holds
        # the dropped tiles until the filter's indices mapping is flattened
        tiles = tiles.flatten_indices()
        super().__init__(slides_and_tiles=(slides, tiles))

    def generate_datasets(self) -> Iterable[SlideEmbeddings]:
        return (
            SlideEmbeddings(Path(path).stem, self.filter_tiles_by_slide(slide_id))
            for slide_id, path in zip(
                self.slides["id"], self.slides["path"], strict=True
            )
        )
