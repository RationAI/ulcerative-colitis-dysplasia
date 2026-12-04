"""Tile embeddings of one split, labelled by the rules in ``configs/labels/``."""

from datasets import Dataset

from ml.data.datasets.labels import LabelConfig, assign_labels, labelled_tiles
from ml.data.splits import check_splits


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
