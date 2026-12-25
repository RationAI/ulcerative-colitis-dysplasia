"""Tile embeddings of one split, labelled by the rules in ``configs/labels/``.

Tile order contract, for every consumer of the tile artifacts: the row order
of a slide's tiles is not deterministic. mlkit's ``SlidesTilesLoader`` groups
the tile table by slide with a multi-threaded ``group_by`` that does not keep
row order, so a slide sharded over several parquet files can come back in a
different order on every load. Every dataset therefore sorts each slide's
tiles by ``(x, y)`` when it is built (``by_position``), and anything seeded or
order-dependent reads that order. Prediction parquets are never paired with
the tile table or with each other by row position, only joined on
``(slide, x, y)``.
"""

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset, Features, concatenate_datasets
from rationai.mlkit.data.datasets import MetaTiledSlides, SlidesTilesLoader
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset as TorchDataset

from ml.data.datasets.labels import (
    NEGATIVE,
    POSITIVE,
    LabelConfig,
    assign_labels,
    labelled_tiles,
)
from ml.data.splits import check_splits
from ml.typing import PredictSample, Sample, TileMetadata


def label_tile_table(
    split: str, tiles: Dataset, slides: Dataset, config: LabelConfig
) -> Dataset:
    """Every tile of ``split`` with ``label`` (1, 0 or -1) and ``reason``.

    ``tiles`` and ``slides`` are the split's tile and slide tables (see
    ``assign_labels``). Labels need the coverage columns and the slide table,
    not the embedding, so ``assign_labels`` runs without ``embedding`` and its
    two columns are joined back; the embeddings are never copied.

    Raises:
        PermissionError: If ``split`` is test_final, before any tile is read.
    """
    check_splits([split])
    columns = [c for c in tiles.column_names if c != "embedding"]
    labels = assign_labels(tiles.select_columns(columns), slides, config)
    return concatenate_datasets(
        [tiles, labels.select_columns(["label", "reason"])], axis=1
    )


def by_position(tiles: Dataset) -> Dataset:
    """The tiles of one slide in ``(x, y)`` order.

    Row order is a property of storage, not of the data: preprocessing may
    shard a slide's tiles over several files, and the per-slide index of mlkit
    does not keep the order either. Everything that depends on the order of a
    slide's tiles (the seeded cap, the iteration, the prediction output) reads
    them in this order. The order is an indices mapping kept in memory, so
    nothing is written to the HF cache (``Dataset.sort`` would write it there).
    """
    order = np.lexsort((tiles["y"][:], tiles["x"][:]))  # by x, then y
    return tiles.select(order, keep_in_memory=True)


class SlideEmbeddings(TorchDataset[Sample]):
    """The labelled tiles of one slide in ``(x, y)`` order, read lazily."""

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
    in the order of its dataset (``(x, y)``, see ``by_position``), both of
    which decide the draw from ``default_rng([cap_seed, val_fold])``.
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


def shuffle_slide_labels(
    tiles: pd.DataFrame, slides: pd.DataFrame, shuffle_seed: int
) -> pd.DataFrame:
    """``tiles`` with the positive fractions of its slides permuted within each fold.

    The shuffled-label check of protocol §9 permutes labels at slide level.
    ``tiles`` holds ``slide_id``, ``x``, ``y`` and ``label`` (1, 0 or -1) of
    every tile; ``slides`` holds ``id``, ``path`` and ``fold``. Within each
    fold, the slides with at least one labelled tile, in name order (``path``
    stem, then ``id``), take a permutation of their positive fractions
    ``f = n_pos / n`` drawn from ``default_rng([shuffle_seed, fold])``: slide
    ``i`` takes the fraction of slide ``permutation[i]``. A slide of one class
    has ``f`` 1 or 0, so without a slide of both classes every labelled tile
    takes the class its slide drew, as a permutation of the classes would.

    How a slide of both classes (mixed) is shuffled is our decision; the
    protocol does not say. A slide with ``n`` labelled tiles gets
    ``k = floor(f * n + 0.5)`` positives, in integers; when the fraction comes
    from a mixed slide and ``n >= 2``, ``k`` is clipped to ``1..n - 1``, so
    both classes stay. The positives are one side of the slide's labelled
    tiles: the ``k`` with the largest ``x cos θ + y sin θ``, ties by ``(x,
    y)``, so the row order never matters as long as ``(x, y)`` is unique in a
    slide. ``θ`` comes from ``_directions``, one per slide; a slide that gets
    ``k`` 0 or ``n`` does not depend on it. Tiles labelled -1 and every other
    column are kept; ``tiles`` is not changed.

    Raises:
        ValueError: If a tile belongs to no slide of ``slides``.
    """
    names = pd.Series(
        [Path(path).stem for path in slides["path"]], index=slides["id"].to_numpy()
    )
    folds = pd.Series(slides["fold"].to_numpy(), index=slides["id"].to_numpy())
    unknown = sorted(set(tiles["slide_id"]) - set(names.index))
    if unknown:
        raise ValueError(f"tiles of slides not in the slide table: {unknown}")
    is_labelled = tiles["label"].isin([POSITIVE, NEGATIVE]).to_numpy()
    labelled = tiles.loc[is_labelled]
    counts = (
        (labelled["label"] == POSITIVE)
        .groupby(labelled["slide_id"])
        .agg(["size", "sum"])
    )
    units = pd.DataFrame(
        {
            "slide_id": counts.index,
            "name": names[counts.index].to_numpy(),
            "fold": folds[counts.index].to_numpy(),
            "n": counts["size"].to_numpy(),
            "n_pos": counts["sum"].to_numpy(),
        }
    ).sort_values(["name", "slide_id"])
    drawn: dict[str, tuple[int, float]] = {}  # slide -> (k, θ)
    for fold, unit in units.groupby("fold", sort=True):
        rng = np.random.default_rng([shuffle_seed, int(fold)])
        donor = unit.iloc[rng.permutation(len(unit))]
        n = unit["n"].to_numpy()
        n_pos, n_donor = donor["n_pos"].to_numpy(), donor["n"].to_numpy()
        k = (2 * n_pos * n + n_donor) // (2 * n_donor)  # floor(f * n + 0.5)
        mixed = (n_pos > 0) & (n_pos < n_donor) & (n >= 2)
        k[mixed] = np.clip(k[mixed], 1, n[mixed] - 1)
        theta = _directions(shuffle_seed, int(fold), len(unit))
        drawn.update(
            zip(
                unit["slide_id"],
                zip(k.tolist(), theta.tolist(), strict=True),
                strict=True,
            )
        )
    label = tiles["label"].to_numpy().copy()
    rows = np.flatnonzero(is_labelled)
    x = labelled["x"].to_numpy(dtype=np.float64)
    y = labelled["y"].to_numpy(dtype=np.float64)
    for slide_id, at in labelled.groupby("slide_id").indices.items():
        k, angle = drawn[slide_id]
        side = x[at] * np.cos(angle) + y[at] * np.sin(angle)
        order = np.lexsort((y[at], x[at], -side))  # largest side first, then (x, y)
        new = np.full(len(at), NEGATIVE, dtype=label.dtype)
        new[order[:k]] = POSITIVE
        label[rows[at]] = new
    return tiles.assign(label=label)


def _directions(shuffle_seed: int, fold: int, n: int) -> np.ndarray:
    """``n`` angles uniform on ``[0, 2π)``, one per slide of ``fold`` in name order.

    A generator of its own, never the permutation's: ``default_rng([s, f, 0])``
    would give the same stream as ``[s, f]``, so the spawn key tells them apart.
    """
    seed = np.random.SeedSequence([shuffle_seed, fold], spawn_key=(1,))
    return np.random.Generator(np.random.PCG64(seed)).uniform(0, 2 * np.pi, n)


def fit_scaler(
    slides: Iterable[SlideEmbeddings], batch_size: int, min_std: float
) -> StandardScaler:
    """``StandardScaler`` fitted batch by batch on the float32 embeddings of ``slides``.

    Pass the training slides after the cap; the validation slides never.
    Dimensions whose std is below ``min_std`` get ``scale_`` 1.0: sklearn does
    that only for an exactly constant column (up to float rounding), so a dead
    dimension with std ~1e-9 would be divided by almost zero and become the
    largest feature.
    """
    scaler = StandardScaler()
    for ds in slides:
        tiles = ds.tiles.with_format("numpy", columns=["embedding"])
        for batch in tiles.iter(batch_size):
            scaler.partial_fit(np.asarray(batch["embedding"], dtype=np.float32))
    scaler.scale_[np.sqrt(scaler.var_) < min_std] = 1.0
    return scaler


def class_weights(slides: Iterable[SlideEmbeddings]) -> tuple[float, float]:
    """``(w_neg, w_pos)`` with ``w = n / (2 * n_class)``: both classes weigh the same.

    Pass the training slides after the cap.

    Raises:
        ValueError: If a class has no tile.
    """
    label = np.concatenate([np.asarray(ds.tiles["label"]) for ds in slides])
    n_neg, n_pos = (label == NEGATIVE).sum(), (label == POSITIVE).sum()
    if not n_neg or not n_pos:
        raise ValueError(f"training needs both classes, got {n_neg=} {n_pos=}")
    n = len(label)
    # Python floats: numpy scalars would break a weights-only checkpoint load
    return float(n / (2 * n_neg)), float(n / (2 * n_pos))


def _load_tables(
    split: str, uri: str, cache_dir: str, val_fold: int | None
) -> tuple[Dataset, Dataset]:
    """The slide table and the tile table of ``split``."""
    check_splits([split])
    slides, tiles = SlidesTilesLoader.load_slides_and_tiles(
        [], [uri], {"path": "parquet", "split": "train", "cache_dir": cache_dir}
    )
    if val_fold is not None and val_fold not in set(slides["fold"]):
        raise ValueError(f"no slide of {split} is in fold {val_fold}")
    return slides, tiles


def _with_shuffled_labels(
    tiles: Dataset, slides: Dataset, shuffle_seed: int
) -> Dataset:
    """``tiles`` with only its ``label`` column replaced by ``shuffle_slide_labels``.

    The embeddings are not copied and nothing is written to the HF cache: the
    new column is an in-memory table joined side by side, in the original
    column order, with the original row order and label type.
    """
    shuffled = shuffle_slide_labels(
        tiles.select_columns(["slide_id", "x", "y", "label"]).to_pandas(),
        slides.select_columns(["id", "path", "fold"]).to_pandas(),
        shuffle_seed,
    )
    label = Dataset.from_dict(
        {"label": shuffled["label"].to_numpy()},
        features=Features({"label": tiles.features["label"]}),
    )
    return concatenate_datasets(
        [tiles.remove_columns("label"), label], axis=1
    ).select_columns(tiles.column_names)


def _load_split(
    split: str,
    uri: str,
    labels: LabelConfig,
    cache_dir: str,
    val_fold: int | None,
    shuffle_seed: int | None = None,
) -> tuple[Dataset, Dataset]:
    """The slide table and the tile table with ``label`` and ``reason``.

    With ``shuffle_seed`` the labels of the whole split, every fold, are
    shuffled (``shuffle_slide_labels``) before any fold or tile is selected.
    """
    slides, tiles = _load_tables(split, uri, cache_dir, val_fold)
    tiles = label_tile_table(split, tiles, slides, labels)
    if shuffle_seed is not None:
        tiles = _with_shuffled_labels(tiles, slides, shuffle_seed)
    return slides, tiles


class TileEmbeddings(MetaTiledSlides[Sample]):
    """The labelled tile embeddings of one fold side, one dataset per slide.

    ``uri`` is the split's artifact with ``slides/`` and ``tiles/``; the tile
    table carries the coverage columns and ``embedding``. With ``validation``
    the dataset holds the slides of ``val_fold``, otherwise all other slides
    of the split. ``neg_cap`` caps the negatives per slide (see
    ``cap_negatives``); validation is never capped. HF writes its Arrow copy
    of the tables to ``cache_dir``.

    ``shuffle_seed`` (protocol §9) shuffles the labels of the train split
    between slides within each fold, as the slides' positive fractions
    (``shuffle_slide_labels``), for the training and the validation side
    alike, before the negative cap; None is a real run. Pass the same seed to
    both sides.

    Raises:
        PermissionError: If ``split`` is test_final, before anything is
            downloaded.
        ValueError: If validation is capped, no slide is in ``val_fold``, or
            ``shuffle_seed`` is negative or given for a split other than
            train (before anything is downloaded).
    """

    def __init__(
        self,
        split: str,
        uri: str,
        labels: LabelConfig,
        val_fold: int,
        validation: bool,
        neg_cap: int | None,
        cap_seed: int,
        cache_dir: str,
        shuffle_seed: int | None = None,
    ) -> None:
        check_splits([split])
        if validation and neg_cap is not None:
            raise ValueError("validation tiles are never capped")
        if shuffle_seed is not None and split != "train":
            raise ValueError(
                f"labels are shuffled on the train split only, not {split}"
            )
        if shuffle_seed is not None and shuffle_seed < 0:
            raise ValueError(f"shuffle_seed must be >= 0, got {shuffle_seed}")
        self.val_fold = val_fold
        self.validation = validation
        self.neg_cap = neg_cap
        self.cap_seed = cap_seed
        super().__init__(
            slides_and_tiles=_load_split(
                split, uri, labels, cache_dir, val_fold, shuffle_seed
            )
        )

    def generate_datasets(self) -> Iterable[SlideEmbeddings]:
        # excluded tiles are dropped per slide, so mlkit indexes the unfiltered
        # table (mlkit before db38501 ignored a filtered table's indices mapping)
        slides = [
            SlideEmbeddings(
                Path(path).stem,
                labelled_tiles(by_position(self.filter_tiles_by_slide(slide_id))),
            )
            for slide_id, path, fold in zip(
                self.slides["id"], self.slides["path"], self.slides["fold"], strict=True
            )
            if (fold == self.val_fold) == self.validation
        ]
        if self.neg_cap is None:
            return slides
        return cap_negatives(slides, self.neg_cap, self.cap_seed, self.val_fold)


class SlidePredictEmbeddings(TorchDataset[PredictSample]):
    """Every tile of one slide in ``(x, y)`` order, unlabelled."""

    def __init__(self, slide: str, tiles: Dataset) -> None:
        self.slide = slide
        self.tiles = tiles

    def __len__(self) -> int:
        return len(self.tiles)

    def __getitem__(self, idx: int) -> PredictSample:
        tile = self.tiles[idx]
        return (
            torch.tensor(tile["embedding"], dtype=torch.float32),
            TileMetadata(slide=self.slide, x=tile["x"], y=tile["y"]),
        )


class TileEmbeddingsPredict(MetaTiledSlides[PredictSample]):
    """Every tile to predict on, one dataset per slide, never capped or labelled.

    The slides of ``val_fold``, or the whole split when it is None. The
    predictions do not depend on a label config: the evaluation joins the
    labels on ``(slide, x, y)`` and drops excluded slides and tiles there.

    Raises:
        PermissionError: If ``split`` is test_final, before anything is
            downloaded.
        ValueError: If no slide is in ``val_fold``.
    """

    def __init__(
        self,
        split: str,
        uri: str,
        val_fold: int | None,
        cache_dir: str,
    ) -> None:
        check_splits([split])
        self.val_fold = val_fold
        super().__init__(slides_and_tiles=_load_tables(split, uri, cache_dir, val_fold))

    def generate_datasets(self) -> Iterable[SlidePredictEmbeddings]:
        # the whole split needs no fold column (test_preliminary has no folds)
        whole = [None] * len(self.slides)
        folds = whole if self.val_fold is None else self.slides["fold"]
        for slide_id, path, fold in zip(
            self.slides["id"], self.slides["path"], folds, strict=True
        ):
            if fold == self.val_fold:
                yield SlidePredictEmbeddings(
                    Path(path).stem, by_position(self.filter_tiles_by_slide(slide_id))
                )
