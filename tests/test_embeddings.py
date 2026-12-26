"""Unit tests for ml.data.datasets.embeddings -- synthetic datasets only."""

from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
import torch
from datasets import Dataset
from hydra.utils import instantiate
from omegaconf import OmegaConf
from sklearn.preprocessing import StandardScaler
from torch.utils.data import ConcatDataset, DataLoader

from ml.data.datasets import embeddings
from ml.data.datasets.embeddings import (
    SlideEmbeddings,
    SlidePredictEmbeddings,
    TileEmbeddings,
    TileEmbeddingsPredict,
    cap_negatives,
    class_weights,
    fit_scaler,
    label_tile_table,
    shuffle_slide_labels,
)
from ml.data.datasets.labels import LabelConfig, assign_labels, labelled_tiles


REPO = Path(__file__).resolve().parents[1]
CONFIG: LabelConfig = instantiate(OmegaConf.load(REPO / "configs/labels/huncrc.yaml"))
#: the coverage columns the HunCRC label rules read
CLASSES = (*CONFIG.positive.classes, *CONFIG.negative.classes, *CONFIG.exclude.classes)

SLIDES = Dataset.from_dict(
    {
        "id": ["s1", "s2", "s3", "s4", "s5"],
        "path": [f"/d/{n}.mrxs" for n in ("001", "002", "043", "004", "005")],
        "category": ["adenoma", "negative", "negative", "adenoma", "negative"],
        "polyp_type": [
            "tubular_adenoma",
            "Not_applicable",
            "Not_applicable",
            "sessile_serrated",
            "Not_applicable",
        ],
        # the tests read the training side of val_fold 1, i.e. slides 001-004
        "fold": [0, 0, 0, 0, 1],
    }
)


def _tile(slide_id: str, x: int, **coverage: float) -> dict[str, Any]:
    tile: dict[str, Any] = {"slide_id": slide_id, "x": x, "y": 0}
    tile |= dict.fromkeys(CLASSES, 0.0) | coverage
    tile["annotation"] = sum(coverage.values())
    tile["dist_to_lesion_um"] = 1000.0
    return tile


#: (tile, expected label or None when excluded)
CASES: list[tuple[dict[str, Any], int | None]] = [
    (_tile("s1", 0, lowgrade_dysplasia=0.5), 1),
    (_tile("s1", 1, highgrade_dysplasia=1.0), 1),
    (_tile("s1", 2, adenocarcinoma=0.2), None),  # never-negative class
    (_tile("s1", 3, normal=1.0), None),  # normal on an adenoma slide
    (_tile("s2", 0), 0),  # unannotated tile on a negative slide
    (_tile("s2", 1, normal=1.0), 0),
    (_tile("s2", 2, lowgrade_dysplasia=1.0), 1),  # mixed labels on one slide
    (_tile("s3", 0), None),  # excluded slide 043
    (_tile("s4", 0, lowgrade_dysplasia=1.0), None),  # serrated polyp
]


def _tiles(cases: list[tuple[dict[str, Any], int | None]] = CASES) -> Dataset:
    return Dataset.from_list([tile for tile, _ in cases])


@pytest.mark.parametrize("split", ["train", "test_preliminary"])
def test_labels_follow_pr1_rules(split: str) -> None:
    out = labelled_tiles(label_tile_table(split, _tiles(), SLIDES, CONFIG))
    expected = [(t["slide_id"], t["x"], lab) for t, lab in CASES if lab is not None]
    assert list(zip(out["slide_id"], out["x"], out["label"], strict=True)) == expected


def test_test_final_fails_before_reading_tiles() -> None:
    unreadable: Any = object()  # any read of it would fail differently
    with pytest.raises(PermissionError):
        label_tile_table("test_final", unreadable, unreadable, CONFIG)


def test_old_coverage_column_names_fail() -> None:
    # tiling on diploma-thesis still writes "LG Dysplasia" / "HG Dysplasia"
    tiles = _tiles().rename_columns(
        {"lowgrade_dysplasia": "LG Dysplasia", "highgrade_dysplasia": "HG Dysplasia"}
    )
    with pytest.raises(KeyError):
        label_tile_table("train", tiles, SLIDES, CONFIG)


# --- per-slide datasets ---------------------------------------------------------


def _write_split(
    root: Path,
    cases: list[tuple[dict[str, Any], int | None]],
    dim: int = 3,
    shard: int | None = None,
    slides: Dataset = SLIDES,
) -> str:
    """Write a split artifact as preprocessing does: row shards, not per slide.

    Rows go out in the order of ``cases``: the first 3, then the rest, or
    ``shard`` rows per file.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = []
    for tile, _ in cases:
        # the embedding encodes its own key, so metadata can be checked against it
        slide = int(tile["slide_id"][1:])
        key = [float(slide), tile["x"] + 0.5, 1 / 3]
        rows.append(tile | {"embedding": key + [0.0] * (dim - len(key))})
    (root / "slides").mkdir(parents=True)
    (root / "tiles").mkdir()
    pq.write_table(pa.Table.from_pydict(slides.to_dict()), root / "slides/0.parquet")
    table = pa.Table.from_pylist(rows)  # embedding is list<double>
    starts = [0, 3] if shard is None else range(0, len(rows), shard)
    ends = [*starts[1:], len(rows)]
    for i, (start, end) in enumerate(zip(starts, ends, strict=True)):
        pq.write_table(table.slice(start, end - start), root / f"tiles/{i}.parquet")
    return str(root)


def _train_side(uri: str, labels: LabelConfig = CONFIG) -> TileEmbeddings:
    """Slides 001-004 uncapped: the training side of val_fold 1."""
    return TileEmbeddings(
        "train",
        uri,
        labels,
        val_fold=1,
        validation=False,
        neg_cap=None,
        cap_seed=0,
        cache_dir=str(Path(uri).parent / "hf"),
    )


@pytest.fixture
def hf_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import datasets.config

    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", tmp_path / "hf")


@pytest.mark.usefixtures("hf_cache")
def test_excluded_tile_never_reaches_a_batch(tmp_path: Path) -> None:
    ds = _train_side(_write_split(tmp_path / "t", CASES * 50))
    loader: DataLoader[Any] = DataLoader(ds, batch_size=7)
    labels = [int(v) for _, label, _ in loader for v in label]
    assert set(labels) == {0, 1}
    assert len(labels) == 50 * sum(lab is not None for _, lab in CASES)


def test_labelling_never_reads_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    import ml.data.datasets.embeddings as module

    seen: list[str] = []

    def spy(tiles: Dataset, *args: Any) -> Dataset:
        seen.extend(tiles.column_names)
        return assign_labels(tiles, *args)

    monkeypatch.setattr(module, "assign_labels", spy)
    tiles = _tiles().add_column("embedding", [[float(i)] for i in range(len(CASES))])
    out = label_tile_table("train", tiles, SLIDES, CONFIG)
    assert seen and "embedding" not in seen
    assert out.column_names == [*tiles.column_names, "label", "reason"]
    assert out["embedding"][:] == tiles["embedding"][:]


@pytest.mark.usefixtures("hf_cache")
def test_one_dataset_per_slide(tmp_path: Path) -> None:
    ds = _train_side(_write_split(tmp_path / "train", CASES))
    slides = [d for d in ds.datasets if isinstance(d, SlideEmbeddings)]
    sizes = {d.slide: len(d) for d in slides}
    assert len(slides) == len(ds.datasets)
    assert sizes == {"001": 2, "002": 3, "043": 0, "004": 0}
    assert len(ds) == 5


@pytest.mark.usefixtures("hf_cache")
def test_samples_keep_their_metadata_label_and_float32(tmp_path: Path) -> None:
    ds = _train_side(_write_split(tmp_path / "train", CASES))
    expected = {
        (t["slide_id"].replace("s", "00"), t["x"], t["y"]): lab
        for t, lab in CASES
        if lab is not None
    }
    seen = {}
    for embedding, label, meta in (ds[i] for i in range(len(ds))):
        assert embedding.dtype == label.dtype == torch.float32
        assert embedding.shape == (3,) and label.shape == (1,)
        assert embedding.tolist()[:2] == [int(meta["slide"]), meta["x"] + 0.5]
        assert embedding[2].item() == torch.tensor(1 / 3, dtype=torch.float32).item()
        seen[meta["slide"], meta["x"], meta["y"]] = int(label.item())
    assert seen == expected


@pytest.mark.usefixtures("hf_cache")
@pytest.mark.parametrize("dim", [1536, 2560])  # prov-gigapath, Virchow2
def test_embedding_dimension_comes_from_the_data(tmp_path: Path, dim: int) -> None:
    ds = _train_side(_write_split(tmp_path / "t", CASES, dim))
    slides = [d for d in ds.datasets if isinstance(d, SlideEmbeddings)]
    capped = cap_negatives(slides, cap=1, cap_seed=0, val_fold=0)
    shapes = {tuple(d[i][0].shape) for d in capped for i in range(len(d))}
    assert shapes == {(dim,)}


@pytest.mark.usefixtures("hf_cache")
def test_label_config_is_a_parameter(tmp_path: Path) -> None:
    # the "Restricted" variant: adenoma slides are also safe for negatives
    negative = replace(
        CONFIG.negative, categories=(*(CONFIG.negative.categories or ()), "adenoma")
    )
    uri = _write_split(tmp_path / "train", CASES)
    labels = {}
    for name, config in [
        ("default", CONFIG),
        ("restricted", replace(CONFIG, negative=negative)),
    ]:
        ds = _train_side(uri, config)
        labels[name] = {
            d.slide: list(d.tiles["label"])
            for d in ds.datasets
            if isinstance(d, SlideEmbeddings)
        }
    assert labels["default"]["001"] == [1, 1]
    assert labels["restricted"]["001"] == [1, 1, 0]  # normal tile on the adenoma
    assert labels["default"]["002"] == labels["restricted"]["002"]


#: a negative slide s2 on a 4 x 3 grid and positives on s1
GRID: list[tuple[dict[str, Any], int | None]] = [
    (_tile("s2", x) | {"y": y}, 0) for x in range(4) for y in range(3)
] + [(_tile("s1", x, lowgrade_dysplasia=1.0) | {"y": 1}, 1) for x in (2, 0, 1)]


@pytest.mark.usefixtures("hf_cache")
def test_tile_order_does_not_depend_on_the_row_order(tmp_path: Path) -> None:
    def order(cases: list[tuple[dict[str, Any], int | None]], name: str) -> Any:
        uri = _write_split(tmp_path / name, cases, shard=2)
        cache_dir = str(tmp_path / name / "hf")
        capped = TileEmbeddings(
            "train", uri, CONFIG, 1, False, neg_cap=5, cap_seed=0, cache_dir=cache_dir
        )
        predict = TileEmbeddingsPredict("train", uri, None, cache_dir)
        slides = cast(
            "list[SlideEmbeddings | SlidePredictEmbeddings]",
            [*capped.datasets, *predict.datasets],
        )
        return [
            [(d.slide, x, y) for x, y in zip(d.tiles["x"], d.tiles["y"], strict=True)]
            for d in slides
        ]

    rng = np.random.default_rng(0)
    shuffled = [GRID[i] for i in rng.permutation(len(GRID))]
    expected = order(GRID, "stored")
    assert order(shuffled, "shuffled") == expected
    assert order(GRID[::-1], "reversed") == expected
    for tiles in expected:
        assert tiles == sorted(tiles, key=lambda t: (t[1], t[2]))


@pytest.mark.parametrize(
    "uri",
    [
        "mlflow-artifacts:/x/test_final",
        "/mnt/nowhere/test_final",  # a stable local path, the recommended procedure
    ],
)
def test_test_final_is_refused_before_download(
    uri: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def download(**_: Any) -> str:
        raise AssertionError("downloaded")

    monkeypatch.setattr(
        "rationai.mlkit.data.datasets.slides_tiles_loader.download_artifacts",
        download,
    )
    # the local path does not exist: had the guard not fired first, the
    # loader would fail with FileNotFoundError, not PermissionError
    with pytest.raises(PermissionError):
        TileEmbeddings(
            "test_final",
            uri,
            CONFIG,
            val_fold=0,
            validation=True,
            neg_cap=None,
            cap_seed=0,
            cache_dir="unused",
        )


# --- negative cap -----------------------------------------------------------------


def _reference_subsample_per_slide(
    rows: np.ndarray, names: np.ndarray, cap: int | None, rng: np.random.Generator
) -> np.ndarray:
    """Verbatim from scripts/huncrc/within_slide_cv.py at 8b5955c.

    That is the cap of the exploration baseline (#23-26). Matching it is a
    regression anchor for the procedure (seed, slide order, row order) on
    synthetic labels, not a requirement on the selected tiles: with the new
    labels the real negatives, and so the real selection, differ.
    """
    if cap is None:
        return np.sort(rows)
    keep = []
    for n in np.unique(names[rows]):
        r = rows[names[rows] == n]
        keep.append(r if len(r) <= cap else rng.choice(r, cap, replace=False))
    return np.sort(np.concatenate(keep)) if keep else rows[:0]


def _slides(seed: int = 0) -> list[SlideEmbeddings]:
    """Slides in no name order, labels shuffled within each, some under the cap."""
    rng = np.random.default_rng(seed)
    slides = []
    for name, n_pos, n_neg in [
        ("007", 2, 9),
        ("002", 0, 12),
        ("011", 4, 2),
        ("005", 3, 3),
        ("001", 1, 7),
    ]:
        label = rng.permutation([1] * n_pos + [0] * n_neg)
        n = len(label)
        tiles = Dataset.from_dict(
            {"x": list(range(n)), "y": [0] * n, "label": label.tolist()}
            | {"embedding": rng.random((n, 3)).tolist()}  # not exact in float32
        )
        slides.append(SlideEmbeddings(name, tiles))
    return slides


def _rows(slides: list[SlideEmbeddings]) -> list[tuple[str, int]]:
    return [(d.slide, x) for d in slides for x in d.tiles["x"]]


@pytest.mark.parametrize("val_fold", range(5))
def test_cap_keeps_the_reference_rows(val_fold: int) -> None:
    slides = _slides()
    keys = np.array(_rows(slides), dtype=object)
    names = keys[:, 0].astype(str)
    labels = np.concatenate([np.asarray(d.tiles["label"]) for d in slides])
    rng = np.random.default_rng([0, val_fold])
    negatives = _reference_subsample_per_slide(
        np.flatnonzero(labels == 0), names, 3, rng
    )
    expected = np.sort(np.concatenate([np.flatnonzero(labels == 1), negatives]))
    expected_rows = sorted(map(tuple, keys[expected].tolist()))

    capped = cap_negatives(slides, cap=3, cap_seed=0, val_fold=val_fold)
    assert [d.slide for d in capped] == ["001", "002", "005", "007", "011"]
    assert _rows(capped) == expected_rows


def test_cap_keeps_positives_and_small_slides() -> None:
    slides = _slides()
    capped = {d.slide: d for d in cap_negatives(slides, cap=3, cap_seed=0, val_fold=0)}
    for d in slides:
        label = np.asarray(d.tiles["label"])
        out = np.asarray(capped[d.slide].tiles["label"])
        assert (out == 1).sum() == (label == 1).sum()
        assert (out == 0).sum() == min((label == 0).sum(), 3)
        if (label == 0).sum() <= 3:
            assert capped[d.slide] is d


def test_cap_is_drawn_once() -> None:
    capped = cap_negatives(_slides(), cap=3, cap_seed=0, val_fold=1)
    loader: DataLoader[Any] = DataLoader(ConcatDataset(capped), shuffle=True)
    epochs = [sorted((m["slide"][0], int(m["x"])) for _, _, m in loader) for _ in "ab"]
    assert epochs[0] == epochs[1] == sorted(_rows(capped))
    again = cap_negatives(_slides(), cap=3, cap_seed=0, val_fold=1)
    assert _rows(again) == _rows(capped)


# --- scaler and class weights ---------------------------------------------------


def _embeddings(slides: list[SlideEmbeddings]) -> np.ndarray:
    return np.concatenate(
        [np.asarray(d.tiles["embedding"][:], dtype=np.float32) for d in slides]
    )


def test_scaler_is_fitted_on_the_capped_training_tiles() -> None:
    slides = _slides()
    capped = cap_negatives(slides, cap=3, cap_seed=0, val_fold=0)
    scaler = fit_scaler(capped, batch_size=2, min_std=1e-8)
    # one fit on the same float32 rows; only the float64 summation order differs
    expected = StandardScaler().fit(_embeddings(capped))
    assert scaler.n_samples_seen_ == expected.n_samples_seen_ == 24
    np.testing.assert_allclose(scaler.mean_, expected.mean_, rtol=1e-12)
    np.testing.assert_allclose(scaler.var_, expected.var_, rtol=1e-12)
    np.testing.assert_allclose(scaler.scale_, expected.scale_, rtol=1e-12)
    uncapped = StandardScaler().fit(_embeddings(slides))
    assert not np.allclose(scaler.mean_, uncapped.mean_, rtol=1e-6)


@pytest.mark.parametrize("dim", [1536, 2560])
def test_scaler_takes_its_dimension_from_the_data(dim: int) -> None:
    rows = np.random.default_rng(0).random((5, dim)).tolist()
    tiles = Dataset.from_dict({"embedding": rows, "label": [1, 0, 0, 1, 0]})
    scaler = fit_scaler([SlideEmbeddings("001", tiles)], batch_size=2, min_std=1e-8)
    assert scaler.mean_.shape == scaler.scale_.shape == (dim,)


def test_scaler_does_not_blow_up_a_dead_dimension() -> None:
    # columns: normal, dead (std ~1e-9), constant, small but alive (std ~1e-6)
    rng = np.random.default_rng(0)
    columns = np.array([1.0, 1e-9, 0.0, 1e-6]) * rng.normal(size=(1000, 4))
    columns[:, 2] += 2
    rows = columns.astype(np.float32)
    tiles = Dataset.from_dict({"embedding": rows.tolist(), "label": [0] * 1000})
    slides = [SlideEmbeddings("001", tiles)]
    plain = StandardScaler().fit(rows)
    assert plain.scale_[1] < 1e-8 and plain.scale_[2] == 1.0  # sklearn alone
    scaler = fit_scaler(slides, batch_size=128, min_std=1e-8)
    assert scaler.scale_[1] == scaler.scale_[2] == 1.0
    for alive in (0, 3):
        np.testing.assert_allclose(scaler.scale_[alive], plain.scale_[alive], rtol=1e-6)
    assert fit_scaler(slides, batch_size=128, min_std=0.0).scale_[1] < 1e-8


def test_class_weights_come_from_the_capped_training_labels() -> None:
    capped = cap_negatives(_slides(), cap=3, cap_seed=0, val_fold=0)
    # 10 positives, negatives 3 + 3 + 2 + 3 + 3 after the cap (33 before)
    assert class_weights(capped) == (24 / (2 * 14), 24 / (2 * 10))
    assert class_weights(_slides()) == (43 / (2 * 33), 43 / (2 * 10))
    assert {type(w) for w in class_weights(capped)} == {float}


def test_class_weights_need_both_classes() -> None:
    tiles = Dataset.from_dict({"label": [0, 0]})
    with pytest.raises(ValueError, match="both classes"):
        class_weights([SlideEmbeddings("001", tiles)])


#: (id, name, fold, labels of its tiles); ids are not in name order on purpose.
#: Fold 0 has two classes and an unlabelled slide, fold 1 another mix, fold 2
#: one class only.
SHUFFLE_SLIDES = [
    ("s9", "p01", 0, [1, 1, -1]),
    ("s2", "p02", 0, [1, -1, 1]),
    ("s7", "n01", 0, [0, 0, -1]),
    ("s4", "n02", 0, [-1, 0, 0]),
    ("s5", "u01", 0, [-1, -1, -1]),
    ("s6", "p03", 1, [1, 1, 1]),
    ("s3", "n03", 1, [0, -1, 0]),
    ("s8", "n04", 1, [0, 0, 0]),
    ("s1", "n05", 1, [-1, 0, 0]),
    ("s10", "n06", 2, [0, 0, -1]),
    ("s11", "n07", 2, [0, 0, 0]),
]
#: SHUFFLE_SLIDES and two slides of both classes, for a grid 3 tiles wide
MIXED_SLIDES = [
    *SHUFFLE_SLIDES,
    ("s12", "m01", 1, [1, 0, 0, -1, 1, 0]),
    ("s13", "m02", 0, [0, 1, 0, 0, 0, 0, 0, 0, 0]),
]


def _shuffle_tables(
    rows: list[tuple[str, str, int, list[int]]] = SHUFFLE_SLIDES,
    width: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The tiles of a slide in one row at y 0, or ``width`` per row of a grid."""
    slides = pd.DataFrame(
        {
            "id": [r[0] for r in rows],
            "path": [f"/d/{r[1]}.mrxs" for r in rows],
            "fold": [r[2] for r in rows],
        }
    )
    tiles = pd.DataFrame(
        [
            {
                "slide_id": slide_id,
                "x": 224 * (i if width is None else i % width),
                "y": 0 if width is None else 224 * (i // width),
                "label": label,
                "reason": "" if label != -1 else "near_lesion",
            }
            for slide_id, _, _, labels in rows
            for i, label in enumerate(labels)
        ]
    ).astype({"label": np.int8})
    return tiles, slides


def _slide_class(tiles: pd.DataFrame) -> pd.Series:
    """The one label of every slide's labelled tiles."""
    labelled = tiles[tiles["label"] != -1].groupby("slide_id")["label"]
    assert (labelled.nunique() == 1).all(), "a slide got two classes"
    return labelled.first()


def _positives_per_fold(tiles: pd.DataFrame, slides: pd.DataFrame) -> pd.Series:
    fold = slides.set_index("id")["fold"]
    classes = _slide_class(tiles)
    return classes.groupby(classes.index.map(fold)).sum()


class _FixedRng:
    """Stands in for ``np.random.default_rng``: a fixed permutation, every seed kept."""

    def __init__(self, order: str) -> None:
        self.order = order
        self.seeds: list[list[int]] = []

    def __call__(self, seed: list[int]) -> "_FixedRng":
        self.seeds.append(list(seed))
        return self

    def permutation(self, n: int) -> np.ndarray:
        identity = np.arange(n)
        return identity if self.order == "identity" else identity[::-1]


def test_the_identity_permutation_gives_the_original_labels_exactly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tiles, slides = _shuffle_tables()
    rng = _FixedRng("identity")
    monkeypatch.setattr(np.random, "default_rng", rng)
    pd.testing.assert_frame_equal(shuffle_slide_labels(tiles, slides, 7), tiles)
    # one generator per fold, drawn from (shuffle_seed, fold) only
    assert rng.seeds == [[7, 0], [7, 1], [7, 2]]


def test_slides_are_permuted_in_name_order(monkeypatch: pytest.MonkeyPatch) -> None:
    tiles, slides = _shuffle_tables()
    monkeypatch.setattr(np.random, "default_rng", _FixedRng("reversed"))
    shuffled = _slide_class(shuffle_slide_labels(tiles, slides, 0))
    # fold 0 in name order: n01 0, n02 0, p01 1, p02 1 -> reversed: 1, 1, 0, 0
    # fold 1: n03 0, n04 0, n05 0, p03 1 -> reversed: 1, 0, 0, 0
    names = dict(zip(slides["id"], slides["path"].str[3:6], strict=True))
    by_name = {names[slide_id]: int(c) for slide_id, c in shuffled.items()}
    assert by_name == {
        "n01": 1, "n02": 1, "p01": 0, "p02": 0,
        "n03": 1, "n04": 0, "n05": 0, "p03": 0,
        "n06": 0, "n07": 0,
    }  # fmt: skip


@pytest.mark.parametrize("seed", range(20))
def test_without_mixed_slides_each_fold_keeps_its_number_of_positive_slides(
    seed: int,
) -> None:
    tiles, slides = _shuffle_tables()
    shuffled = shuffle_slide_labels(tiles, slides, seed)
    pd.testing.assert_series_equal(
        _positives_per_fold(shuffled, slides), _positives_per_fold(tiles, slides)
    )


def test_a_class_never_moves_to_another_fold() -> None:
    # fold 0 is all positive, fold 1 all negative: any draw across the folds
    # would mix them
    rows = [(f"a{i}", f"a{i}", 0, [1, 1]) for i in range(4)]
    rows += [(f"b{i}", f"b{i}", 1, [0, 0]) for i in range(4)]
    tiles, slides = _shuffle_tables(rows)
    for seed in range(20):
        pd.testing.assert_frame_equal(shuffle_slide_labels(tiles, slides, seed), tiles)


@pytest.mark.parametrize("mixed", [False, True])
def test_unlabelled_tiles_reason_and_the_input_are_kept(mixed: bool) -> None:
    tiles, slides = _shuffle_tables(MIXED_SLIDES, 3) if mixed else _shuffle_tables()
    before = tiles.copy()
    shuffled = shuffle_slide_labels(tiles, slides, 3)
    pd.testing.assert_frame_equal(tiles, before)  # not changed in place
    pd.testing.assert_frame_equal(
        shuffled.drop(columns="label"), tiles.drop(columns="label")
    )
    assert shuffled["label"].dtype == tiles["label"].dtype
    unlabelled = tiles["label"] == -1
    assert (shuffled["label"][unlabelled] == -1).all()
    assert (shuffled["label"][~unlabelled] != -1).all()


@pytest.mark.parametrize("mixed", [False, True])
def test_the_result_does_not_depend_on_the_row_order(mixed: bool) -> None:
    tiles, slides = _shuffle_tables(MIXED_SLIDES, 3) if mixed else _shuffle_tables()
    rng = np.random.default_rng(0)
    moved_tiles = tiles.iloc[rng.permutation(len(tiles))]
    moved_slides = slides.iloc[rng.permutation(len(slides))]
    key = ["slide_id", "x", "y"]
    for seed in range(5):
        expected = shuffle_slide_labels(tiles, slides, seed).sort_values(key)
        got = shuffle_slide_labels(moved_tiles, moved_slides, seed).sort_values(key)
        pd.testing.assert_frame_equal(got, expected)


def test_the_same_seed_gives_the_same_labels_and_seeds_differ() -> None:
    tiles, slides = _shuffle_tables()
    once = shuffle_slide_labels(tiles, slides, 4)
    pd.testing.assert_frame_equal(shuffle_slide_labels(tiles, slides, 4), once)
    drawn = {
        tuple(shuffle_slide_labels(tiles, slides, seed)["label"]) for seed in range(10)
    }
    assert len(drawn) > 1


#: what cddcdf3 (before mixed slides) gave on SHUFFLE_SLIDES for seeds 0..19: the
#: label column, 1 / 0 / - for -1, in row order. Taken by running cddcdf3's
#: shuffle_slide_labels on the same tables (PR 5b log, mixed slides).
CDDCDF3_LABELS = {
    0: "00-1-111--00---0001-1000-0000-000",
    1: "11-1-100--00---1110-0000-0000-000",
    2: "00-0-011--11---1110-0000-0000-000",
    3: "00-0-011--11---1110-0000-0000-000",
    4: "00-1-111--00---0000-0000-1100-000",
    5: "11-0-011--00---0000-0000-1100-000",
    6: "00-1-100--11---1110-0000-0000-000",
    7: "00-1-100--11---0000-0000-1100-000",
    8: "11-0-011--00---1110-0000-0000-000",
    9: "11-0-011--00---1110-0000-0000-000",
    10: "00-0-011--11---0000-0000-1100-000",
    11: "00-1-111--00---0000-0111-0000-000",
    12: "11-0-000--11---0000-0111-0000-000",
    13: "00-0-011--11---0001-1000-0000-000",
    14: "11-0-000--11---0000-0111-0000-000",
    15: "11-0-000--11---1110-0000-0000-000",
    16: "11-1-100--00---0000-0111-0000-000",
    17: "00-1-100--11---0001-1000-0000-000",
    18: "00-1-100--11---0000-0000-1100-000",
    19: "00-1-111--00---0000-0111-0000-000",
}


def test_without_mixed_slides_the_labels_are_those_of_cddcdf3() -> None:
    tiles, slides = _shuffle_tables()
    for seed, expected in CDDCDF3_LABELS.items():
        label = shuffle_slide_labels(tiles, slides, seed)["label"]
        assert "".join({1: "1", 0: "0", -1: "-"}[int(v)] for v in label) == expected


def _received(
    donor: list[int], n: int, monkeypatch: pytest.MonkeyPatch, reverse: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Slide a (``donor``) and b (``n`` negatives, a grid 3 wide) of one fold, swapped.

    With ``reverse`` the tile rows go in reversed order.
    """
    monkeypatch.setattr(np.random, "default_rng", _FixedRng("reversed"))
    tiles, slides = _shuffle_tables(
        [("a", "a", 0, donor), ("b", "b", 0, [0] * n)], width=3
    )
    if reverse:
        tiles = tiles.iloc[::-1]
    shuffled = shuffle_slide_labels(tiles, slides, 0)
    return shuffled[shuffled["slide_id"] == "a"], shuffled[shuffled["slide_id"] == "b"]


@pytest.mark.parametrize(
    ("donor", "n", "k"),
    [
        ([1, 0, 0, 0], 6, 2),  # 1/4 * 6 = 1.5 -> 2
        ([1, 0, 0], 4, 1),  # 1.33 -> 1
        ([1, 1, 0], 4, 3),  # 2.67 -> 3
        ([1, 0], 3, 2),  # 1.5 -> 2
        ([1, 0], 5, 3),  # 2.5 -> 3
    ],
)
def test_a_mixed_slide_passes_on_its_positive_fraction(
    donor: list[int], n: int, k: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    a, b = _received(donor, n, monkeypatch)
    assert (b["label"] == 1).sum() == k and (b["label"] == 0).sum() == n - k
    assert (a["label"] == 0).all()  # a takes b's fraction 0: one class now


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_a_mixed_fraction_leaves_both_classes_to_two_tiles_or_more(
    n: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, few = _received([1] + [0] * 99, n, monkeypatch)  # f = 1/100
    _, most = _received([1] * 99 + [0], n, monkeypatch)  # f = 99/100
    if n == 1:  # nothing to clip: floor(f + 0.5)
        assert few["label"].tolist() == [0] and most["label"].tolist() == [1]
    else:
        assert (few["label"] == 1).sum() == 1
        assert (most["label"] == 1).sum() == n - 1


@pytest.mark.parametrize(
    ("theta", "k", "positives"),
    [
        (0.0, 2, {(448, 0), (448, 224)}),  # the largest x
        (np.pi / 2, 3, {(0, 224), (224, 224), (448, 224)}),  # the largest y
        (np.pi, 2, {(0, 0), (0, 224)}),  # the smallest x
        (0.0, 1, {(448, 0)}),  # a tie in x: by (x, y), y 0 first
    ],
)
@pytest.mark.parametrize("reverse", [False, True])
def test_the_positives_are_the_side_the_direction_points_to(
    theta: float,
    k: int,
    positives: set[tuple[int, int]],
    reverse: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        embeddings, "_directions", lambda seed, fold, n: np.full(n, theta)
    )
    # a 3 x 2 grid takes k of 6 from a donor of 6 tiles, k of them positive;
    # reversed rows put (448, 224) before (448, 0), so the tie is not row order
    _, b = _received([1] * k + [0] * (6 - k), 6, monkeypatch, reverse)
    called = b[b["label"] == 1]
    assert set(zip(called["x"], called["y"], strict=True)) == positives


#: cos 0.8 and sin 0.6: (672, 0) and (0, 896) both project on 537.6
TIE_THETA = float(np.arctan2(3, 4))


@pytest.mark.parametrize("reverse", [False, True])
def test_a_tie_in_the_projection_goes_to_the_smaller_x(
    reverse: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    cos, sin = np.cos(TIE_THETA), np.sin(TIE_THETA)
    # an exact tie in float, as the code computes it, not only on paper
    assert 672.0 * cos + 0.0 * sin == 0.0 * cos + 896.0 * sin
    monkeypatch.setattr(np.random, "default_rng", _FixedRng("reversed"))
    monkeypatch.setattr(
        embeddings, "_directions", lambda seed, fold, n: np.full(n, TIE_THETA)
    )
    slides = pd.DataFrame(
        {"id": ["a", "b"], "path": ["/d/a.mrxs", "/d/b.mrxs"], "fold": [0, 0]}
    )
    recipient = [(0, 0), (672, 0), (0, 896)]
    rows = [("a", 0, 0, 1), ("a", 224, 0, 0), ("a", 448, 0, 0)]  # f = 1/3
    rows += [("b", x, y, 0) for x, y in (recipient[::-1] if reverse else recipient)]
    tiles = pd.DataFrame(rows, columns=["slide_id", "x", "y", "label"]).astype(
        {"label": np.int8}
    )
    shuffled = shuffle_slide_labels(tiles, slides, 0)
    # k = floor(1/3 * 3 + 0.5) = 1, and of the two tied tiles x 0 comes first
    called = shuffled[(shuffled["slide_id"] == "b") & (shuffled["label"] == 1)]
    assert list(zip(called["x"], called["y"], strict=True)) == [(0, 896)]


@pytest.mark.parametrize("seed", range(20))
def test_the_directions_are_a_stream_of_their_own_one_angle_per_slide(
    seed: int,
) -> None:
    for fold in range(5):
        theta = embeddings._directions(seed, fold, 6)
        assert ((theta >= 0) & (theta < 2 * np.pi)).all()
        assert len(set(theta.tolist())) == 6  # not one angle for the whole fold
        # not the permutation's generator, default_rng([seed, fold])
        permutation_stream = np.random.default_rng([seed, fold]).uniform(
            0, 2 * np.pi, 6
        )
        assert not np.isin(theta, permutation_stream).any()


def test_the_positives_are_one_side_for_every_drawn_direction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    drawn: dict[tuple[int, int], np.ndarray] = {}
    directions = embeddings._directions

    def recorded(seed: int, fold: int, n: int) -> np.ndarray:
        drawn[seed, fold] = directions(seed, fold, n)
        return drawn[seed, fold]

    monkeypatch.setattr(embeddings, "_directions", recorded)
    tiles, slides = _shuffle_tables(MIXED_SLIDES, 3)
    names = dict(zip(slides["id"], slides["path"].str[3:6], strict=True))
    fold = dict(zip(slides["id"], slides["fold"], strict=True))
    labelled = tiles[tiles["label"] != -1]
    order = {  # each fold's slides with a labelled tile, in name order
        f: sorted(
            set(labelled["slide_id"][labelled["slide_id"].map(fold) == f]),
            key=lambda slide_id: names[slide_id],
        )
        for f in set(fold.values())
    }
    split = 0
    for seed in range(20):
        shuffled = shuffle_slide_labels(tiles, slides, seed)
        for slide_id, rows in shuffled[shuffled["label"] != -1].groupby("slide_id"):
            theta = drawn[seed, fold[slide_id]][order[fold[slide_id]].index(slide_id)]
            side = rows["x"] * np.cos(theta) + rows["y"] * np.sin(theta)
            positive = rows["label"] == 1
            if positive.any() and not positive.all():
                assert side[positive].min() >= side[~positive].max(), (seed, slide_id)
                split += 1
    assert split  # some slide got both classes


def test_a_mixed_slide_does_not_change_the_permutation() -> None:
    pure, slides = _shuffle_tables()
    mixed = pure.copy()
    # p01 (s9): labels 1, 1 -> 1, 0
    mixed.loc[(mixed["slide_id"] == "s9") & (mixed["x"] == 224), "label"] = 0
    for seed in range(20):
        before = shuffle_slide_labels(pure, slides, seed)
        after = shuffle_slide_labels(mixed, slides, seed)
        moved = after[after["label"] != before["label"]]
        # only the slide that drew p01's fraction (1/2 of 2 tiles) differs
        assert moved["slide_id"].nunique() == 1, seed
        got = after[after["slide_id"] == moved["slide_id"].iloc[0]]
        assert (got["label"] == 1).sum() == 1, seed


def test_with_equal_tile_counts_a_fold_keeps_its_positive_counts() -> None:
    rows = [
        (f"s{i}", f"n{i}", 0, [1] * n_pos + [0] * (4 - n_pos))
        for i, n_pos in enumerate([0, 1, 3, 4])
    ]
    tiles, slides = _shuffle_tables(rows, 2)
    for seed in range(20):
        shuffled = shuffle_slide_labels(tiles, slides, seed)
        counts = shuffled.groupby("slide_id")["label"].sum()
        assert sorted(counts) == [0, 1, 3, 4], seed


def test_a_fold_of_one_class_is_kept_without_an_error() -> None:
    tiles, slides = _shuffle_tables()
    in_fold_2 = tiles["slide_id"].isin(["s10", "s11"])
    for seed in range(20):
        shuffled = shuffle_slide_labels(tiles, slides, seed)
        pd.testing.assert_frame_equal(shuffled[in_fold_2], tiles[in_fold_2])


def test_a_slide_without_labelled_tiles_takes_no_part() -> None:
    # one labelled slide among unlabelled ones: whatever the seed, it keeps its class
    rows = [("a", "a", 0, [-1, -1]), ("b", "b", 0, [1, -1]), ("c", "c", 0, [-1])]
    tiles, slides = _shuffle_tables(rows)
    for seed in range(20):
        pd.testing.assert_frame_equal(shuffle_slide_labels(tiles, slides, seed), tiles)


def test_a_tile_of_an_unknown_slide_fails() -> None:
    tiles, slides = _shuffle_tables()
    with pytest.raises(ValueError, match=r"not in the slide table: \['s9'\]"):
        shuffle_slide_labels(tiles, slides[slides["id"] != "s9"], 0)


# --- shuffled labels in TileEmbeddings ---------------------------------------------

#: 5 folds, each with an adenoma slide (6 LG tiles, one carcinoma tile) and a
#: negative slide (3 normal tiles, one carcinoma tile); names 111-120
CV_SLIDES = Dataset.from_dict(
    {
        "id": [f"s{n}" for n in range(11, 21)],
        "path": [f"/d/{100 + n}.mrxs" for n in range(11, 21)],
        "category": ["adenoma", "negative"] * 5,
        "polyp_type": ["tubular_adenoma", "Not_applicable"] * 5,
        "fold": [0, 0, 1, 1, 2, 2, 3, 3, 4, 4],
    }
)
CV_CASES: list[tuple[dict[str, Any], int | None]] = [
    case
    for i, slide_id in enumerate(CV_SLIDES["id"])
    for case in (
        [(_tile(slide_id, x, lowgrade_dysplasia=1.0), 1) for x in range(6)]
        + [(_tile(slide_id, 6, adenocarcinoma=1.0), None)]
        if i % 2 == 0
        else [(_tile(slide_id, x, normal=1.0), 0) for x in range(3)]
        + [(_tile(slide_id, 3, adenocarcinoma=0.2), None)]
    )
]
#: what c25ba83 (before shuffle_seed) gave on this split for val_fold 1, the
#: training side capped at 2 negatives with cap_seed 0: slide -> (label, x of
#: its tiles), the scaler (batch 4, min_std 1e-8) and the class weights. Taken
#: by running c25ba83's ml/ on the same split (golden.py, PR 5 log, step 2);
#: the same script on the new code gave identical output for all 5 folds.
C25BA83_TRAIN = {
    "111": (1, [0, 1, 2, 3, 4, 5]),
    "112": (0, [1, 2]),
    "115": (1, [0, 1, 2, 3, 4, 5]),
    "116": (0, [0, 1]),
    "117": (1, [0, 1, 2, 3, 4, 5]),
    "118": (0, [0, 2]),
    "119": (1, [0, 1, 2, 3, 4, 5]),
    "120": (0, [0, 2]),
}
C25BA83_VAL = {"113": (1, [0, 1, 2, 3, 4, 5]), "114": (0, [0, 1, 2])}
C25BA83_SCALER_MEAN = [15.75, 2.6249999999999996, 0.3333333432674408]
C25BA83_SCALER_SCALE = [2.98956518577535, 1.6723860200324565, 1.0]
C25BA83_CLASS_WEIGHTS = (2.0, 0.6666666666666666)


def _cv_side(
    uri: str,
    val_fold: int,
    *,
    validation: bool,
    shuffle_seed: int | None,
    neg_cap: int | None = None,
) -> TileEmbeddings:
    return TileEmbeddings(
        "train",
        uri,
        CONFIG,
        val_fold=val_fold,
        validation=validation,
        neg_cap=neg_cap,
        cap_seed=0,
        cache_dir=str(Path(uri).parent / "hf"),
        shuffle_seed=shuffle_seed,
    )


def _by_slide(ds: TileEmbeddings) -> dict[str, tuple[int, list[int]]]:
    """Slide -> (its one label, x of its tiles); fails if a slide has two labels."""
    out = {}
    for d in cast("list[SlideEmbeddings]", ds.datasets):
        labels = set(d.tiles["label"])
        assert len(labels) == 1, (d.slide, labels)
        out[d.slide] = (int(labels.pop()), list(d.tiles["x"]))
    return out


def _fold_0_swap_seed() -> int:
    """A seed whose permutation swaps the two slides of fold 0 (111 and 112)."""
    return next(
        s
        for s in range(100)
        if np.random.default_rng([s, 0]).permutation(2).tolist() == [1, 0]
    )


@pytest.mark.usefixtures("hf_cache")
def test_a_real_run_reads_what_c25ba83_read(tmp_path: Path) -> None:
    uri = _write_split(tmp_path / "train", CV_CASES, slides=CV_SLIDES)
    train = _cv_side(uri, 1, validation=False, shuffle_seed=None, neg_cap=2)
    val = _cv_side(uri, 1, validation=True, shuffle_seed=None)
    assert _by_slide(train) == C25BA83_TRAIN
    assert _by_slide(val) == C25BA83_VAL
    slides = cast("list[SlideEmbeddings]", train.datasets)
    scaler = fit_scaler(slides, batch_size=4, min_std=1e-8)
    assert scaler.mean_.tolist() == C25BA83_SCALER_MEAN
    assert scaler.scale_.tolist() == C25BA83_SCALER_SCALE
    assert class_weights(slides) == C25BA83_CLASS_WEIGHTS


@pytest.mark.usefixtures("hf_cache")
def test_every_model_sees_the_same_shuffled_class_of_a_slide(tmp_path: Path) -> None:
    uri = _write_split(tmp_path / "train", CV_CASES, slides=CV_SLIDES)
    seed = _fold_0_swap_seed()
    seen: dict[str, set[int]] = {}
    for val_fold in range(5):
        for validation in (False, True):
            side = _cv_side(uri, val_fold, validation=validation, shuffle_seed=seed)
            for slide, (label, _) in _by_slide(side).items():
                seen.setdefault(slide, set()).add(label)
    # every slide is in 4 training sides and 1 validation side, always one class
    assert set(seen) == {str(100 + n) for n in range(11, 21)}
    assert all(len(labels) == 1 for labels in seen.values()), seen
    assert seen["111"] == {0} and seen["112"] == {1}  # fold 0 swapped


@pytest.mark.usefixtures("hf_cache")
def test_the_cap_falls_on_the_shuffled_negatives(tmp_path: Path) -> None:
    uri = _write_split(tmp_path / "train", CV_CASES, slides=CV_SLIDES)
    real = _by_slide(_cv_side(uri, 1, validation=False, shuffle_seed=None, neg_cap=2))
    assert (real["111"], real["112"]) == ((1, [0, 1, 2, 3, 4, 5]), (0, [1, 2]))
    seed = _fold_0_swap_seed()
    shuffled = _by_slide(
        _cv_side(uri, 1, validation=False, shuffle_seed=seed, neg_cap=2)
    )
    label, xs = shuffled["111"]  # was positive, now negative: capped to 2
    assert label == 0 and len(xs) == 2 and set(xs) <= set(range(6))
    assert shuffled["112"] == (1, [0, 1, 2])  # was negative, now positive: all kept


#: CV_CASES with one LG tile on the negative slide 112 (fold 0): its labelled
#: tiles are x 0, 1, 2 (0) and 4 (1), so its positive fraction is 1/4
CV_MIXED_CASES = [*CV_CASES, (_tile("s12", 4, lowgrade_dysplasia=1.0), 1)]


def _by_tile(ds: TileEmbeddings) -> dict[tuple[str, int], int]:
    """(slide, x) -> label of every tile of ``ds``."""
    return {
        (d.slide, x): int(label)
        for d in cast("list[SlideEmbeddings]", ds.datasets)
        for x, label in zip(d.tiles["x"], d.tiles["label"], strict=True)
    }


@pytest.mark.usefixtures("hf_cache")
def test_every_model_sees_the_same_labels_of_a_mixed_slide(tmp_path: Path) -> None:
    uri = _write_split(tmp_path / "train", CV_MIXED_CASES, slides=CV_SLIDES)
    real = _by_tile(_cv_side(uri, 0, validation=True, shuffle_seed=None))
    assert [real["112", x] for x in (0, 1, 2, 4)] == [0, 0, 0, 1]  # mixed
    seed = _fold_0_swap_seed()
    seen: dict[tuple[str, int], set[int]] = {}
    for val_fold in range(5):
        for validation in (False, True):
            side = _cv_side(uri, val_fold, validation=validation, shuffle_seed=seed)
            for tile, label in _by_tile(side).items():
                seen.setdefault(tile, set()).add(label)
    assert all(len(labels) == 1 for labels in seen.values()), seen
    # fold 0 swapped: 112 takes 111's fraction 1, 111 takes 1/4 of 6 tiles -> 2
    assert {seen["112", x].pop() for x in (0, 1, 2, 4)} == {1}
    positives = {x for x in range(6) if seen["111", x] == {1}}
    assert positives in ({0, 1}, {4, 5})  # one side of the row


@pytest.mark.usefixtures("hf_cache")
def test_the_cap_falls_on_the_new_negatives_of_a_mixed_fraction(tmp_path: Path) -> None:
    uri = _write_split(tmp_path / "train", CV_MIXED_CASES, slides=CV_SLIDES)
    seed = _fold_0_swap_seed()
    side = _cv_side(uri, 1, validation=False, shuffle_seed=seed, neg_cap=2)
    slide_111 = {x: label for (s, x), label in _by_tile(side).items() if s == "111"}
    # 2 positives, all kept; 4 new negatives capped to 2
    assert sorted(slide_111.values()) == [0, 0, 1, 1]


#: CV_CASES with a 3 x 2 grid on the negative slide 112 (fold 0) at y 10 and
#: 11: LG on (0, 10) and (1, 11), normal elsewhere, so 112 is mixed and its
#: tiles differ in x and in y
CV_GRID_CASES = [
    *CV_CASES,
    *(
        (_tile("s12", x, lowgrade_dysplasia=1.0) | {"y": y}, 1)
        if (x, y) in {(0, 10), (1, 11)}
        else (_tile("s12", x, normal=1.0) | {"y": y}, 0)
        for x in range(3)
        for y in (10, 11)
    ),
]


@pytest.mark.usefixtures("hf_cache")
def test_the_split_takes_the_shuffled_labels_by_x_and_y(tmp_path: Path) -> None:
    uri = _write_split(tmp_path / "train", CV_GRID_CASES, slides=CV_SLIDES)
    cache_dir = str(Path(uri).parent / "hf")
    slides, real = embeddings._load_split("train", uri, CONFIG, cache_dir, 0)
    key = ["slide_id", "x", "y"]
    table = real.select_columns([*key, "label"]).to_pandas()
    slide_table = slides.select_columns(["id", "path", "fold"]).to_pandas()
    swapped = table.rename(columns={"x": "y", "y": "x"})
    sensitive = False
    for seed in range(10):
        _, shuffled = embeddings._load_split("train", uri, CONFIG, cache_dir, 0, seed)
        got = shuffled.select_columns([*key, "label"]).to_pandas()
        expected = shuffle_slide_labels(table, slide_table, seed)
        pd.testing.assert_frame_equal(got, expected[got.columns])
        # the check can fail: x and y swapped would give other labels
        other = shuffle_slide_labels(swapped, slide_table, seed)["label"]
        sensitive |= not other.equals(expected["label"])
    assert sensitive


@pytest.mark.usefixtures("hf_cache")
def test_the_shuffle_changes_only_the_label_column_and_writes_no_cache(
    tmp_path: Path,
) -> None:
    import datasets.config

    import ml.data.datasets.embeddings as module

    uri = _write_split(tmp_path / "train", CV_CASES, slides=CV_SLIDES)
    cache_dir = str(Path(uri).parent / "hf")
    _, real = module._load_split("train", uri, CONFIG, cache_dir, 1)
    caches = [Path(cache_dir), Path(datasets.config.HF_DATASETS_CACHE)]

    def files() -> set[Path]:
        return {f for c in caches if c.exists() for f in c.rglob("*")}

    # the tables a TileEmbeddings is built from; the per-slide filter of
    # labelled_tiles afterwards writes its indices as in a real run
    before = files()
    _, shuffled = module._load_split(
        "train", uri, CONFIG, cache_dir, 1, _fold_0_swap_seed()
    )
    assert files() == before
    assert shuffled.column_names == real.column_names
    assert shuffled.features == real.features
    changed = [c for c in real.column_names if real[c][:] != shuffled[c][:]]
    assert changed == ["label"]  # every other column in the same row order


@pytest.mark.usefixtures("hf_cache")
def test_shuffle_seed_zero_shuffles_and_none_does_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ml.data.datasets.embeddings as module

    seeds: list[int] = []

    def spy(tiles: Any, slides: Any, shuffle_seed: int) -> Any:
        seeds.append(shuffle_seed)
        return shuffle_slide_labels(tiles, slides, shuffle_seed)

    monkeypatch.setattr(module, "shuffle_slide_labels", spy)
    uri = _write_split(tmp_path / "train", CV_CASES, slides=CV_SLIDES)
    _cv_side(uri, 1, validation=False, shuffle_seed=None)
    assert seeds == []
    _cv_side(uri, 1, validation=False, shuffle_seed=0)
    assert seeds == [0]


@pytest.mark.parametrize(
    ("split", "error"),
    [("test_preliminary", ValueError), ("test_final", PermissionError)],
)
@pytest.mark.parametrize("seed", [0, -1])
def test_a_shuffle_seed_off_the_train_split_fails_before_download(
    split: str, error: type[Exception], seed: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    def download(**_: Any) -> str:
        raise AssertionError("downloaded")

    monkeypatch.setattr(
        "rationai.mlkit.data.datasets.slides_tiles_loader.download_artifacts",
        download,
    )
    # test_final is refused first, whatever the seed; a missing local path would
    # fail with FileNotFoundError had a guard not fired before the loader
    with pytest.raises(error, match="test_final" if split == "test_final" else "train"):
        TileEmbeddings(
            split,
            f"/mnt/nowhere/{split}",
            CONFIG,
            val_fold=0,
            validation=False,
            neg_cap=None,
            cap_seed=0,
            cache_dir="unused",
            shuffle_seed=seed,
        )


def test_a_negative_shuffle_seed_fails_before_download(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def download(**_: Any) -> str:
        raise AssertionError("downloaded")

    monkeypatch.setattr(
        "rationai.mlkit.data.datasets.slides_tiles_loader.download_artifacts",
        download,
    )
    with pytest.raises(ValueError, match="shuffle_seed must be >= 0, got -1"):
        TileEmbeddings(
            "train",
            "/mnt/nowhere/train",
            CONFIG,
            val_fold=0,
            validation=False,
            neg_cap=None,
            cap_seed=0,
            cache_dir="unused",
            shuffle_seed=-1,
        )
