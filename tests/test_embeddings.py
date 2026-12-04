"""Unit tests for ml.data.datasets.embeddings -- synthetic datasets only."""

from pathlib import Path
from typing import Any

import pytest
import torch
from datasets import Dataset
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from ml.data.datasets.embeddings import (
    SlideEmbeddings,
    TileEmbeddings,
    labelled_tile_table,
)
from ml.data.datasets.labels import LabelConfig


REPO = Path(__file__).resolve().parents[1]
CONFIG: LabelConfig = instantiate(OmegaConf.load(REPO / "configs/labels/huncrc.yaml"))
#: the coverage columns the HunCRC label rules read
CLASSES = (*CONFIG.positive.classes, *CONFIG.negative.classes, *CONFIG.exclude.classes)

SLIDES = Dataset.from_dict(
    {
        "id": ["s1", "s2", "s3", "s4"],
        "path": ["/d/001.mrxs", "/d/002.mrxs", "/d/043.mrxs", "/d/004.mrxs"],
        "category": ["adenoma", "negative", "negative", "adenoma"],
        "polyp_type": [
            "tubular_adenoma",
            "Not_applicable",
            "Not_applicable",
            "sessile_serrated",
        ],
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
    out = labelled_tile_table(split, _tiles(), SLIDES, CONFIG)
    expected = [(t["slide_id"], t["x"], lab) for t, lab in CASES if lab is not None]
    assert list(zip(out["slide_id"], out["x"], out["label"], strict=True)) == expected


def test_test_final_fails_before_reading_tiles() -> None:
    unreadable: Any = object()  # any read of it would fail differently
    with pytest.raises(PermissionError):
        labelled_tile_table("test_final", unreadable, unreadable, CONFIG)


def test_old_coverage_column_names_fail() -> None:
    # tiling on diploma-thesis still writes "LG Dysplasia" / "HG Dysplasia"
    tiles = _tiles().rename_columns(
        {"lowgrade_dysplasia": "LG Dysplasia", "highgrade_dysplasia": "HG Dysplasia"}
    )
    with pytest.raises(KeyError):
        labelled_tile_table("train", tiles, SLIDES, CONFIG)


def test_excluded_tile_never_reaches_a_batch() -> None:
    out = labelled_tile_table("train", _tiles(CASES * 50), SLIDES, CONFIG)
    loader = DataLoader(out.with_format("torch", columns=["label"]), batch_size=7)
    labels = [int(v) for batch in loader for v in batch["label"]]
    assert set(labels) == {0, 1}
    assert len(labels) == 50 * sum(lab is not None for _, lab in CASES)


# --- per-slide datasets ---------------------------------------------------------


def _write_split(root: Path, cases: list[tuple[dict[str, Any], int | None]]) -> str:
    """Write a split artifact as preprocessing does: row shards, not per slide."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = []
    for tile, _ in cases:
        # the embedding encodes its own key, so metadata can be checked against it
        slide = int(tile["slide_id"][1:])
        rows.append(tile | {"embedding": [float(slide), tile["x"] + 0.5, 1 / 3]})
    (root / "slides").mkdir(parents=True)
    (root / "tiles").mkdir()
    pq.write_table(pa.Table.from_pydict(SLIDES.to_dict()), root / "slides/0.parquet")
    table = pa.Table.from_pylist(rows)  # embedding is list<double>
    pq.write_table(table.slice(0, 3), root / "tiles/0.parquet")
    pq.write_table(table.slice(3), root / "tiles/1.parquet")
    return str(root)


@pytest.fixture
def hf_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import datasets.config

    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", tmp_path / "hf")


@pytest.mark.usefixtures("hf_cache")
def test_one_dataset_per_slide(tmp_path: Path) -> None:
    ds = TileEmbeddings("train", _write_split(tmp_path / "train", CASES), CONFIG)
    slides = [d for d in ds.datasets if isinstance(d, SlideEmbeddings)]
    sizes = {d.slide: len(d) for d in slides}
    assert len(slides) == len(ds.datasets)
    assert sizes == {"001": 2, "002": 3, "043": 0, "004": 0}
    assert len(ds) == 5


@pytest.mark.usefixtures("hf_cache")
def test_samples_keep_their_metadata_label_and_float32(tmp_path: Path) -> None:
    ds = TileEmbeddings("train", _write_split(tmp_path / "train", CASES), CONFIG)
    expected = {
        (t["slide_id"].replace("s", "00"), t["x"], t["y"]): lab
        for t, lab in CASES
        if lab is not None
    }
    seen = {}
    for embedding, label, meta in (ds[i] for i in range(len(ds))):
        assert embedding.dtype == label.dtype == torch.float32
        assert embedding.tolist()[:2] == [int(meta["slide"]), meta["x"] + 0.5]
        assert embedding[2].item() == torch.tensor(1 / 3, dtype=torch.float32).item()
        seen[meta["slide"], meta["x"], meta["y"]] = int(label.item())
    assert seen == expected


def test_test_final_is_refused_before_download(monkeypatch: pytest.MonkeyPatch) -> None:
    def download(**_: Any) -> str:
        raise AssertionError("downloaded")

    monkeypatch.setattr(
        "rationai.mlkit.data.datasets.slides_tiles_loader.download_artifacts",
        download,
    )
    with pytest.raises(PermissionError):
        TileEmbeddings("test_final", "mlflow-artifacts:/x/test_final", CONFIG)
