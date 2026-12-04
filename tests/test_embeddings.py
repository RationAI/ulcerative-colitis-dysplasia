"""Unit tests for ml.data.datasets.embeddings -- synthetic datasets only."""

from pathlib import Path
from typing import Any

import pytest
from datasets import Dataset
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from ml.data.datasets.embeddings import labelled_tile_table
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
