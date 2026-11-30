"""The annotation_coverage stage: inputs, guards and configs."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import MissingMandatoryValue, OmegaConf

from ml.data.datasets.labels import HG, LG, LabelConfig
from preprocessing.annotation_coverage import (
    annotate_slide,
    annotation_flags,
    check_inputs,
    check_squares,
    slide_items,
)


CONFIGS = Path(__file__).resolve().parents[1] / "configs"
SPLITS = {"001": "train", "010": "test_preliminary", "020": "test_final"}


def _item(name: str, x0: int, x1: int) -> dict[str, object]:
    corners = [[x0, 0], [x1, 0], [x1, 896], [x0, 896], [x0, 0]]
    return {"name": name, "type": "polygon", "coordinates": corners}


@pytest.fixture
def tiling(tmp_path: Path) -> Path:
    """One mixed shard; the annotation JSON of the test_final slide is missing."""
    (tmp_path / "slides").mkdir()
    (tmp_path / "tiles").mkdir()
    (tmp_path / "annotations").mkdir()
    slides = pd.DataFrame(
        {
            "id": [f"h{name}" for name in SPLITS],
            "path": [f"/wsi/{name}.mrxs" for name in SPLITS],
            "split": list(SPLITS.values()),
            "fold": [0.0, None, None],
            "tile_extent_x": 224,
            "stride_x": 112,
            "downsample": 4.0,
        }
    )
    slides.to_parquet(tmp_path / "slides" / "slides.parquet")
    csv = {"slideID": list(SPLITS), "CATEGORY": "adenoma", "Polyp type": "tubular"}
    pd.DataFrame(csv).to_csv(tmp_path / "slides.csv", index=False)

    # LG covers the central half [224, 672] of the first tile only
    tiles = [
        pd.DataFrame({"slide_id": f"h{name}", "x": [0, 1000], "y": 0, LG: [1.0, 0.0]})
        for name in SPLITS
    ]
    pd.concat(tiles).assign(**{HG: 0.0, "split": "train"}).to_parquet(
        tmp_path / "tiles" / "tiles_0000.parquet"
    )
    for name in ("001", "010"):
        items = {"items": [_item(LG, 0, 896)]}
        (tmp_path / "annotations" / f"{name}.json").write_text(json.dumps(items))
    return tmp_path


def test_stage_never_opens_test_final(tiling: Path) -> None:
    splits = ["train", "test_preliminary"]
    items = slide_items(tiling, tiling / "slides.csv", splits, set())
    assert [slide["name"] for slide, _ in items] == ["001", "010"]
    for slide, tiles in items:
        out = annotate_slide(slide, tiles, tiling / "annotations", 2)
        assert set(out["slide_id"]) == {slide["id"]}
        assert out["annotated_section"].tolist() == [True, False]


def test_stage_refuses_test_final(tiling: Path) -> None:
    with pytest.raises(PermissionError):
        slide_items(tiling, tiling / "slides.csv", ["train", "test_final"], set())


def _run_stage(
    tiling: Path, uri: Path, splits: str
) -> subprocess.CompletedProcess[str]:
    """Run the real stage (Hydra, Ray, MLflow) with a local MLflow database."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("MLFLOW_")}
    env |= {
        "MLFLOW_TRACKING_URI": f"sqlite:///{tiling / 'mlflow.db'}",
        "PYTHONPATH": str(CONFIGS.parent),
    }
    command = [
        *(sys.executable, "-m", "preprocessing.annotation_coverage"),
        "+experiment=preprocessing/annotation_coverage/huncrc",
        f"dataset.mlflow_uris.tiling={uri}",
        f"dataset.annot_path={tiling / 'annotations'}",
        f"dataset.slide_csv={tiling / 'slides.csv'}",
        f"dataset.splits={splits}",
        f"output_dir={tiling / 'out'}",
        "metadata.experiment_name=test",
    ]
    return subprocess.run(
        command, cwd=tiling, env=env, check=False, capture_output=True, text=True
    )


def test_stage_refuses_test_final_before_any_download(tiling: Path) -> None:
    # the tiling does not exist, so a download would fail with another error
    result = _run_stage(tiling, tiling / "missing", "[train,test_final]")
    assert result.returncode == 1
    assert "PermissionError: test_final must not be read" in result.stderr
    assert not (tiling / "out").exists()  # created before the download


def test_no_test_final_row_reaches_the_stage_output(tiling: Path) -> None:
    # the shard is mixed; with this file a leaked slide would not just crash
    (tiling / "annotations" / "020.json").write_text(
        json.dumps({"items": [_item(LG, 0, 896)]})
    )
    result = _run_stage(tiling, tiling, "[train,test_preliminary]")
    assert result.returncode == 0, result.stderr

    logged = sorted(tiling.glob("**/annotation_coverage/*"))
    for files in (sorted((tiling / "out" / "tiles").iterdir()), logged):
        assert [path.name for path in files] == ["001.parquet", "010.parquet"]
        rows = pd.concat([pd.read_parquet(path) for path in files])
        assert rows["slide_id"].tolist() == ["h001", "h001", "h010", "h010"]


def test_stage_skips_finished_slides(tiling: Path) -> None:
    splits = ["train", "test_preliminary"]
    items = slide_items(tiling, tiling / "slides.csv", splits, {"001"})
    assert [slide["name"] for slide, _ in items] == ["010"]


@pytest.mark.parametrize("column", [LG, HG])
@pytest.mark.parametrize("value", [1e-12, float("nan")])
def test_coverage_that_differs_from_the_tiling_fails(
    tiling: Path, column: str, value: float
) -> None:
    items = slide_items(tiling, tiling / "slides.csv", ["train"], set())
    ((slide, tiles),) = items
    # only one tile differs (its coverage is 0); max() would skip a single NaN
    tiles = tiles.assign(**{column: [tiles[column].iloc[0], value]})
    with pytest.raises(ValueError, match=f"001: {column} differs .* on 1 tiles"):
        annotate_slide(slide, tiles, tiling / "annotations", 2)


def test_resume_with_other_inputs_is_refused(tmp_path: Path) -> None:
    check_inputs(tmp_path, {"tiling": "a"})
    check_inputs(tmp_path, {"tiling": "a"})
    with pytest.raises(ValueError, match="other inputs"):
        check_inputs(tmp_path, {"tiling": "b"})


def test_dysplasia_only_in_the_ring_is_not_strict_normal(tmp_path: Path) -> None:
    # tile [0, 896]: centre [224, 672] fully normal, LG only in the outer ring
    path = tmp_path / "001.json"
    items = [_item("normal", 0, 700), _item(LG, 700, 896)]
    path.write_text(json.dumps({"items": items}))
    flags = annotation_flags(path, [0], [0]).iloc[0]
    assert flags[f"{LG}_half"] == 0.0 and flags[f"{LG}_full"] > 0.0
    assert flags["normal"]
    assert not flags["strict_normal"]


def test_non_polygon_item_is_rejected(tmp_path: Path) -> None:
    # EMPAIAParser.get_polygons() would silently skip the circle
    circle = {"name": "normal", "type": "circle", "coordinates": [1, 1]}
    path = tmp_path / "007.json"
    path.write_text(json.dumps({"items": [_item("normal", 0, 5), circle]}))
    with pytest.raises(ValueError, match="axis-aligned") as error:
        check_squares(path)
    assert "007.json" in str(error.value)
    assert "'circle'" in str(error.value)


def test_configs() -> None:
    with initialize_config_dir(str(CONFIGS), version_base=None):
        config = compose(
            "preprocessing",
            [
                "+preprocessing=annotation_coverage",
                "+experiment=preprocessing/annotation_coverage/huncrc",
            ],
        )
        labels = instantiate(compose("labels/huncrc").labels)
    # the data locations are configuration, never defaults
    for key in ("dataset.mlflow_uris.tiling", "dataset.annot_path"):
        with pytest.raises(MissingMandatoryValue):
            OmegaConf.select(config, key, throw_on_missing=True)
    assert config.section_eps_strides == 2
    assert "test_final" not in OmegaConf.to_yaml(config.dataset)

    assert isinstance(labels, LabelConfig)
    assert labels.min_coverage == 0.0
    assert set(labels.exclude_slides) == {"043", "135", "140"}
    assert dict(labels.negative_sections) == {
        "negative": "all",
        "non_neoplastic_lesion": "annotated",
    }
    assert labels.within_slide_negatives and labels.exclude_carcinoma
