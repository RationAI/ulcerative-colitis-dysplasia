"""The evaluation stage end to end -- synthetic data, local MLflow only."""

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from hydra import compose, initialize_config_dir
from mlflow import MlflowClient
from omegaconf import OmegaConf

from tests.test_averageable import ALIASES, AVERAGEABLE, STAGE_COLUMNS, canonical
from tests.test_embeddings import CLASSES
from tests.test_thresholds import _write_file


REPO = Path(__file__).resolve().parents[1]
MODEL = "prov-gigapath"
#: name -> (fold, category, polyp type, tiles); 043 and 135 (no tile at all) are
#: excluded by name, s07 by type; p04 has a carcinoma tile (label -1). Every
#: "neg" tile is normal (labels unchanged); on p01 the strict definitions split:
#: "far" is beyond the test's 2000 um but has LG in the outer ring ("lg_full"),
#: the other is clean but at 1000 um; s05 has an inflammation tile ("inf")
SPLIT = {
    "p01": (0, "negative", "Not_applicable", ["lg", "lg", "hg", "far", "neg"]),
    "s02": (0, "negative", "Not_applicable", ["neg", "neg", "neg"]),
    "u03": (0, "non_neoplastic_lesion", "Not_applicable", ["unl", "unl"]),
    "p04": (1, "negative", "Not_applicable", ["lg", "hg", "hg", "neg", "neg", "crc"]),
    "s05": (1, "negative", "Not_applicable", ["neg", "neg", "inf"]),
    "043": (1, "negative", "Not_applicable", ["lg", "neg"]),
    "s07": (1, "adenoma", "sessile_serrated", ["lg", "neg"]),
    "135": (1, "negative", "Not_applicable", []),
}
#: the prediction of every tile kind; one negative of s02 scores above the
#: positives, one normal tile of p04 above its LG
SCORE = {
    "lg": 0.7,
    "hg": 0.9,
    "neg": 0.2,
    "far": 0.2,
    "inf": 0.2,
    "unl": 0.5,
    "crc": 0.99,
}
#: the strict normal columns and limits of every run here (the names of the
#: full-tile columns are made up)
STRICT = (
    "strict_normal.strict_full_tile.columns=[lg_full,hg_full]",
    "strict_normal.strict_distance.min=2000",
    "min_tiles_per_class=1",
)
#: fold 1 calls its LG tile negative, fold 0 does not
THRESHOLDS = "thresholds={0:0.6,1:0.8}"


def _write_split(root: Path, folds: bool = True) -> str:
    rows = []
    for y, (name, (_, _, _, kinds)) in enumerate(SPLIT.items()):
        for x, kind in enumerate(kinds):
            tile: dict[str, Any] = {"slide_id": f"id{name}", "x": x, "y": y}
            tile |= dict.fromkeys(CLASSES, 0.0)
            tile |= dict.fromkeys(["artifact", "resection_edge", "hg_full"], 0.0)
            tile["lg_full"] = 0.1 if kind == "far" else 0.0
            if kind in ("neg", "far"):
                tile["normal"] = 1.0
            if kind == "inf":
                tile["inflammation"] = 1.0
            if kind == "lg":
                tile["lowgrade_dysplasia"] = 1.0
            if kind == "hg":
                tile["highgrade_dysplasia"] = 1.0
            if kind == "crc":
                tile["adenocarcinoma"] = 1.0
            annotated = kind in ("lg", "hg", "crc")
            tile["annotation"] = float(kind not in ("unl",))
            tile["dist_to_lesion_um"] = (
                0.0 if annotated else 3000.0 if kind == "far" else 1000.0
            )
            rows.append(tile | {"embedding": [0.0, 0.0]})
    slides: dict[str, list[Any]] = {
        "id": [f"id{n}" for n in SPLIT],
        "path": [f"/d/{n}.mrxs" for n in SPLIT],
        "category": [s[1] for s in SPLIT.values()],
        "polyp_type": [s[2] for s in SPLIT.values()],
    }
    if folds:
        slides["fold"] = [s[0] for s in SPLIT.values()]
    (root / "slides").mkdir(parents=True)
    (root / "tiles").mkdir()
    pq.write_table(pa.Table.from_pydict(slides), root / "slides/0.parquet")
    pq.write_table(pa.Table.from_pylist(rows), root / "tiles/0.parquet")
    return str(root)


def _files(root: Path, fold: int | None) -> Path:
    """The prediction files of fold model ``fold`` on its slides (None: all)."""
    root.mkdir(parents=True)
    for y, (name, (slide_fold, _, _, kinds)) in enumerate(SPLIT.items()):
        if (fold is None or slide_fold == fold) and kinds:  # no tile, no file
            score = [SCORE[k] for k in kinds]
            if name == "s02":
                score[0] = 0.75
            if name == "p04":
                score[3] = 0.75  # above its LG: within-slide AUROC 5/6, not 1
            _write_file(root / f"{name}.parquet", y, score)
    return root


def _tracking(tmp_path: Path) -> str:
    return f"sqlite:///{tmp_path / 'mlflow.db'}"  # local, never the server


def _predictions(tmp_path: Path, whole_split: bool) -> str:
    client = MlflowClient(_tracking(tmp_path))
    experiment = client.create_experiment("predict", str(tmp_path / "artifacts"))
    runs = []
    for fold in (0, 1):
        files = _files(tmp_path / f"pred{fold}", None if whole_split else fold)
        run = client.create_run(experiment).info.run_id
        client.log_artifacts(run, str(files), "predictions")
        runs.append(f"{fold}:'runs:/{run}/predictions'")
    return f"predictions={{{','.join(runs)}}}"


def _run(
    tmp_path: Path, split: str, *overrides: str
) -> subprocess.CompletedProcess[str]:
    env = {
        "PATH": os.environ["PATH"],
        "HOME": os.environ.get("HOME", str(tmp_path)),
        "PYTHONPATH": str(REPO),
        "MLFLOW_TRACKING_URI": _tracking(tmp_path),
    }
    data = _write_split(tmp_path / "split", folds=split == "train")
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "postprocessing.evaluate",
            f"split={split}",
            f"embedding_model={MODEL}",
            f"uri={data}",
            f"cache_dir={tmp_path / 'hf'}",
            "thresholds_run=abc123",
            "specificities=[0.5]",
            "bootstrap_seed=0",
            "n_resamples=20",
            "metadata.experiment_name=test",
            *STRICT,
            *overrides,
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _evaluation(tmp_path: Path) -> tuple[Any, dict[str, pd.DataFrame]]:
    client = MlflowClient(_tracking(tmp_path))
    experiment = client.get_experiment_by_name("test")
    assert experiment is not None
    (run,) = client.search_runs([experiment.experiment_id])
    out = Path(client.download_artifacts(run.info.run_id, "evaluation", str(tmp_path)))
    tables = {
        str(p.relative_to(out).with_suffix("")): pd.read_csv(p, dtype={"slide": str})
        for p in out.rglob("*.csv")
    }
    return run, tables


def _check_averaging_decisions(run: Any, tables: dict[str, pd.DataFrame]) -> None:
    """Every name the stage wrote has a decision on averaging (test_averageable)."""
    columns = {canonical(c) for table in tables.values() for c in table.columns}
    assert columns - AVERAGEABLE.keys() - STAGE_COLUMNS == set(), "no decision"
    for key in tables["bootstrap"]["Unnamed: 0"]:
        *parent, metric = key.split("/")
        # a CI over the fold models is a CI of their mean; per fold, any metric
        assert parent[-1].startswith("fold_") or AVERAGEABLE[canonical(metric)], key
    for key in run.data.metrics:
        *head, last = key.split("/")
        if last in ("mean", "ci_low", "ci_high"):
            assert AVERAGEABLE[canonical(ALIASES.get(head[-1], head[-1]))], key


def test_the_run_inputs_of_the_stage_have_no_default() -> None:
    with initialize_config_dir(config_dir=str(REPO / "configs"), version_base=None):
        config = compose("postprocessing", overrides=["+postprocessing=evaluate"])
    for key in (
        "split",
        "embedding_model",
        "cache_dir",
        "predictions",
        "thresholds",
        "thresholds_run",
        "specificities",
        "bootstrap_seed",
    ):
        assert OmegaConf.is_missing(config, key), key
    assert config.n_resamples == 1000
    # 4b: (a) has no default columns; (b) as approved
    assert OmegaConf.is_missing(config.strict_normal.strict_full_tile, "columns")
    assert config.strict_normal.strict_full_tile.max == 0
    assert dict(config.strict_normal.strict_distance) == {
        "columns": ["dist_to_lesion_um"],
        "min": 500,
    }
    assert config.min_tiles_per_class == 50
    assert config.normal == "normal"
    assert {k: dict(v) for k, v in config.tissues.items()} == {
        "inflammation": {"columns": ["inflammation"]},
        "carcinoma": {"columns": ["adenocarcinoma"]},
        "suspicious_for_invasion": {"columns": ["suspicious_for_invasion"]},
        "necrosis": {"columns": ["tumor_necrosis"]},
        "artifact": {"columns": ["artifact"]},
        "resection_edge": {"columns": ["resection_edge"]},
        "excluded_class": {"reason": "excluded_class"},
    }


def test_python_m_postprocessing_evaluate_on_the_validation_folds(
    tmp_path: Path,
) -> None:
    result = _run(tmp_path, "train", _predictions(tmp_path, False), THRESHOLDS)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    run, tables = _evaluation(tmp_path)
    assert run.info.status == "FINISHED"
    params = run.data.params
    assert (params["split"], params["thresholds_run"]) == ("train", "abc123")
    assert "env/torch" in params

    tiles = tables["tiles/per_fold"].set_index("fold")
    assert tiles[["n_pos", "n_neg", "n_excluded"]].to_dict("index") == {
        0: {"n_pos": 3, "n_neg": 5, "n_excluded": 2},  # u03 unlabelled
        1: {"n_pos": 3, "n_neg": 5, "n_excluded": 5},  # 043, s07, carcinoma
    }
    assert tiles.loc[0, "prevalence"] == 3 / 8
    assert tiles.loc[0, "f1_all_dysplasia"] == 2 * (3 / 8) / (1 + 3 / 8)
    # fold 0 at 0.6: three positives and the 0.75 negative of s02 called, F1 = 6 / 7;
    # fold 1 at 0.8: two HG called of three positives, nothing else: F1 = 4 / 5
    assert tiles.loc[0, "f1"] == 6 / 7 and tiles.loc[1, "f1"] == 0.8
    # §6 at the same thresholds
    assert tiles["sensitivity_at_threshold"].to_dict() == {0: 1.0, 1: 2 / 3}
    assert tiles["specificity_at_threshold"].to_dict() == {0: 4 / 5, 1: 1.0}
    summary = tables["tiles/summary"].set_index("Unnamed: 0")
    assert "auroc" in summary and "auprc" not in summary and "f1" not in summary

    pooled = tables["grades/pooled"].set_index("Unnamed: 0")
    assert pooled.loc["HG", "n_pos"] == 3 and pooled.loc["LG", "n_pos"] == 3
    assert pooled.loc["LG+HG", "n_neg"] == 10
    # each tile at its own fold's threshold: the LG of p04 (0.7) misses 0.8 of
    # fold 1; the negatives are the same for every grade
    assert pooled["sensitivity_at_threshold"].to_dict() == {
        "LG": 2 / 3,
        "HG": 1.0,
        "LG+HG": 5 / 6,
    }
    assert (pooled["specificity_at_threshold"] == 9 / 10).all()

    slides = tables["slides/per_fold"]
    assert set(slides["aggregation"]) == {
        "mean_all",
        "top1pct_mean",
        "frac_above_thr",
        "max",
    }
    assert (slides["n_pos"] == 1).all() and (slides["n_neg"] == 1).all()
    assert "f1" not in slides
    assert set(tables["excluded/slides"]["slide"]) == {"043", "s07", "135"}
    p04 = tables["slides/scores"].set_index("slide").loc["p04"]
    # every tile of the slide counts, the carcinoma one too (as B-E), at 0.8
    assert p04["max"] == pytest.approx(0.99) and p04["frac_above_thr"] == 3 / 6
    thresholds = tables["provenance/thresholds"].set_index("fold")
    assert thresholds["applied"].to_dict() == {
        0: float(np.float32(0.6)),
        1: float(np.float32(0.8)),
    }
    assert set(tables["unlabelled/slides"]["slide"]) == {"u03"}

    ci = tables["bootstrap"].set_index("Unnamed: 0")
    assert {"tile/auroc", "slide/max/auroc", "grade_pooled/HG/auroc"} <= set(ci.index)
    assert {
        f"{prefix}/{key}"
        for prefix in ("tile", "grade_pooled/HG")
        for key in ("sensitivity_at_threshold", "specificity_at_threshold")
    } <= set(ci.index)
    assert (ci["n_resamples"] == 20).all()
    assert (ci[["n_positive", "n_safe"]] == 2).all().all()
    assert not {"n_excluded", "n_unlabelled"} & set(ci.columns)  # never resampled
    with_tiles = [n for n, (*_, kinds) in SPLIT.items() if kinds]  # 135 has no file
    assert sorted(tables["inputs"]["file"]) == sorted(
        f"{n}.parquet" for n in with_tiles
    )

    metrics = run.data.metrics
    assert (metrics["tile/n_pos"], metrics["tile/n_neg"]) == (6, 10)
    assert (metrics["slide/n_pos"], metrics["slide/n_neg"]) == (2, 2)
    assert metrics["tile/prevalence/fold_0"] == 3 / 8
    for key in ("auroc_vs_safe_negatives/mean", "f1/fold_1", "f1_all_dysplasia/fold_1"):
        assert f"tile/{key}" in metrics
    assert metrics["tile/f1/fold_1"] == 0.8
    assert "slide/max/auroc/ci_high" in metrics
    assert not any(k.startswith("tile/auroc/") for k in metrics)
    # §6 at the threshold: tables and bootstrap only, no MLflow headline
    assert not any(k.startswith(("tile/", "grade")) and "_at_thr" in k for k in metrics)

    # PR 4b: within-slide (§4), shortcut (§5), breakdowns (§11)
    within = tables["within_slide/per_fold"].set_index(["fold", "definition"])
    counts = ["n_slides", "n_pos", "n_neg"]
    assert within[counts].to_dict("index") == {
        (0, "normal"): {"n_slides": 1, "n_pos": 3, "n_neg": 2},  # p01
        (0, "strict_full_tile"): {"n_slides": 1, "n_pos": 3, "n_neg": 1},
        (0, "strict_distance"): {"n_slides": 1, "n_pos": 3, "n_neg": 1},
        (1, "normal"): {"n_slides": 1, "n_pos": 3, "n_neg": 2},  # p04
        (1, "strict_full_tile"): {"n_slides": 1, "n_pos": 3, "n_neg": 2},
        (1, "strict_distance"): {"n_slides": 0, "n_pos": 0, "n_neg": 0},
    }
    assert np.isnan(within.loc[(1, "strict_distance"), "auroc"])  # NaN, no error
    assert within.loc[(0, "normal"), "specificity_at_threshold"] == 1.0
    assert within.loc[(0, "strict_distance"), "rule"] == (
        "normal >= 0.999999999 and dist_to_lesion_um >= 2000"
    )
    assert set(tables["within_slide/summary"]["definition"]) == set(
        within.index.get_level_values("definition")
    )
    per_slide = tables["within_slide/slides"]
    assert set(per_slide["slide"]) == {"p01", "p04"}  # positive slides only
    assert (per_slide["left_out"].fillna("") == "").sum() == 5  # p04 has no (b)
    every = tables["within_slide/all_slides"].set_index("definition")
    assert every.loc["normal", "n_slides_in_median"] == 2  # both folds' slides

    shortcut = tables["shortcut/per_fold"].set_index(["fold", "definition", "group"])
    rows = shortcut.loc[(0, "normal")]
    assert rows["n_tiles"].to_dict() == {
        "normal_in_positive": 2,
        "normal_in_safe": 3,
        "negative_in_safe": 3,
    }
    assert rows.loc["normal_in_safe", "fraction_above_threshold"] == 1 / 3  # 0.75
    # (b) at 2000 um: s02's normal tiles are at 1000 um, p01's "far" one is in
    strict = shortcut.loc[(0, "strict_distance"), "n_tiles"]
    assert strict[["normal_in_positive", "normal_in_safe"]].tolist() == [1, 0]
    # §5 per slide: p04's normal tiles are 0.75 and 0.2 (float32), none at
    # 0.8 of fold 1
    index = ["fold", "definition", "group", "slide"]
    shortcut_slides = tables["shortcut/slides"].set_index(index)
    assert shortcut_slides.loc[
        (1, "normal", "normal_in_positive", "p04")
    ].to_dict() == {
        "n_tiles": 2,
        "median_score": pytest.approx(0.475),
        "fraction_above_threshold": 0.0,
        "rule": "normal >= 0.999999999",
    }
    s02 = shortcut_slides.loc[(0, "normal", "normal_in_safe", "s02")]
    assert s02["median_score"] == pytest.approx(0.2)
    assert s02["fraction_above_threshold"] == 1 / 3  # 0.75 of 0.75, 0.2, 0.2
    # no row for a slide without tiles in the group: (b) has none on p04
    assert (
        1,
        "strict_distance",
        "normal_in_positive",
    ) not in shortcut_slides.index.droplevel("slide")
    for key, row in shortcut.iterrows():
        rows = shortcut_slides[shortcut_slides.index.droplevel("slide") == key]
        assert len(rows) == row["n_slides"], key
        assert rows["n_tiles"].sum() == row["n_tiles"], key
        assert set(rows["rule"]) <= {row["rule"]}, key
        if row["n_tiles"]:
            weighted = (rows["fraction_above_threshold"] * rows["n_tiles"]).sum()
            assert weighted / row["n_tiles"] == pytest.approx(
                row["fraction_above_threshold"]
            ), key

    breakdown = tables["breakdowns/per_fold"].set_index(["fold", "category", "tissue"])
    # p04's carcinoma tile, named and in the aggregate the labels excluded
    assert breakdown.loc[(1, "negative", "carcinoma"), "n_tiles"] == 1
    assert breakdown.loc[(1, "negative", "excluded_class"), "n_tiles"] == 1
    assert breakdown.loc[(1, "all", "inflammation"), "n_tiles"] == 1  # s05
    # only positive and safe slides: u03, 043, s07 and their categories are out
    assert set(breakdown.index.get_level_values("category")) == {"negative", "all"}
    assert breakdown.loc[(0, "all", "all_tiles"), "n_tiles"] == 8  # p01 + s02
    rules = breakdown.xs((0, "all"), level=("fold", "category"))["rule"]
    assert rules[
        ["dysplasia", "excluded_class", "all_tiles", "carcinoma"]
    ].tolist() == [
        "label == 1",
        "reason == 'excluded_class'",
        "every tile",
        "adenocarcinoma >= 0.999999999",
    ]

    on_safe = tables["slides/positive_on_safe_category"].set_index("slide")
    assert on_safe["n_pos"].to_dict() == {"p01": 3, "p04": 3}  # category negative
    assert metrics["slide/n_positive_on_safe_category"] == 2
    assert set(tables["notes"]["topic"]) == {
        "normal_sets",
        "shortcut",
        "breakdowns",
        "per_slide_median",
    }
    assert {
        "within_slide/normal/auroc",
        "within_slide/normal/fold_0/auprc",
        "within_slide/normal/all_slides/auroc_slide_median",
        "shortcut/strict_full_tile/normal_in_safe/fraction_above_threshold",
    } <= set(ci.index)
    assert "within_slide/strict_distance/auroc_slide_median/ci_low" in metrics
    # the median is weighted by the draws: a fold whose positive slide was not
    # drawn has no median, exactly as its pooled AUROC has no tiles
    pooled_auroc, median = (
        "within_slide/normal/auroc",
        "within_slide/normal/auroc_slide_median",
    )
    assert ci.loc[median, "n_valid"] == ci.loc[pooled_auroc, "n_valid"] < 20
    # over all slides: p01 (1.0) and p04 (5/6) drawn in different numbers
    all_median = ci.loc["within_slide/normal/all_slides/auroc_slide_median"]
    assert all_median["low"] == pytest.approx(5 / 6) and all_median["high"] == 1.0
    assert within.loc[(1, "normal"), "auroc"] == pytest.approx(5 / 6)
    # the definitions behind every number are in the run's params
    assert params["strict_normal/strict_distance/min"] == "2000"
    assert params["strict_normal/strict_full_tile/columns"] == "['lg_full', 'hg_full']"
    assert params["tissues/excluded_class/reason"] == "excluded_class"
    _check_averaging_decisions(run, tables)


def test_python_m_postprocessing_evaluate_on_test_preliminary(tmp_path: Path) -> None:
    result = _run(
        tmp_path, "test_preliminary", _predictions(tmp_path, True), THRESHOLDS
    )
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    run, tables = _evaluation(tmp_path)
    tiles = tables["tiles/per_fold"].set_index("fold")
    # every fold model scores the whole split
    assert (tiles["n_pos"] == 6).all() and (tiles["n_neg"] == 10).all()
    assert (tiles["n_excluded"] == 7).all()
    assert "grades/pooled" not in tables  # each model already sees every HG tile
    assert "grade_pooled/HG/auroc" not in set(tables["bootstrap"]["Unnamed: 0"])
    # every model scores every slide: no median over all slides of the split
    assert "within_slide/all_slides" not in tables
    within = tables["within_slide/per_fold"]
    assert (within[within["definition"] == "normal"]["n_slides"] == 2).all()
    _check_averaging_decisions(run, tables)


@pytest.mark.parametrize(
    ("split", "error"),
    [("test_final", "PermissionError"), ("validation", "ValueError")],
)
def test_the_stage_refuses_other_splits_before_reading(
    tmp_path: Path, split: str, error: str
) -> None:
    result = _run(tmp_path, split, "predictions={}", "thresholds={}")
    assert result.returncode != 0
    assert error in result.stderr
    assert not (tmp_path / "hf").exists()


def test_the_stage_needs_one_threshold_per_run(tmp_path: Path) -> None:
    result = _run(
        tmp_path, "train", _predictions(tmp_path, False), "thresholds={0:0.6}"
    )
    assert result.returncode != 0
    assert "one threshold per prediction run" in result.stderr
    assert not (tmp_path / "hf").exists()


def test_a_validation_run_given_for_test_preliminary_fails_the_join(
    tmp_path: Path,
) -> None:
    # fold 0's val_fold run lacks the slides of fold 1
    result = _run(
        tmp_path, "test_preliminary", _predictions(tmp_path, False), THRESHOLDS
    )
    assert result.returncode != 0
    assert "JoinError: slides with tiles but no prediction file" in result.stderr
