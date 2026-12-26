"""The fold thresholds (Youden) -- synthetic data only."""

import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from hydra import compose, initialize_config_dir
from mlflow import MlflowClient
from omegaconf import OmegaConf
from sklearn.metrics import roc_curve

from postprocessing.thresholds import (
    fold_thresholds,
    read_thresholds,
    write_thresholds,
    youden_threshold,
)
from tests.test_data_module import MODEL, SLIDES, _write_split


REPO = Path(__file__).resolve().parents[1]


def _b_to_e(target: np.ndarray, score: np.ndarray) -> float:
    """``youden_threshold`` of ml/huncrc_eval.py:22 (B-E), verbatim."""
    fpr, tpr, thr = roc_curve(target, score)
    j = tpr - fpr
    i = int(np.argmax(j))
    t = float(thr[i])
    return min(t, 1.0)


def _exact(target: np.ndarray, score: np.ndarray) -> float:
    """The rule in exact fractions: the largest J, the highest threshold on a tie."""
    n_pos, n_neg = int((target == 1).sum()), int((target == 0).sum())
    best_j, best_t = Fraction(0), 1.0  # predicting nothing: J = 0
    for t in sorted(set(score.tolist()), reverse=True):
        above = score >= t
        j = Fraction(int((above & (target == 1)).sum()), n_pos) - Fraction(
            int((above & (target == 0)).sum()), n_neg
        )
        if j > best_j:
            best_j, best_t = j, t
    return best_t


def _random(seed: int, n: int = 400) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    target = rng.integers(0, 2, n)
    logits = rng.normal(size=n) + 1.5 * target
    score = (1 / (1 + np.exp(-logits))).astype(np.float32)
    return target, np.round(score, 3).astype(np.float32)  # with ties


@pytest.mark.parametrize("seed", range(5))
def test_the_threshold_is_the_exact_youden_rule_in_the_stored_dtype(seed: int) -> None:
    target, score = _random(seed)
    threshold = youden_threshold(target, score)
    assert isinstance(threshold, np.float32)
    assert threshold == np.float32(_exact(target, score))
    assert threshold in score  # a tile's own prediction


def test_an_exact_youden_tie_takes_the_highest_threshold_not_the_rounding() -> None:
    # J is exactly 2/36 at 0.84, 0.81, 0.73 and 0.70. B-E gave 0.70 (roc_curve
    # with drop_intermediate=True, its default) or 0.81 (with it off): float
    # rounding in tpr - fpr and the pruning decided. The rule takes 0.84.
    rng = np.random.default_rng(12792)
    n = rng.integers(2, 60)
    target = rng.integers(0, 2, n)
    scale = rng.choice([1, 0.2])
    score = np.round(rng.random(n) * scale, rng.integers(1, 3)).astype(np.float32)
    assert _b_to_e(target, score) == float(np.float32(0.7))  # the case is real
    assert youden_threshold(target, score) == np.float32(_exact(target, score))
    assert youden_threshold(target, score) == np.float32(0.84)


def test_tied_youden_values_take_the_highest_threshold() -> None:
    # 0.8 and 0.4 both give J = 0.5 exactly; the highest one wins
    target = np.array([1, 0, 1, 0])
    score = np.array([0.8, 0.6, 0.4, 0.2], dtype=np.float32)
    assert youden_threshold(target, score) == np.float32(0.8)


def test_a_useless_score_gives_the_threshold_one() -> None:
    target = np.array([1, 1, 0, 0])
    score = np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float32)
    threshold = youden_threshold(target, score)
    assert threshold == np.float32(1.0) and isinstance(threshold, np.float32)


def test_a_constant_score_gives_the_threshold_one() -> None:
    # one distinct value everywhere, as the constant baselines of protocol §9
    # ("predict all dysplasia", the majority class): a single ROC point
    target = np.array([1, 1, 0, 0])
    score = np.ones(4, dtype=np.float32)
    threshold = youden_threshold(target, score)
    assert threshold == np.float32(1.0) and isinstance(threshold, np.float32)


def test_no_threshold_without_both_classes() -> None:
    with pytest.raises(ValueError, match="0 pos, 2 neg"):
        youden_threshold(np.array([0, 0]), np.array([0.1, 0.2], dtype=np.float32))


def _joined(target: np.ndarray, score: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"label": target, "prediction": score})


def test_each_fold_gets_its_threshold_from_its_labelled_tiles_only() -> None:
    target, score = _random(0)
    fold = _joined(target, score)
    # an excluded tile with a high score must not move the threshold
    excluded = pd.DataFrame(
        {"label": [-1], "prediction": np.array([0.999], dtype=np.float32)}
    )
    table = fold_thresholds({3: pd.concat([fold, excluded])}, "train")
    row = table.loc[3]
    assert row["threshold"] == youden_threshold(target, score)
    assert row["dtype"] == "float32"
    assert (row["n_pos"], row["n_neg"]) == (target.sum(), (target == 0).sum())
    # the counts at prediction >= threshold
    assert row["sensitivity"] == (score[target == 1] >= row["threshold"]).mean()
    assert row["specificity"] == (score[target == 0] < row["threshold"]).mean()
    assert row["youden_j"] == pytest.approx(row["sensitivity"] + row["specificity"] - 1)


def test_a_tile_exactly_at_the_threshold_counts_as_positive() -> None:
    target = np.array([1, 0, 1, 0])
    score = np.array([0.8, 0.6, 0.4, 0.2], dtype=np.float32)
    row = fold_thresholds({0: _joined(target, score)}, "train").loc[0]
    assert row["threshold"] == np.float32(0.8)
    assert row["sensitivity"] == 0.5  # 0.8 itself is above
    assert row["specificity"] == 1.0


def test_a_negative_exactly_at_the_threshold_is_a_false_positive() -> None:
    # a negative tied with the positive at 0.8: J = 1 - 1/3 at 0.8
    target = np.array([1, 0, 0, 0])
    score = np.array([0.8, 0.8, 0.2, 0.1], dtype=np.float32)
    row = fold_thresholds({0: _joined(target, score)}, "train").loc[0]
    assert row["threshold"] == np.float32(0.8)
    assert row["specificity"] == pytest.approx(2 / 3)


@pytest.mark.parametrize("split", ["test_preliminary", "val"])
def test_a_threshold_is_never_chosen_outside_the_validation_folds(split: str) -> None:
    with pytest.raises(ValueError, match="never on"):
        fold_thresholds({0: _joined(*_random(0))}, split)


def test_test_final_is_refused_by_the_split_guard() -> None:
    with pytest.raises(PermissionError, match="test_final"):
        fold_thresholds({0: _joined(*_random(0))}, "test_final")


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_saved_thresholds_read_back_exactly_in_their_dtype(
    tmp_path: Path, dtype: str
) -> None:
    folds = {}
    for fold in range(5):
        target, score = _random(fold)
        folds[fold] = _joined(target, score.astype(dtype))
    table = fold_thresholds(folds, "train")
    path = tmp_path / "thresholds.yaml"
    write_thresholds(table, path)
    read = read_thresholds(path)
    assert list(read) == list(range(5))
    for fold, threshold in read.items():
        assert threshold.dtype == np.dtype(dtype)
        assert threshold == table.loc[fold, "threshold"]
    assert [p.name for p in tmp_path.iterdir()] == ["thresholds.yaml"]


def test_a_float32_threshold_that_is_not_a_short_decimal_survives_saving(
    tmp_path: Path,
) -> None:
    # float32(0.7) = 0.699999988...: written as float64, read back as float32
    table = pd.DataFrame(
        {"threshold": [np.float32(0.7)], "dtype": ["float32"]},
        index=pd.Index([0], name="fold"),
    )
    path = tmp_path / "t.yaml"
    write_thresholds(table, path)
    assert read_thresholds(path)[0] == np.float32(0.7)
    assert "0.699999988" in path.read_text()


# --- the stage -----------------------------------------------------------------------


def test_the_run_inputs_of_the_stage_have_no_default() -> None:
    with initialize_config_dir(config_dir=str(REPO / "configs"), version_base=None):
        config = compose("postprocessing", overrides=["+postprocessing=thresholds"])
    assert config.split == "train"
    for key in ("embedding_model", "cache_dir", "predictions"):
        assert OmegaConf.is_missing(config, key)


#: the positive tiles of fold f score POSITIVE_SCORE[f], every negative 0.25
POSITIVE_SCORE = {0: 0.5, 1: 0.6, 2: 0.7}
#: slides and tiles of ``_write_split(excluded=True)`` beyond SLIDES, all in fold 1:
#: 043 (excluded by name) and 107 (serrated), one positive and one negative each
#: at y = 6 and 7, and a carcinoma tile (label -1) after the tiles of 103
EXCLUDED = {"043": 6, "107": 7}
#: labelled tiles per fold: the excluded ones never count
COUNTS = {0: (3, 9), 1: (3, 11), 2: (3, 12)}


def _fold_files(fold: int, root: Path, other_fold: str | None = None) -> Path:
    """The ``val_fold`` prediction files of one fold of ``_write_split(excluded=True)``.

    Excluded tiles score as if they would change the threshold if they counted.
    ``other_fold`` adds the file of that slide of another fold.
    """
    root.mkdir(parents=True)
    for y, (name, (slide_fold, n_pos, n_neg)) in enumerate(SLIDES.items()):
        if slide_fold == fold or name == other_fold:
            score = [POSITIVE_SCORE[fold]] * n_pos + [0.25] * n_neg
            score += [0.99] if name == "103" else []  # the carcinoma tile
            _write_file(root / f"{name}.parquet", y, score)
    if fold == 1:
        for name, y in EXCLUDED.items():
            _write_file(root / f"{name}.parquet", y, [0.1, 0.99])
    return root


def _write_file(path: Path, y: int, score: list[float]) -> None:
    pd.DataFrame(
        {"x": range(len(score)), "y": y, "prediction": np.array(score, np.float32)}
    ).to_parquet(path)


def _tracking(tmp_path: Path) -> str:
    return f"sqlite:///{tmp_path / 'mlflow.db'}"  # local, never the server


def _predictions(
    tmp_path: Path, folds: list[int], other_fold: str | None = None
) -> str:
    """One logged predict run per fold, as the override of ``predictions``."""
    client = MlflowClient(_tracking(tmp_path))
    experiment = client.create_experiment("predict", str(tmp_path / "artifacts"))
    runs = []
    for fold in folds:
        files = _fold_files(fold, tmp_path / f"pred{fold}", other_fold)
        run = client.create_run(experiment).info.run_id
        client.log_artifacts(run, str(files), "predictions")
        runs.append(f"{fold}:'runs:/{run}/predictions'")
    return f"predictions={{{','.join(runs)}}}"


def _run_stage(tmp_path: Path, *overrides: str) -> subprocess.CompletedProcess[str]:
    split = _write_split(tmp_path / "split", excluded=True)
    env = {
        "PATH": os.environ["PATH"],
        "HOME": os.environ.get("HOME", str(tmp_path)),
        "PYTHONPATH": str(REPO),
        "MLFLOW_TRACKING_URI": _tracking(tmp_path),
    }
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "postprocessing.thresholds",
            f"embedding_model={MODEL}",
            f"dataset.mlflow_uris.embeddings.{MODEL}.train={split}",
            f"cache_dir={tmp_path / 'hf'}",
            "metadata.experiment_name=test",
            *overrides,
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_python_m_postprocessing_thresholds_logs_each_folds_threshold(
    tmp_path: Path,
) -> None:
    result = _run_stage(tmp_path, _predictions(tmp_path, [0, 1, 2]))
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    client = MlflowClient(_tracking(tmp_path))
    experiment = client.get_experiment_by_name("test")
    assert experiment is not None
    (run,) = client.search_runs([experiment.experiment_id])
    assert run.info.status == "FINISHED"
    assert "env/torch" in run.data.params
    out = Path(client.download_artifacts(run.info.run_id, "thresholds", str(tmp_path)))
    thresholds = read_thresholds(out / "thresholds.yaml")
    assert thresholds == {f: np.float32(s) for f, s in POSITIVE_SCORE.items()}
    assert all(type(t) is np.float32 for t in thresholds.values())
    table = yaml.safe_load((out / "thresholds.yaml").read_text())
    assert {f: (r["n_pos"], r["n_neg"]) for f, r in table.items()} == COUNTS
    inputs = pd.read_csv(out / "inputs.csv", dtype={"file": str})
    assert sorted(inputs["file"]) == sorted(
        f"{n}.parquet" for n in [*SLIDES, *EXCLUDED]
    )
    for row in inputs.itertuples():
        assert len(row.sha256) == 64


def test_the_stage_refuses_a_file_of_a_slide_of_another_fold(tmp_path: Path) -> None:
    result = _run_stage(tmp_path, _predictions(tmp_path, [0, 1, 2], other_fold="101"))
    assert result.returncode != 0
    assert "JoinError" in result.stderr


def test_the_stage_refuses_a_test_preliminary_run_in_place_of_a_fold(
    tmp_path: Path,
) -> None:
    # the split guard reads the config, not the URIs: the join is what stops it
    client = MlflowClient(_tracking(tmp_path))
    experiment = client.create_experiment("predict", str(tmp_path / "artifacts"))
    other = tmp_path / "test_preliminary"
    other.mkdir()
    for y, name in enumerate(["201", "202"]):  # slides the train split does not have
        _write_file(other / f"{name}.parquet", y, [0.3, 0.7])
    runs = []
    for fold in [0, 1, 2]:
        files = other if fold == 0 else _fold_files(fold, tmp_path / f"pred{fold}")
        run = client.create_run(experiment).info.run_id
        client.log_artifacts(run, str(files), "predictions")
        runs.append(f"{fold}:'runs:/{run}/predictions'")
    result = _run_stage(tmp_path, f"predictions={{{','.join(runs)}}}")
    assert result.returncode != 0
    assert "JoinError: prediction files without a slide: 201, 202" in result.stderr
    stage = client.get_experiment_by_name("test")
    assert stage is not None
    (run,) = client.search_runs([stage.experiment_id])
    assert not client.list_artifacts(run.info.run_id, "thresholds")


def test_the_stage_needs_one_prediction_run_per_fold(tmp_path: Path) -> None:
    result = _run_stage(tmp_path, _predictions(tmp_path, [0, 1]))
    assert result.returncode == 1
    assert "one prediction run per fold of train" in result.stderr
    # FAILED, not FINISHED by MLflow's exit hook (fail_run_on_error)
    client = MlflowClient(_tracking(tmp_path))
    experiment = client.get_experiment_by_name("test")
    assert experiment is not None
    (run,) = client.search_runs([experiment.experiment_id])
    assert run.info.status == "FAILED"


@pytest.mark.parametrize(
    ("split", "error"),
    [("test_final", "PermissionError"), ("test_preliminary", "ValueError")],
)
def test_the_stage_refuses_any_other_split_before_reading_it(
    tmp_path: Path, split: str, error: str
) -> None:
    result = _run_stage(tmp_path, f"split={split}", "predictions={}")
    assert result.returncode != 0
    assert error in result.stderr
    assert not (tmp_path / "hf").exists()  # nothing was loaded
