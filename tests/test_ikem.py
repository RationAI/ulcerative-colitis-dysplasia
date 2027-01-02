"""The IKEM cohort, from one option to the thresholds -- synthetic data, local MLflow."""

import os
import runpy
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
import yaml
from hydra import compose, initialize_config_dir
from mlflow import MlflowClient
from omegaconf import DictConfig, OmegaConf


REPO = Path(__file__).resolve().parents[1]
MODEL = "prov-gigapath"
DIM = 4
LABELS = {"huncrc": "huncrc.yaml", "ikem": "ikem.yaml"}
DATASETS = {"huncrc": ("huncrc", 0.4851), "ikem": ("ikem", 0.52)}
ML_EXPERIMENTS = (
    "train/linear",
    "train/mlp",
    "predict/linear",
    "predict/mlp",
    "predict/untrained",
)
STAGES = (*ML_EXPERIMENTS, "thresholds")


def _compose(stage: str, *overrides: str) -> DictConfig:
    import ml.__main__  # noqa: F401  # registers the run-name resolvers

    if stage == "thresholds":
        name, inputs = "postprocessing", ["+postprocessing=thresholds"]
        inputs += [f"embedding_model={MODEL}", "cache_dir=/unused", "predictions={}"]
    else:
        name, inputs = "ml", [f"+experiment=ml/{stage}", "data.num_workers=0"]
        inputs += ["data.train.val_fold=1", "data.train.cache_dir=/unused"]
        inputs += ["checkpoint=/unused"]
    with initialize_config_dir(config_dir=str(REPO / "configs"), version_base=None):
        return compose(name, overrides=[*inputs, *overrides])


# --- the option ---------------------------------------------------------------------


@pytest.mark.parametrize("stage", STAGES)
@pytest.mark.parametrize(
    ("choice", "cohort"),
    [([], "huncrc"), (["cohort=huncrc"], "huncrc"), (["cohort=ikem"], "ikem")],
    ids=["default", "huncrc", "ikem"],
)
def test_one_option_sets_the_dataset_and_the_labels(
    stage: str, choice: list[str], cohort: str
) -> None:
    config = _compose(stage, *choice)
    assert (config.dataset.cohort, config.dataset.mpp) == DATASETS[cohort]
    assert config.labels == OmegaConf.load(REPO / "configs/labels" / LABELS[cohort])
    uri = config.dataset.mlflow_uris.embeddings[MODEL].train
    if stage == "thresholds":
        assert config.uri == uri
    else:
        data = config.data
        assert data.train.uri == data.val.uri == data.predict.uri == uri
        assert data.train.labels == data.val.labels == config.labels
    assert cohort in config.metadata.run_name.split()
    assert cohort in config.metadata.description.split()


@pytest.mark.parametrize("stage", STAGES)
def test_the_cohort_changes_nothing_else(stage: str) -> None:
    def rest(cohort: str) -> Any:
        config = _compose(stage, f"cohort={cohort}")
        for key in ("run_name", "description"):
            config.metadata[key] = config.metadata[key].replace(cohort, "same")
        config.labels = "same"
        config.dataset = {
            "cohort": "same",
            "mlflow_uris": {"embeddings": {MODEL: {"train": "uri"}}},
        }
        return OmegaConf.to_container(config, resolve=True)

    assert rest("ikem") == rest("huncrc")


# --- the job templates --------------------------------------------------------------


@pytest.mark.parametrize("stage", ["train", "predict"])
def test_the_ikem_jobs_stay_on_the_secure_cluster(
    monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    kube_jobs = MagicMock()  # never the real one: it would submit the job
    monkeypatch.setitem(sys.modules, "kube_jobs", kube_jobs)
    runpy.run_path(str(REPO / f"scripts/ml/ikem/{stage}.py"))
    (call,) = kube_jobs.submit_job.call_args_list
    assert call.kwargs["public"] is False
    assert call.kwargs["storage"] == [kube_jobs.storage.secure.PROJECTS]
    *setup, command = call.kwargs["script"]
    assert f"+experiment=ml/{stage}/" in command and "cohort=ikem" in command.split()
    # a placeholder: the address is not known yet, and it is never the public one
    assert [s for s in setup if "MLFLOW" in s] == ["export MLFLOW_TRACKING_URI='...'"]


# --- end to end ---------------------------------------------------------------------


#: made-up slides of made-up cases: name -> (fold, annot_path, LG coverage per tile).
#: A case has slides of both kinds and keeps to one fold, as the split makes it.
ANNOTATED = "/a/made_up.json"
SLIDES: dict[str, tuple[int, str, list[float]]] = {
    "900001_1_HE_A": (0, ANNOTATED, [1.0, 0.5, 0.4, 0.0, 0.0]),
    "900001_1_HE_B": (0, "NEGATIVE", [0.0] * 4),
    "900002_1_HE_A": (0, "NEGATIVE", [0.0] * 3),
    "900003_1_HE_A": (1, ANNOTATED, [0.9, 0.8, 0.7, 0.1, 0.0]),
    "900003_1_HE_B": (1, ANNOTATED, [0.0, 0.0]),
    "900004_1_HE_A": (1, "NEGATIVE", [0.0] * 6),
}
#: fold -> (positive, negative) tiles by the IKEM rules
COUNTS = {0: (2, 7), 1: (3, 6)}


def _write_split(root: Path) -> str:
    """A train split with the slide columns of the IKEM reader."""
    rng = np.random.default_rng(0)
    slides, tiles = [], []
    for name, (fold, annot_path, coverages) in SLIDES.items():
        slides.append(
            {
                "id": f"id{name}",
                "path": f"/d/{name}.czi",
                "case_id": "/".join(name.split("_")[:2]),
                "annot_path": annot_path,
                "clarity": "clear",
                "fold": fold,
            }
        )
        tiles += [
            {
                "slide_id": f"id{name}",
                "x": x,
                "y": 0,
                "lowgrade_dysplasia": coverage,
                "highgrade_dysplasia": 0.0,
                "annotation": coverage,
                "embedding": (rng.normal(size=DIM) + 5 * coverage).tolist(),
            }
            for x, coverage in enumerate(coverages)
        ]
    for table, rows in (("slides", slides), ("tiles", tiles)):
        (root / table).mkdir(parents=True)
        pd.DataFrame(rows).to_parquet(root / table / "0.parquet")
    return str(root)


def test_ikem_trains_predicts_and_gets_thresholds(tmp_path: Path) -> None:
    uri = f"dataset.mlflow_uris.embeddings.{MODEL}.train={_write_split(tmp_path / 's')}"
    tracking = f"sqlite:///{tmp_path / 'mlflow.db'}"  # local, never the server
    client = MlflowClient(tracking)

    def run(module: str, name: str, *overrides: str) -> str:
        """Run one stage as IKEM in its own experiment; the ID of its run."""
        result = subprocess.run(
            [
                *(sys.executable, "-m", module, "cohort=ikem", uri),
                *(f"metadata.experiment_name={name}", *overrides),
            ],
            cwd=tmp_path,
            env={
                "PATH": os.environ["PATH"],
                "HOME": os.environ.get("HOME", str(tmp_path)),
                "PYTHONPATH": str(REPO),
                "MLFLOW_TRACKING_URI": tracking,
            },
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
        experiment = client.get_experiment_by_name(name)
        assert experiment is not None
        (logged,) = client.search_runs([experiment.experiment_id])
        assert logged.info.status == "FINISHED"
        names.append(logged.info.run_name)
        return logged.info.run_id

    names: list[str] = []
    predictions = []
    for fold in COUNTS:
        common = [
            f"data.train.val_fold={fold}",
            f"data.train.cache_dir={tmp_path / 'hf'}",
            "data.num_workers=0",
            "data.batch_size=4",
            f"model.in_features={DIM}",
            "+trainer.accelerator=cpu",
        ]
        trained = run(
            "ml",
            f"train{fold}",
            "+experiment=ml/train/linear",
            "trainer.max_epochs=1",
            *common,
        )
        (best,) = client.list_artifacts(trained, "checkpoints")
        checkpoint = client.download_artifacts(trained, f"{best.path}/checkpoint.ckpt")
        predicted = run(
            "ml",
            f"predict{fold}",
            "+experiment=ml/predict/linear",
            f'checkpoint="{checkpoint}"',
            *common,
        )
        files = client.list_artifacts(predicted, "predictions")
        # every slide of the fold's cases and no other, unlabelled tiles included
        expected = {s: len(c) for s, (f, _, c) in SLIDES.items() if f == fold}
        out = {
            Path(f.path).stem: len(
                pd.read_parquet(client.download_artifacts(predicted, f.path))
            )
            for f in files
        }
        assert out == expected
        predictions.append(f"{fold}:'runs:/{predicted}/predictions'")

    stage = run(
        "postprocessing.thresholds",
        "thresholds",
        f"embedding_model={MODEL}",
        f"cache_dir={tmp_path / 'hf'}",
        f"predictions={{{','.join(predictions)}}}",
    )
    path = client.download_artifacts(stage, "thresholds/thresholds.yaml")
    table = yaml.safe_load(Path(path).read_text())
    assert {f: (r["n_pos"], r["n_neg"]) for f, r in table.items()} == COUNTS
    assert names == [
        *(f"ikem {MODEL} linear {k}fold 0" for k in ("", "predict ")),
        *(f"ikem {MODEL} linear {k}fold 1" for k in ("", "predict ")),
        f"Thresholds ikem {MODEL}",
    ]
