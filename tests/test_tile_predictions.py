"""The per-slide prediction files -- synthetic data, local MLflow only."""

import logging
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from hydra import compose, initialize_config_dir
from lightning import LightningModule, Trainer
from mlflow import MlflowClient
from rationai.mlkit.lightning.loggers import MLFlowLogger
from torch import Tensor

from ml.callbacks import TilePredictions
from ml.typing import PredictInput
from tests.test_data_module import DIM, MODEL, _data_module, _write_split


REPO = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("experiment", "hidden_dims"), [("linear", []), ("mlp", [512, 256])]
)
def test_predict_experiments_load_their_own_head(
    experiment: str, hidden_dims: list[int]
) -> None:
    with initialize_config_dir(config_dir=str(REPO / "configs"), version_base=None):
        config = compose(
            "ml",
            overrides=[
                f"+experiment=ml/predict/{experiment}",
                "data.train.val_fold=1",
                "data.train.cache_dir=/unused",
                "data.num_workers=0",
            ],
        )
    assert config.mode == "predict"
    assert set(config.trainer.callbacks) == {"checkpoint", "predictions"}
    assert config.trainer.callbacks.predictions._target_ == (
        "ml.callbacks.TilePredictions"
    )
    assert list(config.model.decode_head.hidden_dims) == hidden_dims
    assert config.metadata.hyperparams.head == experiment


class FirstFeature(LightningModule):
    """Predicts the first embedding feature, so each row can be checked."""

    def __init__(self) -> None:
        super().__init__()
        self.layer = torch.nn.Linear(1, 1)

    def predict_step(
        self, batch: PredictInput, batch_idx: int, dataloader_idx: int = 0
    ) -> Tensor:
        return batch[0][:, 0]


def _add_empty_slide(uri: str) -> None:
    """Slide 199 of fold 1 without tiles, between 103 and 104."""
    path = Path(uri, "slides/0.parquet")
    rows = pq.read_table(path).to_pylist()
    empty = {
        "id": "id199",
        "path": "/d/199.mrxs",
        "category": "negative",
        "polyp_type": "Not_applicable",
        "fold": 1,
    }
    at = [r["id"] for r in rows].index("id103") + 1
    pq.write_table(pa.Table.from_pylist([*rows[:at], empty, *rows[at:]]), path)


def _artifacts(client: MlflowClient, run_id: str, root: Path) -> dict[str, Path]:
    """The logged prediction files by slide, downloaded but not read."""
    local = Path(client.download_artifacts(run_id, "predictions", str(root)))
    return {p.stem: p for p in local.iterdir()}


def test_one_file_per_predicted_slide(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    uri = _write_split(tmp_path / "train")
    _add_empty_slide(uri)
    data = _data_module(uri, tmp_path / "hf", 1, 3)
    tracking = f"sqlite:///{tmp_path / 'mlflow.db'}"  # local, never the server
    # the logger makes MLflow write this variable; monkeypatch restores it after
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking)
    logger = MLFlowLogger(
        experiment_name="test",
        tracking_uri=tracking,
        artifact_location=str(tmp_path / "artifacts"),  # not ./mlruns
    )
    trainer = Trainer(
        accelerator="cpu",
        logger=logger,
        callbacks=[TilePredictions()],
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    with caplog.at_level(logging.WARNING, logger="ml.callbacks.tile_predictions"):
        trainer.predict(FirstFeature(), datamodule=data)

    # the loaders are fold 1 only (103, 199, 104), the slide table is the whole
    # split: predict.slides[dataloader_idx] would name 101, 102, 103
    slides = [d.slide for d in data.predict.datasets]
    assert slides == ["103", "199", "104"]
    assert len(data.predict.slides) == 7
    paths = _artifacts(MlflowClient(tracking), logger.run_id or "", tmp_path / "out")
    # 199 has no tiles, so no file; the names first, so a stray or empty
    # file fails here and not in the parquet reader
    assert {p.name for p in paths.values()} == {"103.parquet", "104.parquet"}
    files = {slide: pd.read_parquet(p) for slide, p in paths.items()}
    assert [
        r.getMessage()
        for r in caplog.records
        if r.name == "ml.callbacks.tile_predictions"
    ] == ["Slide 199 has no tiles: no prediction file"]
    for dataset in data.predict.datasets:
        if dataset.slide == "199":
            continue
        table = files[dataset.slide]
        assert list(table.columns) == ["x", "y", "prediction"]
        expected = [dataset[i] for i in range(len(dataset))]  # (x, y) order
        assert table["x"].tolist() == [m["x"] for _, m in expected]
        assert table["y"].tolist() == [m["y"] for _, m in expected]
        assert table["prediction"].tolist() == [float(e[0]) for e, _ in expected]
        assert table["prediction"].dtype == "float32"


def test_python_m_ml_predicts_with_the_trained_checkpoint(tmp_path: Path) -> None:
    split = _write_split(tmp_path / "split")
    tracking = f"sqlite:///{tmp_path / 'mlflow.db'}"  # local, never the server
    env = {
        "PATH": os.environ["PATH"],
        "HOME": os.environ.get("HOME", str(tmp_path)),
        "PYTHONPATH": str(REPO),
        "MLFLOW_TRACKING_URI": tracking,
    }
    common = [
        "data.train.val_fold=1",
        f"data.train.cache_dir={tmp_path / 'hf'}",
        "data.num_workers=0",
        f"dataset.mlflow_uris.embeddings.{MODEL}.train={split}",
        f"model.in_features={DIM}",
        "data.batch_size=4",
        "data.train.neg_cap=3",
        "+trainer.accelerator=cpu",
    ]

    def run(*overrides: str) -> None:
        result = subprocess.run(
            [sys.executable, "-m", "ml", *overrides, *common],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]

    client = MlflowClient(tracking)
    run(
        "+experiment=ml/train/linear",
        "trainer.max_epochs=1",
        "metadata.experiment_name=train",
    )
    train = client.get_experiment_by_name("train")
    assert train is not None
    (trained,) = client.search_runs([train.experiment_id])
    (best,) = client.list_artifacts(trained.info.run_id, "checkpoints")
    checkpoint = client.download_artifacts(
        trained.info.run_id, f"{best.path}/checkpoint.ckpt", str(tmp_path / "ckpt")
    )

    run(
        "+experiment=ml/predict/linear",
        f"checkpoint={checkpoint}",
        "metadata.experiment_name=predict",
    )
    predict = client.get_experiment_by_name("predict")
    assert predict is not None
    (predicted,) = client.search_runs([predict.experiment_id])
    assert predicted.info.status == "FINISHED"
    assert predicted.info.run_name == "huncrc prov-gigapath linear predict fold 1"
    paths = _artifacts(client, predicted.info.run_id, tmp_path / "out")
    assert {p.name for p in paths.values()} == {"103.parquet", "104.parquet"}
    files = {slide: pd.read_parquet(p) for slide, p in paths.items()}
    assert {name: len(t) for name, t in files.items()} == {"103": 9, "104": 5}
    for table in files.values():
        assert table["prediction"].between(0, 1).all()

    # the untrained heads (protocol §9) over the scaler of the same checkpoint
    run(
        "+experiment=ml/predict/untrained",
        f"checkpoint={checkpoint}",
        "metadata.experiment_name=untrained",
    )
    untrained = client.get_experiment_by_name("untrained")
    assert untrained is not None
    (heads,) = client.search_runs([untrained.experiment_id])
    assert heads.info.status == "FINISHED"
    assert heads.info.run_name == "huncrc prov-gigapath linear untrained heads fold 1"
    assert heads.data.params["n_heads"] == "50"
    logged = [a.path for a in client.list_artifacts(heads.info.run_id)]
    assert "untrained" in logged and "predictions" not in logged
    local = Path(
        client.download_artifacts(
            heads.info.run_id, "untrained", str(tmp_path / "heads")
        )
    )
    head_files = {p.stem: pd.read_parquet(p) for p in local.iterdir()}
    assert set(head_files) == set(files)
    columns = ["x", "y", *(f"head_{k}" for k in range(50))]
    for slide, table in head_files.items():
        assert list(table.columns) == columns
        real = files[slide]
        # the same tiles as the real model's predictions, joined on (x, y)
        assert len(table) == len(real)
        assert set(zip(table["x"], table["y"], strict=True)) == set(
            zip(real["x"], real["y"], strict=True)
        )


@pytest.mark.parametrize("n_heads", [50, 1])  # one head: still head_0
def test_untrained_heads_are_written_one_column_per_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, n_heads: int
) -> None:
    from copy import deepcopy

    from ml.model import TileClassifier
    from tests.test_model import _heads, _real_checkpoint

    ckpt, data = _real_checkpoint(tmp_path)
    tracking = f"sqlite:///{tmp_path / 'mlflow.db'}"  # local, never the server
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking)
    logger = MLFlowLogger(
        experiment_name="test",
        tracking_uri=tracking,
        artifact_location=str(tmp_path / "artifacts"),
    )
    trainer = Trainer(
        accelerator="cpu",
        logger=logger,
        callbacks=[TilePredictions(artifact_path="untrained")],
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    heads = _heads(n_heads)
    trainer.predict(heads, datamodule=data, ckpt_path=ckpt)  # one pass

    client = MlflowClient(tracking)
    local = Path(
        client.download_artifacts(
            logger.run_id or "", "untrained", str(tmp_path / "out")
        )
    )
    files = {p.stem: pd.read_parquet(p) for p in local.iterdir()}
    assert set(files) == {d.slide for d in data.predict.datasets} == {"103", "104"}
    columns = ["x", "y", *(f"head_{k}" for k in range(n_heads))]
    # head k on its own: a TileClassifier with that head and the same scaler
    singles = []
    for head in heads.heads:
        single = TileClassifier(
            deepcopy(head),
            DIM,
            lr=0.1,
            weight_decay=0.0,
            class_weighting=False,
            min_std=1e-8,
        )
        single.mean.copy_(heads.mean)
        single.scale.copy_(heads.scale)
        singles.append(single.eval())
    for dataset, loader in zip(
        data.predict.datasets, data.predict_dataloader(), strict=True
    ):
        table = files[dataset.slide]
        assert list(table.columns) == columns
        assert (table.dtypes.iloc[2:] == "float32").all()
        batches = list(loader)
        x = torch.cat([b[1]["x"] for b in batches]).tolist()
        y = torch.cat([b[1]["y"] for b in batches]).tolist()
        with torch.no_grad():
            # each head's logits on its own, then the sigmoid of each batch's
            # (batch, n_heads) block, as the model takes it: torch's sigmoid of a
            # block of another shape can differ in the last bit (1 ulp)
            alone = torch.cat(
                [
                    torch.cat([single(b[0]) for single in singles], dim=1).sigmoid()
                    for b in batches
                ]
            )
        expected = pd.DataFrame(
            {"x": x, "y": y}
            | {f"head_{k}": alone[:, k].numpy() for k in range(n_heads)}
        )
        joined = table.merge(expected, on=["x", "y"], suffixes=("", "_alone"))
        assert len(joined) == len(table) == len(expected)
        for k in range(n_heads):
            np.testing.assert_array_equal(
                joined[f"head_{k}"], joined[f"head_{k}_alone"]
            )
