"""The training entry point and its configs -- synthetic data, local MLflow only."""

import os
import runpy
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from lightning import LightningModule, Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from mlflow import MlflowClient
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ml import _mlflow_compat
from ml.model import TileClassifier, UntrainedHeads
from tests.test_data_module import DIM, MODEL, _write_split


REPO = Path(__file__).resolve().parents[1]
RUN_INPUTS = (
    "data.train.val_fold=1",
    "data.train.cache_dir=/unused",
    "data.num_workers=0",
)


def _compose(experiment: str, *overrides: str) -> DictConfig:
    with initialize_config_dir(config_dir=str(REPO / "configs"), version_base=None):
        return compose(
            "ml", overrides=[f"+experiment=ml/train/{experiment}", *overrides]
        )


@pytest.mark.parametrize(
    ("experiment", "hidden_dims"), [("linear", []), ("mlp", [512, 256])]
)
def test_train_experiments_follow_the_protocol(
    experiment: str, hidden_dims: list[int]
) -> None:
    config = _compose(experiment, *RUN_INPUTS)
    assert config.mode == "fit" and config.checkpoint is None
    assert config.trainer.max_epochs == 10
    assert set(config.trainer.callbacks) == {"checkpoint"}  # no early stopping
    assert "EarlyStopping" not in OmegaConf.to_yaml(config)
    checkpoint = config.trainer.callbacks.checkpoint
    assert checkpoint._target_ == "lightning.pytorch.callbacks.ModelCheckpoint"
    assert (checkpoint.monitor, checkpoint.mode, checkpoint.save_top_k) == (
        "validation/AUPRC",
        "max",
        1,
    )
    assert config.seed == config.data.train.val_fold == 1
    model = config.model
    assert list(model.decode_head.hidden_dims) == hidden_dims
    assert model.in_features == model.decode_head.in_features == 1536
    assert (model.lr, model.weight_decay, model.decode_head.dropout) == (
        1e-4,
        0.01,
        0.5,
    )
    assert model.class_weighting is True
    assert model.min_std == 1e-8
    data = config.data
    assert (data.embedding_model, data.batch_size) == (MODEL, 512)
    assert (data.train.neg_cap, data.train.cap_seed) == (5000, 0)
    assert config.metadata.hyperparams.head == experiment


@pytest.mark.parametrize("experiment", ["linear", "mlp"])
def test_the_model_config_builds_the_classifier(experiment: str) -> None:
    model = instantiate(_compose(experiment, *RUN_INPUTS).model)
    assert isinstance(model, TileClassifier)
    assert model.mean.shape == (1536,)
    linear = [m for m in model.decode_head.modules() if isinstance(m, nn.Linear)]
    expected = (
        [(1536, 1)] if experiment == "linear" else [(1536, 512), (512, 256), (256, 1)]
    )
    assert [(m.in_features, m.out_features) for m in linear] == expected


EXPERIMENTS = (
    "train/linear",
    "train/mlp",
    "predict/linear",
    "predict/mlp",
    "predict/untrained",
)


@pytest.mark.parametrize("experiment", EXPERIMENTS)
@pytest.mark.parametrize(
    ("choice", "embedding_model", "dim"),
    [
        ([], "prov-gigapath", 1536),
        (["ml/embedding=prov-gigapath"], "prov-gigapath", 1536),
        (["ml/embedding=virchow2"], "virchow2", 2560),
    ],
    ids=["default", "prov-gigapath", "virchow2"],
)
def test_one_option_sets_the_embedding_model_and_its_size(
    experiment: str, choice: list[str], embedding_model: str, dim: int
) -> None:
    config = _experiment(experiment, *choice)
    data = config.data
    assert data.embedding_model == embedding_model
    assert config.metadata.hyperparams.embedding_model == embedding_model
    assert config.metadata.run_name.startswith(f"huncrc {embedding_model} ")
    uris = config.dataset.mlflow_uris.embeddings[embedding_model]
    assert data.train.uri == data.val.uri == data.predict.uri == uris.train
    model = instantiate(config.model)
    assert model.mean.shape == model.scale.shape == (dim,)
    heads = model.heads if experiment == "predict/untrained" else [model.decode_head]
    for head in heads:
        first = next(m for m in head.modules() if isinstance(m, nn.Linear))
        assert first.in_features == dim


def test_the_embedding_option_changes_nothing_else() -> None:
    def rest(choice: str) -> Any:
        config = _experiment("train/mlp", choice)
        config.data.embedding_model = "same"
        config.dataset.mlflow_uris.embeddings = {"same": {"train": "uri"}}
        config.model.in_features = 1
        return OmegaConf.to_container(config, resolve=True)

    assert rest("ml/embedding=virchow2") == rest("ml/embedding=prov-gigapath")


@pytest.mark.parametrize("experiment", ["linear", "mlp"])
def test_the_unweighted_variant_is_an_override(experiment: str) -> None:
    config = _compose(experiment, *RUN_INPUTS, "model.class_weighting=false")
    assert config.model.class_weighting is False
    assert config.metadata.hyperparams.class_weighting is False
    model = instantiate(config.model)
    assert isinstance(model, TileClassifier) and model.class_weighting is False


@pytest.mark.parametrize("missing", RUN_INPUTS)
def test_run_inputs_have_no_default(missing: str) -> None:
    config = _compose("linear", *(o for o in RUN_INPUTS if o != missing))
    parent, _, key = missing.split("=")[0].rpartition(".")
    assert OmegaConf.is_missing(OmegaConf.select(config, parent), key)


# --- epoch selection ----------------------------------------------------------------


class Scripted(LightningModule):
    """Logs a given validation AUPRC per epoch; trains nothing that matters."""

    def __init__(self, auprc: list[float]) -> None:
        super().__init__()
        self.auprc = auprc
        self.layer = nn.Linear(1, 1)

    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        return self.layer(batch[0]).sum() * 0.0

    def validation_step(self, batch: Any, batch_idx: int) -> None:
        pass

    def on_validation_epoch_end(self) -> None:
        self.log("validation/AUPRC", self.auprc[self.current_epoch])

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.SGD(self.parameters(), lr=0.0)


@pytest.mark.parametrize(
    ("auprc", "best_epoch"),
    [
        ([0.5, 0.7, 0.7, 0.6, 0.7], 1),  # ties keep the first epoch with the maximum
        ([0.5, 0.7, 0.7, 0.8, 0.7], 3),  # a strictly greater value replaces it
    ],
)
def test_the_checkpoint_keeps_the_first_best_epoch(
    tmp_path: Path, auprc: list[float], best_epoch: int
) -> None:
    config = _compose("linear", *RUN_INPUTS).trainer.callbacks.checkpoint
    checkpoint = instantiate(config, dirpath=tmp_path, filename="{epoch}")
    assert isinstance(checkpoint, ModelCheckpoint)
    loader = DataLoader(TensorDataset(torch.zeros(2, 1)), batch_size=2)
    Trainer(
        accelerator="cpu",
        max_epochs=len(auprc),
        logger=False,
        callbacks=[checkpoint],
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
    ).fit(Scripted(auprc), loader, loader)
    assert Path(checkpoint.best_model_path).name == f"epoch={best_epoch}.ckpt"
    assert float(checkpoint.best_model_score) == pytest.approx(max(auprc))  # type: ignore[arg-type]
    assert [p.name for p in tmp_path.glob("*.ckpt")] == [f"epoch={best_epoch}.ckpt"]


# --- end to end ---------------------------------------------------------------------


def _smoke_overrides(tmp_path: Path, max_epochs: int) -> list[str]:
    split = _write_split(tmp_path / "split")
    return [
        "+experiment=ml/train/linear",
        "data.train.val_fold=1",
        f"data.train.cache_dir={tmp_path / 'hf'}",
        "data.num_workers=0",
        f"dataset.mlflow_uris.embeddings.{MODEL}.train={split}",
        f"model.in_features={DIM}",
        "data.batch_size=4",
        "data.train.neg_cap=3",
        f"trainer.max_epochs={max_epochs}",
        "+trainer.accelerator=cpu",
        "metadata.experiment_name=test",
    ]


def test_python_m_ml_trains_and_logs_a_checkpoint(tmp_path: Path) -> None:
    tracking = f"sqlite:///{tmp_path / 'mlflow.db'}"  # local, never the server
    env = {
        "PATH": os.environ["PATH"],
        "HOME": os.environ.get("HOME", str(tmp_path)),
        "PYTHONPATH": str(REPO),
        "MLFLOW_TRACKING_URI": tracking,
    }
    result = subprocess.run(
        [sys.executable, "-m", "ml", *_smoke_overrides(tmp_path, max_epochs=2)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    client = MlflowClient(tracking)
    experiment = client.get_experiment_by_name("test")
    assert experiment is not None
    (run,) = client.search_runs([experiment.experiment_id])
    assert run.info.status == "FINISHED"
    assert run.info.run_name == "huncrc prov-gigapath linear fold 1"
    assert run.data.params["seed"] == run.data.params["val_fold"] == "1"
    assert run.data.params["env/torch"] == torch.__version__  # logged by main
    history = client.get_metric_history(run.info.run_id, "validation/AUPRC")
    assert len(history) == 2  # one value per epoch
    (best,) = client.list_artifacts(run.info.run_id, "checkpoints")
    assert [a.path for a in client.list_artifacts(run.info.run_id, best.path)] == [
        f"{best.path}/MLmodel",
        f"{best.path}/checkpoint.ckpt",
    ]
    configs = {a.path for a in client.list_artifacts(run.info.run_id, "configs")}
    assert "configs/config-resolved.yaml" in configs


def _run_ml(tmp_path: Path, *overrides: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "ml", *overrides],
        cwd=tmp_path,
        env={
            "PATH": os.environ["PATH"],
            "HOME": os.environ.get("HOME", str(tmp_path)),
            "PYTHONPATH": str(REPO),
            "MLFLOW_TRACKING_URI": f"sqlite:///{tmp_path / 'mlflow.db'}",
        },
        capture_output=True,
        text=True,
        check=False,
    )


def _virchow2_overrides(tmp_path: Path, *choice: str) -> list[str]:
    """The smoke run on 2560-d embeddings, the size only from ``choice``."""
    split = _write_split(tmp_path / "virchow2", dim=2560)
    return [
        *(
            o
            for o in _smoke_overrides(tmp_path, max_epochs=1)
            if not o.startswith(("model.in_features=", "dataset."))
        ),
        f"dataset.mlflow_uris.embeddings.virchow2.train={split}",
        *choice,
    ]


def test_python_m_ml_trains_and_predicts_with_virchow2(tmp_path: Path) -> None:
    overrides = _virchow2_overrides(tmp_path, "ml/embedding=virchow2")
    result = _run_ml(tmp_path, *overrides)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    client = MlflowClient(f"sqlite:///{tmp_path / 'mlflow.db'}")
    experiment = client.get_experiment_by_name("test")
    assert experiment is not None
    (training,) = client.search_runs([experiment.experiment_id])
    assert training.info.run_name == "huncrc virchow2 linear fold 1"
    assert training.data.params["embedding_model"] == "virchow2"
    (best,) = client.list_artifacts(training.info.run_id, "checkpoints")
    checkpoint = client.download_artifacts(
        training.info.run_id, f"{best.path}/checkpoint.ckpt"
    )
    state = torch.load(checkpoint, weights_only=True)["state_dict"]
    assert state["mean"].shape == (2560,)
    assert state["decode_head.proj.weight"].shape == (1, 2560)

    overrides[0] = "+experiment=ml/predict/linear"
    result = _run_ml(tmp_path, *overrides, f'checkpoint="{checkpoint}"')
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    (prediction,) = (
        run
        for run in client.search_runs([experiment.experiment_id])
        if run.info.run_id != training.info.run_id
    )
    assert prediction.info.run_name == "huncrc virchow2 linear predict fold 1"
    files = client.list_artifacts(prediction.info.run_id, "predictions")
    assert [f.path for f in files] == [
        "predictions/103.parquet",
        "predictions/104.parquet",
    ]


def test_the_embedding_model_without_its_size_fails(tmp_path: Path) -> None:
    # past ml/embedding: 2560-d data, but still the 1536 of the default
    overrides = _virchow2_overrides(tmp_path, "data.embedding_model=virchow2")
    result = _run_ml(tmp_path, *overrides)
    assert result.returncode != 0
    assert "(1536) must match the size of tensor b (2560)" in result.stderr
    client = MlflowClient(f"sqlite:///{tmp_path / 'mlflow.db'}")
    experiment = client.get_experiment_by_name("test")
    assert experiment is not None
    (run,) = client.search_runs([experiment.experiment_id])
    assert run.info.status == "FAILED"
    assert not client.list_artifacts(run.info.run_id, "checkpoints")


def test_main_applies_the_mlflow_compat_patch_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    # the call site only; the shim itself needs a 2.x server to show anything
    calls: list[None] = []
    monkeypatch.setattr(
        _mlflow_compat, "apply_mlflow_compat_patch", lambda: calls.append(None)
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["ml", *_smoke_overrides(tmp_path, max_epochs=1)])
    runpy.run_module("ml", run_name="__main__")  # as python -m ml
    assert len(calls) == 1
    assert "env/torch" in capfd.readouterr().out  # printed for the job log


@pytest.mark.parametrize("checkpoint", [None, ""])  # missing, or empty `$(cat ...)`
def test_predict_without_a_checkpoint_stops_before_loading_data(
    tmp_path: Path, checkpoint: str | None
) -> None:
    overrides = _smoke_overrides(tmp_path, max_epochs=1)
    overrides[0] = "+experiment=ml/predict/linear"  # and no checkpoint=
    if checkpoint is not None:
        overrides.append(f"checkpoint={checkpoint}")
    result = subprocess.run(
        [sys.executable, "-m", "ml", *overrides],
        cwd=tmp_path,
        env={
            "PATH": os.environ["PATH"],
            "HOME": os.environ.get("HOME", str(tmp_path)),
            "PYTHONPATH": str(REPO),
            "MLFLOW_TRACKING_URI": f"sqlite:///{tmp_path / 'mlflow.db'}",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "predict needs a trained model: set checkpoint=" in result.stderr
    assert not (tmp_path / "hf").exists()  # the dataset cache was never built


def test_a_failed_python_m_ml_run_ends_as_failed(tmp_path: Path) -> None:
    """A refused run is FAILED in MLflow, not FINISHED.

    Hydra turns the error into sys.exit(1), and MLflow's exit hook would then
    end the still active run as FINISHED; fail_run_on_error ends it first.
    """
    overrides = _smoke_overrides(tmp_path, max_epochs=1)
    overrides[0] = "+experiment=ml/predict/linear"  # and no checkpoint=
    tracking = f"sqlite:///{tmp_path / 'mlflow.db'}"  # local, never the server
    result = subprocess.run(
        [sys.executable, "-m", "ml", *overrides],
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
    assert result.returncode == 1
    assert "predict needs a trained model: set checkpoint=" in result.stderr
    client = MlflowClient(tracking)
    experiment = client.get_experiment_by_name("test")
    assert experiment is not None
    (run,) = client.search_runs([experiment.experiment_id])
    assert run.info.status == "FAILED"


def test_reverting_the_falsy_checkpoint_check_to_is_none_is_caught(
    tmp_path: Path,
) -> None:
    """The test above only guards empty strings if the check stays falsy.

    Runs ``python -m ml`` on a scratch copy of the package whose guard is
    mutated back to ``config.checkpoint is None``: an empty ``checkpoint=```
    must then get past the guard (that is the failure the first plumbing job
    died on), which is exactly what the test above fails on. Catches the
    mutation.
    """
    shutil.copytree(REPO / "ml", tmp_path / "ml")
    (tmp_path / "configs").symlink_to(REPO / "configs", target_is_directory=True)
    (tmp_path / "preprocessing").symlink_to(
        REPO / "preprocessing", target_is_directory=True
    )
    source = (REPO / "ml" / "__main__.py").read_text(encoding="utf-8")
    mutated = source.replace(
        'config.mode == "predict" and not config.checkpoint',
        'config.mode == "predict" and config.checkpoint is None',
    )
    assert mutated != source, "the mutation did not apply"
    (tmp_path / "ml" / "__main__.py").write_text(mutated, encoding="utf-8")

    overrides = _smoke_overrides(tmp_path, max_epochs=1)
    overrides[0] = "+experiment=ml/predict/linear"
    overrides.append("checkpoint=")
    result = subprocess.run(
        [sys.executable, "-m", "ml", *overrides],
        cwd=tmp_path,
        env={
            "PATH": os.environ["PATH"],
            "HOME": os.environ.get("HOME", str(tmp_path)),
            "PYTHONPATH": str(tmp_path),
            "MLFLOW_TRACKING_URI": f"sqlite:///{tmp_path / 'mlflow.db'}",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    # the mutant lets the empty string through: the guard never fires and the
    # run dies later in lightning's checkpoint connector instead (it parses
    # the path before the datamodule setup, so no cache is built either way)
    assert result.returncode != 0
    assert "predict needs a trained model" not in result.stderr
    assert "found no path for the best weights" in result.stderr


# --- shuffled labels (protocol §9) -------------------------------------------------


@pytest.mark.parametrize("experiment", ["linear", "mlp"])
@pytest.mark.parametrize("seed", [None, 0, 4])
def test_the_val_side_takes_the_shuffle_seed_of_the_train_side(
    experiment: str, seed: int | None
) -> None:
    given = [] if seed is None else [f"data.train.shuffle_seed={seed}"]
    config = _compose(experiment, *RUN_INPUTS, *given)
    data = config.data
    assert data.train.shuffle_seed == data.val.shuffle_seed == seed
    assert config.metadata.hyperparams.shuffle_seed == seed
    # the shuffle changes the labels only: training seed and cap seed stay
    assert config.seed == data.train.val_fold == 1
    assert data.train.cap_seed == data.val.cap_seed == 0
    assert "shuffle_seed" not in data.predict  # predicting reads no labels


@pytest.mark.parametrize(
    "experiment", ["train/linear", "train/mlp", "predict/linear", "predict/mlp"]
)
def test_a_shuffled_run_says_so_in_its_name(experiment: str) -> None:
    import ml.__main__  # noqa: F401  # registers the run-name resolvers

    def names(*overrides: str) -> tuple[str, str]:
        with initialize_config_dir(config_dir=str(REPO / "configs"), version_base=None):
            config = compose(
                "ml",
                overrides=[f"+experiment=ml/{experiment}", *RUN_INPUTS, *overrides],
            )
        return config.metadata.run_name, config.metadata.description

    head = experiment.split("/")[1]
    real_name, real_description = names()
    assert real_name == (
        f"huncrc prov-gigapath {head} predict fold 1"
        if experiment.startswith("predict")
        else f"huncrc prov-gigapath {head} fold 1"
    )  # unchanged by the shuffle_seed key
    assert real_description.endswith("validation fold 1.")
    name, description = names("data.train.shuffle_seed=0")  # 0 is a seed, not off
    assert name == f"{real_name}, shuffled labels seed 0"
    assert description == f"{real_description[:-1]}, shuffled labels seed 0."


# --- untrained heads (protocol §9) --------------------------------------------------


def _experiment(experiment: str, *overrides: str) -> DictConfig:
    import ml.__main__  # noqa: F401  # registers the run-name resolvers

    with initialize_config_dir(config_dir=str(REPO / "configs"), version_base=None):
        return compose(
            "ml", overrides=[f"+experiment=ml/{experiment}", *RUN_INPUTS, *overrides]
        )


def test_the_untrained_config_builds_50_linear_heads_of_1536() -> None:
    config = _experiment("predict/untrained")
    assert config.mode == "predict"
    assert config.model.decode_head._partial_ is True
    model = instantiate(config.model)
    assert isinstance(model, UntrainedHeads)
    assert list(model.decode_head.parameters()) == []
    assert model.mean.shape == (1536,)
    assert len(model.heads) == 50
    for head in model.heads:
        linear = [m for m in head.modules() if isinstance(m, nn.Linear)]
        assert [(m.in_features, m.out_features) for m in linear] == [(1536, 1)]
    # everything but the head and n_heads is the linear model's
    linear_model = _experiment("predict/linear").model
    for key in ("in_features", "lr", "weight_decay", "class_weighting", "min_std"):
        assert config.model[key] == linear_model[key], key
    assert config.model.decode_head.dropout == linear_model.decode_head.dropout


def test_untrained_heads_are_written_to_untrained_not_predictions() -> None:
    callbacks = _experiment("predict/untrained").trainer.callbacks
    assert callbacks.predictions._target_ == "ml.callbacks.TilePredictions"
    assert callbacks.predictions.artifact_path == "untrained"
    for real in ("predict/linear", "predict/mlp"):
        predictions = _experiment(real).trainer.callbacks.predictions
        assert predictions.artifact_path == "predictions"


def test_the_untrained_run_says_so_in_its_name() -> None:
    metadata = _experiment("predict/untrained").metadata
    assert metadata.run_name == "huncrc prov-gigapath linear untrained heads fold 1"
    assert metadata.description == (
        "50 untrained linear heads over the scaler of the huncrc linear "
        "classifier of validation fold 1, the null of the shuffled-label check."
    )
    assert metadata.hyperparams.n_heads == 50


@pytest.mark.parametrize(
    ("experiment", "name", "description"),
    [
        ("train/linear", "huncrc prov-gigapath linear fold 1", "validation fold 1."),
        ("train/mlp", "huncrc prov-gigapath mlp fold 1", "validation fold 1."),
        (
            "predict/linear",
            "huncrc prov-gigapath linear predict fold 1",
            "Tile predictions of the huncrc linear classifier of validation fold 1.",
        ),
        (
            "predict/mlp",
            "huncrc prov-gigapath mlp predict fold 1",
            "Tile predictions of the huncrc mlp classifier of validation fold 1.",
        ),
    ],
)
def test_the_real_run_names(experiment: str, name: str, description: str) -> None:
    metadata = _experiment(experiment).metadata
    assert metadata.run_name == name
    assert metadata.description.endswith(description)
    assert "n_heads" not in metadata.hyperparams
