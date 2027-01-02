"""The shuffled-label stage -- synthetic runs and data, local MLflow only."""

import copy
import functools
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from lightning import LightningModule, Trainer
from mlflow import MlflowClient
from mlflow.entities import Metric
from omegaconf import OmegaConf
from rationai.mlkit.lightning.loggers import MLFlowLogger
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ml.data.datasets.embeddings import shuffle_slide_labels
from postprocessing.metrics import tile_metrics
from postprocessing.provenance import (
    COMMIT,
    FOLDS,
    REAL_TRAIN,
    SEEDS,
    Record,
    Run,
    runs,
)
from postprocessing.provenance import fetch as fetch_records
from postprocessing.shuffled_labels import (
    AUPRC,
    AUROC,
    _auroc_auprc,
    check_counts,
    check_inputs,
    logged_validation,
    read_heads,
    verdict,
)
from tests.test_embeddings import CLASSES
from tests.test_provenance import _composed


REPO = Path(__file__).resolve().parents[1]
MODEL = "prov-gigapath"
N_HEADS = 50
#: three epochs of 4 batches; the checkpoint is epoch 1, not the last
KEY = "epoch=1-step=8"
DROPS = (0.1, 0.0, 0.05)  # below the checkpoint's validation, per epoch
#: per fold two positive slides of 4 dysplasia and 4 normal tiles and two safe
#: slides of 10 normal tiles; every normal tile is labelled negative
SLIDES = {f"{k}{f}{s}": (f, k) for f in FOLDS for k in "ps" for s in "ab"}
KINDS = {"p": ["lg"] * 4 + ["neg"] * 4, "s": ["neg"] * 10}
#: the real model's score per (slide kind, tile kind): "good" passes both B
#: tests; "tile_bad" ranks every safe tile first (tile AUROC 8/28, within-slide
#: AUROC 1); "slide_bad" ranks the normal tiles of a positive slide above its
#: dysplasia (tile AUROC 20/28, within-slide AUROC 0)
PROFILES = {
    "good": {("p", "lg"): 0.9, ("p", "neg"): 0.1, ("s", "neg"): 0.1},
    "tile_bad": {("p", "lg"): 0.3, ("p", "neg"): 0.2, ("s", "neg"): 0.95},
    "slide_bad": {("p", "lg"): 0.8, ("p", "neg"): 0.9, ("s", "neg"): 0.05},
}
TILES = pd.DataFrame(
    [
        {
            "slide_id": f"id{name}",
            "slide": name,
            "fold": fold,
            "on": on,
            "kind": kind,
            "x": x,
            "y": y,
            "label": int(kind == "lg"),
        }
        for y, (name, (fold, on)) in enumerate(SLIDES.items())
        for x, kind in enumerate(KINDS[on])
    ]
)
SLIDE_TABLE = pd.DataFrame(
    {
        "id": [f"id{n}" for n in SLIDES],
        "path": [f"/d/{n}.mrxs" for n in SLIDES],
        "fold": [fold for fold, _ in SLIDES.values()],
    }
)


# --- synthetic data and runs ---------------------------------------------------------


def _write_split(root: Path) -> str:
    rows = []
    for t in TILES.itertuples():
        tile: dict[str, Any] = {"slide_id": t.slide_id, "x": t.x, "y": t.y}
        tile |= dict.fromkeys(CLASSES, 0.0)
        tile["lowgrade_dysplasia" if t.kind == "lg" else "normal"] = 1.0
        tile["annotation"] = 1.0
        tile["dist_to_lesion_um"] = 0.0 if t.kind == "lg" else 1000.0
        rows.append(tile | {"embedding": [0.0, 0.0]})
    slides = SLIDE_TABLE.assign(category="negative", polyp_type="Not_applicable")
    (root / "slides").mkdir(parents=True)
    (root / "tiles").mkdir()
    pq.write_table(pa.Table.from_pandas(slides), root / "slides/0.parquet")
    pq.write_table(pa.Table.from_pylist(rows), root / "tiles/0.parquet")
    return str(root)


def _own(seed: int | None) -> pd.Series:
    """The labels a run trained and validated on: true, or shuffled by ``seed``."""
    if seed is None:
        return TILES["label"]
    tiles = TILES[["slide_id", "x", "y", "label"]]
    return shuffle_slide_labels(tiles, SLIDE_TABLE, seed)["label"]


def _scores(profile: str, fold: int, seed: int = 0) -> pd.Series:
    tiles = TILES[TILES["fold"] == fold]
    if profile == "noise":
        values = np.random.default_rng([7, seed, fold]).uniform(size=len(tiles))
    else:
        values = np.array([PROFILES[profile][t.on, t.kind] for t in tiles.itertuples()])
    return pd.Series(values.astype(np.float32), index=tiles.index)


def _heads(profile: str, fold: int) -> dict[str, pd.Series]:
    if profile == "perfect":
        return {f"head_{k}": _scores("good", fold) for k in range(N_HEADS)}
    return {f"head_{k}": _scores("noise", fold, 1000 + k) for k in range(N_HEADS)}


def _validation(labels: pd.Series, scores: pd.Series) -> tuple[float, float]:
    target = labels[scores.index].to_numpy() == 1
    score = scores.to_numpy(np.float64)
    return roc_auc_score(target, score), average_precision_score(target, score)


@functools.cache
def _template(experiment: str, fold: int) -> dict[str, Any]:
    """The resolved config of a run of ``experiment`` on ``fold``, composed once."""
    return _composed(experiment, fold, "checkpoint=none")


class _Store:
    """Fake runs as the stage reads them: tags, resolved config, files, metrics."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.tracking = f"sqlite:///{root / 'mlflow.db'}"  # local, never the server
        self.client = MlflowClient(self.tracking)
        self.experiment = self.client.create_experiment("runs", str(root / "artifacts"))
        self.n = 0

    def _directory(self) -> Path:
        self.n += 1
        directory = self.root / "local" / str(self.n)
        directory.mkdir(parents=True)
        return directory

    def _config(self, experiment: str, fold: int, seed: int | None) -> dict[str, Any]:
        config = copy.deepcopy(_template(experiment, fold))
        config["data"]["train"]["shuffle_seed"] = seed
        config["data"]["val"]["shuffle_seed"] = seed
        return config

    def _log(
        self, config: dict[str, Any], artifacts: dict[str, Path], history: list[Metric]
    ) -> str:
        run_id = self.client.create_run(self.experiment).info.run_id
        self.client.set_tag(run_id, COMMIT, "c0ffee")
        local = self._directory()
        OmegaConf.save(OmegaConf.create(config), local / "config-resolved.yaml")
        self.client.log_artifact(run_id, str(local / "config-resolved.yaml"), "configs")
        for path, directory in artifacts.items():
            self.client.log_artifacts(run_id, str(directory), path)
        if history:
            self.client.log_batch(run_id, metrics=history)
        self.client.set_terminated(run_id, "FINISHED")
        return run_id

    def _files(self, columns: dict[str, pd.Series], fold: int) -> Path:
        directory = self._directory()
        for slide, tiles in TILES[TILES["fold"] == fold].groupby("slide"):
            frame = pd.DataFrame(
                {"x": tiles["x"], "y": tiles["y"]}
                | {c: v[tiles.index].to_numpy(np.float32) for c, v in columns.items()}
            )
            frame.to_parquet(directory / f"{slide}.parquet", index=False)
        return directory

    def training(
        self, fold: int, seed: int | None, scores: pd.Series, labels_of: int | None
    ) -> str:
        """A training whose logged validation comes from the labels of ``labels_of``."""
        auroc, auprc = _validation(_own(labels_of), scores)
        history = []
        for epoch, drop in enumerate(DROPS):
            step = 4 * epoch + 3  # S - 1 of the epoch's checkpoint, epoch=E-step=S
            history += [
                Metric("epoch", epoch, 0, step),
                Metric(AUROC, auroc - drop, 0, step),
                Metric(AUPRC, auprc - drop, 0, step),
            ]
        checkpoint = self._directory()
        (checkpoint / "checkpoint.ckpt").write_bytes(b"not a checkpoint")
        config = self._config("train/linear", fold, seed)
        return self._log(config, {f"checkpoints/{KEY}": checkpoint}, history)

    def predict(
        self,
        experiment: str,
        fold: int,
        seed: int | None,
        training: str,
        columns: dict[str, pd.Series],
    ) -> str:
        config = self._config(experiment, fold, seed)
        uri = self.client.get_run(training).info.artifact_uri
        config["checkpoint"] = f"{uri}/checkpoints/{KEY}/checkpoint.ckpt"
        path = "untrained" if experiment == "predict/untrained" else "predictions"
        return self._log(config, {path: self._files(columns, fold)}, [])

    def pair(
        self,
        fold: int,
        seed: int | None,
        scores: pd.Series,
        labels_of: int | None = None,
    ) -> dict[str, str]:
        train = self.training(
            fold, seed, scores, seed if labels_of is None else labels_of
        )
        predict = self.predict(
            "predict/linear", fold, seed, train, {"prediction": scores}
        )
        return {"train": train, "predict": predict}


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Every run of the scenarios below, in one local MLflow."""
    root = tmp_path_factory.mktemp("store")
    runs = _Store(root)
    real = {
        profile: {f: runs.pair(f, None, _scores(profile, f)) for f in FOLDS}
        for profile in PROFILES
    }
    heads = {
        (profile, kind): {
            f: runs.predict(
                "predict/untrained", f, None, real[profile][f]["train"], _heads(kind, f)
            )
            for f in FOLDS
        }
        for profile, kind in [(p, "noise") for p in PROFILES] + [("good", "perfect")]
    }
    shuffled = {
        s: {f: runs.pair(f, s, _scores("noise", f, s)) for f in FOLDS} for s in SEEDS
    }
    # seed 3's training of fold 0, validated on the labels of seed 4
    wrong = runs.pair(0, 3, _scores("noise", 0, 3), labels_of=4)
    return {
        "root": root,
        "tracking": runs.tracking,
        "split": _write_split(root / "split"),
        "real": real,
        "heads": heads,
        "shuffled": shuffled,
        "wrong": wrong,
    }


def _stage(
    store: dict[str, Any],
    name: str,
    real: str = "good",
    heads: str = "noise",
    wrong: bool = False,
) -> subprocess.CompletedProcess[str]:
    shuffled = copy.deepcopy(store["shuffled"])
    if wrong:
        shuffled[3][0] = store["wrong"]
    runs = store["root"] / f"{name}.yaml"
    OmegaConf.save(
        OmegaConf.create(
            {
                "real": store["real"][real],
                "shuffled": shuffled,
                "heads": store["heads"][real, heads],
            }
        ),
        runs,
    )
    env = {
        "PATH": os.environ["PATH"],
        "HOME": os.environ.get("HOME", str(store["root"])),
        "PYTHONPATH": str(REPO),
        "MLFLOW_TRACKING_URI": store["tracking"],
    }
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "postprocessing.shuffled_labels",
            f"embedding_model={MODEL}",
            f"uri={store['split']}",
            f"cache_dir={store['root'] / 'hf'}",
            f"runs={runs}",
            "tolerance=1e-9",
            "min_tiles_per_class=2",
            f"metadata.experiment_name={name}",
        ],
        cwd=store["root"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _result(store: dict[str, Any], name: str) -> tuple[Any, dict[str, pd.DataFrame]]:
    client = MlflowClient(store["tracking"])
    experiment = client.get_experiment_by_name(name)
    assert experiment is not None
    (run,) = client.search_runs([experiment.experiment_id])
    if run.info.status != "FINISHED":
        return run, {}
    out = Path(
        client.download_artifacts(
            run.info.run_id, "shuffled_labels", str(store["root"] / name)
        )
    )
    tables = {
        str(p.relative_to(out).with_suffix("")): pd.read_csv(p)
        for p in out.rglob("*.csv")
    }
    return run, tables


# --- the checkpoint's epoch ----------------------------------------------------------


class Scripted(LightningModule):
    """Logs a given validation AUROC and AUPRC per epoch; trains nothing."""

    def __init__(self, auroc: list[float], auprc: list[float]) -> None:
        super().__init__()
        self.auroc, self.auprc = auroc, auprc
        self.layer = nn.Linear(1, 1)

    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        return self.layer(batch[0]).sum() * 0.0

    def validation_step(self, batch: Any, batch_idx: int) -> None:
        pass

    def on_validation_epoch_end(self) -> None:
        self.log(AUROC, self.auroc[self.current_epoch])
        self.log(AUPRC, self.auprc[self.current_epoch])

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.SGD(self.parameters(), lr=0.0)


def test_the_validation_of_the_saved_epoch_is_read_not_the_last(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tracking = f"sqlite:///{tmp_path / 'mlflow.db'}"  # local, never the server
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking)
    monkeypatch.chdir(tmp_path)
    auroc, auprc = [0.55, 0.85, 0.8], [0.6, 0.9, 0.7]  # the best, epoch 1, is not last
    with initialize_config_dir(config_dir=str(REPO / "configs"), version_base=None):
        config = compose("ml", overrides=["+experiment=ml/train/linear"])
    checkpoint = instantiate(
        config.trainer.callbacks.checkpoint, dirpath=tmp_path / "ckpt"
    )
    logger = MLFlowLogger(experiment_name="lightning", tracking_uri=tracking)
    loader = DataLoader(TensorDataset(torch.zeros(8, 1)), batch_size=2)  # 4 batches
    Trainer(
        accelerator="cpu",
        max_epochs=len(auprc),
        logger=logger,
        callbacks=[checkpoint],
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
    ).fit(Scripted(auroc, auprc), loader, loader)
    run_id = str(logger.run_id)
    (record,) = fetch_records([Run(REAL_TRAIN, 0, None, run_id)], tmp_path / "configs")
    assert f"checkpoints/{KEY}/checkpoint.ckpt" in record.files  # E = 1, S = 8
    client = MlflowClient(tracking)
    steps = {m.step: m.value for m in client.get_metric_history(run_id, AUPRC)}
    assert steps[7] == pytest.approx(0.9)  # logged at S - 1, not at S
    assert {m.step: m.value for m in client.get_metric_history(run_id, "epoch")}[7] == 1
    assert client.get_run(run_id).data.metrics[AUPRC] == pytest.approx(0.7)  # last
    logged = logged_validation(client, record)
    assert logged == {
        "epoch": 1,
        "auroc": pytest.approx(0.85),
        "auprc": pytest.approx(0.9),
    }


def _record(files: tuple[str, ...], run_id: str = "r1") -> Record:
    return Record(
        Run(REAL_TRAIN, 0, None, run_id), "FINISHED", "/a", "c0ffee", None, files
    )


@pytest.mark.parametrize(
    ("key", "auprc", "message"),
    [
        ("epoch=2-step=12", [0.6, 0.9, 0.7], "the first highest"),  # not the best
        ("epoch=1-step=8", [0.6, 0.9, 0.9], None),  # a later tie keeps epoch 1
        ("epoch=2-step=12", [0.6, 0.9, 0.9], "the first highest"),
        ("last", [0.6, 0.9, 0.7], "one checkpoints/epoch=<E>-step=<S>/ expected"),
    ],
)
def test_the_checkpoint_must_be_the_first_best_epoch(
    tmp_path: Path, key: str, auprc: list[float], message: str | None
) -> None:
    client = MlflowClient(f"sqlite:///{tmp_path / 'mlflow.db'}")
    run_id = client.create_run(client.create_experiment("t", str(tmp_path))).info.run_id
    history = [
        m
        for epoch, value in enumerate(auprc)
        for m in (
            Metric("epoch", epoch, 0, 4 * epoch + 3),
            Metric(AUROC, value, 0, 4 * epoch + 3),
            Metric(AUPRC, value, 0, 4 * epoch + 3),
        )
    ]
    client.log_batch(run_id, metrics=history)
    record = _record((f"checkpoints/{key}/checkpoint.ckpt",), run_id)
    if message is None:
        assert logged_validation(client, record)["epoch"] == 1
    else:
        with pytest.raises(ValueError, match=message) as error:
            logged_validation(client, record)
        assert run_id in str(error.value)


@pytest.mark.parametrize(
    ("entries", "message"),
    [
        ([(0, 3), (2, 11)], "one at the checkpoint's epoch 1"),  # 1 never validated
        ([(0, 3), (0, 5), (1, 7)], "one value per epoch"),  # epoch 0 validated twice
        ([(0, 3), (None, 7)], r"at step 7 has epoch \[\]"),  # no epoch at that step
    ],
)
def test_a_validation_history_that_does_not_fix_the_epoch_is_refused(
    tmp_path: Path, entries: list[tuple[int | None, int]], message: str
) -> None:
    client = MlflowClient(f"sqlite:///{tmp_path / 'mlflow.db'}")
    run_id = client.create_run(client.create_experiment("t", str(tmp_path))).info.run_id
    history = []
    for epoch, step in entries:
        value = 0.5 + 0.1 * (epoch or 1)  # the later the epoch, the higher
        if epoch is not None:
            history.append(Metric("epoch", epoch, 0, step))
        history += [Metric(AUROC, value, 0, step), Metric(AUPRC, value, 0, step)]
    client.log_batch(run_id, metrics=history)
    record = _record((f"checkpoints/{KEY}/checkpoint.ckpt",), run_id)
    with pytest.raises(ValueError, match=message) as error:
        logged_validation(client, record)
    assert run_id in str(error.value)


# --- files ---------------------------------------------------------------------------


def test_a_file_with_fewer_rows_than_its_slide_has_tiles_is_refused(
    tmp_path: Path,
) -> None:
    for slide, rows in (("a", 3), ("b", 2)):
        pd.DataFrame({"x": range(rows), "y": 0, "prediction": 0.5}).to_parquet(
            tmp_path / f"{slide}.parquet"
        )
    record = _record((), "r7")
    assert check_counts(record, tmp_path, {"a": 3, "b": 2}) == []
    (problem,) = check_counts(record, tmp_path, {"a": 3, "b": 3})
    assert "r7" in problem and "slide b has 2 rows, 3 tiles" in problem


def test_head_files_need_exactly_x_y_and_every_head(tmp_path: Path) -> None:
    frame = pd.DataFrame({"x": [0], "y": [0]} | {f"head_{k}": [0.5] for k in range(3)})
    frame.to_parquet(tmp_path / "a.parquet")
    record = _record((), "r9")
    assert list(read_heads(record, tmp_path, 3).columns) == [*frame.columns, "slide"]
    with pytest.raises(ValueError, match=r"r9.*not x, y, head_0\.\.head_3"):
        read_heads(record, tmp_path, 4)


# --- metrics and verdict -------------------------------------------------------------


def test_the_tile_auroc_is_that_of_tile_metrics() -> None:
    labels = pd.Series([1, 0, 1, 0, -1, 0])
    scores = pd.Series([0.9, 0.4, 0.3, 0.5, 0.99, 0.1], dtype=np.float32)
    joined = pd.DataFrame({"label": labels, "prediction": scores, "threshold": 0.5})
    expected = tile_metrics(joined, [0.5])["auroc"]
    assert _auroc_auprc(labels, scores)[0] == pytest.approx(expected)


def _per_cv(own: float, true: float, median: float) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.01, (len(SEEDS), 3))
    return pd.DataFrame(
        {
            "tile_auroc_own_labels": own + noise[:, 0],
            "tile_auroc_true_labels": true + noise[:, 1],
            "auroc_slide_median": median + noise[:, 2],
        }
    )


@pytest.mark.parametrize(
    ("real_tile", "real_slide", "heads", "per_cv", "failed"),
    [
        (0.9, 0.9, 0.5, (0.5, 0.5, 0.5), None),
        (0.9, 0.9, 0.8, (0.5, 0.5, 0.5), "A"),
        (0.5, 0.9, 0.5, (0.5, 0.5, 0.5), "B_tile_auroc"),
        (0.9, 0.5, 0.5, (0.5, 0.5, 0.5), "B_slide_median_auroc"),
        # one column of the shuffled CVs away from the others, so a test that
        # reads another column than its own gives another verdict
        (0.9, 0.9, 0.5, (0.7, 0.5, 0.5), None),
        (0.9, 0.9, 0.5, (0.95, 0.5, 0.5), "B_tile_auroc"),
        (0.9, 0.9, 0.5, (0.5, 0.5, 0.95), "B_slide_median_auroc"),
    ],
)
def test_the_verdict_is_a_and_b_tile_and_b_slide(
    real_tile: float,
    real_slide: float,
    heads: float,
    per_cv: tuple[float, float, float],
    failed: str | None,
) -> None:
    head_values = pd.Series(heads + np.random.default_rng(1).normal(0, 0.01, N_HEADS))
    table = verdict(real_tile, real_slide, _per_cv(*per_cv), head_values)
    passed = table["passed"].astype(bool).to_dict()
    expected = dict.fromkeys(("A", "B_tile_auroc", "B_slide_median_auroc"), True)
    if failed:
        expected[failed] = False
    assert passed == expected | {"passed": failed is None}


# --- inputs: folds, files and their rows -------------------------------------------


@pytest.fixture(scope="module")
def records(
    store: dict[str, Any], tmp_path_factory: pytest.TempPathFactory
) -> Iterator[list[Record]]:
    """The records of the passing scenario, as ``check_runs`` gives them."""
    before = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(store["tracking"])
    found = runs(
        store["real"]["good"], store["shuffled"], store["heads"]["good", "noise"]
    )
    yield fetch_records(found, tmp_path_factory.mktemp("configs"))
    mlflow.set_tracking_uri(before)


def test_the_inputs_of_the_passing_scenario_pass(
    records: list[Record], tmp_path: Path
) -> None:
    downloaded, inputs = check_inputs(records, TILES, SLIDE_TABLE, tmp_path)
    assert len(downloaded) == len(FOLDS) * (2 + len(SEEDS))  # predict and head runs
    assert len(inputs) == len(downloaded) * len(SLIDES) // len(FOLDS)


def test_a_slide_table_without_exactly_the_five_folds_is_refused(
    records: list[Record], tmp_path: Path
) -> None:
    slides = SLIDE_TABLE.assign(fold=SLIDE_TABLE["fold"].replace(4, 5))
    with pytest.raises(ValueError, match=r"folds \[0, 1, 2, 3, 4\] expected"):
        check_inputs(records, TILES, slides, tmp_path)


def test_a_slide_with_tiles_but_no_file_is_refused(
    records: list[Record], tmp_path: Path
) -> None:
    extra = TILES.iloc[[0]].assign(slide="p0c")
    with pytest.raises(ValueError, match="no file of slides") as error:
        check_inputs(records, pd.concat([TILES, extra]), SLIDE_TABLE, tmp_path)
    assert "p0c" in str(error.value)
    assert _run_of(records, "real_predict", 0) in str(error.value)


def test_a_file_missing_a_tile_of_its_slide_is_refused(
    records: list[Record], tmp_path: Path
) -> None:
    extra = TILES.iloc[[0]].assign(x=99)  # one more tile of p0a
    with pytest.raises(ValueError, match="incomplete result files") as error:
        check_inputs(records, pd.concat([TILES, extra]), SLIDE_TABLE, tmp_path)
    line = next(l for l in str(error.value).splitlines() if "real_predict fold 0" in l)
    assert _run_of(records, "real_predict", 0) in line
    assert "slide p0a has 8 rows, 9 tiles" in line


def _run_of(records: list[Record], kind: str, fold: int) -> str:
    (record,) = [r for r in records if r.run.kind == kind and r.run.fold == fold]
    return record.run.run_id


# --- end to end ----------------------------------------------------------------------


def test_the_run_inputs_of_the_stage_have_no_default() -> None:
    with initialize_config_dir(config_dir=str(REPO / "configs"), version_base=None):
        config = compose(
            "postprocessing", overrides=["+postprocessing=shuffled_labels"]
        )
    for key in ("embedding_model", "cache_dir", "runs", "tolerance"):
        assert OmegaConf.is_missing(config, key), key


def _auroc(labels: pd.Series, scores: pd.Series) -> float:
    return float(roc_auc_score(labels[scores.index] == 1, scores.to_numpy(np.float64)))


def _slide_median(scores: pd.Series) -> float:
    """B(ii) of one CV: the median per-slide AUROC on the true labels."""
    tiles = TILES.loc[scores.index]
    positive = tiles[tiles["on"] == "p"]
    values = [
        _auroc(TILES["label"], scores[t.index]) for _, t in positive.groupby("slide")
    ]
    return float(np.median(values))


def test_python_m_postprocessing_shuffled_labels_passes_on_a_real_signal(
    store: dict[str, Any],
) -> None:
    result = _stage(store, "pass")
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    run, tables = _result(store, "pass")
    assert run.info.status == "FINISHED"
    verdict_table = tables["verdict"].set_index("test")
    assert verdict_table["passed"].astype(bool).to_dict() == {
        "A": True,
        "B_tile_auroc": True,
        "B_slide_median_auroc": True,
        "passed": True,
    }
    assert run.data.metrics["shuffled_labels/passed"] == 1.0
    assert run.data.metrics["shuffled_labels/B_tile_auroc/k"] == 0
    # B(i) of a shuffled CV on its own labels, A on the true ones: they differ
    per_fold = tables["shuffled/per_fold"].set_index(["seed", "fold"])
    for seed in SEEDS:
        for fold in FOLDS:
            scores = _scores("noise", fold, seed)
            row = per_fold.loc[seed, fold]
            assert row["tile_auroc_own_labels"] == pytest.approx(
                _auroc(_own(seed), scores)
            )
            assert row["tile_auroc_true_labels"] == pytest.approx(
                _auroc(_own(None), scores)
            )
    assert not np.allclose(
        per_fold["tile_auroc_own_labels"], per_fold["tile_auroc_true_labels"]
    )
    # B(ii) on the true labels over the positive slides of all folds
    per_cv = tables["shuffled/per_cv"].set_index("seed")
    for seed in SEEDS:
        scores = pd.concat([_scores("noise", f, seed) for f in FOLDS])
        assert per_cv.loc[seed, "auroc_slide_median"] == pytest.approx(
            _slide_median(scores)
        )
        assert per_cv.loc[seed, "n_slides_in_median"] == 2 * len(FOLDS)
    # head k is the mean of head k over the folds, never of another head
    per_head = tables["heads/per_head"].set_index("head")["tile_auroc_true_labels"]
    for k in (0, 1, N_HEADS - 1):
        expected = np.mean(
            [_auroc(_own(None), _heads("noise", f)[f"head_{k}"]) for f in FOLDS]
        )
        assert per_head[k] == pytest.approx(expected)
    agreement = tables["agreement"]
    assert len(agreement) == len(FOLDS) * (1 + len(SEEDS))
    assert (agreement["epoch"] == 1).all()  # the checkpoint's, not the last
    notes = " ".join(tables["notes"]["note"])
    assert "must beat all 19" in notes
    # every run went through check_runs: 205 rows and the stage's
    assert len(tables["provenance/runs"]) == 205 + 1


@pytest.mark.parametrize(
    ("name", "real", "heads", "failed"),
    [
        ("only_a", "good", "perfect", "A"),
        ("only_b_tile", "tile_bad", "noise", "B_tile_auroc"),
        ("only_b_slide", "slide_bad", "noise", "B_slide_median_auroc"),
    ],
)
def test_each_test_failing_alone_fails_the_verdict(
    store: dict[str, Any], name: str, real: str, heads: str, failed: str
) -> None:
    result = _stage(store, name, real, heads)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    run, tables = _result(store, name)
    passed = tables["verdict"].set_index("test")["passed"].astype(bool).to_dict()
    expected = {"A": True, "B_tile_auroc": True, "B_slide_median_auroc": True}
    assert passed == expected | {failed: False, "passed": False}
    assert run.data.metrics["shuffled_labels/passed"] == 0.0


def test_labels_of_another_shuffle_seed_fail_the_run(store: dict[str, Any]) -> None:
    result = _stage(store, "wrong_seed", wrong=True)
    assert result.returncode != 0
    run, tables = _result(store, "wrong_seed")
    assert run.info.status == "FAILED"
    assert tables == {}
    assert f"seed 3 ({store['wrong']['train']})" in result.stderr
    assert "shuffle seed 3, fold 0" in result.stderr
