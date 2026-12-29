"""Provenance of the shuffled-label check's runs -- fake runs, the repo's configs, local MLflow only."""

import copy
import dataclasses
import re
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from mlflow import MlflowClient
from omegaconf import OmegaConf

from postprocessing import provenance
from postprocessing.provenance import (
    COMMIT,
    CONFIG,
    FOLDS,
    HEADS,
    REAL_PREDICT,
    REAL_TRAIN,
    SEEDS,
    SHUFFLED_PREDICT,
    SHUFFLED_TRAIN,
    Record,
    Run,
    Stage,
    check_files,
    check_records,
    check_runs,
    fetch,
    runs,
)


REPO = Path(__file__).resolve().parents[1]
LABELS = {"positive": {"classes": ["lowgrade_dysplasia"], "min_coverage": 0.0}}
#: test_final is listed in the dataset config; it is compared, never opened
DATASET = {
    "mlflow_uris": {
        "embeddings": {
            "prov-gigapath": {
                "train": "mlflow-artifacts:/1/a/artifacts/train",
                "test_final": "mlflow-artifacts:/1/a/artifacts/test_final",
            }
        }
    }
}
STAGE = Stage("stage", "c0ffee", LABELS, DATASET, "prov-gigapath")
CHECKPOINT_FILES = (
    "checkpoints/epoch=3-step=40/MLmodel",
    "checkpoints/epoch=3-step=40/checkpoint.ckpt",
)
SLIDES = {fold: [f"s{fold}a", f"s{fold}b"] for fold in FOLDS}

Key = tuple[str, int | None, int]


def _run_id(kind: str, seed: int | None, fold: int) -> str:
    return f"{kind}-{seed}-{fold}"


def _artifact_uri(run_id: str) -> str:
    return f"/mlruns/1/{run_id}/artifacts"


def _checkpoint(run_id: str) -> str:
    return f"{_artifact_uri(run_id)}/checkpoints/epoch=3-step=40/checkpoint.ckpt"


def _model(heads: bool) -> dict[str, Any]:
    decode_head: dict[str, Any] = {
        "_target_": "ml.modeling.decode_head.EmbeddingClassifier",
        "in_features": 1536,
        "hidden_dims": [],
        "dropout": 0.5,
    }
    model: dict[str, Any] = {
        "_target_": "ml.model.TileClassifier",
        "decode_head": decode_head,
        "in_features": 1536,
        "lr": 0.0001,
        "weight_decay": 0.01,
        "class_weighting": True,
        "min_std": 1e-08,
    }
    if heads:
        decode_head["_partial_"] = True
        model |= {"_target_": "ml.model.UntrainedHeads", "n_heads": 50}
    return model


def _config(kind: str, seed: int | None, fold: int) -> dict[str, Any]:
    def side(validation: bool) -> dict[str, Any]:
        return {
            "split": "train",
            "uri": "mlflow-artifacts:/1/a/artifacts/train",
            "labels": copy.deepcopy(LABELS),
            "val_fold": fold,
            "validation": validation,
            "neg_cap": None if validation else 5000,
            "cap_seed": 0,
            "cache_dir": "/cache",
            "shuffle_seed": seed,
        }

    training = provenance.TRAINING_OF.get(kind, REAL_TRAIN)
    return {
        "seed": fold,
        "mode": "fit" if kind in (REAL_TRAIN, SHUFFLED_TRAIN) else "predict",
        "checkpoint": (
            None
            if kind in (REAL_TRAIN, SHUFFLED_TRAIN)
            else _checkpoint(_run_id(training, seed, fold))
        ),
        "labels": copy.deepcopy(LABELS),
        "dataset": copy.deepcopy(DATASET),
        "model": _model(kind == HEADS),
        "data": {
            "embedding_model": "prov-gigapath",
            "batch_size": 512,
            "num_workers": 4,
            "train": side(False),
            "val": side(True),
            "predict": {"split": "train", "val_fold": fold, "cache_dir": "/cache"},
        },
        "trainer": {
            "max_epochs": 10,
            "callbacks": {"checkpoint": {"monitor": "validation/AUPRC", "mode": "max"}},
        },
        "logger": {"run_name": f"fold {fold}"},
        "metadata": {"run_name": f"fold {fold}"},
    }


def _record(kind: str, seed: int | None, fold: int) -> Record:
    run_id = _run_id(kind, seed, fold)
    files = (
        CHECKPOINT_FILES
        if kind in (REAL_TRAIN, SHUFFLED_TRAIN)
        else tuple(f"{provenance.ARTIFACTS[kind]}/{s}.parquet" for s in SLIDES[fold])
    )
    return Record(
        Run(kind, fold, seed, run_id),
        "FINISHED",
        _artifact_uri(run_id),
        "c0ffee",
        _config(kind, seed, fold),
        files,
    )


def _records() -> dict[Key, Record]:
    keys: list[Key] = [
        (kind, None, fold)
        for fold in FOLDS
        for kind in (REAL_TRAIN, REAL_PREDICT, HEADS)
    ]
    keys += [
        (kind, seed, fold)
        for seed in SEEDS
        for fold in FOLDS
        for kind in (SHUFFLED_TRAIN, SHUFFLED_PREDICT)
    ]
    return {key: _record(*key) for key in keys}


def _set(record: Record, path: str, value: Any) -> Record:
    config = copy.deepcopy(dict(record.config or {}))
    *parents, last = path.split(".")
    node = config
    for key in parents:
        node = node[key]
    node[last] = value
    return dataclasses.replace(record, config=config)


def _refused(records: dict[Key, Record], *names: str) -> None:
    """``check_records`` fails with one line naming all of ``names``."""
    with pytest.raises(ValueError) as error:
        check_records(records.values(), STAGE)
    lines = str(error.value).splitlines()
    pattern = ".*".join(re.escape(n) for n in names)
    assert any(re.search(pattern, line) for line in lines), str(error.value)


def _config_maps() -> tuple[dict[int, Any], dict[int, Any], dict[int, str]]:
    real = {
        f: {
            "train": _run_id(REAL_TRAIN, None, f),
            "predict": _run_id(REAL_PREDICT, None, f),
        }
        for f in FOLDS
    }
    shuffled = {
        s: {
            f: {
                "train": _run_id(SHUFFLED_TRAIN, s, f),
                "predict": _run_id(SHUFFLED_PREDICT, s, f),
            }
            for f in FOLDS
        }
        for s in SEEDS
    }
    heads = {f: _run_id(HEADS, None, f) for f in FOLDS}
    return real, shuffled, heads


# --- the runs of the config ---------------------------------------------------------


def test_the_config_gives_205_runs_each_once() -> None:
    found = runs(*_config_maps())
    assert len(found) == 5 * 3 + 19 * 5 * 2
    assert len({r.run_id for r in found}) == len(found)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda r, s, h: s.pop(18), "shuffled runs, seeds"),
        (lambda r, s, h: s.update({19: s[0]}), "shuffled runs, seeds"),
        (lambda r, s, h: r.pop(4), "real runs, folds"),
        (lambda r, s, h: h.pop(0), "untrained heads, folds"),
        (lambda r, s, h: s[7].pop(2), "shuffled runs of seed 7, folds"),
        (lambda r, s, h: h.update({0: r[0]["train"]}), "a run given twice"),
    ],
    ids=[
        "seed 18 missing",
        "seed 19 extra",
        "real fold missing",
        "heads fold missing",
        "a fold of seed 7 missing",
        "a run twice",
    ],
)
def test_the_config_needs_seeds_0_to_18_and_folds_0_to_4_once(
    change: Any, message: str
) -> None:
    real, shuffled, heads = _config_maps()
    change(real, shuffled, heads)
    with pytest.raises(ValueError, match=re.escape(message)):
        runs(real, shuffled, heads)


# --- every run on its own -----------------------------------------------------------


def test_complete_runs_give_the_table_with_the_stage_row_and_no_note() -> None:
    table, notes = check_records(_records().values(), STAGE)
    assert notes == []
    assert len(table) == 205 + 1
    stage = table[table["kind"] == "stage"].iloc[0]
    assert (stage["run_id"], stage["commit"]) == ("stage", "c0ffee")
    assert table["commit"].eq("c0ffee").all()
    assert table["labels_sha256"].nunique() == 1
    assert table["dataset_sha256"].nunique() == 1
    real = table[table["run_id"] == _run_id(REAL_PREDICT, None, 3)].iloc[0]
    assert real["checkpoint"] == _checkpoint(_run_id(REAL_TRAIN, None, 3))
    assert real["files"] == 2


@pytest.mark.parametrize("status", ["RUNNING", "FAILED", "KILLED"])
def test_a_run_that_did_not_finish_is_refused(status: str) -> None:
    records = _records()
    key = (SHUFFLED_PREDICT, 4, 1)
    records[key] = dataclasses.replace(records[key], status=status)
    _refused(records, records[key].run.run_id, f"status {status}")


@pytest.mark.parametrize(
    ("key", "files", "message"),
    [
        ((SHUFFLED_TRAIN, 2, 0), (), "one checkpoint expected"),
        (
            (REAL_TRAIN, None, 0),
            (*CHECKPOINT_FILES, "checkpoints/last/checkpoint.ckpt"),
            "one checkpoint expected",
        ),
        (
            (REAL_PREDICT, None, 2),
            ("predictions/notes.txt",),
            "no parquet file under predictions/",
        ),
        ((HEADS, None, 3), (), "no parquet file under untrained/"),
    ],
    ids=["no checkpoint", "two checkpoints", "no prediction file", "no head file"],
)
def test_a_run_without_its_result_is_refused(
    key: Key, files: tuple[str, ...], message: str
) -> None:
    records = _records()
    records[key] = dataclasses.replace(records[key], files=files)
    _refused(records, records[key].run.run_id, message)


def test_a_run_without_its_config_is_refused() -> None:
    records = _records()
    key = (SHUFFLED_TRAIN, 5, 2)
    records[key] = dataclasses.replace(records[key], config=None)
    _refused(records, records[key].run.run_id, CONFIG)


@pytest.mark.parametrize(
    ("key", "path", "value"),
    [
        ((SHUFFLED_TRAIN, 3, 1), "data.train.shuffle_seed", 4),
        ((SHUFFLED_PREDICT, 3, 1), "data.train.shuffle_seed", None),
        ((REAL_TRAIN, None, 1), "data.train.shuffle_seed", 0),
        ((HEADS, None, 1), "data.train.shuffle_seed", 0),
        ((SHUFFLED_TRAIN, 3, 1), "data.train.val_fold", 2),
        ((REAL_PREDICT, None, 4), "data.train.val_fold", 0),
    ],
    ids=[
        "shuffled seed",
        "shuffled predict unshuffled",
        "real with a seed",
        "heads with a seed",
        "shuffled fold",
        "real predict fold",
    ],
)
def test_a_run_of_another_seed_or_fold_is_refused(
    key: Key, path: str, value: Any
) -> None:
    records = _records()
    records[key] = _set(records[key], path, value)
    _refused(records, records[key].run.run_id, path)


@pytest.mark.parametrize(
    ("path", "value", "key_named"),
    [
        ("labels.positive.min_coverage", 0.5, "labels.positive.min_coverage"),
        (
            "dataset.mlflow_uris.embeddings.prov-gigapath.train",
            "elsewhere",
            "dataset.mlflow_uris.embeddings.prov-gigapath.train",
        ),
        ("data.embedding_model", "virchow2", "data.embedding_model"),
    ],
    ids=["labels", "dataset", "embedding model"],
)
def test_a_run_with_other_labels_dataset_or_embedding_model_is_refused(
    path: str, value: Any, key_named: str
) -> None:
    records = _records()
    key = (SHUFFLED_PREDICT, 11, 3)
    records[key] = _set(records[key], path, value)
    _refused(records, records[key].run.run_id, key_named, "differs from the stage")


@pytest.mark.parametrize(
    ("path", "value"),
    [("data.predict.split", "test_preliminary"), ("data.predict.val_fold", None)],
)
@pytest.mark.parametrize("key", [(REAL_PREDICT, None, 2), (HEADS, None, 2)])
def test_a_prediction_off_the_validation_fold_of_train_is_refused(
    key: Key, path: str, value: Any
) -> None:
    records = _records()
    records[key] = _set(records[key], path, value)
    _refused(records, records[key].run.run_id, path)


# --- runs against each other (D-b) --------------------------------------------------


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("model.lr", 0.001),
        ("model.decode_head.hidden_dims", [512, 256]),
        ("seed", 7),
        ("data.batch_size", 256),
        ("data.train.neg_cap", 1000),
        ("data.train.labels.positive.min_coverage", 0.5),
        ("data.val.neg_cap", 5000),
        ("trainer.max_epochs", 20),
        ("trainer.callbacks.checkpoint.monitor", "validation/AUROC"),
        ("trainer.limit_train_batches", 0.1),  # a key the real training lacks
    ],
)
def test_a_shuffled_training_set_up_unlike_the_real_one_of_its_fold_is_refused(
    path: str, value: Any
) -> None:
    records = _records()
    key = (SHUFFLED_TRAIN, 6, 2)
    records[key] = _set(records[key], path, value)
    real = records[REAL_TRAIN, None, 2].run.run_id
    _refused(records, records[key].run.run_id, path, "differs from", real)


@pytest.mark.parametrize(
    "path",
    [
        "data.train.cache_dir",
        "data.val.cache_dir",
        "data.num_workers",
        "logger.run_name",
        "metadata.run_name",
    ],
)
def test_technical_keys_of_a_shuffled_training_may_differ(path: str) -> None:
    records = _records()
    key = (SHUFFLED_TRAIN, 6, 2)
    records[key] = _set(records[key], path, "other")
    check_records(records.values(), STAGE)


def test_a_predict_run_with_another_model_than_its_training_is_refused() -> None:
    records = _records()
    key = (SHUFFLED_PREDICT, 9, 4)
    records[key] = _set(records[key], "model.decode_head.dropout", 0.1)
    training = records[SHUFFLED_TRAIN, 9, 4].run.run_id
    _refused(records, records[key].run.run_id, "model.decode_head.dropout", training)


@pytest.mark.parametrize(
    "path", ["model.in_features", "model.min_std", "model.decode_head.dropout"]
)
def test_heads_unlike_the_real_linear_model_of_their_fold_are_refused(
    path: str,
) -> None:
    records = _records()
    key = (HEADS, None, 1)
    records[key] = _set(records[key], path, 768)
    real = records[REAL_TRAIN, None, 1].run.run_id
    _refused(records, records[key].run.run_id, path, real)


def test_heads_differ_from_the_real_model_in_partial_lr_and_target_on_purpose() -> None:
    records = _records()
    key = (HEADS, None, 1)
    records[key] = _set(records[key], "model.lr", 0.5)
    check_records(
        records.values(), STAGE
    )  # _partial_, _target_, n_heads already differ


@pytest.mark.parametrize(
    ("n_heads", "message"), [(40, "at least 50"), (60, "differs across")]
)
def test_heads_fewer_than_50_or_unequal_across_folds_are_refused(
    n_heads: int, message: str
) -> None:
    records = _records()
    key = (HEADS, None, 0)
    records[key] = _set(records[key], "model.n_heads", n_heads)
    _refused(records, "model.n_heads", message)


# --- lineage ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("key", "other"),
    [
        ((SHUFFLED_PREDICT, 2, 3), (SHUFFLED_TRAIN, 3, 3)),
        ((REAL_PREDICT, None, 3), (REAL_TRAIN, None, 4)),
        ((HEADS, None, 3), (SHUFFLED_TRAIN, 0, 3)),
    ],
    ids=["shuffled on another seed", "real on another fold", "heads on a shuffled run"],
)
def test_a_run_on_another_runs_checkpoint_is_refused(key: Key, other: Key) -> None:
    records = _records()
    records[key] = _set(
        records[key], "checkpoint", _checkpoint(records[other].run.run_id)
    )
    _refused(records, records[key].run.run_id, "checkpoint", "is not one of")


@pytest.mark.parametrize("uri", ["s3://bucket/1/x/artifacts", "runs:/x/artifacts"])
def test_a_checkpoint_under_an_artifact_uri_of_unknown_form_is_refused(
    uri: str,
) -> None:
    records = _records()
    key = (REAL_TRAIN, None, 0)
    records[key] = dataclasses.replace(records[key], artifact_uri=uri)
    predict = (REAL_PREDICT, None, 0)
    records[predict] = _set(
        records[predict],
        "checkpoint",
        f"{uri}/checkpoints/epoch=3-step=40/checkpoint.ckpt",
    )
    _refused(records, records[predict].run.run_id, "unknown form")


@pytest.mark.parametrize(
    "uri", ["file:///mlruns/1/x/artifacts", "mlflow-artifacts:/1/x/artifacts"]
)
def test_a_checkpoint_under_a_known_artifact_uri_form_is_accepted(uri: str) -> None:
    records = _records()
    key = (REAL_TRAIN, None, 0)
    records[key] = dataclasses.replace(records[key], artifact_uri=uri)
    for other in ((REAL_PREDICT, None, 0), (HEADS, None, 0)):
        records[other] = _set(
            records[other],
            "checkpoint",
            f"{uri}/checkpoints/epoch=3-step=40/checkpoint.ckpt",
        )
    check_records(records.values(), STAGE)


# --- the repo's own configs -------------------------------------------------------


def _composed(experiment: str, fold: int, *overrides: str) -> dict[str, Any]:
    """The configs/config-resolved.yaml that @autolog writes for this run."""
    import ml.__main__  # noqa: F401  # registers the run-name resolvers

    with initialize_config_dir(config_dir=str(REPO / "configs"), version_base=None):
        config = compose(
            "ml",
            overrides=[
                f"+experiment=ml/{experiment}",
                f"data.train.val_fold={fold}",
                "data.train.cache_dir=/cache",
                "data.num_workers=4",
                *overrides,
            ],
        )
    resolved = OmegaConf.to_container(config, resolve=True)
    assert isinstance(resolved, dict)
    return {str(k): v for k, v in resolved.items()}


def test_the_configs_of_the_experiments_pass_every_check_of_a_fold() -> None:
    """A change to configs/ must not make the checks refuse a correct run."""
    fold, seed = 2, 6
    real, shuffled = (REAL_TRAIN, None, fold), (SHUFFLED_TRAIN, seed, fold)
    shuffle = f"data.train.shuffle_seed={seed}"

    def on(training: Key) -> str:
        return f"checkpoint='{_checkpoint(_run_id(*training))}'"

    configs = {
        real: _composed("train/linear", fold),
        (REAL_PREDICT, None, fold): _composed("predict/linear", fold, on(real)),
        (HEADS, None, fold): _composed("predict/untrained", fold, on(real)),
        shuffled: _composed("train/linear", fold, shuffle),
        (SHUFFLED_PREDICT, seed, fold): _composed(
            "predict/linear", fold, shuffle, on(shuffled)
        ),
    }
    records = {
        key: dataclasses.replace(_record(*key), config=config)
        for key, config in configs.items()
    }
    own = configs[real]
    # a node renamed away would compare <missing> with <missing> and pass
    for path in (*provenance.TRAINING, *provenance.HEADS_MODEL, *provenance.SAME):
        assert provenance._get(own, path) is not provenance.MISSING, path
    stage = Stage(
        "stage", "c0ffee", own["labels"], own["dataset"], own["data"]["embedding_model"]
    )
    problems = [p for r in records.values() for p in provenance._check_run(r, stage)]
    assert problems + provenance._check_pairs(records) == []


# --- commits (D-e) ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("commit", "message"), [(None, f"no tag {COMMIT}"), ("deadbeef", "commit deadbeef")]
)
def test_a_shuffled_training_without_the_common_commit_is_refused(
    commit: str | None, message: str
) -> None:
    records = _records()
    key = (SHUFFLED_TRAIN, 17, 4)
    records[key] = dataclasses.replace(records[key], commit=commit)
    _refused(records, records[key].run.run_id, message)


def test_another_commit_of_the_stage_or_the_real_trainings_is_only_a_note() -> None:
    records = _records()
    key = (REAL_TRAIN, None, 2)
    records[key] = dataclasses.replace(records[key], commit="deadbeef")
    stage = dataclasses.replace(STAGE, commit="beef")
    table, notes = check_records(records.values(), stage)
    assert any("the stage runs at commit beef" in n for n in notes), notes
    assert any("the real trainings ran at" in n and "deadbeef" in n for n in notes), (
        notes
    )
    assert (
        table.loc[table["run_id"] == records[key].run.run_id, "commit"].item()
        == "deadbeef"
    )


def test_every_problem_is_listed_not_only_the_first() -> None:
    records = _records()
    first, second = (SHUFFLED_TRAIN, 0, 0), (HEADS, None, 4)
    records[first] = dataclasses.replace(records[first], status="FAILED")
    records[second] = _set(records[second], "data.predict.split", "test_preliminary")
    with pytest.raises(ValueError) as error:
        check_records(records.values(), STAGE)
    assert records[first].run.run_id in str(error.value)
    assert records[second].run.run_id in str(error.value)


# --- result files against the slides ------------------------------------------------


def test_files_of_exactly_the_fold_slides_pass() -> None:
    check_files(_records().values(), SLIDES)


@pytest.mark.parametrize(
    ("key", "files", "message"),
    [
        (
            (SHUFFLED_PREDICT, 1, 2),
            ("predictions/s2a.parquet",),
            "no file of slides ['s2b']",
        ),
        (
            (HEADS, None, 2),
            ("untrained/s2a.parquet", "untrained/s2b.parquet", "untrained/s3a.parquet"),
            "not in fold 2: ['s3a']",
        ),
    ],
    ids=["a slide missing", "a slide of another fold"],
)
def test_result_files_not_matching_the_fold_slides_are_refused(
    key: Key, files: tuple[str, ...], message: str
) -> None:
    records = _records()
    records[key] = dataclasses.replace(records[key], files=files)
    with pytest.raises(
        ValueError, match=re.escape(records[key].run.run_id) + ".*" + re.escape(message)
    ):
        check_files(records.values(), SLIDES)


# --- what is read -------------------------------------------------------------------


def test_the_split_is_checked_before_anything_is_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(splits: Any) -> None:
        raise PermissionError("test_final must not be read")

    def unreachable(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("MLflow was asked before the split check")

    monkeypatch.setattr(provenance, "check_splits", refuse)
    monkeypatch.setattr(provenance, "MlflowClient", unreachable)
    with pytest.raises(PermissionError):
        check_runs(*_config_maps(), STAGE, Path("unused"))


def test_fetch_downloads_only_the_resolved_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    client = MlflowClient()
    experiment = client.create_experiment("check", str(tmp_path / "artifacts"))
    source = tmp_path / "source"
    (source / "configs").mkdir(parents=True)
    (source / "configs" / "config-resolved.yaml").write_text(
        "seed: 0\ndataset:\n  uri: mlflow-artifacts:/1/a/artifacts/test_final\n"
    )
    (source / "configs" / "config.yaml").write_text("seed: ${x}\n")
    (source / "predictions").mkdir()
    pd.DataFrame({"x": [0], "y": [0], "prediction": [0.5]}).to_parquet(
        source / "predictions" / "s0a.parquet"
    )
    run_id = client.create_run(experiment, tags={COMMIT: "c0ffee"}).info.run_id
    client.log_artifacts(run_id, str(source))
    client.set_terminated(run_id)

    downloaded: list[str] = []
    real_download = mlflow.artifacts.download_artifacts

    def recording(**kwargs: Any) -> str:
        downloaded.append(kwargs["artifact_path"])
        return str(real_download(**kwargs))

    monkeypatch.setattr(mlflow.artifacts, "download_artifacts", recording)
    (record,) = fetch([Run(REAL_PREDICT, 0, None, run_id)], tmp_path / "configs")
    assert downloaded == [CONFIG]
    assert record.status == "FINISHED"
    assert record.commit == "c0ffee"
    assert record.files == ("predictions/s0a.parquet",)
    assert record.config == {
        "seed": 0,
        "dataset": {"uri": "mlflow-artifacts:/1/a/artifacts/test_final"},
    }
    assert record.artifact_uri.startswith(provenance.URI_FORMS)


def test_fetch_gives_no_config_for_a_run_without_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    client = MlflowClient()
    experiment = client.create_experiment("check", str(tmp_path / "artifacts"))
    run_id = client.create_run(experiment).info.run_id
    (record,) = fetch([Run(REAL_TRAIN, 0, None, run_id)], tmp_path / "configs")
    assert record.config is None
    assert record.commit is None
    assert record.files == ()
