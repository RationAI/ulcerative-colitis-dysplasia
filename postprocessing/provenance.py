"""Provenance of the runs of HunCRC's shuffled-label check (PR 5 plan §19).

The check uses 5 real trainings and their predict runs, 95 shuffled trainings
(seeds 0..18 x folds 0..4) and their predict runs, and 5 untrained-head runs.
Before anything is computed, every run is checked from what MLflow holds
about it: its status and git commit tag, the config it ran with
(``configs/config-resolved.yaml``, written by ``@autolog``) and the list of
its artifacts. Only that config file is downloaded: no checkpoint, no
prediction, and none of the URIs of the ``dataset`` node (test_final's among
them), which are compared as text.

- every run FINISHED, with its result: one checkpoint for a training, parquet
  files for a predict or head run (``check_files`` matches them to the
  slides of the fold once the stage has the tile table);
- the seeds and folds it was given, the stage's ``labels``, ``dataset`` and
  embedding model, and a predict or head run on its validation fold of the
  train split;
- a shuffled training set up as the real training of its fold, except for
  ``shuffle_seed`` and ``cache_dir`` (``logger``, ``metadata`` and
  ``num_workers`` are outside the compared nodes); a predict run's model as
  its training's; the heads' embedding size, ``min_std`` and head as the
  real training's;
- each predict run on its training's checkpoint, each head run on the real
  training of its fold;
- one git commit for all 95 shuffled trainings. Another commit of the stage
  or of the real trainings is not an error, only a note.

Every problem is listed in one ``ValueError``, each line naming the run and
the key. The stage never repeats or replaces a run (plan §15).
"""

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
from mlflow import MlflowClient
from omegaconf import OmegaConf

from ml.data.splits import check_splits
from postprocessing.permutation_stats import MIN_HEADS, N_SHUFFLED


#: the split every run of the check trained and predicted on
SPLIT = "train"
FOLDS = tuple(range(5))
SEEDS = tuple(range(N_SHUFFLED))
REAL_TRAIN, REAL_PREDICT, HEADS = "real_train", "real_predict", "heads"
SHUFFLED_TRAIN, SHUFFLED_PREDICT = "shuffled_train", "shuffled_predict"
#: the training each predict run must have used
TRAINING_OF = {REAL_PREDICT: REAL_TRAIN, SHUFFLED_PREDICT: SHUFFLED_TRAIN}
#: where each kind of run keeps its result
ARTIFACTS = {
    REAL_TRAIN: "checkpoints",
    SHUFFLED_TRAIN: "checkpoints",
    REAL_PREDICT: "predictions",
    SHUFFLED_PREDICT: "predictions",
    HEADS: "untrained",
}
CONFIG = "configs/config-resolved.yaml"
CHECKPOINT = "checkpoint.ckpt"
COMMIT = "mlflow.source.git.commit"
#: the artifact URI forms whose checkpoint URI is known: a local path, a
#: file URI, and the only scheme the mlkit Trainer downloads. The server's
#: form is not verified (plan §19.8), so any other form is an error.
URI_FORMS = ("/", "file:", "mlflow-artifacts:/")
#: compared between a shuffled training and the real training of its fold
TRAINING = (
    "model",
    "seed",
    "data.batch_size",
    "data.train",
    "data.val",
    "trainer.max_epochs",
    "trainer.callbacks.checkpoint",
)
NOT_COMPARED = frozenset({"shuffle_seed", "cache_dir"})
#: compared between the untrained heads and the real training of their fold
HEADS_MODEL = ("model.in_features", "model.min_std", "model.decode_head")
#: the same in every run as in the stage: run key -> attribute of ``Stage``
SAME = {
    "labels": "labels",
    "dataset": "dataset",
    "data.embedding_model": "embedding_model",
}


class _Missing:
    def __repr__(self) -> str:
        return "<missing>"


MISSING: Any = _Missing()


@dataclass(frozen=True)
class Run:
    kind: str
    fold: int
    seed: int | None
    run_id: str

    def __str__(self) -> str:
        seed = "" if self.seed is None else f" seed {self.seed}"
        return f"{self.kind} fold {self.fold}{seed} ({self.run_id})"


@dataclass(frozen=True)
class Record:
    """What MLflow holds about one run; ``config`` is None without the file."""

    run: Run
    status: str
    artifact_uri: str
    commit: str | None
    config: Mapping[str, Any] | None
    files: tuple[str, ...]  # artifact paths under ARTIFACTS[run.kind]


@dataclass(frozen=True)
class Stage:
    """The stage's own run and config, against which every run is checked."""

    run_id: str
    commit: str | None
    labels: Mapping[str, Any]
    dataset: Mapping[str, Any]
    embedding_model: str


def _keys(found: Iterable[Any], expected: tuple[int, ...], what: str) -> None:
    found = list(found)
    if set(found) != set(expected):
        raise ValueError(
            f"{what}: exactly {list(expected)}, got {sorted(found, key=str)}"
        )


def runs(
    real: Mapping[Any, Mapping[str, str]],
    shuffled: Mapping[Any, Mapping[Any, Mapping[str, str]]],
    heads: Mapping[Any, str],
) -> list[Run]:
    """The runs of the config: ``real`` and ``heads`` by fold, ``shuffled`` by seed and fold.

    Raises:
        ValueError: If a seed or fold is missing or extra, or a run is given twice.
    """
    _keys(real, FOLDS, "real runs, folds")
    _keys(heads, FOLDS, "untrained heads, folds")
    _keys(shuffled, SEEDS, "shuffled runs, seeds")
    found = []
    for fold in FOLDS:
        found += [
            Run(REAL_TRAIN, fold, None, real[fold]["train"]),
            Run(REAL_PREDICT, fold, None, real[fold]["predict"]),
            Run(HEADS, fold, None, heads[fold]),
        ]
    for seed in SEEDS:
        _keys(shuffled[seed], FOLDS, f"shuffled runs of seed {seed}, folds")
        for fold in FOLDS:
            found += [
                Run(SHUFFLED_TRAIN, fold, seed, shuffled[seed][fold]["train"]),
                Run(SHUFFLED_PREDICT, fold, seed, shuffled[seed][fold]["predict"]),
            ]
    twice = [r for r in found if [s.run_id for s in found].count(r.run_id) > 1]
    if twice:
        raise ValueError(f"a run given twice: {', '.join(map(str, twice))}")
    return found


def _files(client: MlflowClient, run_id: str, path: str) -> list[str]:
    files: list[str] = []
    for item in client.list_artifacts(run_id, path):
        files += _files(client, run_id, item.path) if item.is_dir else [item.path]
    return files


def fetch(found: Iterable[Run], directory: Path) -> list[Record]:
    """The ``Record`` of every run; only ``configs/config-resolved.yaml`` is downloaded."""
    client = MlflowClient()
    records = []
    for run in found:
        info = client.get_run(run.run_id)
        config: dict[str, Any] | None = None
        if CONFIG in _files(client, run.run_id, "configs"):
            local = mlflow.artifacts.download_artifacts(
                run_id=run.run_id,
                artifact_path=CONFIG,
                dst_path=str(directory / run.run_id),
            )
            loaded = OmegaConf.to_container(OmegaConf.load(local))
            if isinstance(loaded, dict):
                config = {str(k): v for k, v in loaded.items()}
        records.append(
            Record(
                run=run,
                status=info.info.status,
                artifact_uri=info.info.artifact_uri,
                commit=info.data.tags.get(COMMIT),
                config=config,
                files=tuple(sorted(_files(client, run.run_id, ARTIFACTS[run.kind]))),
            )
        )
    return records


def _get(config: Mapping[str, Any] | None, path: str) -> Any:
    node: Any = config
    for key in path.split("."):
        if not isinstance(node, Mapping) or key not in node:
            return MISSING
        node = node[key]
    return node


def _without(node: Any, keys: frozenset[str]) -> Any:
    if isinstance(node, Mapping):
        return {k: _without(v, keys) for k, v in node.items() if k not in keys}
    return node


def _differences(a: Any, b: Any, path: str) -> list[str]:
    """The keys under ``path`` where ``a`` and ``b`` differ, missing ones too."""
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return [
            key
            for k in sorted(set(a) | set(b), key=str)
            for key in _differences(a.get(k, MISSING), b.get(k, MISSING), f"{path}.{k}")
        ]
    return [] if a == b else [path]


def _checkpoints(record: Record) -> list[str]:
    """The keys of ``checkpoints/<key>/checkpoint.ckpt`` among the run's files."""
    parts = [f.split("/") for f in record.files]
    return sorted(p[1] for p in parts if len(p) == 3 and p[2] == CHECKPOINT)


def _check_run(record: Record, stage: Stage) -> list[str]:
    run, config = record.run, record.config
    problems = []
    if record.status != "FINISHED":
        problems.append(f"{run}: status {record.status}, not FINISHED")
    if run.kind in TRAINING_OF.values():
        if len(_checkpoints(record)) != 1:
            problems.append(
                f"{run}: checkpoints/ holds {_checkpoints(record)}, one checkpoint expected"
            )
    elif not any(f.endswith(".parquet") for f in record.files):
        problems.append(f"{run}: no parquet file under {ARTIFACTS[run.kind]}/")
    if config is None:
        return [*problems, f"{run}: no {CONFIG}"]
    wanted: list[tuple[str, Any]] = [
        ("data.train.shuffle_seed", run.seed),
        ("data.train.val_fold", run.fold),
    ]
    if run.kind not in TRAINING_OF.values():
        wanted += [("data.predict.split", SPLIT), ("data.predict.val_fold", run.fold)]
    problems += [
        f"{run}: {key} is {_get(config, key)!r}, not {value!r}"
        for key, value in wanted
        if _get(config, key) != value
    ]
    for key, attribute in SAME.items():
        own = getattr(stage, attribute)
        problems += [
            f"{run}: {k} differs from the stage's"
            for k in _differences(_get(config, key), own, key)
        ]
    return problems


def _compare(
    record: Record, other: Record, paths: Iterable[str], keys: frozenset[str]
) -> list[str]:
    if record.config is None or other.config is None:
        return []  # reported by _check_run
    return [
        f"{record.run}: {key} differs from {other.run}"
        for path in paths
        for key in _differences(
            _without(_get(record.config, path), keys),
            _without(_get(other.config, path), keys),
            path,
        )
    ]


def _lineage(record: Record, training: Record) -> list[str]:
    if not training.artifact_uri.startswith(URI_FORMS):
        return [
            (
                f"{record.run}: checkpoint not checked, {training.run} has an artifact"
                f" URI of unknown form {training.artifact_uri!r}"
            )
        ]
    own = {
        f"{training.artifact_uri}/checkpoints/{key}/{CHECKPOINT}"
        for key in _checkpoints(training)
    }
    checkpoint = _get(record.config, "checkpoint")
    if checkpoint not in own:
        return [f"{record.run}: checkpoint {checkpoint!r} is not one of {training.run}"]
    return []


def _check_pairs(records: Mapping[tuple[str, int | None, int], Record]) -> list[str]:
    problems = []
    for (kind, seed, fold), record in records.items():
        if kind == SHUFFLED_TRAIN:
            real = records[REAL_TRAIN, None, fold]
            problems += _compare(record, real, TRAINING, NOT_COMPARED)
        elif kind in TRAINING_OF:
            training = records[TRAINING_OF[kind], seed, fold]
            problems += _compare(record, training, ["model"], frozenset())
            problems += _lineage(record, training)
        elif kind == HEADS:
            real = records[REAL_TRAIN, None, fold]
            problems += _compare(record, real, HEADS_MODEL, frozenset({"_partial_"}))
            problems += _lineage(record, real)
    return problems


def _check_heads(records: Iterable[Record]) -> list[str]:
    n_heads = {
        str(r.run): _get(r.config, "model.n_heads")
        for r in records
        if r.run.kind == HEADS and r.config is not None
    }
    problems = [
        f"{run}: model.n_heads is {n!r}, at least {MIN_HEADS} needed"
        for run, n in n_heads.items()
        if not isinstance(n, int) or n < MIN_HEADS
    ]
    if len({repr(n) for n in n_heads.values()}) > 1:
        problems.append(f"model.n_heads differs across the head runs: {n_heads}")
    return problems


def _check_commits(
    records: Iterable[Record], stage: Stage
) -> tuple[list[str], list[str]]:
    """Problems and notes: one commit for every shuffled training (D-e)."""
    records = list(records)
    shuffled = [r for r in records if r.run.kind == SHUFFLED_TRAIN]
    problems = [f"{r.run}: no tag {COMMIT}" for r in shuffled if not r.commit]
    counts = Counter(r.commit for r in shuffled if r.commit)
    if not counts:
        return problems, []
    common = counts.most_common(1)[0][0]
    problems += [
        f"{r.run}: commit {r.commit}, the other shuffled trainings {common}"
        for r in shuffled
        if r.commit and r.commit != common
    ]
    notes = []
    if stage.commit != common:
        notes.append(
            f"the stage runs at commit {stage.commit}, the shuffled trainings at {common}"
        )
    real = sorted({str(r.commit) for r in records if r.run.kind == REAL_TRAIN})
    if real != [common]:
        notes.append(
            f"the real trainings ran at {real}, the shuffled trainings at {common}"
        )
    return problems, notes


def _sha256(node: Any) -> str:
    text = json.dumps(node, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def _table(records: Iterable[Record], stage: Stage) -> pd.DataFrame:
    rows = [
        {
            "run_id": r.run.run_id,
            "kind": r.run.kind,
            "seed": r.run.seed,
            "fold": r.run.fold,
            "status": r.status,
            "commit": r.commit,
            "checkpoint": _get(r.config, "checkpoint"),
            "files": len(r.files),
            "labels_sha256": _sha256(_get(r.config, "labels")),
            "dataset_sha256": _sha256(_get(r.config, "dataset")),
            "embedding_model": _get(r.config, "data.embedding_model"),
        }
        for r in records
    ]
    rows.append(
        {
            "run_id": stage.run_id,
            "kind": "stage",
            "commit": stage.commit,
            "labels_sha256": _sha256(stage.labels),
            "dataset_sha256": _sha256(stage.dataset),
            "embedding_model": stage.embedding_model,
        }
    )
    return pd.DataFrame(rows)


def check_records(
    records: Iterable[Record], stage: Stage
) -> tuple[pd.DataFrame, list[str]]:
    """The ``provenance/runs`` table and the notes, or every problem found.

    Raises:
        ValueError: Listing every problem, each naming its run and key.
    """
    records = list(records)
    by_run = {(r.run.kind, r.run.seed, r.run.fold): r for r in records}
    problems = [p for r in records for p in _check_run(r, stage)]
    problems += _check_pairs(by_run)
    problems += _check_heads(records)
    commits, notes = _check_commits(records, stage)
    problems += commits
    if problems:
        raise ValueError(
            "the runs of the shuffled-label check:\n" + "\n".join(problems)
        )
    return _table(records, stage), notes


def check_files(records: Iterable[Record], slides: Mapping[int, Iterable[str]]) -> None:
    """Every predict and head run has one parquet file per slide of its fold.

    ``slides`` holds, per fold, the names of the slides with tiles.

    Raises:
        ValueError: Naming the run and the missing or extra slides.
    """
    problems = []
    for record in records:
        if record.run.kind in TRAINING_OF.values():
            continue
        found = {Path(f).stem for f in record.files if f.endswith(".parquet")}
        expected = set(slides[record.run.fold])
        if expected - found:
            problems.append(
                f"{record.run}: no file of slides {sorted(expected - found)}"
            )
        if found - expected:
            problems.append(
                f"{record.run}: files of slides not in fold {record.run.fold}:"
                f" {sorted(found - expected)}"
            )
    if problems:
        raise ValueError("the result files:\n" + "\n".join(problems))


def check_runs(
    real: Mapping[Any, Mapping[str, str]],
    shuffled: Mapping[Any, Mapping[Any, Mapping[str, str]]],
    heads: Mapping[Any, str],
    stage: Stage,
    directory: Path,
) -> tuple[list[Record], pd.DataFrame, list[str]]:
    """Check every run of the config; the records, the table and the notes."""
    check_splits([SPLIT])  # before anything is read
    records = fetch(runs(real, shuffled, heads), directory)
    table, notes = check_records(records, stage)
    return records, table, notes
