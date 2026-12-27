"""HunCRC's shuffled-label check (protocol §9; PR 5 plan §15-§19): the verdict.

The real 5-fold model against 19 shuffled-label 5-fold CVs (seeds 0..18) and
at least 50 untrained heads, all on the validation folds of the train split:

- A: the shuffled CVs' tile AUROC on the TRUE labels against the heads' on the
  same tiles (``untrained_heads_test``);
- B(i): the tile AUROC, the real model on the true labels and each shuffled CV
  on its OWN shuffled labels (``permutation_test``);
- B(ii): the median per-slide AUROC, dysplasia against ``normal`` tiles on the
  positive slides of all folds, on the TRUE labels, real and each CV.

HunCRC passes only if A and B(i) and B(ii) pass. With n = 19 the real model
must beat all 19 shuffled CVs: p = (k + 1) / 20 <= 0.05 only at k = 0.

Before anything is computed, in this order: ``check_runs`` (the split, then
each run's metadata, resolved config and artifact list), the folds of the
slide table, ``check_files``, and the rows of every result file against the
tiles of its slide, so an incomplete prediction is refused. Each training's
labels are then checked by its own validation: the stage's AUROC and AUPRC of
the predictions on the labels the training validated on (its shuffled
labels, or the true ones) must lie within ``tolerance`` of the
``validation/AUROC`` and ``validation/AUPRC`` it logged at the epoch of its
saved checkpoint. Any failure raises and the run ends FAILED, with no table.
"""

import hashlib
import re
import tempfile
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import hydra
import mlflow
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from mlflow import MlflowClient
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.data.datasets import SlidesTilesLoader
from rationai.mlkit.lightning.loggers import MLFlowLogger
from sklearn.metrics import average_precision_score, roc_auc_score

from ml._mlflow_compat import apply_mlflow_compat_patch
from ml.data.datasets.embeddings import label_tile_table, shuffle_slide_labels
from ml.data.datasets.labels import NEGATIVE, POSITIVE, excluded_slide_names
from ml.environment import environment
from postprocessing.metrics import slide_classes
from postprocessing.permutation_stats import (
    N_SHUFFLED,
    fold_means,
    overlap_fraction,
    permutation_test,
    untrained_heads_test,
)
from postprocessing.predictions import join_predictions, read_predictions, slide_names
from postprocessing.provenance import (
    ARTIFACTS,
    COMMIT,
    FOLDS,
    HEADS,
    SEEDS,
    SPLIT,
    TRAINING_OF,
    Record,
    Stage,
    check_files,
    check_runs,
)
from postprocessing.tile_sets import NORMAL, normal_sets
from postprocessing.within_slide import median_auroc, slide_aurocs
from preprocessing.mlflow_status import fail_run_on_error


#: ModelCheckpoint's default name: the epoch and the global step at saving
CHECKPOINT = re.compile(r"checkpoints/epoch=(\d+)-step=(\d+)/checkpoint\.ckpt")
AUROC, AUPRC = "validation/AUROC", "validation/AUPRC"
#: tables written without their index
UNINDEXED = ("agreement", "inputs", "provenance/runs", "real/slide_median")
NOTES = {
    "verdict": "HunCRC passes only if A and B(i) and B(ii) pass.",
    "n": f"With n = {N_SHUFFLED} shuffled CVs, p = (k + 1) / {N_SHUFFLED + 1} <= 0.05"
    f" only at k = 0: the real model must beat all {N_SHUFFLED}; a tie counts"
    " against it.",
    "labels": "B(i) scores each shuffled CV on its own shuffled labels; A and B(ii)"
    " score every run on the true labels.",
    "test_A": "Two-sided Mann-Whitney, asymptotic with continuity correction; the"
    " 5 and 95 % points of the heads are numpy's linear ones, the interval"
    " includes its ends.",
}


def _auroc_auprc(labels: pd.Series, scores: pd.Series) -> tuple[float, float]:
    """AUROC and AUPRC of the tiles labelled 1 or 0; NaN without both classes."""
    labelled = labels.isin([POSITIVE, NEGATIVE]).to_numpy()
    target = labels.to_numpy()[labelled] == POSITIVE
    score = scores.to_numpy()[labelled]
    if target.all() or not target.any():
        return np.nan, np.nan
    return float(roc_auc_score(target, score)), float(
        average_precision_score(target, score)
    )


def logged_validation(client: MlflowClient, record: Record) -> dict[str, float]:
    """``validation/AUROC`` and ``/AUPRC`` of a training at its checkpoint's epoch.

    The checkpoint is ``checkpoints/epoch=E-step=S/``. Lightning logs epoch
    E's validation metrics with an ``epoch`` metric at step S - 1, before the
    last batch's step is counted, so they are found by that epoch, never by
    S and never as the run's last value. E must be the first epoch with the
    highest ``validation/AUPRC``, as ``ModelCheckpoint(mode="max")`` keeps it.

    Raises:
        ValueError: Naming the run, if any of that does not hold.
    """
    found = [match for f in record.files if (match := CHECKPOINT.fullmatch(f))]
    if len(found) != 1:
        raise ValueError(
            f"{record.run}: one checkpoints/epoch=<E>-step=<S>/ expected,"
            f" files {list(record.files)}"
        )
    epoch = int(found[0].group(1))
    epochs: dict[int, set[float]] = {}
    for metric in client.get_metric_history(record.run.run_id, "epoch"):
        epochs.setdefault(metric.step, set()).add(metric.value)
    values: dict[str, dict[int, float]] = {}
    for key in (AUROC, AUPRC):
        rows = []
        for metric in client.get_metric_history(record.run.run_id, key):
            at = epochs.get(metric.step, set())
            if len(at) != 1:
                raise ValueError(
                    f"{record.run}: {key} at step {metric.step} has epoch {sorted(at)}"
                )
            rows.append((int(next(iter(at))), metric.value))
        counts = Counter(e for e, _ in rows)
        if max(counts.values(), default=0) > 1 or counts[epoch] != 1:
            raise ValueError(
                f"{record.run}: {key} needs one value per epoch and one at the"
                f" checkpoint's epoch {epoch}, got {sorted(rows)}"
            )
        values[key] = dict(rows)
    best = min(e for e, v in values[AUPRC].items() if v == max(values[AUPRC].values()))
    if best != epoch:
        raise ValueError(
            f"{record.run}: the checkpoint is of epoch {epoch}, the first highest"
            f" {AUPRC} of epoch {best}"
        )
    return {
        "epoch": epoch,
        "auroc": values[AUROC][epoch],
        "auprc": values[AUPRC][epoch],
    }


def _download(record: Record, directory: Path) -> tuple[Path, list[dict[str, Any]]]:
    """The run's result files, downloaded, and the sha256 of every one."""
    local = Path(
        mlflow.artifacts.download_artifacts(
            run_id=record.run.run_id,
            artifact_path=ARTIFACTS[record.run.kind],
            dst_path=str(directory / record.run.run_id),
        )
    )
    inputs = [
        {
            "run_id": record.run.run_id,
            "file": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        for path in sorted(local.glob("*.parquet"))
    ]
    return local, inputs


def check_counts(
    record: Record, directory: Path, tiles_per_slide: Mapping[str, int]
) -> list[str]:
    """Every file of the run has as many rows as its slide has tiles."""
    return [
        f"{record.run}: slide {path.stem} has {rows} rows,"
        f" {tiles_per_slide.get(path.stem, 0)} tiles"
        for path in sorted(directory.glob("*.parquet"))
        if (rows := pq.ParquetFile(path).metadata.num_rows)
        != tiles_per_slide.get(path.stem, 0)
    ]


def check_inputs(
    records: list[Record], tiles: pd.DataFrame, slides: pd.DataFrame, directory: Path
) -> tuple[dict[str, Path], list[dict[str, Any]]]:
    """The folds of the slide table, ``check_files``, then the rows of every file.

    ``tiles`` holds ``slide`` and ``fold`` of every tile. Returns the local
    directory of every run's result files and the sha256 of every file.

    Raises:
        ValueError: Naming the folds, or the runs and their slides.
    """
    if set(slides["fold"]) != set(FOLDS):
        raise ValueError(
            f"folds {list(FOLDS)} expected, the slide table has"
            f" {sorted(set(slides['fold']))}"
        )
    fold_of = tiles.groupby("slide")["fold"].first()
    check_files(records, {f: list(fold_of.index[fold_of == f]) for f in FOLDS})
    per_slide = tiles.groupby("slide").size().to_dict()
    downloaded, inputs, problems = {}, [], []
    for record in records:
        if record.run.kind not in TRAINING_OF.values():
            downloaded[record.run.run_id], files = _download(record, directory)
            inputs += files
            problems += check_counts(record, downloaded[record.run.run_id], per_slide)
    if problems:
        raise ValueError("incomplete result files:\n" + "\n".join(problems))
    return downloaded, inputs


def read_heads(record: Record, directory: Path, n_heads: int) -> pd.DataFrame:
    """The head files as slide, x, y, head_0..head_<n - 1>; other columns refused."""
    columns = {"x", "y", *(f"head_{k}" for k in range(n_heads))}
    frames = []
    for path in sorted(directory.glob("*.parquet")):
        frame = pd.read_parquet(path)
        if set(frame.columns) != columns:
            raise ValueError(
                f"{record.run}: {path.name} has columns {list(frame.columns)},"
                f" not x, y, head_0..head_{n_heads - 1}"
            )
        frames.append(frame.assign(slide=path.stem))
    return pd.concat(frames, ignore_index=True)


def agreement(
    record: Record,
    logged: Mapping[str, float],
    labels: pd.Series,
    scores: pd.Series,
    tolerance: float,
) -> dict[str, Any]:
    """The stage's AUROC and AUPRC against the training's, or an error naming it."""
    auroc, auprc = _auroc_auprc(labels, scores)
    if not (
        abs(auroc - logged["auroc"]) <= tolerance
        and abs(auprc - logged["auprc"]) <= tolerance
    ):
        raise ValueError(
            f"{record.run}: the labels of shuffle seed {record.run.seed}, fold"
            f" {record.run.fold} do not give its validation at epoch"
            f" {logged['epoch']}: AUROC {auroc} vs {logged['auroc']}, AUPRC {auprc}"
            f" vs {logged['auprc']} (tolerance {tolerance})"
        )
    return {
        "run_id": record.run.run_id,
        "kind": record.run.kind,
        "seed": record.run.seed,
        "fold": record.run.fold,
        "epoch": logged["epoch"],
        "logged_auroc": logged["auroc"],
        "auroc": auroc,
        "logged_auprc": logged["auprc"],
        "auprc": auprc,
    }


def verdict(
    real_tile: float, real_slide: float, per_cv: pd.DataFrame, heads: pd.Series
) -> pd.DataFrame:
    """Tests A, B(i), B(ii) and the verdict "A and B(i) and B(ii)", one row each.

    ``value`` is the shuffled CVs' median for A and the real model's value for B.
    """
    a = untrained_heads_test(per_cv["tile_auroc_true_labels"].tolist(), heads.tolist())
    tile = permutation_test(real_tile, per_cv["tile_auroc_own_labels"].tolist())
    slide = permutation_test(real_slide, per_cv["auroc_slide_median"].tolist())
    rows: dict[str, dict[str, Any]] = {
        "A": {"value": a.median, "p": a.p, "low": a.low, "high": a.high}
        | {"inside": a.inside, "passed": a.passed},
        "B_tile_auroc": {"value": tile.real, "k": tile.k, "p": tile.p}
        | {"passed": tile.passed},
        "B_slide_median_auroc": {"value": slide.real, "k": slide.k, "p": slide.p}
        | {"passed": slide.passed},
    }
    rows["passed"] = {"passed": a.passed and tile.passed and slide.passed}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("test")


@with_cli_args(["+postprocessing=shuffled_labels"])
@hydra.main(config_path="../configs", config_name="postprocessing", version_base=None)
@fail_run_on_error  # a run that raises ends FAILED, not FINISHED by MLflow's exit hook
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    apply_mlflow_compat_patch()
    logger.log_hyperparams(environment())
    client = MlflowClient()
    runs = OmegaConf.load(config.runs)
    run_id = str(logger.run_id)
    stage = Stage(
        run_id,
        client.get_run(run_id).data.tags.get(COMMIT),
        OmegaConf.to_container(config.labels, resolve=True),  # type: ignore[arg-type]
        OmegaConf.to_container(config.dataset, resolve=True),  # type: ignore[arg-type]
        config.embedding_model,
    )
    with tempfile.TemporaryDirectory() as tmp_name:
        tmp = Path(tmp_name)
        records, provenance, notes = check_runs(
            runs.real, runs.shuffled, runs.heads, stage, tmp / "configs"
        )
        tables, metrics = _compute(config, client, records, tmp)
        tables["provenance/runs"] = provenance
        tables["notes"] = pd.DataFrame(
            {"note": NOTES | {f"provenance_{i}": n for i, n in enumerate(notes)}}
        )
        out = tmp / "shuffled_labels"
        for name, table in tables.items():
            path = out / f"{name}.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            table.to_csv(path, index=name not in UNINDEXED)
        OmegaConf.save(runs, out / "runs.yaml")
        logger.log_artifacts(str(out), "shuffled_labels")
    own = provenance[provenance["kind"] == "stage"].iloc[0]
    logger.log_hyperparams(
        {
            "label_config_sha256": own["labels_sha256"],
            "dataset_sha256": own["dataset_sha256"],
        }
    )
    logger.log_metrics(metrics)


def _compute(
    config: DictConfig, client: MlflowClient, records: list[Record], tmp: Path
) -> tuple[dict[str, pd.DataFrame], dict[str, float]]:
    """The checks on the tile table and the files, then the tests and their tables."""
    slides, tiles = SlidesTilesLoader.load_slides_and_tiles(
        [],
        [config.uri],
        {"path": "parquet", "split": SPLIT, "cache_dir": config.cache_dir},
    )
    labels = hydra.utils.instantiate(config.labels)
    tiles = label_tile_table(SPLIT, tiles, slides, labels)
    tiles = tiles.select_columns(
        ["slide_id", "x", "y", "label", "reason", config.normal]
    ).to_pandas()
    slides = slides.to_pandas()
    tiles["slide"] = tiles["slide_id"].map(slide_names(slides))
    tiles["fold"] = tiles["slide_id"].map(slides.set_index("id")["fold"])
    tiles[NORMAL] = normal_sets(tiles, config.normal, {})[NORMAL]
    downloaded, inputs = check_inputs(records, tiles, slides, tmp / "results")

    classes = slide_classes(
        tiles,
        slides,
        labels.negative.categories,
        excluded_slide_names(slides, labels.exclude),
    )
    own: dict[int | None, pd.Series] = {None: tiles["label"]}
    overlap = {}
    for s in SEEDS:
        shuffled = shuffle_slide_labels(
            tiles[["slide_id", "x", "y", "label"]], slides[["id", "path", "fold"]], s
        )
        own[s], overlap[s] = shuffled["label"], overlap_fraction(tiles, shuffled)

    by_key = {(r.run.kind, r.run.seed, r.run.fold): r for r in records}
    Key = tuple[int | None, int]  # (seed, fold); seed None is the real model
    rows: dict[Key, dict[str, Any]] = {}
    slide_tables: dict[Key, pd.DataFrame] = {}
    agreed: list[dict[str, Any]] = []
    heads: dict[int, list[float]] = {}
    columns = ["slide_id", "x", "y", "label", "own", NORMAL]
    for (kind, seed, fold), record in by_key.items():
        if kind in TRAINING_OF.values():
            continue
        fold_tiles = tiles[tiles["fold"] == fold].assign(own=own[seed])[columns]
        local = downloaded[record.run.run_id]
        if kind == HEADS:
            n_heads = int((record.config or {})["model"]["n_heads"])
            joined = join_predictions(
                fold_tiles, slides, read_heads(record, local, n_heads)
            )
            heads[fold] = [
                _auroc_auprc(joined["label"], joined[f"head_{k}"])[0]
                for k in range(n_heads)
            ]
            continue
        joined = join_predictions(fold_tiles, slides, read_predictions(local))
        training = by_key[TRAINING_OF[kind], seed, fold]
        logged = logged_validation(client, training)
        agreed.append(
            agreement(
                training, logged, joined["own"], joined["prediction"], config.tolerance
            )
        )
        slide_tables[seed, fold] = slide_aurocs(
            joined, NORMAL, classes, min_tiles=config.min_tiles_per_class
        )
        rows[seed, fold] = {
            "tile_auroc_own_labels": agreed[-1]["auroc"],
            "tile_auroc_true_labels": _auroc_auprc(
                joined["label"], joined["prediction"]
            )[0],
            "n_pos_own_labels": int((joined["own"] == POSITIVE).sum()),
            "n_neg_own_labels": int((joined["own"] == NEGATIVE).sum()),
        }

    real = pd.DataFrame.from_dict(
        {f: rows[None, f] for f in FOLDS}, orient="index"
    ).rename_axis("fold")
    shuffled_folds = pd.DataFrame.from_dict(
        {(s, f): rows[s, f] for s in SEEDS for f in FOLDS}, orient="index"
    ).rename_axis(["seed", "fold"])

    def median(seed: int | None) -> dict[str, float | int]:
        return median_auroc(pd.concat([slide_tables[seed, f] for f in FOLDS]))

    per_cv = pd.DataFrame(
        {
            "tile_auroc_own_labels": fold_means(
                shuffled_folds["tile_auroc_own_labels"].unstack("fold")
            ),
            "tile_auroc_true_labels": fold_means(
                shuffled_folds["tile_auroc_true_labels"].unstack("fold")
            ),
        }
    ).join(pd.DataFrame.from_dict({s: median(s) for s in SEEDS}, orient="index"))
    per_cv["overlap_fraction"] = pd.Series(overlap)
    per_cv = per_cv.rename_axis("seed")
    heads_per_fold = pd.DataFrame(heads)[list(FOLDS)].rename_axis("head")
    per_head = fold_means(heads_per_fold).rename("tile_auroc_true_labels")
    real_tile = float(fold_means(real[["tile_auroc_own_labels"]].T).iloc[0])
    real_slide = median(None)
    table = verdict(real_tile, real_slide["auroc_slide_median"], per_cv, per_head)

    metrics = {}
    for test, row in table.iterrows():
        for key, value in row.dropna().items():
            name = f"{test}/{key}" if test != "passed" else "passed"
            metrics[f"shuffled_labels/{name}"] = float(value)
    tables = {
        "verdict": table,
        "real/per_fold": real,
        "real/slides": pd.concat(
            {f: slide_tables[None, f] for f in FOLDS}, names=["fold", "slide"]
        ),
        "real/slide_median": pd.DataFrame([real_slide]),
        "shuffled/per_fold": shuffled_folds,
        "shuffled/per_cv": per_cv,
        "heads/per_fold": heads_per_fold,
        "heads/per_head": per_head.to_frame(),
        "agreement": pd.DataFrame(agreed),
        "inputs": pd.DataFrame(inputs),
    }
    return tables, metrics


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
