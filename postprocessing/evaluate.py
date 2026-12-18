"""The evaluation stage: tile, grade and slide metrics of the fold models on one split.

Run: ``python -m postprocessing.evaluate split=<train|test_preliminary>
embedding_model=<model> cache_dir=<dir> predictions='{0: <uri>, ...}'
thresholds='{0: <t>, ...}' thresholds_run=<run id> specificities='[0.9,0.95]'
bootstrap_seed=<seed>`` (``configs/postprocessing/evaluate.yaml``).

``train`` is the out-of-fold evaluation: the predictions of fold model f are
its validation fold. ``test_preliminary`` selects the model: every fold model
predicts the whole split. Nothing is chosen on the evaluated data: the
thresholds (Youden on the validation folds, copied in full from the
thresholds stage), the specificities and the aggregations come from config
(protocol §7, §8).

Everything goes to the ``evaluation/`` artifact as tables. The main result
compares positive with safe slides; excluded and unlabelled slides are in
tables of their own. HG is rare per fold, so on ``train`` the grades are also
pooled across folds, each tile at its own fold's threshold, and only the
pooled grades get a CI. MLflow metrics are a few numbers, each next to what
it must be read against: AUPRC with its prevalence, F1 with its all-dysplasia
baseline, an AUROC with its n. The tile AUROC is named for what it measures,
positives against negatives of safe slides, which is not the clinical task:
IBD-49 found that 0.993 there was a shortcut through the slide type.
"""

import tempfile
from collections.abc import Mapping
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.data.datasets import SlidesTilesLoader
from rationai.mlkit.lightning.loggers import MLFlowLogger

from ml._mlflow_compat import apply_mlflow_compat_patch
from ml.data.datasets.embeddings import label_tile_table
from ml.data.datasets.labels import NEGATIVE, POSITIVE, excluded_slide_names
from ml.data.splits import check_splits
from ml.environment import environment
from postprocessing.aggregations import SCORES, slide_scores
from postprocessing.bootstrap import bootstrap, repeat_slides
from postprocessing.metrics import (
    AVERAGEABLE_PREFIXES,
    fold_summary,
    grade_metrics,
    slide_classes,
    slide_metrics,
    tile_metrics,
    tiles_in_several_grades,
)
from postprocessing.predictions import fetch_predictions, join_predictions, slide_names


#: the splits the stage evaluates; test_final is refused by check_splits first
EVALUATION_SPLITS = ("train", "test_preliminary")
#: the split whose fold models predict their own validation fold
OUT_OF_FOLD = "train"
#: the slide classes resampled by the bootstrap, as B-E
STRATA = ("positive", "safe", "other")


def _check_split(split: str) -> None:
    check_splits([split])
    if split not in EVALUATION_SPLITS:
        raise ValueError(f"the evaluation runs on {EVALUATION_SPLITS}, not on {split}")


def _averageable(metrics: Mapping[str, object]) -> list[str]:
    return [k for k in metrics if k.startswith(AVERAGEABLE_PREFIXES)]


def _per_fold(rows: Mapping[int, pd.DataFrame], level: str) -> pd.DataFrame:
    """Per-fold tables of one row per ``level``, stacked with a fold level."""
    return pd.concat(rows, names=["fold", level])


def _summary(per_fold: pd.DataFrame, level: str) -> pd.DataFrame:
    """``fold_summary`` of every value of ``level`` of a ``_per_fold`` table."""
    return pd.concat(
        {
            key: fold_summary(per_fold.xs(key, level=level))
            for key in per_fold.index.unique(level)
        },
        names=[level],
    )


@with_cli_args(["+postprocessing=evaluate"])
@hydra.main(config_path="../configs", config_name="postprocessing", version_base=None)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    _check_split(config.split)  # before anything is downloaded
    if set(config.thresholds) != set(config.predictions):
        raise ValueError(
            f"one threshold per prediction run: thresholds for {sorted(config.thresholds)},"
            f" runs for {sorted(config.predictions)}"
        )
    apply_mlflow_compat_patch()
    logger.log_hyperparams(environment())
    slides, tiles = SlidesTilesLoader.load_slides_and_tiles(
        [],
        [config.uri],
        {"path": "parquet", "split": "train", "cache_dir": config.cache_dir},
    )
    labels = hydra.utils.instantiate(config.labels)
    grades = {name: list(columns) for name, columns in config.grades.items()}
    coverage = sorted({c for columns in grades.values() for c in columns})
    tiles = label_tile_table(config.split, tiles, slides, labels)
    tiles = tiles.select_columns(
        ["slide_id", "x", "y", "label", "reason", *coverage]
    ).to_pandas()
    slides = slides.to_pandas()
    out_of_fold = config.split == OUT_OF_FOLD
    if out_of_fold and set(config.predictions) != set(slides["fold"]):
        raise ValueError(
            f"one prediction run per fold of {config.split} is needed:"
            f" folds {sorted(set(slides['fold']))}, runs for {sorted(config.predictions)}"
        )
    names = slide_names(slides)
    classes = slide_classes(
        tiles.assign(slide=tiles["slide_id"].map(names)),
        slides,
        labels.negative.categories,
        excluded_slide_names(slides, labels.exclude),
    )
    specificities = list(config.specificities)
    min_coverage = labels.positive.min_coverage

    joined, scores, inputs = {}, {}, []
    with tempfile.TemporaryDirectory() as tmp:
        for fold, uri in config.predictions.items():
            threshold = config.thresholds[fold]
            run_slides = slides[slides["fold"] == fold] if out_of_fold else slides
            predictions, files = fetch_predictions(uri, Path(tmp, str(fold)))
            run_tiles = tiles[tiles["slide_id"].isin(run_slides["id"])]
            joined[fold] = join_predictions(run_tiles, slides, predictions).assign(
                threshold=threshold
            )
            scores[fold] = slide_scores(
                joined[fold],
                slide_names(run_slides),
                threshold,
                include_excluded=config.include_excluded,
            ).assign(slide_class=lambda s: s["slide"].map(classes))
            inputs += [{"fold": fold} | row for row in files]

        def statistic(counts: pd.Series) -> dict[str, float]:
            values: dict[str, list[float]] = {}
            for fold, fold_tiles in joined.items():
                tile = tile_metrics(repeat_slides(fold_tiles, counts), specificities)
                for key in _averageable(tile):
                    values.setdefault(f"tile/{key}", []).append(float(tile[key]))
                slide = slide_metrics(
                    repeat_slides(scores[fold], counts), classes, specificities
                )
                for name in SCORES:
                    for key in _averageable(slide.loc[name].to_dict()):
                        value = float(slide.loc[name, key])
                        values.setdefault(f"slide/{name}/{key}", []).append(value)
            # the CI of the fold mean, as B-E; a NaN fold makes the replicate NaN
            means = {key: float(np.mean(v)) for key, v in values.items()}
            if out_of_fold:
                pooled = grade_metrics(
                    repeat_slides(pd.concat(joined.values()), counts),
                    grades,
                    specificities,
                    min_coverage=min_coverage,
                )
                for grade, row in pooled.iterrows():
                    for key in _averageable(row.to_dict()):
                        means[f"grade_pooled/{grade}/{key}"] = float(row[key])
            return means

        tile_table = pd.DataFrame.from_dict(
            {f: tile_metrics(j, specificities) for f, j in joined.items()},
            orient="index",
        ).rename_axis("fold")
        grade_table = _per_fold(
            {
                f: grade_metrics(j, grades, specificities, min_coverage=min_coverage)
                for f, j in joined.items()
            },
            "grade",
        )
        slide_table = _per_fold(
            {f: slide_metrics(s, classes, specificities) for f, s in scores.items()},
            "aggregation",
        )
        all_scores = pd.concat(scores, names=["fold", "row"]).droplevel("row")
        ci = bootstrap(
            classes[classes.isin(STRATA)],
            statistic,
            n_resamples=config.n_resamples,
            seed=config.bootstrap_seed,
        )
        tables = {
            "tiles/per_fold": tile_table,
            "tiles/summary": fold_summary(tile_table),
            "grades/per_fold": grade_table,
            "grades/summary": _summary(grade_table, "grade"),
            "slides/scores": all_scores,
            "slides/per_fold": slide_table,
            "slides/summary": _summary(slide_table, "aggregation"),
            "excluded/slides": all_scores[all_scores["slide_class"] == "excluded"],
            "unlabelled/slides": all_scores[all_scores["slide_class"] == "unlabelled"],
            "bootstrap": ci,
            "provenance/thresholds": pd.DataFrame(
                {
                    "threshold": dict(config.thresholds),
                    "applied": {
                        f: float(np.asarray(t, dtype=joined[f]["prediction"].dtype))
                        for f, t in config.thresholds.items()
                    },
                    "dtype": {f: str(j["prediction"].dtype) for f, j in joined.items()},
                }
            ).rename_axis("fold"),
            "inputs": pd.DataFrame(inputs),
        }
        if out_of_fold:
            pooled = grade_metrics(
                pd.concat(joined.values()),
                grades,
                specificities,
                min_coverage=min_coverage,
            )
            pooled["n_tiles_in_several_grades"] = tiles_in_several_grades(
                pd.concat(joined.values()), coverage, min_coverage=min_coverage
            )
            tables["grades/pooled"] = pooled
        out = Path(tmp, "evaluation")
        for name, table in tables.items():
            path = out / f"{name}.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            table.to_csv(path, index=name != "inputs")
        logger.log_artifacts(str(out), "evaluation")

    main_slides = classes[classes.isin(["positive", "safe"])]
    headline = {
        "tile/auroc_vs_safe_negatives/mean": tile_table["auroc"].mean(),
        "tile/auroc_vs_safe_negatives/ci_low": ci.loc["tile/auroc", "low"],
        "tile/auroc_vs_safe_negatives/ci_high": ci.loc["tile/auroc", "high"],
        "tile/n_pos": int((tiles["label"] == POSITIVE).sum()),
        "tile/n_neg": int((tiles["label"] == NEGATIVE).sum()),
        "slide/n_pos": int((main_slides == "positive").sum()),
        "slide/n_neg": int((main_slides == "safe").sum()),
    }
    for fold, row in tile_table.iterrows():
        for key in ("auprc", "prevalence", "f1", "f1_all_dysplasia"):
            headline[f"tile/{key}/fold_{fold}"] = row[key]
    for name in SCORES:
        aurocs = slide_table.xs(name, level="aggregation")["auroc"]
        headline[f"slide/{name}/auroc/mean"] = aurocs.mean()
        headline[f"slide/{name}/auroc/ci_low"] = ci.loc[f"slide/{name}/auroc", "low"]
        headline[f"slide/{name}/auroc/ci_high"] = ci.loc[f"slide/{name}/auroc", "high"]
    logger.log_metrics({k: float(v) for k, v in headline.items()})


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
