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

The pass conditions come with it (PR 4b): the within-slide metric (§4) for
normal and every strict normal definition in config, none of them primary;
the shortcut test (§5), without a verdict, as its pass limit is open (§13),
with carcinoma against normal tiles of the same slides as its last part (a
fold without a slide with both has no value there, so that CI is NaN);
and the breakdowns by slide category and tissue (§11). The ``notes`` table
says how to read them. Slides of a safe category with dysplasia tiles are
listed on their own: that is a finding, not noise.

``baselines/summary`` holds the model against the constant baselines of §9,
"predict all dysplasia" and the majority class (``constant_baselines``).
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
from postprocessing.breakdowns import (
    ALL_TILES,
    category_groups,
    group_rates,
    positive_on_safe_categories,
    shortcut_groups,
    slide_rates,
)
from postprocessing.metrics import (
    AVERAGEABLE_PREFIXES,
    beats_baselines,
    constant_baselines,
    fold_summary,
    grade_metrics,
    slide_classes,
    slide_metrics,
    tile_metrics,
    tiles_in_several_grades,
)
from postprocessing.predictions import fetch_predictions, join_predictions, slide_names
from postprocessing.tile_sets import (
    NORMAL,
    StrictRule,
    TissueRule,
    normal_rules,
    normal_sets,
    tissue_sets,
)
from postprocessing.within_slide import median_auroc, pooled_metrics, slide_aurocs
from preprocessing.mlflow_status import fail_run_on_error


#: the splits the stage evaluates; test_final is refused by check_splits first
EVALUATION_SPLITS = ("train", "test_preliminary")
#: the split whose fold models predict their own validation fold
OUT_OF_FOLD = "train"
#: the slide classes resampled by the bootstrap: B-E's, and the unlabelled
#: slides, which the carcinoma part of the shortcut test reads
STRATA = ("positive", "safe", "other", "unlabelled")
#: column prefixes of the normal sets and the tissues on the joined tiles
SET, TISSUE = "set:", "tissue:"
#: column of the shortcut test's carcinoma tiles on the joined tiles
CARCINOMA = "shortcut:carcinoma"
#: the shortcut groups whose fraction above the threshold goes to MLflow
SHORTCUT_HEADLINE = (
    "normal_in_positive",
    "normal_in_safe",
    "carcinoma_with_normal",
    "normal_with_carcinoma",
)
#: the §11 tissue of the tiles labelled dysplasia
DYSPLASIA = "dysplasia"
#: how to read the PR 4b tables, written next to them
NOTES = {
    "normal_sets": "Every strict normal set is a subset of normal, so its smaller"
    " n is expected. No definition is the primary one: that decision is open.",
    "shortcut": "No verdict: the pass limit of the shortcut test is open for the"
    " pathologists (protocol §13). In MLflow, n_folds next to a fraction counts the"
    " folds with a value: the mean leaves out a fold without tiles in the group."
    " n_valid counts the bootstrap replicates behind the CI, as in the bootstrap"
    " table: a replicate without a value is left out.",
    "shortcut_carcinoma": "carcinoma_with_normal and normal_with_carcinoma take only"
    " the slides with both, of every class but excluded, so adenoma and CRC slides"
    " without LG/HG (unlabelled) count too. A carcinoma tile is one that one of the"
    " shortcut_carcinoma columns covers fully; a tile both normal and carcinoma is"
    " carcinoma only, and a slide has both only after that. A fold without such a"
    " slide has no value: the MLflow mean is over the other folds (n_folds), and the"
    " CI is NaN, as the bootstrap's mean over the folds is.",
    "breakdowns": "excluded_class takes any coverage > 0 of the classes the labels"
    " exclude, lymphovascular_invasion too; a named tissue takes the tiles one of its"
    " columns covers fully, over whatever area the tiling measured that column on."
    " The aggregate is not the sum of the named rows.",
    "baselines": "Predict all dysplasia and the majority class are both constant:"
    " AUROC 0.5 and AUPRC = the prevalence for either, so beating one there is"
    " beating the other. Only the rows with decides count; F1 and the within-slide"
    " AUROC are reported. An empty beats is a value that cannot be computed, or F1."
    " Beating a constant does not rule out the shortcut through the slide type.",
    "per_slide_median": "A slide enters the median at min_tiles_per_class original"
    " tiles of each class. A slide drawn twice by the bootstrap brings the same"
    " tiles twice, not new ones, so the limit is never counted on drawn tiles.",
}


def _check_split(split: str) -> None:
    check_splits([split])
    if split not in EVALUATION_SPLITS:
        raise ValueError(f"the evaluation runs on {EVALUATION_SPLITS}, not on {split}")


def _averageable(metrics: Mapping[str, object]) -> list[str]:
    return [k for k in metrics if k.startswith(AVERAGEABLE_PREFIXES)]


def _per_fold(rows: Mapping[int, pd.DataFrame], level: str) -> pd.DataFrame:
    """Per-fold tables of one row per ``level``, stacked with a fold level."""
    return pd.concat(rows, names=["fold", level])


def _tissues(joined: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """The §11 tissues of the joined tiles: dysplasia, normal and those of config."""
    configured = joined[[TISSUE + n for n in names]].rename(
        columns=lambda c: c.removeprefix(TISSUE)
    )
    return pd.concat(
        [
            pd.DataFrame(
                {DYSPLASIA: joined["label"] == POSITIVE, NORMAL: joined[SET + NORMAL]}
            ),
            configured,
        ],
        axis=1,
    )


def _with_rule(
    table: pd.DataFrame, level: str, rules: Mapping[str, str]
) -> pd.DataFrame:
    """``table`` with the rule behind each value of ``level`` in a ``rule`` column."""
    return table.assign(rule=table.index.get_level_values(level).map(rules))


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
@fail_run_on_error  # a run that raises ends FAILED, not FINISHED by MLflow's exit hook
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
    strict = {
        name: StrictRule(
            columns=tuple(rule.columns), min=rule.get("min"), max=rule.get("max")
        )
        for name, rule in config.strict_normal.items()
    }
    tissues = {
        name: TissueRule(
            columns=tuple(rule.get("columns", ())), reason=rule.get("reason")
        )
        for name, rule in config.tissues.items()
    }
    carcinoma = TissueRule(columns=tuple(config.shortcut_carcinoma.columns))
    if {DYSPLASIA, NORMAL} & set(tissues):
        raise ValueError(f"a tissue cannot be named {DYSPLASIA!r} or {NORMAL!r}")
    rules = normal_rules(config.normal, strict)
    tissue_rules = (
        {DYSPLASIA: f"label == {POSITIVE}", NORMAL: rules[NORMAL]}
        | {name: str(rule) for name, rule in tissues.items()}
        | {ALL_TILES: "every tile"}
    )
    read = {config.normal, *coverage}
    read |= {c for rule in strict.values() for c in rule.columns}
    read |= {c for rule in tissues.values() for c in rule.columns}
    read |= set(carcinoma.columns)
    tiles = label_tile_table(config.split, tiles, slides, labels)
    tiles = tiles.select_columns(
        ["slide_id", "x", "y", "label", "reason", *sorted(read)]
    ).to_pandas()
    tiles = pd.concat(
        [
            tiles,
            normal_sets(tiles, config.normal, strict).add_prefix(SET),
            tissue_sets(tiles, tissues).add_prefix(TISSUE),
            tissue_sets(tiles, {CARCINOMA: carcinoma}),
        ],
        axis=1,
    )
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
    categories = pd.Series(slides["category"].to_numpy(), index=names.to_numpy())
    positive_on_safe = positive_on_safe_categories(
        tiles["slide_id"].map(names),
        tiles["label"],
        categories,
        labels.negative.categories,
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

        within, aurocs, shortcut, shortcut_slides, breakdown = {}, {}, {}, {}, {}
        for fold, j in joined.items():
            for name in rules:
                aurocs[fold, name] = slide_aurocs(
                    j, SET + name, classes, min_tiles=config.min_tiles_per_class
                )
                within[fold, name] = pooled_metrics(
                    j, SET + name, classes
                ) | median_auroc(aurocs[fold, name])
                normal_groups = shortcut_groups(j, SET + name, CARCINOMA, classes)
                shortcut[fold, name] = group_rates(j, normal_groups)
                shortcut_slides[fold, name] = slide_rates(j, normal_groups)
            groups = category_groups(
                _tissues(j, list(tissues)), j["slide"], classes, categories
            )
            rates = group_rates(j, groups)
            rates.index = pd.MultiIndex.from_tuples(rates.index)
            breakdown[fold] = rates
        all_aurocs = {
            name: pd.concat([aurocs[fold, name] for fold in joined]) for name in rules
        }

        def statistic(counts: pd.Series) -> dict[str, float]:
            values: dict[str, list[float]] = {}
            per_fold: dict[str, float] = {}
            for fold, fold_tiles in joined.items():
                drawn = repeat_slides(fold_tiles, counts)
                tile = tile_metrics(drawn, specificities)
                for key in _averageable(tile):
                    values.setdefault(f"tile/{key}", []).append(float(tile[key]))
                for name in rules:
                    prefix = f"within_slide/{name}"
                    pooled = pooled_metrics(drawn, SET + name, classes)
                    median = median_auroc(aurocs[fold, name], counts)
                    for metrics in (pooled, median):
                        for key in _averageable(metrics):
                            value = float(metrics[key])
                            values.setdefault(f"{prefix}/{key}", []).append(value)
                    # AUPRC is never averaged, so its CI is per fold
                    per_fold[f"{prefix}/fold_{fold}/auprc"] = float(pooled["auprc"])
                    rates = group_rates(
                        drawn, shortcut_groups(drawn, SET + name, CARCINOMA, classes)
                    )
                    for group, row in rates.iterrows():
                        for key in _averageable(row.to_dict()):
                            values.setdefault(
                                f"shortcut/{name}/{group}/{key}", []
                            ).append(float(row[key]))
                slide = slide_metrics(
                    repeat_slides(scores[fold], counts), classes, specificities
                )
                for name in SCORES:
                    for key in _averageable(slide.loc[name].to_dict()):
                        value = float(slide.loc[name, key])
                        values.setdefault(f"slide/{name}/{key}", []).append(value)
            # the CI of the fold mean, as B-E; a NaN fold makes the replicate NaN
            means = {key: float(np.mean(v)) for key, v in values.items()} | per_fold
            if out_of_fold:
                for name, table in all_aurocs.items():
                    median = median_auroc(table, counts)
                    for key in _averageable(median):
                        means[f"within_slide/{name}/all_slides/{key}"] = float(
                            median[key]
                        )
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
        within_table = _with_rule(
            pd.DataFrame(
                list(within.values()),
                index=pd.MultiIndex.from_tuples(within, names=["fold", "definition"]),
            ),
            "definition",
            rules,
        )
        shortcut_table = _with_rule(
            pd.concat(shortcut, names=["fold", "definition", "group"]),
            "definition",
            rules,
        )
        ci = bootstrap(
            classes[classes.isin(STRATA)],
            statistic,
            n_resamples=config.n_resamples,
            seed=config.bootstrap_seed,
        )
        baselines = constant_baselines(
            tile_table,
            ci.loc[["tile/auroc", *(f"within_slide/{name}/auroc" for name in rules)]],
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
            "slides/positive_on_safe_category": positive_on_safe,
            "within_slide/per_fold": within_table,
            "within_slide/summary": _with_rule(
                _summary(within_table.drop(columns="rule"), "definition"),
                "definition",
                rules,
            ),
            "within_slide/slides": pd.concat(aurocs, names=["fold", "definition"]),
            "shortcut/per_fold": shortcut_table,
            "shortcut/slides": _with_rule(
                pd.concat(
                    shortcut_slides, names=["fold", "definition", "group", "slide"]
                ),
                "definition",
                rules,
            ),
            "breakdowns/per_fold": _with_rule(
                pd.concat(breakdown, names=["fold", "category", "tissue"]),
                "tissue",
                tissue_rules,
            ),
            "notes": pd.Series(NOTES, name="note").rename_axis("topic").to_frame(),
            "bootstrap": ci,
            "baselines/summary": baselines,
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
            tables["within_slide/all_slides"] = pd.DataFrame.from_dict(
                {
                    name: median_auroc(table) | {"rule": rules[name]}
                    for name, table in all_aurocs.items()
                },
                orient="index",
            ).rename_axis("definition")
        out = Path(tmp, "evaluation")
        for name, table in tables.items():
            path = out / f"{name}.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            table.to_csv(path, index=name not in ("inputs", "baselines/summary"))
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
    for name in rules:
        prefix = f"within_slide/{name}"
        rows = within_table.xs(name, level="definition")
        for key in ("auroc", "auroc_slide_median", "specificity_at_threshold"):
            headline[f"{prefix}/{key}/mean"] = rows[key].mean()
            headline[f"{prefix}/{key}/ci_low"] = ci.loc[f"{prefix}/{key}", "low"]
            headline[f"{prefix}/{key}/ci_high"] = ci.loc[f"{prefix}/{key}", "high"]
        for fold, row in rows.iterrows():
            for key in ("auprc", "prevalence", "n_slides", "n_pos", "n_neg"):
                headline[f"{prefix}/{key}/fold_{fold}"] = row[key]
        for group in SHORTCUT_HEADLINE:
            key = f"shortcut/{name}/{group}/fraction_above_threshold"
            fractions = shortcut_table.xs((name, group), level=("definition", "group"))
            headline[f"{key}/mean"] = fractions["fraction_above_threshold"].mean()
            headline[f"{key}/ci_low"] = ci.loc[key, "low"]
            headline[f"{key}/ci_high"] = ci.loc[key, "high"]
            headline[f"{key}/n_folds"] = fractions["fraction_above_threshold"].count()
            headline[f"{key}/n_valid"] = ci.loc[key, "n_valid"]
    headline["slide/n_positive_on_safe_category"] = len(positive_on_safe)
    headline |= {
        f"baselines/{key}": value for key, value in beats_baselines(baselines).items()
    }
    logger.log_metrics({k: float(v) for k, v in headline.items()})


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
