"""Split dataset.csv into train / test_preliminary / test_final, stratified.

All inputs come from dataset.csv (written by the cohort readers): per-slide
grade / n_polygons, and for HunCRC also category and stratum. The split
never parses annotation JSONs or reads slide-level CSVs from the share.

Stratification uses config.stratify_column ("grade" for IKEM, "stratum" for
HunCRC) and groups are cases (case_id; for HunCRC case_id == slide_id). The
case label is the highest stratum among the case's slides (IKEM has several
slides per case).

The train/test draw is a two-step ratiopath.model_selection.train_test_split
over the case table (train vs test, then test -> test_preliminary /
test_final), the same pattern as the Nancy project. keep_test_sets mode
(config.keep_test_sets non-empty) keeps those test sets verbatim and only
redraws the folds inside train.

Folds are StratifiedGroupKFold over the train cases, and every fold must
contain HG in its validation part -- the run fails otherwise. A per-split /
per-fold summary (slides, cases, grade/stratum/category counts, annotation
cells) is logged as split_summary.csv.
"""

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import hydra
import pandas as pd
from mlflow.artifacts import download_artifacts
from omegaconf import DictConfig
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from ratiopath.model_selection import train_test_split
from sklearn.model_selection import StratifiedGroupKFold


GROUP_COLUMN = "case_id"
GRADES = ("negative", "LG", "HG")
SPLIT_NAMES = ("train", "test_preliminary", "test_final")


def read_split_csv(uri: str) -> pd.DataFrame:
    """Read a dataset/split CSV keeping zero-padded slide ids as strings."""
    return pd.read_csv(download_artifacts(uri), dtype={"slide_id": str, "case_id": str})


def case_labels(dataset: pd.DataFrame, column: str, order: list[str]) -> pd.Series:
    """Highest stratum per case (max over the case's slides, ranked by order)."""
    rank = {stratum: i for i, stratum in enumerate(order)}
    return dataset.groupby(GROUP_COLUMN)[column].agg(
        lambda values: max(values, key=rank.__getitem__)
    )


def stratified_group_split(
    dataset: pd.DataFrame,
    column: str,
    order: list[str],
    ratios: dict[str, float],
    random_state: int,
) -> dict[str, pd.DataFrame]:
    """Assign every case to train/test_preliminary/test_final.

    Two-step ratiopath split over the case table (Nancy pattern): first
    train vs test, then test into test_preliminary / test_final, both
    stratified on the case label. Ratios apply to cases, not rows.
    """
    labels = case_labels(dataset, column, order)
    cases = labels.index.to_numpy()
    labels_values = labels.to_numpy()

    test_ratio = ratios["test_preliminary"] + ratios["test_final"]
    train_cases, test_cases = train_test_split(
        cases, test_size=test_ratio, random_state=random_state, stratify=labels_values
    )
    test_labels = pd.Series(labels_values, index=cases).loc[test_cases].to_numpy()
    prelim_cases, final_cases = train_test_split(
        test_cases,
        test_size=ratios["test_final"] / test_ratio,
        random_state=random_state,
        stratify=test_labels,
    )

    return {
        "train": dataset[dataset[GROUP_COLUMN].isin(train_cases)],
        "test_preliminary": dataset[dataset[GROUP_COLUMN].isin(prelim_cases)],
        "test_final": dataset[dataset[GROUP_COLUMN].isin(final_cases)],
    }


def add_folds(
    train: pd.DataFrame, column: str, n_folds: int, random_state: int
) -> pd.DataFrame:
    train = train.copy()
    splitter = StratifiedGroupKFold(
        n_splits=n_folds, shuffle=True, random_state=random_state
    )

    train["fold"] = -1
    for fold, (_, val_idx) in enumerate(
        splitter.split(train, train[column], train[GROUP_COLUMN])
    ):
        train.loc[train.iloc[val_idx].index, "fold"] = fold

    for fold in range(n_folds):
        if not (train.loc[train["fold"] == fold, "grade"] == "HG").any():
            raise ValueError(f"fold {fold} has no HG validation slides")

    return train


def load_kept(kept_uris: DictConfig, dataset: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Read the kept test sets verbatim, topping up newer columns.

    Columns the new dataset.csv carries but the kept sets predate
    (e.g. grade, stratum) are filled in from it.
    """
    kept: dict[str, pd.DataFrame] = {}
    for name, uri in kept_uris.items():
        df = read_split_csv(str(uri))
        missing = [c for c in dataset.columns if c not in df.columns]
        if missing and "slide_id" in df.columns:
            extra = dataset.set_index("slide_id").loc[df["slide_id"].values, missing]
            extra.index = df.index
            df[missing] = extra.values
        kept[str(name)] = df
    return kept


def summarize(df: pd.DataFrame) -> dict[str, Any]:
    grade_counts = df["grade"].value_counts().reindex(GRADES, fill_value=0)
    row: dict[str, Any] = {
        "slides": len(df),
        "cases": df[GROUP_COLUMN].nunique(),
        "negative": int(grade_counts["negative"]),
        "LG": int(grade_counts["LG"]),
        "HG": int(grade_counts["HG"]),
        "annot_cells": int(df["n_polygons"].sum()) if "n_polygons" in df else 0,
    }
    for column in ("stratum", "category"):
        if column in df.columns:
            counts = df[column].value_counts(dropna=False)
            row[f"{column}_counts"] = ", ".join(f"{k}={v}" for k, v in counts.items())
    return row


def main_split(
    config: DictConfig,
) -> dict[str, pd.DataFrame]:
    """Run the split; returns the output split dataframes."""
    dataset = read_split_csv(config.dataset.mlflow_uris.dataset)
    column = config.stratify_column

    if len(config.keep_test_sets):
        kept = load_kept(config.keep_test_sets, dataset)
        kept_groups = set(kept["test_preliminary"][GROUP_COLUMN]) | set(
            kept["test_final"][GROUP_COLUMN]
        )
        pool = dataset[~dataset[GROUP_COLUMN].isin(kept_groups)]
        train = add_folds(pool, column, config.n_folds, config.random_state)
        return {"train": train, **kept}

    ratios = {name: float(config.ratios[name]) for name in SPLIT_NAMES}
    splits = stratified_group_split(
        dataset, column, list(config.stratify_order), ratios, config.random_state
    )
    train = add_folds(splits["train"], column, config.n_folds, config.random_state)
    return {
        "train": train,
        "test_preliminary": splits["test_preliminary"],
        "test_final": splits["test_final"],
    }


def build_summary(outputs: dict[str, pd.DataFrame], n_folds: int) -> pd.DataFrame:
    rows = {name: summarize(df) for name, df in outputs.items()}
    for fold in range(n_folds):
        val = outputs["train"].loc[outputs["train"]["fold"] == fold]
        rows[f"fold_{fold}_val"] = summarize(val)
    return pd.DataFrame(rows).T


@with_cli_args(["+preprocessing=split_dataset"])
@hydra.main(config_path="../configs", config_name="preprocessing", version_base=None)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    outputs = main_split(config)
    summary = build_summary(outputs, config.n_folds)

    with TemporaryDirectory() as tmpdir:
        for name, df in outputs.items():
            output_path = Path(tmpdir) / f"{name}.csv"
            df.to_csv(output_path, index=False)
            logger.log_artifact(str(output_path))

        summary_path = Path(tmpdir) / "split_summary.csv"
        summary.to_csv(summary_path)
        logger.log_artifact(str(summary_path))

        print(summary.T.to_string())


if __name__ == "__main__":
    main()
