"""Split dataset.csv into train / test_preliminary / test_final, stratified.

Groups are cases (case_id; for HunCRC case_id == slide_id) and the
stratification key is the highest dysplasia grade in the case
(negative / LG / HG). The grade of a slide comes from its annotation JSON
(dataset.csv annot_path column): HG if it carries the hg class, LG if it
carries the lg class, negative otherwise -- same polygon matching rules as
preprocessing/tiling.py.

Two modes, selected by config.keep_test_sets:
  * empty   -> the whole train/test split is (re)drawn, stratified
  * filled  -> those test sets are kept verbatim (their groups are removed
               from the pool) and only the folds inside train are redrawn

Folds are StratifiedGroupKFold over the train cases, and every fold must
contain HG in its validation part -- the run fails otherwise. A per-split /
per-fold summary (slides, cases, grade counts, annotation cells) is logged
as split_summary.csv.
"""

import re
from pathlib import Path
from tempfile import TemporaryDirectory

import hydra
import numpy as np
import pandas as pd
from mlflow.artifacts import download_artifacts
from omegaconf import DictConfig
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from ratiopath.parsers import EMPAIAParser
from sklearn.model_selection import StratifiedGroupKFold

GROUP_COLUMN = "case_id"
GRADES = ("negative", "LG", "HG")
GRADE_ORDER = {grade: rank for rank, grade in enumerate(GRADES)}
SPLIT_NAMES = ("train", "test_preliminary", "test_final")


def read_split_csv(uri: str) -> pd.DataFrame:
    """Read a dataset/split CSV keeping zero-padded slide ids as strings.

    pd.read_csv re-parses "001" -> 1 (int), which silently breaks every
    join against the string stems (same bug family as the qc-index zfill in
    preprocessing/tiling.py). zfill(3) repairs ids that were already
    written without padding; it is a no-op for IBD (non-numeric stems).
    """
    df = pd.read_csv(download_artifacts(uri), dtype={"slide_id": str, "case_id": str})
    for col in ("slide_id", "case_id"):
        if col in df.columns:
            df[col] = df[col].str.zfill(3)
    return df


def slide_grade(
    annot_path: str, lg_class: str, hg_class: str
) -> tuple[str, int]:
    """(grade, n_polygons) for one slide's annotation JSON.

    HG > LG > negative, by which classes the JSON carries. Polygon
    filtering matches tiling: empty and zero-area polygons do not count,
    so the grade agrees with what tiling will label.
    """
    if annot_path == "NEGATIVE":
        return "negative", 0

    parser = EMPAIAParser(annot_path)
    n_polygons = sum(
        1 for item in parser.annotations["items"] if item["type"] == "polygon"
    )

    def present(cls: str) -> bool:
        return any(
            (not p.is_empty) and p.area > 0
            for p in parser.get_polygons(name=rf"^{re.escape(cls)}$")
        )

    if present(hg_class):
        return "HG", n_polygons
    if present(lg_class):
        return "LG", n_polygons
    return "negative", n_polygons


def add_grades(
    dataset: pd.DataFrame, lg_class: str, hg_class: str
) -> pd.DataFrame:
    dataset = dataset.copy()
    results = [slide_grade(p, lg_class, hg_class) for p in dataset["annot_path"]]
    dataset["grade"] = [grade for grade, _ in results]
    dataset["n_polygons"] = [count for _, count in results]
    return dataset


def group_grades(dataset: pd.DataFrame) -> pd.Series:
    """Highest grade per case (max over the case's slides)."""
    return dataset.groupby(GROUP_COLUMN)["grade"].agg(
        lambda grades: max(grades, key=GRADE_ORDER.get)
    )


def stratified_group_split(
    dataset: pd.DataFrame, ratios: dict[str, float], random_state: int
) -> dict[str, pd.DataFrame]:
    """Assign every case to train/test_preliminary/test_final.

    Greedy and deterministic (seeded): cases are processed highest-grade
    first so the scarce classes are placed first, and each case goes to the
    split furthest below its proportional share of that grade. Ratios apply
    to cases (groups), not rows.
    """
    grades = group_grades(dataset)
    total = {grade: int((grades == grade).sum()) for grade in GRADES}
    counts = {name: {grade: 0 for grade in GRADES} for name in ratios}
    by_split: dict[str, list[str]] = {name: [] for name in ratios}
    rng = np.random.default_rng(random_state)

    for grade in sorted(GRADES, key=GRADE_ORDER.get, reverse=True):
        groups = sorted(grades[grades == grade].index.tolist())
        for i in rng.permutation(len(groups)):
            group = groups[i]
            best = max(
                ratios,
                key=lambda name: ratios[name]
                - counts[name][grade] / max(1, total[grade]),
            )
            by_split[best].append(group)
            counts[best][grade] += 1

    return {
        name: dataset[dataset[GROUP_COLUMN].isin(groups)]
        for name, groups in by_split.items()
    }


def add_folds(
    train: pd.DataFrame, n_folds: int, random_state: int
) -> pd.DataFrame:
    train = train.copy()
    splitter = StratifiedGroupKFold(
        n_splits=n_folds, shuffle=True, random_state=random_state
    )

    train["fold"] = -1
    for fold, (_, val_idx) in enumerate(
        splitter.split(train, train["grade"], train[GROUP_COLUMN])
    ):
        train.loc[train.iloc[val_idx].index, "fold"] = fold

    for fold in range(n_folds):
        if not (train.loc[train["fold"] == fold, "grade"] == "HG").any():
            raise ValueError(f"fold {fold} has no HG validation slides")

    return train


def load_kept(
    kept_uris: DictConfig, dataset: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    """Read the kept test sets verbatim, topping up columns the new
    dataset.csv carries but they predate (e.g. annot_path, grade)."""
    kept = {}
    for name, uri in kept_uris.items():
        df = read_split_csv(str(uri))
        missing = [c for c in dataset.columns if c not in df.columns]
        if missing and "slide_id" in df.columns:
            extra = dataset.set_index("slide_id").loc[df["slide_id"].values, missing]
            extra.index = df.index
            df[missing] = extra.values
        kept[name] = df
    return kept


def summarize(df: pd.DataFrame, categories: bool) -> dict:
    grade_counts = df["grade"].value_counts().reindex(GRADES, fill_value=0)
    row = {
        "slides": len(df),
        "cases": df[GROUP_COLUMN].nunique(),
        "negative": int(grade_counts["negative"]),
        "LG": int(grade_counts["LG"]),
        "HG": int(grade_counts["HG"]),
        "annot_cells": int(df["n_polygons"].sum()) if "n_polygons" in df else 0,
    }
    if categories and "category" in df.columns:
        cats = df["category"].value_counts(dropna=False)
        row["categories"] = ", ".join(f"{k}={v}" for k, v in cats.items())
    return row


def main_split(
    config: DictConfig,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Run the split; returns (outputs, dataset with grade/category)."""
    dataset = read_split_csv(config.dataset.mlflow_uris.dataset)
    dataset = add_grades(dataset, config.lg_class, config.hg_class)

    categories = bool(config.slide_categories_csv)
    if categories:
        cats = pd.read_csv(config.slide_categories_csv, dtype=str)
        slide_col = next(
            (c for c in cats.columns if str(c).lower() in ("slideid", "slide_id")),
            cats.columns[0],
        )
        cats[slide_col] = cats[slide_col].str.zfill(3)
        dataset["category"] = dataset["slide_id"].map(
            cats.set_index(slide_col)["CATEGORY"]
        )

    if len(config.keep_test_sets):
        kept = load_kept(config.keep_test_sets, dataset)
        kept_groups = set(kept["test_preliminary"][GROUP_COLUMN]) | set(
            kept["test_final"][GROUP_COLUMN]
        )
        pool = dataset[~dataset[GROUP_COLUMN].isin(kept_groups)]
        train = add_folds(pool, config.n_folds, config.random_state)
        outputs = {"train": train, **kept}
    else:
        ratios = {name: float(config.ratios[name]) for name in SPLIT_NAMES}
        splits = stratified_group_split(dataset, ratios, config.random_state)
        train = add_folds(splits["train"], config.n_folds, config.random_state)
        outputs = {
            "train": train,
            "test_preliminary": splits["test_preliminary"],
            "test_final": splits["test_final"],
        }

    return outputs, dataset


def build_summary(outputs: dict[str, pd.DataFrame], n_folds: int, categories: bool) -> pd.DataFrame:
    rows = {name: summarize(df, categories) for name, df in outputs.items()}
    for fold in range(n_folds):
        val = outputs["train"].loc[outputs["train"]["fold"] == fold]
        rows[f"fold_{fold}_val"] = summarize(val, categories)
    return pd.DataFrame(rows).T


@with_cli_args(["+preprocessing=split_dataset"])
@hydra.main(config_path="../configs", config_name="preprocessing", version_base=None)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    outputs, _ = main_split(config)
    summary = build_summary(outputs, config.n_folds, bool(config.slide_categories_csv))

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
