"""Shared helpers for cohort dataset readers."""

import re
from collections.abc import Callable
from pathlib import Path

import pandas as pd
from ratiopath.parsers import EMPAIAParser


def slide_grade(annot_path: str, lg_class: str, hg_class: str) -> tuple[str, int]:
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


def add_grades(dataset: pd.DataFrame, lg_class: str, hg_class: str) -> pd.DataFrame:
    """Add per-slide `grade` and `n_polygons` columns from annotation JSONs.

    Computed here (in the readers, at create_dataset time) so downstream
    stages (split, tiling) just read the columns instead of re-parsing.
    lg/hg come from the first two `target_groups` in each raw config.
    """
    dataset = dataset.copy()
    results = [slide_grade(p, lg_class, hg_class) for p in dataset["annot_path"]]
    dataset["grade"] = [grade for grade, _ in results]
    dataset["n_polygons"] = [count for _, count in results]
    return dataset


def get_df(
    folder_path: Path,
    pattern: re.Pattern[str],
    key: str,
    ext: str,
    extract_case_id: Callable[[str], str],
) -> pd.DataFrame:
    """One row per file under folder_path matching pattern, indexed by slide_id.

    Files not matching the cohort regex are reported and skipped rather than
    failing the run, so a stray file cannot break dataset creation.
    """
    data = []
    skipped = []
    for slide_path in sorted(folder_path.glob(ext)):
        if not pattern.search(slide_path.name):
            skipped.append(slide_path.name)
            continue

        data.append(
            {
                "slide_id": slide_path.stem,
                "case_id": extract_case_id(slide_path.stem),
                f"{key}_path": str(slide_path.absolute()),
            }
        )

    if skipped:
        print(
            f"[create_dataset] {key}: {len(skipped)} {ext} entries under "
            f"{folder_path} did not match {pattern.pattern} and were skipped: "
            f"{', '.join(sorted(skipped)[:10])}"
        )

    df = pd.DataFrame(data)
    if df.empty:
        return pd.DataFrame(columns=["slide_id", "case_id", f"{key}_path"]).set_index(
            "slide_id"
        )
    return df.set_index("slide_id")
