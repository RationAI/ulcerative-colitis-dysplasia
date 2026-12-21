"""HunCRC cohort reader.

One slide per patient (.mrxs, 001-200), so case_id == slide_id. Annotations
are the grid-cell JSONs produced by dataprep/make_huncrc_annotations.py --
one <NNN>.json per slide under config.dataset.annot_path.
"""

import re
from pathlib import Path

import pandas as pd
from omegaconf import DictConfig

from preprocessing.readers.common import add_grades, get_df


def slide_stratum(category: str, grade: str) -> str:
    """Stratification key for the split (IBD-A-46).

    "negative" alone would mix three different kinds of slides: true
    negatives, non-neoplastic lesions, and adenoma/CRC without LG/HG --
    only the first two are safe sources of negative tiles, so they get
    their own strata and the rest falls back to grade.
    """
    if category == "negative":
        return "negative"
    if category == "non_neoplastic_lesion":
        return "non_neoplastic_lesion"
    if grade in ("LG", "HG"):
        return grade
    return "other_positive"


def extract_case_id(stem: str) -> str:
    #: HunCRC has one slide per patient, so case_id == slide_id. The column is
    #: kept rather than dropped so split_dataset.py's group-by-case_id works.
    return stem


def create_dataset(config: DictConfig) -> tuple[pd.DataFrame, list[str]]:
    """Build the dataset for the HunCRC cohort.

    Returns (dataset_df indexed by slide_id with [case_id, slide_path,
    annot_path, grade, n_polygons, category, polyp_type, stratum], missing
    slides) -- same contract as the other readers. Excluded slides are dropped.
    """
    pattern = re.compile(config.dataset.regex_pattern)

    slides_df = get_df(
        Path(config.dataset.slides_path),
        pattern,
        key="slide",
        ext="*.mrxs",
        extract_case_id=extract_case_id,
    )

    #: Tiling looks the annotation JSONs up through this column
    #: (preprocessing/tiling.py add_annot_path); they live one per slide under
    #: config.dataset.annot_path. A slide without its JSON is dropped and
    #: listed as missing, so a wrong annot_path shows up here instead of as
    #: a crash in tiling.
    annot_dir = Path(config.dataset.annot_path)
    missing_slides = [
        slide_id
        for slide_id in slides_df.index
        if not (annot_dir / f"{slide_id}.json").is_file()
    ]
    dataset_df = slides_df.drop(index=missing_slides)

    print(
        f"[create_dataset] {len(dataset_df)} slides, "
        f"{len(missing_slides)} without annotation JSON"
    )

    dataset_df["annot_path"] = dataset_df.index.map(
        lambda slide_id: f"{config.dataset.annot_path}/{slide_id}.json"
    )

    dataset_df = dataset_df[["case_id", "slide_path", "annot_path"]]

    #: Per-slide grade/n_polygons for the split stage (LG/HG are the first
    #: two target_groups in raw.yaml), so the split never parses JSONs.
    lg_class, hg_class = config.dataset.target_groups[:2]
    dataset_df = add_grades(dataset_df, lg_class, hg_class)

    #: Slide categories from the cohort's own slide-level CSV (explicit
    #: columns, no name guessing) and the resulting stratum.
    cats = pd.read_csv(
        Path(config.dataset.data_path) / "slide_level_annotations.csv", dtype=str
    )
    cats["slideID"] = cats["slideID"].str.zfill(3)
    cats = cats.set_index("slideID")
    dataset_df["category"] = dataset_df.index.map(cats["CATEGORY"])
    dataset_df["polyp_type"] = dataset_df.index.map(cats["Polyp type"])
    dataset_df["stratum"] = [
        slide_stratum(category, grade)
        for category, grade in zip(
            dataset_df["category"], dataset_df["grade"], strict=True
        )
    ]

    #: Slides with conflicting labels are left out of every split (IBD-A-46);
    #: the reasons are listed next to excluded_slides in raw.yaml.
    excluded = dataset_df.index.isin(list(config.dataset.excluded_slides))
    print(f"[create_dataset] excluding {sorted(dataset_df.index[excluded])}")
    dataset_df = dataset_df[~excluded]

    return dataset_df, missing_slides
