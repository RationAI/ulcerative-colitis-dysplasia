"""HunCRC cohort reader.

One slide per patient (.mrxs, 001-200), so case_id == slide_id. Annotations
are the grid-cell JSONs produced by dataprep/make_huncrc_annotations.py --
one <NNN>.json per slide under config.dataset.annot_path.
"""

import re
from pathlib import Path

import pandas as pd
from omegaconf import DictConfig

from preprocessing.readers.common import get_df


def extract_case_id(stem: str) -> str:
    #: HunCRC has one slide per patient, so case_id == slide_id. The column is
    #: kept rather than dropped so split_dataset.py's group-by-case_id works.
    return stem


def create_dataset(config: DictConfig) -> tuple[pd.DataFrame, list[str]]:
    """Build the dataset for the HunCRC cohort.

    Returns (dataset_df indexed by slide_id with [case_id, slide_path,
    annot_path], missing slides) -- same contract as the other readers.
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

    return dataset_df, missing_slides
