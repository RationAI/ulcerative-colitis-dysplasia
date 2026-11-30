"""Excluded tiles (label -1) never reach training or validation data."""

from collections.abc import Callable

import pandas as pd
import pytest

from ml.data.datasets.labels import (
    HG,
    LG,
    REASONS,
    LabelConfig,
    assign_labels,
    labelled_tiles,
)


TABLE = pd.DataFrame(
    {
        "name": ["001", "002", "010", "043"],
        "category": ["adenoma", "negative", "non_neoplastic_lesion", "adenoma"],
        "polyp_type": "Not_applicable",
    }
)
CONFIG = LabelConfig(
    min_coverage=0.5, within_slide_negatives=True, exclude_carcinoma=True
)


@pytest.fixture
def labelled() -> pd.DataFrame:
    # every rule's outcome, once in fold 0 and once in fold 1
    rows = [
        # slide, LG, strict normal, carcinoma, annotated section
        ("001", 0.5, False, False, True),  # positive
        ("001", 0.1, False, False, True),  # ambiguous
        ("001", 0.0, True, False, True),  # strict normal -> negative
        ("001", 0.0, False, False, False),  # not a safe slide
        ("001", 0.9, False, True, True),  # carcinoma
        ("002", 0.0, False, False, False),  # negative slide -> negative
        ("010", 0.0, False, False, True),  # annotated section -> negative
        ("010", 0.0, False, False, False),  # unannotated section
        ("043", 0.9, False, False, True),  # excluded slide
    ]
    columns = ["name", LG, "strict_normal", "carcinoma", "annotated_section"]
    tiles = pd.DataFrame(rows, columns=columns).assign(**{HG: 0.0})
    tiles = pd.concat([tiles.assign(fold=0), tiles.assign(fold=1)], ignore_index=True)
    return assign_labels(tiles, TABLE, CONFIG)


def test_excluded_tiles_reach_neither_training_nor_validation(
    labelled: pd.DataFrame,
) -> None:
    excluded = labelled.index[labelled["label"] == -1]
    assert set(labelled.loc[excluded, "reason"]) == set(REASONS)  # all rules covered

    data = labelled_tiles(labelled)
    for fold in (0, 1):
        for part in (data[data["fold"] != fold], data[data["fold"] == fold]):
            assert part["label"].tolist() == [1, 0, 0, 0]
            assert not set(part.index) & set(excluded)


@pytest.mark.parametrize(
    "cast",
    [
        lambda label: label.clip(lower=0),  # -1 -> 0, a false negative
        lambda label: label.abs(),  # -1 -> 1, a false positive
        lambda label: label.astype(bool),  # -1 -> True
        lambda label: label.astype("uint8"),  # -1 -> 255
        lambda label: label.where(label >= 0),  # -1 -> NaN
        lambda label: label + 1,  # -1 -> 0 as a third class
    ],
    ids=["clip", "abs", "bool", "uint8", "nan", "shift"],
)
def test_relabelled_excluded_tiles_are_rejected(
    labelled: pd.DataFrame, cast: Callable[[pd.Series], pd.Series]
) -> None:
    with pytest.raises(ValueError, match="label"):
        labelled_tiles(labelled.assign(label=cast(labelled["label"])))


@pytest.mark.parametrize("value", [2, 255, float("nan")])
def test_unknown_label_values_are_rejected(
    labelled: pd.DataFrame, value: float
) -> None:
    # on a positive tile, so the check against ``reason`` cannot catch it
    label = labelled["label"].astype(float).where(labelled["label"] != 1, value)
    with pytest.raises(ValueError, match="must be -1, 0 or 1"):
        labelled_tiles(labelled.assign(label=label))
