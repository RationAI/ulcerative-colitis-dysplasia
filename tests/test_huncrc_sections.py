"""Negatives on non-neoplastic slides come only from the annotated section."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from ml.data.datasets.labels import HG, LG, LabelConfig, assign_labels
from preprocessing.annotation_coverage import annotated_sections


TABLE = pd.DataFrame(
    {
        "name": ["001", "002", "010"],
        "category": ["adenoma", "negative", "non_neoplastic_lesion"],
        "polyp_type": ["tubular_adenoma", "Not_applicable", "hyperplastic"],
    }
)


CONFIG = LabelConfig(within_slide_negatives=False, exclude_carcinoma=False)


def _tiles(name: str, in_section: list[bool]) -> pd.DataFrame:
    return pd.DataFrame(
        {"name": name, LG: 0.0, HG: 0.0, "annotated_section": in_section}
    )


def test_non_neoplastic_negatives_only_from_annotated_section() -> None:
    out = assign_labels(_tiles("010", [True, False]), TABLE, CONFIG)
    assert out["label"].tolist() == [0, -1]
    assert out["reason"].tolist() == [None, "unannotated_section"]
    assert out["neg_source"].tolist() == ["safe_slide", None]


@pytest.mark.parametrize(
    ("name", "reason"), [("001", "not_safe_slide"), ("010", "unannotated_section")]
)
def test_strict_normal_negatives_only_from_annotated_section(
    name: str, reason: str
) -> None:
    tiles = _tiles(name, [True, True, False]).assign(
        **{LG: [0.5, 0.0, 0.0], "strict_normal": [False, True, True]}
    )
    out = assign_labels(tiles, TABLE, replace(CONFIG, within_slide_negatives=True))
    assert out["label"].tolist() == [1, 0, -1]
    assert out["reason"].tolist() == [None, None, reason]


def test_negative_slide_uses_all_sections() -> None:
    out = assign_labels(_tiles("002", [True, False]), TABLE, CONFIG)
    assert out["label"].tolist() == [0, 0]


def test_unannotated_non_neoplastic_slide_has_no_negatives() -> None:
    sections = annotated_sections([0, 112], [0, 0], [False, False], eps=224)
    out = assign_labels(_tiles("010", sections.tolist()), TABLE, CONFIG)
    assert out["label"].tolist() == [-1, -1]


def test_missing_or_non_bool_section_column_is_rejected() -> None:
    tiles = _tiles("010", [True, False])
    with pytest.raises(KeyError, match="annotated_section"):
        assign_labels(tiles.drop(columns="annotated_section"), TABLE, CONFIG)
    # what a failed left join produces; NaN would otherwise count as True
    tiles["annotated_section"] = pd.Series([True, np.nan], dtype=object)
    with pytest.raises(TypeError, match="annotated_section"):
        assign_labels(tiles, TABLE, CONFIG)


def test_only_the_annotated_piece_is_kept() -> None:
    # two pieces that share x, so a split along x could not separate them
    x, y = [0, 112, 224, 0, 112, 224], [0, 0, 0, 1000, 1000, 1000]
    annotated = [False, True, False, False, False, False]
    sections = annotated_sections(x, y, annotated, eps=224)
    assert sections.tolist() == [True] * 3 + [False] * 3


@pytest.mark.parametrize(("gap", "connected"), [(224, True), (225, False)])
def test_pieces_are_connected_up_to_eps(gap: int, connected: bool) -> None:
    sections = annotated_sections([0, gap], [0, 0], [True, False], eps=224)
    assert sections.tolist() == [True, connected]


def test_unknown_section_rule_is_rejected() -> None:
    with pytest.raises(ValueError, match="all/annotated"):
        replace(CONFIG, negative_sections={"negative": "some"})
