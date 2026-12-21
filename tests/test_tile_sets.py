"""Normal, strict normal and the other tissues -- synthetic data only."""

from typing import Any

import numpy as np
import pandas as pd
import pytest

from postprocessing.tile_sets import (
    StrictRule,
    TissueRule,
    normal_rules,
    normal_sets,
    tissue_sets,
)


#: the full-tile columns do not exist yet, so their names are made up here
STRICT = {
    "strict_full_tile": StrictRule(columns=("lg_full", "hg_full"), max=0),
    "strict_distance": StrictRule(columns=("dist_to_lesion_um",), min=500),
}


def _tiles(*rows: dict[str, Any]) -> pd.DataFrame:
    far = {"label": -1, "normal": 1.0, "lg_full": 0.0, "hg_full": 0.0}
    frame = pd.DataFrame([far | {"dist_to_lesion_um": 1000.0} | row for row in rows])
    return frame.set_axis([f"t{i}" for i in range(len(rows))])


def test_the_definitions_disagree_where_they_should() -> None:
    tiles = _tiles(
        {},  # far from the lesion: normal under every definition
        {"dist_to_lesion_um": 300.0},  # near, but no dysplasia in the tile
        {"dist_to_lesion_um": 0.0, "lg_full": 0.1},  # LG in the outer ring
        {"dist_to_lesion_um": 0.0, "hg_full": 0.1},  # HG in the outer ring
        {"normal": 0.5},  # far, but the central half is not all normal
    )
    sets = normal_sets(tiles, "normal", STRICT)
    assert sets.index.equals(tiles.index)
    assert sets.to_dict("list") == {
        "normal": [True, True, True, True, False],
        "strict_full_tile": [True, True, False, False, False],
        "strict_distance": [True, False, False, False, False],
    }


def test_every_strict_set_is_a_subset_of_normal() -> None:
    rng = np.random.default_rng(0)
    n = 500
    tiles = pd.DataFrame(
        {
            "label": -1,
            "normal": rng.choice([0.0, 0.5, 1.0], n),
            "lg_full": rng.choice([0.0, 0.2], n),
            "hg_full": rng.choice([0.0, 0.2], n),
            "dist_to_lesion_um": rng.choice([0.0, 499.0, 500.0, 900.0], n),
        }
    )
    sets = normal_sets(tiles, "normal", STRICT)
    for name in STRICT:
        assert 0 < sets[name].sum() < sets["normal"].sum()
        assert not (sets[name] & ~sets["normal"]).any()


def test_a_tile_exactly_at_the_distance_is_far_enough() -> None:
    tiles = _tiles({"dist_to_lesion_um": 500.0}, {"dist_to_lesion_um": 499.9})
    assert normal_sets(tiles, "normal", STRICT)["strict_distance"].tolist() == [1, 0]


def test_every_column_of_a_rule_must_meet_the_limit() -> None:
    rule = StrictRule(columns=("normal", "dist_to_lesion_um"), min=1)
    tiles = _tiles({}, {"dist_to_lesion_um": 0.0})
    assert normal_sets(tiles, "normal", {"both": rule})["both"].tolist() == [1, 0]


def test_fully_inside_allows_only_the_rounding_of_an_area_ratio() -> None:
    tiles = _tiles({"normal": 1 - 1e-12}, {"normal": 1 - 1e-6})
    assert normal_sets(tiles, "normal", {})["normal"].tolist() == [True, False]


def test_an_infinite_distance_passes_a_min_and_fails_a_max() -> None:
    tiles = _tiles({"dist_to_lesion_um": np.inf})
    near = {"near": StrictRule(columns=("dist_to_lesion_um",), max=500)}
    assert normal_sets(tiles, "normal", STRICT)["strict_distance"].all()
    assert not normal_sets(tiles, "normal", near)["near"].any()


def test_strict_full_tile_can_switch_to_a_full_tile_normal_column() -> None:
    # the other way to write definition (a), in config only
    rule = {"strict_full_tile": StrictRule(columns=("normal_full",), min=0.999999999)}
    tiles = _tiles(
        {"normal_full": 1.0}, {"normal_full": 1 - 1e-12}, {"normal_full": 0.9}
    )
    assert normal_sets(tiles, "normal", rule)["strict_full_tile"].tolist() == [1, 1, 0]
    text = normal_rules("normal", rule)["strict_full_tile"]
    assert text.endswith("normal_full >= 0.999999999")  # not rounded to 1


def test_the_rule_names_the_definition_and_shows_it_narrows_normal() -> None:
    assert normal_rules("normal", STRICT) == {
        "normal": "normal >= 0.999999999",
        "strict_full_tile": "normal >= 0.999999999 and lg_full <= 0 and hg_full <= 0",
        "strict_distance": "normal >= 0.999999999 and dist_to_lesion_um >= 500",
    }
    assert str(TissueRule(reason="excluded_class")) == "reason == 'excluded_class'"
    assert str(TissueRule(columns=("a", "b"))) == "a >= 0.999999999 or b >= 0.999999999"


def test_a_missing_column_or_nan_is_named() -> None:
    tiles = _tiles({}, {})
    with pytest.raises(ValueError, match=r"no column.*hg_full"):
        normal_sets(tiles.drop(columns="hg_full"), "normal", STRICT)
    tiles.loc["t1", "dist_to_lesion_um"] = np.nan
    with pytest.raises(ValueError, match=r"NaN.*dist_to_lesion_um"):
        normal_sets(tiles, "normal", STRICT)
    with pytest.raises(ValueError, match=r"no column.*artifact"):
        tissue_sets(tiles, {"artifact": TissueRule(columns=("artifact",))})
    with pytest.raises(ValueError, match=r"no column.*reason"):
        tissue_sets(tiles, {"carcinoma": TissueRule(reason="excluded_class")})


def test_a_tile_both_normal_and_dysplasia_is_an_error() -> None:
    with pytest.raises(ValueError, match="1 tiles are both normal and dysplasia"):
        normal_sets(_tiles({"label": 1}, {}), "normal", STRICT)


def test_a_rule_needs_a_column_and_a_limit_and_its_own_name() -> None:
    with pytest.raises(ValueError, match="at least one column"):
        StrictRule(columns=(), min=1)
    with pytest.raises(ValueError, match="neither min nor max"):
        StrictRule(columns=("a",))
    with pytest.raises(ValueError, match="cannot be named 'normal'"):
        normal_sets(_tiles({}), "normal", {"normal": STRICT["strict_distance"]})


def test_a_tissue_is_one_class_covering_its_region_fully() -> None:
    tiles = pd.DataFrame(
        {
            "label": [-1, -1, -1, -1, 1],
            "artifact": [1.0, 0.0, 0.5, 0.9, 1.0],
            "resection_edge": [0.0, 1.0, 0.5, 0.0, 0.0],
        },
        index=list("abcde"),
    )
    tissues = {
        "either": TissueRule(columns=("artifact", "resection_edge")),
        "edge": TissueRule(columns=("resection_edge",)),
    }
    sets = tissue_sets(tiles, tissues)
    assert sets.index.equals(tiles.index)
    # c is split between two classes, d only touches one, e is dysplasia
    assert sets["either"].tolist() == [True, True, False, False, False]
    assert sets["edge"].tolist() == [False, True, False, False, False]


def test_carcinoma_is_what_the_labels_excluded_as_a_class() -> None:
    tiles = pd.DataFrame(
        {
            "label": [-1, -1, -1, -1, 0],
            "reason": ["excluded_class", "excluded_slide", "unlabelled", "", ""],
        },
        index=list("abcde"),
    )
    carcinoma = {"carcinoma": TissueRule(reason="excluded_class")}
    # b may hold carcinoma too, but its slide was excluded first (OUTCOMES)
    assert tissue_sets(tiles, carcinoma)["carcinoma"].tolist() == [1, 0, 0, 0, 0]


def test_a_tissue_rule_takes_columns_or_a_known_reason() -> None:
    with pytest.raises(ValueError, match="either columns or a reason"):
        TissueRule()
    with pytest.raises(ValueError, match="either columns or a reason"):
        TissueRule(columns=("a",), reason="excluded_class")
    with pytest.raises(ValueError, match="unknown reason 'excluded_classes'"):
        TissueRule(reason="excluded_classes")
