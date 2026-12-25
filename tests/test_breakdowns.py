"""Group rates for the shortcut test (§5) and the breakdowns (§11) -- synthetic data only."""

import numpy as np
import pandas as pd
import pytest

from postprocessing.breakdowns import (
    category_groups,
    group_rates,
    positive_on_safe_categories,
    shortcut_groups,
    slide_rates,
)


CLASSES = pd.Series({"p": "positive", "s": "safe", "x": "excluded", "u": "unlabelled"})
CATEGORIES = pd.Series(
    {"p": "adenoma", "s": "non_neoplastic_lesion", "x": "CRC", "u": "negative"}
)


def _joined() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "slide": ["p", "p", "p", "s", "s", "s", "x", "u"],
            "label": [1, -1, -1, 0, 0, -1, -1, -1],
            "normal": [False, True, True, True, False, False, True, True],
            "inflammation": [False, False, True, False, True, True, True, True],
            "carcinoma": False,
            "prediction": [0.9, 0.7, 0.2, 0.6, 0.1, 0.8, 0.99, 0.99],
            "threshold": 0.5,
        }
    )


def test_a_group_reports_its_size_median_and_fraction_called() -> None:
    joined = _joined()
    groups = pd.DataFrame(
        {
            "normal": joined["normal"],
            "first_two": [True, True] + [False] * 6,
            "nothing": False,
        }
    )
    table = group_rates(joined, groups)
    assert table.loc["normal"].to_dict() == {
        "n_slides": 4,
        "n_tiles": 5,
        "median_score": 0.7,
        "fraction_above_threshold": 4 / 5,
    }
    assert table.loc["first_two", ["n_slides", "n_tiles"]].tolist() == [1, 2]
    assert table.loc["first_two", "median_score"] == pytest.approx(0.8)
    assert table.loc["nothing", ["n_slides", "n_tiles"]].tolist() == [0, 0]
    assert np.isnan(
        table.loc["nothing", ["median_score", "fraction_above_threshold"]]
    ).all()


def test_a_tile_is_called_at_its_fold_threshold_in_the_score_dtype() -> None:
    joined = pd.DataFrame(
        {
            "slide": ["p", "p", "p"],
            "prediction": np.array([0.7, 0.7, 0.4], dtype=np.float32),
            "threshold": [0.7, 0.8, 0.3],
        }
    )
    rates = group_rates(joined, pd.DataFrame({"all": [True] * 3}))
    # float32(0.7) < 0.7, but the threshold is cast too, so it is called
    assert rates.loc["all", "fraction_above_threshold"] == 2 / 3


def _groups(joined: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "normal": joined["normal"],
            "first_two": [True, True] + [False] * 6,
            "nothing": False,
        }
    )


def test_a_slide_of_a_group_reports_its_size_median_and_fraction_called() -> None:
    table = slide_rates(_joined(), _groups(_joined()))
    # normal of p: 0.7 and 0.2 at 0.5; of s: 0.6; x and u: 0.99 each
    assert table.to_dict("index") == {
        ("normal", "p"): {
            "n_tiles": 2,
            "median_score": pytest.approx(0.45),
            "fraction_above_threshold": 1 / 2,
        },
        ("normal", "s"): {
            "n_tiles": 1,
            "median_score": 0.6,
            "fraction_above_threshold": 1.0,
        },
        ("normal", "u"): {
            "n_tiles": 1,
            "median_score": 0.99,
            "fraction_above_threshold": 1.0,
        },
        ("normal", "x"): {
            "n_tiles": 1,
            "median_score": 0.99,
            "fraction_above_threshold": 1.0,
        },
        ("first_two", "p"): {
            "n_tiles": 2,
            "median_score": pytest.approx(0.8),
            "fraction_above_threshold": 1.0,
        },
    }
    # a slide without a tile in a group has no row there, an empty group none
    assert table.index.names == ["group", "slide"]
    assert table.index.get_level_values("group").unique().tolist() == [
        "normal",
        "first_two",
    ]


def test_the_rows_of_a_slide_table_run_group_by_group_in_the_groups_order() -> None:
    joined = pd.DataFrame(
        {"slide": ["s2", "s1", "s2", "s1"], "prediction": 0.5, "threshold": 0.5}
    )
    groups = pd.DataFrame({"g_b": [True] * 4, "g_a": [True] * 4})
    assert slide_rates(joined, groups).index.tolist() == [
        ("g_b", "s1"),
        ("g_b", "s2"),
        ("g_a", "s1"),
        ("g_a", "s2"),
    ]


def test_the_slides_of_a_group_add_up_to_the_group() -> None:
    joined = _joined()
    groups = pd.concat(
        [_groups(joined), shortcut_groups(joined, "normal", "carcinoma", CLASSES)],
        axis=1,
    )
    whole, slides = group_rates(joined, groups), slide_rates(joined, groups)
    for group, row in whole.iterrows():
        rows = slides[slides.index.get_level_values("group") == group]
        assert len(rows) == row["n_slides"], group
        assert rows["n_tiles"].sum() == row["n_tiles"], group
        if row["n_tiles"]:
            weighted = (rows["fraction_above_threshold"] * rows["n_tiles"]).sum()
            assert weighted / row["n_tiles"] == pytest.approx(
                row["fraction_above_threshold"]
            ), group


def test_a_slide_tile_is_called_at_its_fold_threshold_in_the_score_dtype() -> None:
    joined = pd.DataFrame(
        {
            "slide": ["p", "p", "q"],
            "prediction": np.array([0.7, 0.7, 0.4], dtype=np.float32),
            "threshold": [0.7, 0.8, 0.3],
        }
    )
    rates = slide_rates(joined, pd.DataFrame({"all": [True] * 3}))
    # float32(0.7) < 0.7, but the threshold is cast too, so it is called
    assert rates["fraction_above_threshold"].to_dict() == {
        ("all", "p"): 1 / 2,
        ("all", "q"): 1.0,
    }


def test_a_fold_without_tiles_has_an_empty_slide_table() -> None:
    joined = _joined().iloc[:0]
    table = slide_rates(joined, shortcut_groups(joined, "normal", "carcinoma", CLASSES))
    assert table.empty and table.index.names == ["group", "slide"]
    assert table.dtypes.to_dict() == {
        "n_tiles": np.dtype(int),
        "median_score": np.dtype(float),
        "fraction_above_threshold": np.dtype(float),
    }


def test_the_shortcut_compares_normal_of_positive_and_of_safe_slides() -> None:
    groups = shortcut_groups(_joined(), "normal", "carcinoma", CLASSES)
    assert groups.to_dict("list") == {
        "normal_in_positive": [False, True, True, False, False, False, False, False],
        "normal_in_safe": [False, False, False, True, False, False, False, False],
        # label 0 whether in the normal set or not; never excluded or unlabelled
        "negative_in_safe": [False, False, False, True, True, False, False, False],
        # no carcinoma here (test below)
        "carcinoma_with_normal": [False] * 8,
        "normal_with_carcinoma": [False] * 8,
    }


def test_a_negative_tile_of_a_positive_slide_is_not_a_safe_negative() -> None:
    # a safe-category slide with LG is positive, and its label-0 tiles stay
    joined = pd.DataFrame(
        {"slide": ["p", "s"], "label": [0, 0], "normal": False, "carcinoma": False}
    )
    groups = shortcut_groups(joined, "normal", "carcinoma", CLASSES)
    assert groups["negative_in_safe"].tolist() == [False, True]


def test_carcinoma_and_normal_come_from_the_slides_with_both() -> None:
    # c: CRC without LG/HG (unlabelled); p: positive with an overlap tile and a
    # dysplasia tile in carcinoma; o: only the overlap as normal; k: carcinoma
    # only; x: excluded with both; s: safe, normal only
    rows = [
        ("c", -1, False, True),
        ("c", -1, True, False),
        ("c", -1, True, False),
        ("p", 1, False, False),
        ("p", 1, False, True),
        ("p", -1, True, True),
        ("p", -1, True, False),
        ("o", -1, True, True),
        ("o", -1, False, True),
        ("k", -1, False, True),
        ("x", -1, False, True),
        ("x", -1, True, False),
        ("s", 0, True, False),
    ]
    joined = pd.DataFrame(rows, columns=["slide", "label", "normal", "carcinoma"])
    classes = pd.Series(
        {
            "c": "unlabelled",
            "p": "positive",
            "o": "other",
            "k": "safe",
            "x": "excluded",
            "s": "safe",
        }
    )
    groups = shortcut_groups(joined, "normal", "carcinoma", classes)
    carcinoma = groups["carcinoma_with_normal"]
    normal = groups["normal_with_carcinoma"]
    # the overlap tile of p is carcinoma only; its dysplasia tile is in neither
    assert joined["slide"][carcinoma].tolist() == ["c", "p"]
    assert carcinoma[carcinoma].index.tolist() == [0, 5]
    assert normal[normal].index.tolist() == [1, 2, 6]
    assert not (carcinoma & normal).any()


def test_categories_come_from_the_main_slides_and_all_takes_them_together() -> None:
    joined = _joined()
    tissues = joined[["normal", "inflammation"]]
    groups = category_groups(tissues, joined["slide"], CLASSES, CATEGORIES)
    assert groups.index.equals(joined.index)
    # CRC and negative are only on the excluded and the unlabelled slide
    assert list(groups) == [
        (category, tissue)
        for category in ("adenoma", "non_neoplastic_lesion", "all")
        for tissue in ("normal", "inflammation", "all_tiles")
    ]
    assert groups[("adenoma", "inflammation")].tolist() == [0, 0, 1, 0, 0, 0, 0, 0]
    assert groups[("all", "inflammation")].tolist() == [0, 0, 1, 0, 1, 1, 0, 0]
    rates = group_rates(joined, groups)
    assert rates.loc[("all", "normal"), "n_tiles"] == 3  # not x and u


def test_all_tiles_of_a_category_keep_its_dysplasia() -> None:
    joined = _joined()
    groups = category_groups(joined[["normal"]], joined["slide"], CLASSES, CATEGORIES)
    # p is adenoma with a dysplasia tile; nothing filters it out of all_tiles
    assert groups[("adenoma", "all_tiles")].tolist() == [1, 1, 1, 0, 0, 0, 0, 0]
    assert groups[("all", "all_tiles")].tolist() == [1, 1, 1, 1, 1, 1, 0, 0]


def test_a_category_named_all_or_a_tissue_named_all_tiles_is_refused() -> None:
    joined = _joined()
    with pytest.raises(ValueError, match="cannot be named 'all_tiles'"):
        category_groups(
            joined[["normal"]].rename(columns={"normal": "all_tiles"}),
            joined["slide"],
            CLASSES,
            CATEGORIES,
        )
    with pytest.raises(ValueError, match="cannot be named 'all'"):
        category_groups(
            joined[["normal"]],
            joined["slide"],
            CLASSES,
            CATEGORIES.replace("CRC", "all"),
        )


def test_dysplasia_on_a_safe_category_is_listed_not_filtered() -> None:
    slides = pd.Series(["n1", "n1", "n2", "a1", "n3", "n0"])
    labels = pd.Series([1, 1, 0, 1, -1, 1])
    categories = pd.Series(
        {
            "n0": "negative",
            "n1": "non_neoplastic_lesion",
            "n2": "negative",
            "a1": "adenoma",
            "n3": "negative",
        }
    )
    table = positive_on_safe_categories(
        slides, labels, categories, ["negative", "non_neoplastic_lesion"]
    )
    # a1 is adenoma, n2 has no dysplasia, n3 only an excluded tile
    assert table.to_dict("index") == {
        "n0": {"category": "negative", "n_pos": 1},
        "n1": {"category": "non_neoplastic_lesion", "n_pos": 2},
    }
    assert table.index.tolist() == ["n0", "n1"]  # by name, not by count
