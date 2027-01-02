"""Unit tests for ml.data.datasets.labels -- synthetic datasets only, no real data."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from datasets import Dataset
from hydra.utils import instantiate
from omegaconf import OmegaConf

from ml.data.datasets.labels import (
    EXCLUDED,
    NEGATIVE,
    POSITIVE,
    REASONS,
    Exclude,
    LabelConfig,
    Negative,
    Positive,
    assign_labels,
    excluded_slide_names,
    labelled_tiles,
)


REPO = Path(__file__).resolve().parents[1]
LG, HG, NORMAL, CARCINOMA = "lg", "hg", "normal", "carcinoma"

#: (id, name, category, polyp type); slide info comes only from this table
SLIDE_ROWS = [
    ("h1", "001", "adenoma", "tubular_adenoma"),
    ("h2", "002", "negative", "Not_applicable"),
    ("h3", "043", "non_neoplastic_lesion", "Not_applicable"),
    ("h4", "004", "non_neoplastic_lesion", "hyperplastic"),
    ("h5", "005", "CRC", "Not_applicable"),
    ("h6", "006", "adenoma", "sessile_serrated"),
]
SLIDES = Dataset.from_dict(
    {
        "id": [r[0] for r in SLIDE_ROWS],
        "path": [f"/d/{r[1]}.mrxs" for r in SLIDE_ROWS],
        "category": [r[2] for r in SLIDE_ROWS],
        "polyp_type": [r[3] for r in SLIDE_ROWS],
    }
)
#: one slide of each category that the tests pick by category
SLIDE_OF = {
    "adenoma": "h1",
    "negative": "h2",
    "non_neoplastic_lesion": "h4",
    "CRC": "h5",
}


def _config(
    *,
    positive: dict[str, Any] | None = None,
    negative: dict[str, Any] | None = None,
    exclude: dict[str, Any] | None = None,
) -> LabelConfig:
    return LabelConfig(
        positive=Positive(**{"classes": (LG, HG), **(positive or {})}),
        negative=Negative(
            **{
                "classes": (NORMAL,),
                "unlabelled_on_categories": ("negative",),
                "min_dist_to_lesion_um": 500.0,
                **(negative or {}),
            }
        ),
        exclude=Exclude(
            **{"classes": (CARCINOMA,), "slides": ("043",), **(exclude or {})}
        ),
    )


def _tile(**values: Any) -> dict[str, Any]:
    tile = {
        "slide_id": "h1",
        LG: 0.0,
        HG: 0.0,
        NORMAL: 0.0,
        CARCINOMA: 0.0,
        "annotation": 0.0,
        "dist_to_lesion_um": float("inf"),
    }
    if "category" in values:  # the tile goes on a slide of that category
        values["slide_id"] = SLIDE_OF[values.pop("category")]
    return tile | values


def _label(tiles: list[dict[str, Any]], config: LabelConfig | None = None) -> Dataset:
    data = Dataset.from_list(tiles)
    return assign_labels(data, SLIDES, config or _config())


def _outcomes(out: Dataset) -> list[tuple[int, str]]:
    return list(zip(out["label"], out["reason"], strict=True))


# --- rules ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("tile", "expected"),
    [
        pytest.param(_tile(lg=0.01, annotation=0.01), (POSITIVE, ""), id="tiny LG"),
        pytest.param(_tile(hg=1.0, annotation=1.0), (POSITIVE, ""), id="HG"),
        pytest.param(
            _tile(normal=1.0, annotation=1.0, dist_to_lesion_um=500.0),
            (NEGATIVE, ""),
            id="strict normal at the distance",
        ),
        pytest.param(
            _tile(normal=1.0, annotation=1.0, dist_to_lesion_um=499.0),
            (EXCLUDED, "near_lesion"),
            id="strict normal too close",
        ),
        pytest.param(
            _tile(normal=0.9, annotation=0.9),
            (EXCLUDED, "unlabelled"),
            id="partly normal",
        ),
        pytest.param(
            _tile(category="negative"), (NEGATIVE, ""), id="unannotated on negative"
        ),
        pytest.param(
            _tile(category="non_neoplastic_lesion"),
            (EXCLUDED, "unlabelled"),
            id="unannotated on other category",
        ),
        pytest.param(
            _tile(category="negative", annotation=0.2),
            (EXCLUDED, "unlabelled"),
            id="other class on negative",
        ),
        pytest.param(
            _tile(carcinoma=0.01, lg=0.5, annotation=0.51),
            (EXCLUDED, "excluded_class"),
            id="carcinoma beats positive",
        ),
        pytest.param(
            _tile(slide_id="h3", lg=1.0, annotation=1.0),
            (EXCLUDED, "excluded_slide"),
            id="excluded slide beats all",
        ),
    ],
)
def test_rules(tile: dict[str, Any], expected: tuple[int, str]) -> None:
    assert _outcomes(_label([tile])) == [expected]


def test_min_coverage_makes_small_coverage_ambiguous() -> None:
    config = _config(positive={"min_coverage": 0.5})
    tiles = [
        _tile(lg=0.3, annotation=0.3),
        _tile(lg=0.3, hg=0.3, annotation=0.6),  # max of the classes, not their sum
        _tile(lg=0.2, hg=0.5, annotation=0.7),
    ]
    assert _outcomes(_label(tiles, config)) == [
        (EXCLUDED, "ambiguous_coverage"),
        (EXCLUDED, "ambiguous_coverage"),
        (POSITIVE, ""),
    ]


def test_negative_classes_are_summed() -> None:
    config = _config(negative={"classes": (NORMAL, "inflammation")})
    tile = _tile(normal=0.6, inflammation=0.4, annotation=1.0)
    assert _outcomes(_label([tile], config)) == [(NEGATIVE, "")]


def test_class_negatives_only_on_the_given_categories() -> None:
    config = _config(negative={"categories": ("negative", "non_neoplastic_lesion")})
    tiles = [
        _tile(normal=1.0, annotation=1.0, category="non_neoplastic_lesion"),
        _tile(normal=1.0, annotation=1.0, category="adenoma"),
        _tile(normal=1.0, annotation=1.0, category="CRC"),
    ]
    assert _outcomes(_label(tiles, config)) == [
        (NEGATIVE, ""),
        (EXCLUDED, "unlabelled"),
        (EXCLUDED, "unlabelled"),
    ]


def test_whole_slide_normal_categories() -> None:
    """On unlabelled_on_categories a tile with only negative classes is negative."""
    tiles = [
        _tile(category="negative", normal=0.6, annotation=0.6),
        _tile(category="negative", artifact=0.3, annotation=0.3),
        _tile(category="negative", normal=0.6, artifact=0.3, annotation=0.9),
        _tile(category="non_neoplastic_lesion", normal=0.6, annotation=0.6),
    ]
    assert _outcomes(_label(tiles)) == [
        (NEGATIVE, ""),
        (EXCLUDED, "unlabelled"),
        (EXCLUDED, "unlabelled"),
        (EXCLUDED, "unlabelled"),
    ]


def test_category_comes_from_the_slide_table() -> None:
    """A category column on the tiles is ignored; the slide table decides."""
    tile = _tile(category="adenoma") | {"category": "negative"}
    assert _outcomes(_label([tile])) == [(EXCLUDED, "unlabelled")]


def test_excluded_polyp_types() -> None:
    config = _config(exclude={"polyp_types": ("sessile_serrated",)})
    tiles = [
        _tile(slide_id="h6", lg=1.0, annotation=1.0),
        _tile(slide_id="h1", lg=1.0, annotation=1.0),
    ]
    assert _outcomes(_label(tiles, config)) == [
        (EXCLUDED, "excluded_slide"),
        (POSITIVE, ""),
    ]


def test_tile_of_unknown_slide_fails() -> None:
    with pytest.raises(ValueError, match="not in the slide table"):
        _label([_tile(slide_id="nope")])


def test_cohort_without_categories_or_distance() -> None:
    """IKEM-like: no category, polyp type or dist_to_lesion_um is needed."""
    config = LabelConfig(
        positive=Positive(classes=("LG Dysplasia", "HG Dysplasia")),
        negative=Negative(),
        exclude=Exclude(),
    )
    data = Dataset.from_list(
        [
            {"slide_id": "h1", "LG Dysplasia": 0.2, "HG Dysplasia": 0.0},
            {"slide_id": "h1", "LG Dysplasia": 0.0, "HG Dysplasia": 0.0},
        ]
    )
    slides = Dataset.from_dict({"id": ["h1"], "path": ["/d/1_1_HE_A.czi"]})
    assert _outcomes(assign_labels(data, slides, config)) == [
        (POSITIVE, ""),
        (EXCLUDED, "unlabelled"),
    ]


def test_batches_do_not_change_labels() -> None:
    tiles = [
        _tile(lg=0.5, annotation=0.5),
        _tile(category="negative"),
        _tile(normal=1.0, annotation=1.0, dist_to_lesion_um=100.0),
        _tile(carcinoma=1.0, annotation=1.0),
    ] * 5
    whole = _label(tiles)
    data = Dataset.from_list(tiles)
    small = data.map(
        lambda b: b, batched=True, batch_size=3
    )  # same rows, different batching
    batched = assign_labels(small, SLIDES, _config())
    assert _outcomes(batched) == _outcomes(whole)
    assert set(whole["reason"]) - {""} <= set(REASONS)


# --- invalid input ----------------------------------------------------------


@pytest.mark.parametrize(
    "tile",
    [
        _tile(lg=float("nan")),
        _tile(hg=1.5),
        _tile(normal=-0.1),
        _tile(annotation=float("nan")),
        _tile(dist_to_lesion_um=float("nan")),
    ],
)
def test_invalid_values_are_rejected(tile: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="must"):
        _label([tile])


def test_missing_column_fails() -> None:
    tile = _tile()
    del tile["dist_to_lesion_um"]
    with pytest.raises(KeyError):
        _label([tile])


@pytest.mark.parametrize(
    "make",
    [
        lambda: _config(positive={"classes": ()}),
        lambda: _config(positive={"min_coverage": 1.1}),
        lambda: _config(negative={"min_coverage": -0.1}),
        lambda: _config(negative={"min_dist_to_lesion_um": -1.0}),
        lambda: _config(exclude={"classes": (LG,)}),
        lambda: _config(negative={"classes": (HG,)}),
    ],
)
def test_bad_config(make: Callable[[], LabelConfig]) -> None:
    with pytest.raises(ValueError, match=r"must|one role"):
        make()


def test_huncrc_config_instantiates() -> None:
    config = instantiate(OmegaConf.load(REPO / "configs/labels/huncrc.yaml"))
    assert isinstance(config, LabelConfig)
    assert config.negative.min_dist_to_lesion_um == 500
    assert list(config.exclude.slides) == ["043", "135", "140"]
    assert list(config.negative.classes) == ["normal", "inflammation"]
    assert config.negative.categories is not None
    assert list(config.negative.categories) == ["negative", "non_neoplastic_lesion"]
    assert list(config.exclude.polyp_types) == [
        "sessile_serrated",
        "traditional_serrated",
    ]


# --- IKEM ---------------------------------------------------------------------


IKEM: LabelConfig = instantiate(OmegaConf.load(REPO / "configs/labels/ikem.yaml"))
#: id -> annot_path; no category, polyp_type or distance, as IKEM has none to use
IKEM_SLIDES = Dataset.from_dict(
    {
        "id": ["annotated", "negative"],
        "path": ["/d/900001_1_HE_A.czi", "/d/900002_1_HE_A.czi"],
        "annot_path": ["/a/900001_1_HE_A.json", "NEGATIVE"],
    }
)


@pytest.mark.parametrize(
    ("slide_id", "lg", "hg", "expected"),
    [
        pytest.param("annotated", 0.5, 0.0, (POSITIVE, ""), id="LG at the minimum"),
        pytest.param("annotated", 0.0, 0.5, (POSITIVE, ""), id="HG at the minimum"),
        pytest.param(
            "annotated", 0.49, 0.0, (EXCLUDED, "ambiguous_coverage"), id="LG below"
        ),
        pytest.param(
            "annotated", 0.3, 0.3, (EXCLUDED, "ambiguous_coverage"), id="max, not sum"
        ),
        pytest.param(
            "annotated", 0.0, 0.0, (EXCLUDED, "unlabelled"), id="unannotated tile"
        ),
        pytest.param("negative", 0.0, 0.0, (NEGATIVE, ""), id="negative slide"),
    ],
)
def test_ikem_rules(
    slide_id: str, lg: float, hg: float, expected: tuple[int, str]
) -> None:
    tile = {
        "slide_id": slide_id,
        "lowgrade_dysplasia": lg,
        "highgrade_dysplasia": hg,
        "annotation": lg + hg,
    }
    out = assign_labels(Dataset.from_list([tile]), IKEM_SLIDES, IKEM)
    assert _outcomes(out) == [expected]


def test_the_category_column_decides_both_category_rules() -> None:
    """Every slide has category "negative"; only the configured column counts."""
    slides = SLIDES.remove_columns("category").to_pandas()
    slides = slides.assign(category="negative", group=["a", "b", *"cccc"])
    config = _config(
        negative={
            "category_column": "group",
            "categories": ("a",),
            "unlabelled_on_categories": ("b",),
        }
    )
    tiles = [
        _tile(slide_id=slide, normal=normal, annotation=normal)
        for slide in ("h1", "h2", "h4")
        for normal in (1.0, 0.0)
    ]
    data = Dataset.from_list(tiles)
    out = assign_labels(data, Dataset.from_pandas(slides), config)
    assert out["label"] == [NEGATIVE, EXCLUDED, NEGATIVE, NEGATIVE, EXCLUDED, EXCLUDED]


# --- labelled tiles -----------------------------------------------------------


def test_labelled_tiles_drop_only_excluded() -> None:
    out = labelled_tiles(
        _label(
            [
                _tile(lg=0.5, annotation=0.5),
                _tile(),
                _tile(category="negative"),
                _tile(carcinoma=1.0, annotation=1.0),
            ]
        )
    )
    assert out["label"] == [POSITIVE, NEGATIVE]


def test_relabelled_excluded_tile_is_rejected() -> None:
    out = _label([_tile(carcinoma=1.0, annotation=1.0)])
    relabelled = out.map(lambda t: {"label": 0})
    with pytest.raises(ValueError, match="disagree"):
        labelled_tiles(relabelled)


def test_unknown_label_is_rejected() -> None:
    out = _label([_tile(lg=0.5, annotation=0.5)]).map(lambda t: {"label": 255})
    with pytest.raises(ValueError, match="-1, 0 or 1"):
        labelled_tiles(out)


def test_excluded_tiles_never_reach_training() -> None:
    rng = np.random.default_rng(0)
    tiles = [
        _tile(
            lg=float(rng.choice([0.0, 0.3])),
            normal=float(rng.choice([0.0, 1.0])),
            carcinoma=float(rng.choice([0.0, 0.0, 0.5])),
            category=str(rng.choice(["negative", "adenoma"])),
            dist_to_lesion_um=float(rng.choice([0.0, 1000.0])),
        )
        for _ in range(200)
    ]
    for t in tiles:
        t["annotation"] = t[LG] + t[NORMAL] + t[CARCINOMA]
    out = labelled_tiles(_label(tiles))
    assert set(out["reason"]) == {""}
    assert all(t[CARCINOMA] == 0 for t in out)


# --- excluded slides ----------------------------------------------------------


#: one LG tile on every slide of SLIDE_ROWS, as (label, reason) per exclude config,
#: recorded before the rule moved into excluded_slide_names (behaviour unchanged)
EXCLUDE_CASES: dict[str, tuple[dict[str, Any], list[str]]] = {
    "by name": (
        {"slides": ("043",)},
        ["", "", "excluded_slide", "", "", ""],
    ),
    "by polyp type": (
        {"slides": (), "polyp_types": ("sessile_serrated",)},
        ["", "", "", "", "", "excluded_slide"],
    ),
    "both": (
        {"slides": ("043", "005"), "polyp_types": ("sessile_serrated", "hyperplastic")},
        [
            "",
            "",
            "excluded_slide",
            "excluded_slide",
            "excluded_slide",
            "excluded_slide",
        ],
    ),
    "none": ({"slides": ()}, ["", "", "", "", "", ""]),
}


@pytest.mark.parametrize("case", EXCLUDE_CASES)
def test_assign_labels_excludes_the_same_slides_as_before(case: str) -> None:
    exclude, reasons = EXCLUDE_CASES[case]
    tiles = [_tile(slide_id=r[0], lg=1.0, annotation=1.0) for r in SLIDE_ROWS]
    expected = [(EXCLUDED, r) if r else (POSITIVE, "") for r in reasons]
    assert _outcomes(_label(tiles, _config(exclude=exclude))) == expected


def test_excluded_slide_names_are_the_same_from_a_dataset_or_a_dataframe() -> None:
    exclude = Exclude(slides=("043", "999"), polyp_types=("sessile_serrated",))
    expected = {"043", "999", "006"}  # a listed name stays even without a slide
    assert excluded_slide_names(SLIDES, exclude) == expected
    assert excluded_slide_names(SLIDES.to_pandas(), exclude) == expected


def test_excluded_slide_names_need_no_polyp_type_without_polyp_types() -> None:
    slides = Dataset.from_dict({"id": ["h1"], "path": ["/d/1_1_HE_A.czi"]})
    assert excluded_slide_names(slides, Exclude(slides=("x",))) == {"x"}
