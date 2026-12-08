"""Unit tests for ml.data.tile_data_module -- synthetic split artifacts only."""

from pathlib import Path
from typing import Any, cast

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.errors import InstantiationException
from hydra.utils import instantiate
from lightning import LightningModule, Trainer
from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import InterpolationToMissingValueError, MissingMandatoryValue
from sklearn.preprocessing import StandardScaler
from torch import Tensor, nn
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler

from ml.data.datasets.embeddings import (
    SlideEmbeddings,
    SlidePredictEmbeddings,
    TileEmbeddings,
    TileEmbeddingsPredict,
)
from ml.data.tile_data_module import TileDataModule
from ml.typing import Input, PredictInput
from tests.test_embeddings import CLASSES, CONFIG


REPO = Path(__file__).resolve().parents[1]
DIM = 4
#: slide name -> (fold, positives, negatives); all on negative-category slides
SLIDES = {
    "101": (0, 2, 7),
    "102": (0, 1, 2),
    "103": (1, 3, 6),
    "104": (1, 0, 5),
    "105": (2, 2, 4),
    "106": (2, 1, 8),
}
MODEL = "prov-gigapath"
#: the split URIs of MODEL in the dataset config
URIS = f"dataset.mlflow_uris.embeddings.{MODEL}"


def _write_split(
    root: Path,
    shift: dict[str, float] | None = None,
    dead: bool = False,
    excluded: bool = False,
    folds: bool = True,
) -> str:
    """A train split artifact.

    ``shift`` moves the embeddings of some slides; ``dead`` makes the last
    dimension nearly constant (std ~1e-9). ``excluded`` adds the excluded
    slide 043 and a serrated slide 107 to fold 1, and a carcinoma tile
    (label -1) to slide 103. Without ``folds`` the slide table has no fold
    column, as in test_preliminary.
    """
    rng = np.random.default_rng(0)
    # name, fold, positives, negatives, category, polyp_type
    spec = [
        (n, f, p, k, "negative", "Not_applicable") for n, (f, p, k) in SLIDES.items()
    ]
    if excluded:
        spec += [
            ("043", 1, 1, 1, "negative", "Not_applicable"),
            ("107", 1, 1, 1, "adenoma", "sessile_serrated"),
        ]
    rows = []
    for i, (name, _, n_pos, n_neg, _, _) in enumerate(spec):
        offset = (shift or {}).get(name, 0.0)
        kinds = ["pos"] * n_pos + ["neg"] * n_neg
        if excluded and name == "103":
            kinds.append("carcinoma")
        for x, kind in enumerate(kinds):
            tile: dict[str, Any] = {"slide_id": f"id{name}", "x": x, "y": i}
            tile |= dict.fromkeys(CLASSES, 0.0)
            if kind == "pos":
                tile["lowgrade_dysplasia"] = 1.0
            if kind == "carcinoma":
                tile["adenocarcinoma"] = 1.0
            tile["annotation"] = float(kind != "neg")
            tile["dist_to_lesion_um"] = 1000.0 if kind == "neg" else 0.0
            embedding = 3 + 2 * rng.normal(size=DIM) + offset
            if dead:
                embedding[-1] = 1e-9 * rng.normal()
            rows.append(tile | {"embedding": embedding.tolist()})
    slides: dict[str, list[Any]] = {
        "id": [f"id{n}" for n, *_ in spec],
        "path": [f"/d/{n}.mrxs" for n, *_ in spec],
        "category": [c for *_, c, _ in spec],
        "polyp_type": [t for *_, t in spec],
    }
    if folds:
        slides["fold"] = [f for _, f, *_ in spec]
    (root / "slides").mkdir(parents=True)
    (root / "tiles").mkdir()
    pq.write_table(pa.Table.from_pydict(slides), root / "slides/0.parquet")
    table = pa.Table.from_pylist(rows)
    pq.write_table(table.slice(0, 20), root / "tiles/0.parquet")
    pq.write_table(table.slice(20), root / "tiles/1.parquet")
    return str(root)


def _config(*overrides: str) -> DictConfig:
    with initialize_config_dir(config_dir=str(REPO / "configs"), version_base=None):
        return compose("ml", overrides=["+data=huncrc_embeddings", *overrides])


def _data_module(
    uri: str, cache: Path, val_fold: int = 1, neg_cap: int = 3, *overrides: str
) -> TileDataModule:
    config = _config(
        f"data.embedding_model={MODEL}",
        f"{URIS}.train={uri}",
        *overrides,
        "data.batch_size=4",
        "data.num_workers=0",
        f"data.train.val_fold={val_fold}",
        f"data.train.neg_cap={neg_cap}",
        "data.train.cap_seed=0",
        f"data.train.cache_dir={cache}",
    )
    # as ml/__main__.py does
    return instantiate(config.data, _recursive_=False)


def _slides(dataset: Any) -> dict[str, SlideEmbeddings]:
    return {d.slide: d for d in dataset.datasets}


def _counts(d: SlideEmbeddings) -> tuple[int, int]:
    label = np.asarray(d.tiles["label"])
    return int((label == 1).sum()), int((label == 0).sum())


# --- configuration ----------------------------------------------------------------


def test_run_inputs_have_no_default() -> None:
    config = _config()
    assert OmegaConf.is_missing(config.data, "embedding_model")
    for key in ("val_fold", "cap_seed", "cache_dir"):
        assert OmegaConf.is_missing(config.data.train, key)


def test_the_experiment_picks_the_embedding_model() -> None:
    config = _config(f"data.embedding_model={MODEL}", "data/predict=test_preliminary")
    uris = config.dataset.mlflow_uris.embeddings[MODEL]
    assert config.data.train.uri == config.data.val.uri == uris.train
    assert config.data.predict.uri == uris.test_preliminary


@pytest.mark.parametrize(
    "missing",
    [
        "data.embedding_model",
        "data.train.val_fold",
        "data.train.cap_seed",
        "data.train.cache_dir",
    ],
)
def test_a_missing_input_fails(tmp_path: Path, missing: str) -> None:
    values = {
        "data.embedding_model": MODEL,
        f"{URIS}.train": _write_split(tmp_path / "train"),
        "data.train.val_fold": "1",
        "data.train.cap_seed": "0",
        "data.train.cache_dir": str(tmp_path / "hf"),
    }
    del values[missing]
    config = _config(*(f"{k}={v}" for k, v in values.items()), "data.batch_size=4")
    with pytest.raises((MissingMandatoryValue, InterpolationToMissingValueError)):
        data = instantiate(config.data, _recursive_=False, num_workers=0)
        data.setup("fit")


def test_train_and_val_share_fold_but_only_train_is_capped() -> None:
    data: Any = OmegaConf.to_container(_config().data, resolve=False)
    train, val = data["train"], data["val"]
    assert train["split"] == val["split"] == "train"
    uri = "${dataset.mlflow_uris.embeddings.${..embedding_model}.train}"
    assert train["uri"] == val["uri"] == uri
    for key in ("val_fold", "cap_seed", "cache_dir"):
        assert val[key] == f"${{..train.{key}}}"
    assert (train["validation"], val["validation"]) == (False, True)
    assert (train["neg_cap"], val["neg_cap"]) == (5000, None)


# --- datasets of one fold ---------------------------------------------------------


@pytest.mark.parametrize("val_fold", [0, 1, 2])
def test_train_and_val_share_no_slide(tmp_path: Path, val_fold: int) -> None:
    data = _data_module(_write_split(tmp_path / "train"), tmp_path / "hf", val_fold)
    data.setup("fit")
    train, val = set(_slides(data.train)), set(_slides(data.val))
    assert not train & val
    assert train | val == set(SLIDES)
    assert val == {n for n, (fold, _, _) in SLIDES.items() if fold == val_fold}


def test_only_training_negatives_are_capped(tmp_path: Path) -> None:
    data = _data_module(_write_split(tmp_path / "train"), tmp_path / "hf", neg_cap=3)
    data.setup("fit")
    for name, d in (_slides(data.train) | _slides(data.val)).items():
        _, n_pos, n_neg = SLIDES[name]
        cap = 3 if name in _slides(data.train) else n_neg
        assert _counts(d) == (n_pos, min(n_neg, cap))


def test_unknown_val_fold_fails(tmp_path: Path) -> None:
    data = _data_module(_write_split(tmp_path / "train"), tmp_path / "hf", 5)
    with pytest.raises(InstantiationException, match="no slide of train is in fold 5"):
        data.setup("fit")


def test_validation_cannot_be_capped(tmp_path: Path) -> None:
    def download(**_: Any) -> str:
        raise AssertionError("downloaded")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            "rationai.mlkit.data.datasets.slides_tiles_loader.download_artifacts",
            download,
        )
        with pytest.raises(ValueError, match="never capped"):
            TileEmbeddings(
                "train",
                "mlflow-artifacts:/x/train",
                CONFIG,
                val_fold=1,
                validation=True,
                neg_cap=3,
                cap_seed=0,
                cache_dir=str(tmp_path),
            )


def test_hf_cache_goes_to_cache_dir(tmp_path: Path, monkeypatch: Any) -> None:
    import datasets.config

    default = tmp_path / "default"
    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", default)
    data = _data_module(_write_split(tmp_path / "train"), tmp_path / "hf")
    data.setup("fit")
    assert any((tmp_path / "hf").rglob("*.arrow"))
    assert not default.exists()


# --- scaler and class weights -----------------------------------------------------


def _train_embeddings(data: TileDataModule) -> np.ndarray:
    return np.concatenate(
        [np.asarray(d.tiles["embedding"][:]) for d in _slides(data.train).values()]
    ).astype(np.float32)


def test_scaler_and_weights_come_from_capped_train(tmp_path: Path) -> None:
    data = _data_module(_write_split(tmp_path / "train"), tmp_path / "hf")
    data.setup("fit")
    assert data.mean is not None and data.scale is not None
    expected = StandardScaler().fit(_train_embeddings(data))
    np.testing.assert_allclose(data.mean, expected.mean_.astype(np.float32))
    np.testing.assert_allclose(data.scale, expected.scale_.astype(np.float32))
    # fold 1 is val; train 101, 102, 105, 106: 6 positives, 3 + 2 + 3 + 3 negatives
    assert data.class_weights == (17 / (2 * 11), 17 / (2 * 6))


def test_dead_dimension_is_not_scaled(tmp_path: Path) -> None:
    assert _config().data.min_std == 1e-8
    data = _data_module(_write_split(tmp_path / "train", dead=True), tmp_path / "hf")
    data.setup("fit")
    assert data.scale is not None
    assert data.scale[-1] == 1.0 and (data.scale[:-1] != 1.0).all()


def test_scaler_does_not_see_validation(tmp_path: Path) -> None:
    base = _data_module(_write_split(tmp_path / "a"), tmp_path / "hf")
    moved = _write_split(tmp_path / "b", shift={"103": 50.0, "104": -50.0})
    other = _data_module(moved, tmp_path / "hf")
    base.setup("fit")
    other.setup("fit")
    assert torch.equal(base.mean, other.mean)  # type: ignore[arg-type]
    assert torch.equal(base.scale, other.scale)  # type: ignore[arg-type]


def _batch(data: TileDataModule) -> Input:
    return next(iter(data.val_dataloader()))


def test_batches_are_standardised_with_the_train_scaler(tmp_path: Path) -> None:
    data = _data_module(_write_split(tmp_path / "train"), tmp_path / "hf")
    data.setup("fit")
    expected = StandardScaler().fit(_train_embeddings(data))
    embedding, label, metadata = _batch(data)
    out, out_label, out_metadata = data.on_after_batch_transfer(
        (embedding, label, metadata), 0
    )
    np.testing.assert_allclose(
        out.numpy(), expected.transform(embedding.numpy()), rtol=1e-5, atol=1e-6
    )
    assert out_label is label and out_metadata is metadata


def test_scaler_follows_the_batch_device(tmp_path: Path) -> None:
    data = _data_module(_write_split(tmp_path / "train"), tmp_path / "hf")
    data.setup("fit")
    embedding, label, metadata = _batch(data)
    out, _, _ = data.on_after_batch_transfer((embedding.to("meta"), label, metadata), 0)
    assert out.device.type == "meta"


def test_loaders(tmp_path: Path) -> None:
    data = _data_module(_write_split(tmp_path / "train"), tmp_path / "hf")
    data.setup("fit")
    train, val = data.train_dataloader(), data.val_dataloader()
    assert isinstance(train.sampler, RandomSampler) and train.drop_last  # type: ignore[attr-defined]
    assert isinstance(val.sampler, SequentialSampler) and not val.drop_last  # type: ignore[attr-defined]


# --- fit, checkpoint, validate ----------------------------------------------------


class Probe(LightningModule):
    """A linear head that records what it validates on."""

    def __init__(self) -> None:
        super().__init__()
        self.head = nn.Linear(DIM, 1)
        self.validated: list[Tensor] = []
        self.predicted: list[Tensor] = []

    def training_step(self, batch: Input, batch_idx: int) -> Tensor:
        embedding, label, _ = batch
        return nn.functional.binary_cross_entropy_with_logits(
            self.head(embedding), label
        )

    def validation_step(self, batch: Input, batch_idx: int) -> None:
        self.validated.append(batch[0])

    def predict_step(
        self, batch: PredictInput, batch_idx: int, dataloader_idx: int = 0
    ) -> Tensor:
        # one loader per slide: Lightning requires dataloader_idx here
        self.predicted.append(batch[0])
        return self.head(batch[0])

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.SGD(self.parameters(), lr=0.1)


def _trainer(root: Path) -> Trainer:
    return Trainer(
        accelerator="cpu",
        max_epochs=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=root,
    )


def test_validate_takes_the_scaler_from_the_checkpoint(tmp_path: Path) -> None:
    uri = _write_split(tmp_path / "train")
    fitted = _data_module(uri, tmp_path / "hf")
    trainer = _trainer(tmp_path)
    trainer.fit(Probe(), datamodule=fitted)
    trainer.save_checkpoint(tmp_path / "last.ckpt")

    restored = _data_module(uri, tmp_path / "hf")
    probe = Probe()
    _trainer(tmp_path).validate(
        probe, datamodule=restored, ckpt_path=tmp_path / "last.ckpt"
    )
    assert torch.equal(restored.mean, fitted.mean)  # type: ignore[arg-type]
    assert torch.equal(restored.scale, fitted.scale)  # type: ignore[arg-type]
    assert restored.class_weights == fitted.class_weights
    validated = torch.cat(probe.validated)
    raw = torch.cat([b[0] for b in restored.val_dataloader()])
    assert torch.allclose(validated, (raw - fitted.mean) / fitted.scale)  # type: ignore[operator]


def test_validate_without_a_scaler_fails(tmp_path: Path) -> None:
    data = _data_module(_write_split(tmp_path / "train"), tmp_path / "hf")
    with pytest.raises(RuntimeError, match="no scaler"):
        _trainer(tmp_path).validate(Probe(), datamodule=data)


# --- prediction -------------------------------------------------------------------


def _predict_slides(data: TileDataModule) -> dict[str, SlidePredictEmbeddings]:
    return {d.slide: d for d in data.predict.datasets}


def _labels_and_reasons(d: SlidePredictEmbeddings) -> list[tuple[int, str]]:
    return [(m["label"], m["reason"]) for _, m in (d[i] for i in range(len(d)))]


def test_predict_on_the_val_fold_keeps_every_tile(tmp_path: Path) -> None:
    uri = _write_split(tmp_path / "train", excluded=True)
    data = _data_module(uri, tmp_path / "hf", 1, 3)
    data.setup("predict")
    slides = _predict_slides(data)
    assert set(slides) == {"103", "104"}  # fold 1 without the excluded 043, 107
    for name, d in slides.items():
        _, n_pos, n_neg = SLIDES[name]
        expected = [(1, "")] * n_pos + [(0, "")] * n_neg  # not capped (cap 3)
        if name == "103":
            expected.append((-1, "excluded_class"))
        assert _labels_and_reasons(d) == expected


def test_excluded_slides_only_with_the_switch(tmp_path: Path) -> None:
    uri = _write_split(tmp_path / "train", excluded=True)
    data = _data_module(
        uri, tmp_path / "hf", 1, 3, "data.predict.include_excluded_slides=true"
    )
    data.setup("predict")
    slides = _predict_slides(data)
    assert set(slides) == {"103", "104", "043", "107"}
    for name in ("043", "107"):
        assert _labels_and_reasons(slides[name]) == [(-1, "excluded_slide")] * 2


def test_predict_on_the_whole_test_preliminary(tmp_path: Path) -> None:
    train = _write_split(tmp_path / "train")
    test = _write_split(tmp_path / "test_preliminary", excluded=True, folds=False)
    data = _data_module(
        train,
        tmp_path / "hf",
        1,
        3,
        "data/predict=test_preliminary",
        f"{URIS}.test_preliminary={test}",
    )
    data.setup("predict")
    slides = _predict_slides(data)
    assert set(slides) == set(SLIDES)  # every fold, no 043/107
    assert (-1, "excluded_class") in _labels_and_reasons(slides["103"])  # test's tile
    assert isinstance(data.predict, TileEmbeddingsPredict)


def test_predict_configs_follow_the_protocol() -> None:
    for name in ("val_fold", "test_preliminary"):
        data: Any = OmegaConf.to_container(
            _config(f"data/predict={name}").data, resolve=False
        )
        assert data["predict"]["include_excluded_slides"] is False
        assert data["val"]["split"] == "train"  # test_preliminary is never val
    assert _config().data.predict_num_workers == 0


def test_test_final_is_never_predicted(monkeypatch: pytest.MonkeyPatch) -> None:
    def download(**_: Any) -> str:
        raise AssertionError("downloaded")

    monkeypatch.setattr(
        "rationai.mlkit.data.datasets.slides_tiles_loader.download_artifacts",
        download,
    )
    with pytest.raises(PermissionError):
        TileEmbeddingsPredict(
            "test_final",
            "mlflow-artifacts:/x/test_final",
            CONFIG,
            val_fold=None,
            include_excluded_slides=True,
            cache_dir="unused",
        )


def test_one_predict_loader_per_slide(tmp_path: Path) -> None:
    uri = _write_split(tmp_path / "train", excluded=True)
    data = _data_module(uri, tmp_path / "hf", 1, 3, "data.predict_num_workers=2")
    data.setup("fit")
    data.setup("predict")
    loaders = data.predict_dataloader()
    sizes = [len(cast("SlidePredictEmbeddings", dl.dataset)) for dl in loaders]
    assert sizes == [10, 5]  # 103 (+1 carcinoma), 104
    for dl in loaders:
        assert dl.num_workers == 2 and not dl.persistent_workers
        assert isinstance(dl.sampler, SequentialSampler)
    # read without workers: forking a multi-threaded test process can deadlock
    batch: PredictInput = next(iter(DataLoader(loaders[0].dataset, batch_size=4)))
    embedding, metadata = batch
    out, out_metadata = data.on_after_batch_transfer(batch, 0)
    assert torch.allclose(out, (embedding - data.mean) / data.scale)  # type: ignore[operator]
    assert out_metadata is metadata
    assert set(metadata) == {"slide", "x", "y", "label", "reason"}


def test_predict_takes_the_scaler_from_the_checkpoint(tmp_path: Path) -> None:
    uri = _write_split(tmp_path / "train", excluded=True)
    fitted = _data_module(uri, tmp_path / "hf")
    trainer = _trainer(tmp_path)
    trainer.fit(Probe(), datamodule=fitted)
    trainer.save_checkpoint(tmp_path / "last.ckpt")

    restored = _data_module(uri, tmp_path / "hf")
    probe = Probe()
    out = _trainer(tmp_path).predict(
        probe, datamodule=restored, ckpt_path=tmp_path / "last.ckpt"
    )
    assert out is not None and len(out) == 2  # one list of outputs per slide
    raw = torch.cat([b[0] for dl in restored.predict_dataloader() for b in dl])
    expected = (raw - fitted.mean) / fitted.scale  # type: ignore[operator]
    assert torch.allclose(torch.cat(probe.predicted), expected)


# --- loader safety ----------------------------------------------------------------


def test_only_permitted_split_uris_are_downloaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the URIs as the dataset config gives them, test_final among them
    uris = _config().dataset.mlflow_uris.embeddings[MODEL]
    assert "test_final" in uris
    local = {
        uris.train: _write_split(tmp_path / "train", excluded=True),
        uris.test_preliminary: _write_split(
            tmp_path / "test", excluded=True, folds=False
        ),
    }
    downloaded = []

    def download(artifact_uri: str) -> str:
        downloaded.append(artifact_uri)
        return local[artifact_uri]

    monkeypatch.setattr(
        "rationai.mlkit.data.datasets.slides_tiles_loader.download_artifacts",
        download,
    )
    for predict in ("val_fold", "test_preliminary"):
        config = _config(
            f"data.embedding_model={MODEL}",
            f"data/predict={predict}",
            "data.batch_size=4",
            "data.num_workers=0",
            "data.train.val_fold=1",
            "data.train.neg_cap=3",
            "data.train.cap_seed=0",
            f"data.train.cache_dir={tmp_path / 'hf'}",
        )
        data = instantiate(config.data, _recursive_=False)
        for stage in ("fit", "validate", "predict"):
            data.setup(stage)
    assert set(downloaded) == {uris.train, uris.test_preliminary}
    assert uris.test_final not in downloaded


def test_test_final_from_the_dataset_config_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def download(**_: Any) -> str:
        raise AssertionError("downloaded")

    monkeypatch.setattr(
        "rationai.mlkit.data.datasets.slides_tiles_loader.download_artifacts",
        download,
    )
    config = _config(
        f"data.embedding_model={MODEL}",
        "data/predict=test_preliminary",
        "data.predict.split=test_final",
        f"data.predict.uri=${{dataset.mlflow_uris.embeddings.{MODEL}.test_final}}",
        "data.predict.cache_dir=unused",
    )
    assert config.data.predict.uri.endswith("/test_final")
    with pytest.raises(InstantiationException) as error:
        instantiate(config.data.predict)
    assert isinstance(error.value.__cause__, PermissionError)


def test_no_training_config_names_test_final() -> None:
    # the dataset config of #13 lists test_final; our configs must not use it
    files = [
        *(REPO / "configs/data").rglob("*.yaml"),
        REPO / "configs/labels/huncrc.yaml",
    ]
    assert len(files) >= 4
    for f in files:  # comments may name it; to_yaml drops them
        assert "test_final" not in OmegaConf.to_yaml(OmegaConf.load(f)), f
