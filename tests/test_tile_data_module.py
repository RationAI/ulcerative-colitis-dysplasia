"""Unit tests for ml.data.tile_data_module -- synthetic split artifacts only."""

from pathlib import Path
from typing import Any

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
from torch.utils.data import RandomSampler, SequentialSampler

from ml.data.datasets.embeddings import SlideEmbeddings, TileEmbeddings
from ml.data.tile_data_module import TileDataModule
from ml.typing import Input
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
PROVENANCE = {
    "dataset.mlflow_uris.test_preliminary": "unused",
    "dataset.embedding_model": "synthetic",
    "dataset.embedding_service": "none",
    "dataset.tiling_version": "none",
    "dataset.annotation_version": "none",
}


def _write_split(
    root: Path, shift: dict[str, float] | None = None, dead: bool = False
) -> str:
    """A train split artifact.

    ``shift`` moves the embeddings of some slides; ``dead`` makes the last
    dimension nearly constant (std ~1e-9).
    """
    rng = np.random.default_rng(0)
    rows = []
    for i, (name, (_, n_pos, n_neg)) in enumerate(SLIDES.items()):
        offset = (shift or {}).get(name, 0.0)
        for x, positive in enumerate([True] * n_pos + [False] * n_neg):
            tile: dict[str, Any] = {"slide_id": f"id{name}", "x": x, "y": i}
            tile |= dict.fromkeys(CLASSES, 0.0)
            tile["lowgrade_dysplasia"] = tile["annotation"] = float(positive)
            tile["dist_to_lesion_um"] = 0.0 if positive else 1000.0
            embedding = 3 + 2 * rng.normal(size=DIM) + offset
            if dead:
                embedding[-1] = 1e-9 * rng.normal()
            rows.append(tile | {"embedding": embedding.tolist()})
    slides = {
        "id": [f"id{n}" for n in SLIDES],
        "path": [f"/d/{n}.mrxs" for n in SLIDES],
        "category": ["negative"] * len(SLIDES),
        "polyp_type": ["Not_applicable"] * len(SLIDES),
        "fold": [fold for fold, _, _ in SLIDES.values()],
    }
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
    uri: str, cache: Path, val_fold: int = 1, neg_cap: int = 3
) -> TileDataModule:
    config = _config(
        f"dataset.mlflow_uris.train={uri}",
        *(f"{k}={v}" for k, v in PROVENANCE.items()),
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


def test_provenance_fields_have_no_default() -> None:
    config = _config()
    dataset = OmegaConf.to_container(config.dataset)
    assert dataset == {
        "name": "huncrc_embeddings",
        "mlflow_uris": {"train": "???", "test_preliminary": "???"},
        "embedding_model": "???",
        "embedding_service": "???",
        "tiling_version": "???",
        "annotation_version": "???",
    }
    for key in ("val_fold", "cap_seed", "cache_dir"):
        assert OmegaConf.is_missing(config.data.train, key)


@pytest.mark.parametrize(
    "missing",
    [
        "dataset.mlflow_uris.train",
        "data.train.val_fold",
        "data.train.cap_seed",
        "data.train.cache_dir",
    ],
)
def test_a_missing_input_fails(tmp_path: Path, missing: str) -> None:
    values = {
        "dataset.mlflow_uris.train": _write_split(tmp_path / "train"),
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
    assert train["uri"] == val["uri"] == "${dataset.mlflow_uris.train}"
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

    def training_step(self, batch: Input, batch_idx: int) -> Tensor:
        embedding, label, _ = batch
        return nn.functional.binary_cross_entropy_with_logits(
            self.head(embedding), label
        )

    def validation_step(self, batch: Input, batch_idx: int) -> None:
        self.validated.append(batch[0])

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
