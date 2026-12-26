"""Unit tests for ml.model -- synthetic split artifacts only."""

import re
from functools import partial
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch
from lightning import Callback, LightningModule, Trainer, seed_everything
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch import nn

from ml.data import DataModule
from ml.data.datasets.embeddings import SlideEmbeddings, fit_scaler
from ml.model import TileClassifier, UntrainedHeads
from ml.modeling.decode_head import EmbeddingClassifier
from tests.test_data_module import DIM, URIS, _data_module, _slides, _write_split


def _model(class_weighting: bool = True, hidden_dims: tuple[int, ...] = ()) -> Any:
    torch.manual_seed(0)
    return TileClassifier(
        EmbeddingClassifier(DIM, hidden_dims=hidden_dims, dropout=0.0),
        in_features=DIM,
        lr=0.1,
        weight_decay=0.05,  # not AdamW's default 0.01
        class_weighting=class_weighting,
        min_std=1e-8,
    )


def _trainer(
    root: Path, max_epochs: int = 1, callbacks: list[Callback] | None = None
) -> Trainer:
    return Trainer(
        accelerator="cpu",
        max_epochs=max_epochs,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        default_root_dir=root,
        callbacks=callbacks,
    )


def _fitted(tmp_path: Path, **split: Any) -> tuple[Any, DataModule]:
    data = _data_module(_write_split(tmp_path / "train", **split), tmp_path / "hf")
    model = _model()
    _trainer(tmp_path).fit(model, datamodule=data)
    return model, data


def _train_embeddings(data: DataModule) -> np.ndarray:
    return np.concatenate(
        [np.asarray(d.tiles["embedding"][:]) for d in _slides(data.train).values()]
    ).astype(np.float32)


# w_pos / w_neg of the capped train of _write_split, w = n / (2 * n_class)
POS_WEIGHT = torch.tensor([(17 / (2 * 6)) / (17 / (2 * 11))])


# --- scaler and class weights -----------------------------------------------------


def test_the_buffers_are_the_scaler_of_the_capped_train(tmp_path: Path) -> None:
    model, data = _fitted(tmp_path)
    train = cast("list[SlideEmbeddings]", data.train.datasets)
    # the same call on the same capped datasets: equal bit for bit
    scaler = fit_scaler(train, data.batch_size, 1e-8)
    assert scaler.n_samples_seen_ == 17  # fold 1 is val; 3 negatives per slide
    assert torch.equal(model.mean, torch.from_numpy(scaler.mean_).float())
    assert torch.equal(model.scale, torch.from_numpy(scaler.scale_).float())
    # and an independent fit on all capped training embeddings at once
    expected = StandardScaler().fit(_train_embeddings(data))
    np.testing.assert_allclose(model.mean, expected.mean_.astype(np.float32))
    np.testing.assert_allclose(model.scale, expected.scale_.astype(np.float32))
    # train 101, 102, 105, 106: 6 positives, 3 + 2 + 3 + 3 negatives
    assert torch.equal(model.criterion.pos_weight, POS_WEIGHT)


def test_without_class_weighting_pos_weight_stays_one(tmp_path: Path) -> None:
    data = _data_module(_write_split(tmp_path / "train"), tmp_path / "hf")
    model = _model(class_weighting=False)
    _trainer(tmp_path).fit(model, datamodule=data)
    assert torch.equal(model.criterion.pos_weight, torch.ones(1))


def test_dead_dimension_is_not_scaled(tmp_path: Path) -> None:
    model, _ = _fitted(tmp_path, dead=True)
    assert model.scale[-1] == 1.0 and (model.scale[:-1] != 1.0).all()


def test_the_scaler_does_not_see_validation(tmp_path: Path) -> None:
    base, _ = _fitted(tmp_path / "a")
    other, _ = _fitted(tmp_path / "b", shift={"103": 50.0, "104": -50.0})
    assert torch.equal(base.mean, other.mean)
    assert torch.equal(base.scale, other.scale)


def test_forward_standardises_with_the_buffers(tmp_path: Path) -> None:
    model, data = _fitted(tmp_path)
    model.eval()
    x = torch.randn(5, DIM) * 2 + 3
    with torch.no_grad():
        out = model(x)
        assert torch.equal(out, model.decode_head((x - model.mean) / model.scale))
        expected = StandardScaler().fit(_train_embeddings(data)).transform(x.numpy())
        scaled = torch.from_numpy(expected).float()
        torch.testing.assert_close(out, model.decode_head(scaled))


def test_the_buffers_follow_the_model_device() -> None:
    model = _model().to("meta")
    assert model.mean.device.type == model.scale.device.type == "meta"


@pytest.mark.parametrize("class_weighting", [True, False])
def test_the_checkpoint_holds_the_scaler_and_pos_weight(class_weighting: bool) -> None:
    model = _model(class_weighting, hidden_dims=(3,))
    head = {f"decode_head.{k}" for k in model.decode_head.state_dict()}
    assert set(model.state_dict()) == {
        "mean",
        "scale",
        "criterion.pos_weight",
        *head,
    }


# --- checkpoint ---------------------------------------------------------------------


def _checkpoint(tmp_path: Path) -> tuple[Any, Path, str]:
    uri = _write_split(tmp_path / "train", excluded=True)
    data = _data_module(uri, tmp_path / "hf")
    model = _model()
    trainer = _trainer(tmp_path)
    trainer.fit(model, datamodule=data)
    trainer.save_checkpoint(tmp_path / "last.ckpt")
    return model, tmp_path / "last.ckpt", uri


def test_validate_takes_the_scaler_from_the_checkpoint(tmp_path: Path) -> None:
    fitted, ckpt, uri = _checkpoint(tmp_path)
    restored = _model()
    assert restored.mean.isnan().all()
    data = _data_module(uri, tmp_path / "hf")
    trainer = _trainer(tmp_path)
    trainer.validate(restored, datamodule=data, ckpt_path=ckpt)
    assert torch.equal(restored.mean, fitted.mean)
    assert torch.equal(restored.scale, fitted.scale)
    # the validation loss is weighted like the training loss it is compared to
    assert torch.equal(restored.criterion.pos_weight, POS_WEIGHT)
    # the logged metrics are those of the fitted model on the val fold
    fitted.eval()
    with torch.no_grad():
        batches = list(data.val_dataloader())
        score = torch.cat([fitted(b[0]).sigmoid() for b in batches]).squeeze(1)
    label = torch.cat([b[1] for b in batches]).squeeze(1)
    metrics = trainer.callback_metrics
    assert set(metrics) == {"validation/loss", "validation/AUROC", "validation/AUPRC"}
    np.testing.assert_allclose(
        float(metrics["validation/AUPRC"]),
        average_precision_score(label.numpy(), score.numpy()),
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        float(metrics["validation/AUROC"]),
        roc_auc_score(label.numpy(), score.numpy()),
        rtol=1e-6,
    )


def test_predict_takes_the_scaler_from_the_checkpoint(tmp_path: Path) -> None:
    fitted, ckpt, uri = _checkpoint(tmp_path)
    data = _data_module(uri, tmp_path / "hf")
    out = _trainer(tmp_path).predict(_model(), datamodule=data, ckpt_path=ckpt)
    assert out is not None and len(out) == 4  # one list of outputs per slide
    raw = torch.cat([b[0] for dl in data.predict_dataloader() for b in dl])
    fitted.eval()
    with torch.no_grad():
        logits = fitted.decode_head((raw - fitted.mean) / fitted.scale)
    predicted = torch.cat([p for slide in out for p in cast("list[Any]", slide)])
    assert predicted.shape == (len(raw),)
    torch.testing.assert_close(predicted, logits.sigmoid().squeeze(1))


def test_a_resumed_fit_keeps_the_pos_weight(tmp_path: Path) -> None:
    fitted, ckpt, uri = _checkpoint(tmp_path)
    resumed = _model()
    data = _data_module(uri, tmp_path / "hf")
    _trainer(tmp_path, max_epochs=2).fit(resumed, datamodule=data, ckpt_path=ckpt)
    assert torch.equal(fitted.criterion.pos_weight, POS_WEIGHT)
    assert torch.equal(resumed.criterion.pos_weight, POS_WEIGHT)
    assert torch.equal(resumed.mean, fitted.mean)


@pytest.mark.parametrize("stage", ["validate", "predict"])
def test_without_a_scaler_validate_and_predict_fail(tmp_path: Path, stage: str) -> None:
    data = _data_module(_write_split(tmp_path / "train"), tmp_path / "hf")
    with pytest.raises(RuntimeError, match="no scaler"):
        getattr(_trainer(tmp_path), stage)(_model(), datamodule=data)


# --- validation metrics per epoch ---------------------------------------------------


class ValRecorder(Callback):
    """Per epoch: what was logged for validation, and the model's own val logits."""

    def __init__(self) -> None:
        self.epochs: list[tuple[dict[str, float], torch.Tensor, torch.Tensor]] = []

    def on_train_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        # validation of this epoch has run; the weights have not changed since
        data = cast("DataModule", trainer.datamodule)  # type: ignore[attr-defined]
        pl_module.eval()
        with torch.no_grad():
            batches = list(data.val_dataloader())
            logits = torch.cat([pl_module(b[0]) for b in batches]).squeeze(1)
        pl_module.train()
        label = torch.cat([b[1] for b in batches]).squeeze(1)
        logged = {
            k: float(v)
            for k, v in trainer.callback_metrics.items()
            if k.startswith("validation/")
        }
        self.epochs.append((logged, logits, label))


def _recorded(tmp_path: Path, max_epochs: int) -> tuple[Any, ValRecorder]:
    data = _data_module(_write_split(tmp_path / "train"), tmp_path / "hf")
    model, recorder = _model(), ValRecorder()
    _trainer(tmp_path, max_epochs, [recorder]).fit(model, datamodule=data)
    assert len(recorder.epochs) == max_epochs
    return model, recorder


def test_each_epoch_logs_the_auprc_of_its_own_scores(tmp_path: Path) -> None:
    _, recorder = _recorded(tmp_path, max_epochs=3)
    (_, first, _), *_, (_, last, _) = recorder.epochs
    assert not torch.equal(first, last)  # the scores move between epochs
    for logged, logits, label in recorder.epochs:
        score = logits.sigmoid().numpy()
        np.testing.assert_allclose(
            logged["validation/AUPRC"],
            average_precision_score(label.numpy(), score),
            rtol=1e-6,
        )
        np.testing.assert_allclose(
            logged["validation/AUROC"], roc_auc_score(label.numpy(), score), rtol=1e-6
        )


def test_the_validation_loss_is_weighted_like_training(tmp_path: Path) -> None:
    model, recorder = _recorded(tmp_path, max_epochs=1)
    assert torch.equal(model.criterion.pos_weight, POS_WEIGHT)
    ((logged, logits, label),) = recorder.epochs
    bce = nn.functional.binary_cross_entropy_with_logits(
        logits, label, pos_weight=POS_WEIGHT
    )
    np.testing.assert_allclose(logged["validation/loss"], float(bce), rtol=1e-6)


# --- steps ------------------------------------------------------------------------


def _batch() -> tuple[torch.Tensor, torch.Tensor, Any]:
    torch.manual_seed(1)
    x = torch.randn(6, DIM)
    y = torch.tensor([[1.0], [0.0], [0.0], [1.0], [0.0], [0.0]])
    return x, y, {"slide": ["s"] * 6, "x": torch.arange(6), "y": torch.zeros(6)}


def _unscaled(model: Any) -> Any:
    model.mean.zero_()
    model.scale.fill_(1.0)
    model.log = lambda *_, **__: None  # no trainer attached
    return model


def test_the_loss_weighs_each_tile_by_its_class() -> None:
    model = _unscaled(_model())
    model.criterion.pos_weight.fill_(1.5 / 0.75)  # w_pos / w_neg
    x, y, metadata = _batch()
    bce = nn.functional.binary_cross_entropy_with_logits(
        model.decode_head(x), y, reduction="none"
    )
    # the per-tile weighting by w_pos and w_neg, divided by the constant w_neg
    weights = torch.where(y == 1, 1.5, 0.75)
    torch.testing.assert_close(
        model.training_step((x, y, metadata)), (bce * weights).mean() / 0.75
    )


def test_without_weights_the_loss_is_the_mean_bce() -> None:
    model = _unscaled(_model(class_weighting=False))
    x, y, metadata = _batch()
    expected = nn.functional.binary_cross_entropy_with_logits(model.decode_head(x), y)
    torch.testing.assert_close(model.training_step((x, y, metadata)), expected)


def test_predict_step_gives_one_probability_per_tile() -> None:
    model = _unscaled(_model()).eval()
    x, _, metadata = _batch()
    with torch.no_grad():
        out = model.predict_step((x, metadata), 0)
        assert out.shape == (6,)
        torch.testing.assert_close(out, model(x).sigmoid().squeeze(1))


def test_only_the_head_is_optimised() -> None:
    model = _model(hidden_dims=(3,))
    optimizer = model.configure_optimizers()
    (group,) = optimizer.param_groups
    assert {id(p) for p in group["params"]} == {
        id(p) for p in model.decode_head.parameters()
    }
    assert (group["lr"], group["weight_decay"]) == (0.1, 0.05)


# --- the shuffle seed of a checkpoint (protocol §9) ---------------------------------


class PredictRecorder(Callback):
    """Counts the predict batches that ran."""

    def __init__(self) -> None:
        self.batches = 0

    def on_predict_batch_end(self, *_: Any, **__: Any) -> None:
        self.batches += 1


def _cv_data(
    tmp_path: Path, seed: int | None, val_fold: int = 1, *overrides: str
) -> DataModule:
    """A val fold of a split without mixed slides, so its labels can be shuffled."""
    from tests.test_embeddings import CV_CASES, CV_SLIDES
    from tests.test_embeddings import _write_split as write_cases

    root = tmp_path / "cv"
    uri = (
        str(root)
        if root.exists()
        else write_cases(root, CV_CASES, DIM, None, CV_SLIDES)
    )
    value = "null" if seed is None else seed
    return _data_module(
        uri,
        tmp_path / "hf",
        val_fold,
        3,
        f"data.train.shuffle_seed={value}",
        f"{URIS}.test_preliminary={uri}",
        *overrides,
    )


def _cv_checkpoint(tmp_path: Path, seed: int | None, val_fold: int = 1) -> Path:
    trainer = _trainer(tmp_path)
    trainer.fit(_model(), datamodule=_cv_data(tmp_path, seed, val_fold))
    trainer.save_checkpoint(tmp_path / f"seed_{seed}_fold_{val_fold}.ckpt")
    return tmp_path / f"seed_{seed}_fold_{val_fold}.ckpt"


_MISSING = object()


def _rewritten(ckpt: Path, seed: object, key: str = "shuffle_seed") -> Path:
    """A copy of ``ckpt`` with another value of ``key``, or without the key."""
    checkpoint = torch.load(ckpt, weights_only=True)
    if seed is _MISSING:
        del checkpoint[key]
    else:
        checkpoint[key] = seed
    path = ckpt.with_name(f"rewritten_{ckpt.name}")
    torch.save(checkpoint, path)
    return path


@pytest.mark.parametrize("seed", [None, 0, 3])
def test_a_checkpoint_records_its_shuffle_seed_and_loads_with_it(
    tmp_path: Path, seed: int | None
) -> None:
    ckpt = _cv_checkpoint(tmp_path, seed)
    saved = torch.load(ckpt, weights_only=True)["shuffle_seed"]  # plain types only
    assert saved == seed and type(saved) is type(seed)
    recorder = PredictRecorder()
    data = _cv_data(tmp_path, seed)
    _trainer(tmp_path, callbacks=[recorder]).predict(
        _model(), datamodule=data, ckpt_path=ckpt
    )
    assert recorder.batches > 0


@pytest.mark.parametrize(
    ("saved", "configured"), [(None, 0), (0, None), (3, None), (None, 3), (0, 3)]
)
def test_predict_refuses_a_checkpoint_of_another_shuffle_seed(
    tmp_path: Path, saved: int | None, configured: int | None
) -> None:
    ckpt = _rewritten(_cv_checkpoint(tmp_path, None), saved)
    recorder = PredictRecorder()
    data = _cv_data(tmp_path, configured)
    shown = ["null" if s is None else str(s) for s in (saved, configured, saved)]
    message = (
        "trained with shuffle_seed={}, the config has data.train.shuffle_seed={}: "
        "set data.train.shuffle_seed={}"
    ).format(*shown)
    with pytest.raises(ValueError, match=re.escape(message)):
        _trainer(tmp_path, callbacks=[recorder]).predict(
            _model(), datamodule=data, ckpt_path=ckpt
        )
    assert recorder.batches == 0  # nothing predicted, so nothing written


@pytest.mark.parametrize(("configured", "fails"), [(None, False), (0, True)])
def test_a_checkpoint_without_a_shuffle_seed_is_a_real_run(
    tmp_path: Path, configured: int | None, fails: bool
) -> None:
    ckpt = _rewritten(_cv_checkpoint(tmp_path, None), _MISSING)
    assert "shuffle_seed" not in torch.load(ckpt, weights_only=True)
    trainer = _trainer(tmp_path)
    data = _cv_data(tmp_path, configured)
    if fails:
        with pytest.raises(ValueError, match="trained with shuffle_seed=null"):
            trainer.predict(_model(), datamodule=data, ckpt_path=ckpt)
    else:
        trainer.predict(_model(), datamodule=data, ckpt_path=ckpt)


@pytest.mark.parametrize("stage", ["validate", "fit"])
@pytest.mark.parametrize(("saved", "configured"), [(None, 3), (3, None)])
def test_validate_and_a_resumed_fit_refuse_another_shuffle_seed(
    tmp_path: Path, stage: str, saved: int | None, configured: int | None
) -> None:
    ckpt = _rewritten(_cv_checkpoint(tmp_path, None), saved)
    data = _cv_data(tmp_path, configured)
    model = _model()
    before = model.decode_head.proj.weight.detach().clone()
    learned = torch.load(ckpt, weights_only=True)["state_dict"]
    assert not torch.equal(learned["decode_head.proj.weight"], before)
    with pytest.raises(ValueError, match=re.escape("set data.train.shuffle_seed")):
        getattr(_trainer(tmp_path, max_epochs=2), stage)(
            model, datamodule=data, ckpt_path=ckpt
        )
    # refused before the weights load
    assert torch.equal(model.decode_head.proj.weight, before)


# --- untrained heads (protocol §9) --------------------------------------------------


def _heads(n_heads: int = 50, hidden_dims: tuple[int, ...] = ()) -> UntrainedHeads:
    return UntrainedHeads(
        partial(EmbeddingClassifier, DIM, hidden_dims=hidden_dims, dropout=0.5),
        n_heads=n_heads,
        in_features=DIM,
        lr=0.1,
        weight_decay=0.05,
        class_weighting=True,
        min_std=1e-8,
    )


def _real_checkpoint(
    tmp_path: Path, hidden_dims: tuple[int, ...] = ()
) -> tuple[Path, DataModule]:
    data = _data_module(_write_split(tmp_path / "train"), tmp_path / "hf")
    trainer = _trainer(tmp_path)
    trainer.fit(_model(hidden_dims=hidden_dims), datamodule=data)
    trainer.save_checkpoint(tmp_path / "real.ckpt")
    return tmp_path / "real.ckpt", data


@pytest.mark.parametrize("hidden_dims", [(), (8,)])
def test_untrained_heads_take_only_the_scaler_from_the_checkpoint(
    tmp_path: Path, hidden_dims: tuple[int, ...]
) -> None:
    ckpt, data = _real_checkpoint(tmp_path, hidden_dims)
    heads = _heads(hidden_dims=hidden_dims)
    initial = {k: v.clone() for k, v in heads.heads.state_dict().items()}
    assert list(heads.decode_head.parameters()) == []
    out = _trainer(tmp_path).predict(heads, datamodule=data, ckpt_path=ckpt)
    assert out is not None
    learned = torch.load(ckpt, weights_only=True)["state_dict"]
    assert torch.equal(heads.mean, learned["mean"])
    assert torch.equal(heads.scale, learned["scale"])
    assert not heads.mean.isnan().any()
    loaded = heads.heads.state_dict()
    assert loaded.keys() == initial.keys()
    assert all(torch.equal(loaded[k], initial[k]) for k in initial)
    for head in heads.heads:
        for name, value in head.state_dict().items():
            assert not torch.equal(value, learned[f"decode_head.{name}"]), name


def test_untrained_heads_refuse_a_checkpoint_without_a_scaler(tmp_path: Path) -> None:
    ckpt, data = _real_checkpoint(tmp_path)
    checkpoint = torch.load(ckpt, weights_only=True)
    del checkpoint["state_dict"]["mean"], checkpoint["state_dict"]["scale"]
    torch.save(checkpoint, tmp_path / "no_scaler.ckpt")
    with pytest.raises(RuntimeError, match="no scaler"):
        _trainer(tmp_path).predict(
            _heads(), datamodule=data, ckpt_path=tmp_path / "no_scaler.ckpt"
        )


@pytest.mark.parametrize("seed", [0, 3])
def test_untrained_heads_refuse_a_shuffled_checkpoint_even_with_its_seed(
    tmp_path: Path, seed: int
) -> None:
    ckpt, _ = _real_checkpoint(tmp_path)
    shuffled = _rewritten(ckpt, seed)
    data = _data_module(
        _write_split(tmp_path / "again"),
        tmp_path / "hf",
        1,
        3,
        f"data.train.shuffle_seed={seed}",  # the same seed: still refused
    )
    recorder = PredictRecorder()
    with pytest.raises(ValueError, match=f"real run.*shuffle_seed={seed}$"):
        _trainer(tmp_path, callbacks=[recorder]).predict(
            _heads(), datamodule=data, ckpt_path=shuffled
        )
    assert recorder.batches == 0


@pytest.mark.parametrize("stage", ["fit", "validate"])
def test_untrained_heads_only_predict(tmp_path: Path, stage: str) -> None:
    data = _data_module(_write_split(tmp_path / "train"), tmp_path / "hf")
    with pytest.raises(ValueError, match="untrained heads only predict"):
        getattr(_trainer(tmp_path), stage)(_heads(), datamodule=data)


def test_the_heads_differ_and_each_is_its_own_seed(tmp_path: Path) -> None:
    torch.manual_seed(123)
    state = torch.get_rng_state()
    first = _heads()
    assert torch.equal(torch.get_rng_state(), state)  # the CPU generator is left
    seed_everything(7)
    second = _heads()  # seed_everything changes nothing
    for a, b in zip(first.heads, second.heads, strict=True):
        assert all(torch.equal(a.state_dict()[k], v) for k, v in b.state_dict().items())
    weights = [head.state_dict()["proj.weight"] for head in first.heads]
    assert len(weights) == 50
    assert not any(
        torch.equal(weights[i], weights[j]) for i in range(50) for j in range(i)
    )
    for k in (0, 49):  # head k is the decode head built after manual_seed(k)
        torch.manual_seed(k)
        alone = EmbeddingClassifier(DIM, hidden_dims=(), dropout=0.5)
        built = first.heads[k].state_dict()
        assert built.keys() == alone.state_dict().keys()
        assert all(torch.equal(built[n], v) for n, v in alone.state_dict().items())


# --- the fold of a checkpoint -------------------------------------------------------


def _fold_message(saved: int, configured: int) -> str:
    return re.escape(
        f"trained with val_fold={saved}, the config has data.train.val_fold="
        f"{configured}: set data.train.val_fold={saved} to use this checkpoint"
    )


@pytest.mark.parametrize("kind", ["classifier", "heads"])
@pytest.mark.parametrize("fold", [0, 3])
def test_a_checkpoint_records_its_val_fold_and_loads_with_it(
    tmp_path: Path, fold: int, kind: str
) -> None:
    ckpt = _cv_checkpoint(tmp_path, None, fold)
    saved = torch.load(ckpt, weights_only=True)["val_fold"]  # plain types only
    assert saved == fold and type(saved) is int
    recorder = PredictRecorder()
    model = _model() if kind == "classifier" else _heads()
    _trainer(tmp_path, callbacks=[recorder]).predict(
        model, datamodule=_cv_data(tmp_path, None, fold), ckpt_path=ckpt
    )
    assert recorder.batches > 0


@pytest.mark.parametrize("kind", ["classifier", "heads"])
@pytest.mark.parametrize("predict", ["val_fold", "test_preliminary"])
@pytest.mark.parametrize(("saved", "configured"), [(0, 1), (1, 0)])
def test_predict_refuses_a_checkpoint_of_another_fold(
    tmp_path: Path, saved: int, configured: int, predict: str, kind: str
) -> None:
    ckpt = _cv_checkpoint(tmp_path, None, saved)
    data = _cv_data(tmp_path, None, configured, f"data/predict={predict}")
    recorder = PredictRecorder()
    model = _model() if kind == "classifier" else _heads()
    with pytest.raises(ValueError, match=_fold_message(saved, configured)):
        _trainer(tmp_path, callbacks=[recorder]).predict(
            model, datamodule=data, ckpt_path=ckpt
        )
    assert recorder.batches == 0  # nothing predicted, so nothing written


@pytest.mark.parametrize("stage", ["validate", "fit"])
@pytest.mark.parametrize(("saved", "configured"), [(0, 1), (1, 0)])
def test_validate_and_a_resumed_fit_refuse_another_fold(
    tmp_path: Path, stage: str, saved: int, configured: int
) -> None:
    ckpt = _cv_checkpoint(tmp_path, None, saved)
    data = _cv_data(tmp_path, None, configured)
    model = _model()
    before = model.decode_head.proj.weight.detach().clone()
    learned = torch.load(ckpt, weights_only=True)["state_dict"]
    assert not torch.equal(learned["decode_head.proj.weight"], before)
    with pytest.raises(ValueError, match=_fold_message(saved, configured)):
        getattr(_trainer(tmp_path, max_epochs=2), stage)(
            model, datamodule=data, ckpt_path=ckpt
        )
    # refused before the weights load
    assert torch.equal(model.decode_head.proj.weight, before)


@pytest.mark.parametrize("kind", ["classifier", "heads"])
def test_a_checkpoint_without_a_val_fold_is_refused(tmp_path: Path, kind: str) -> None:
    ckpt = _rewritten(_cv_checkpoint(tmp_path, None), _MISSING, "val_fold")
    assert "val_fold" not in torch.load(ckpt, weights_only=True)
    recorder = PredictRecorder()
    model = _model() if kind == "classifier" else _heads()
    with pytest.raises(ValueError, match="does not record its val_fold"):
        _trainer(tmp_path, callbacks=[recorder]).predict(
            model, datamodule=_cv_data(tmp_path, None), ckpt_path=ckpt
        )
    assert recorder.batches == 0
