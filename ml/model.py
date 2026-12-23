"""The tile classifier: a decode head over standardised frozen embeddings."""

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

import torch
from lightning import LightningModule
from torch import Tensor, nn
from torch.optim import AdamW
from torchmetrics import MetricCollection
from torchmetrics.classification import BinaryAUROC, BinaryAveragePrecision

from ml.data.datasets.embeddings import SlideEmbeddings, class_weights, fit_scaler
from ml.typing import Input, Outputs, PredictInput


if TYPE_CHECKING:
    from ml.data import DataModule


def _yaml(seed: int | None) -> str:
    return "null" if seed is None else str(seed)


class TileClassifier(LightningModule):
    """Standardises the embedding with the training statistics, then ``decode_head``.

    ``setup("fit")`` fits the scaler on the capped training tiles of the
    DataModule and copies its exact mean and scale into buffers, so they are
    saved in the checkpoint with the weights; validate and predict from a
    checkpoint use them, and without one they refuse to run. Dimensions whose
    std is below ``min_std`` are not scaled (see ``fit_scaler``).

    With ``class_weighting`` ``setup("fit")`` sets the ``pos_weight`` of the BCE
    to ``w_pos / w_neg`` (see ``class_weights``), so that both classes weigh the
    same; without it ``pos_weight`` stays 1. The criterion is built in
    ``__init__``, so ``criterion.pos_weight`` is in every state_dict and a
    training checkpoint loads into a model built for validate or predict. A
    resumed fit takes ``pos_weight`` from the checkpoint, which Lightning loads
    after ``setup``; it is the same value, because the cap is seeded and reads
    the tiles in a fixed order. The validation loss uses the same criterion as
    the training loss, so the two curves are comparable.

    A checkpoint records the ``data.train.shuffle_seed`` it was trained with
    (protocol §9), and loading it (predict, validate, a resumed fit) needs the
    same value in the config, so predictions of a shuffled-label model are
    never logged as a real run's. A checkpoint without the key is a real run.
    It also records ``data.train.val_fold``, and loading it needs the same
    fold, ``data/predict=test_preliminary`` included, so a fold's predictions
    always come from that fold's model. A checkpoint without the fold is
    refused, because its fold is unknown.
    """

    mean: Tensor
    scale: Tensor

    def __init__(
        self,
        decode_head: nn.Module,
        in_features: int,
        lr: float,
        weight_decay: float,
        class_weighting: bool,
        min_std: float,
    ) -> None:
        super().__init__()
        self.decode_head = decode_head
        self.lr = lr
        self.weight_decay = weight_decay
        self.class_weighting = class_weighting
        self.min_std = min_std
        # NaN until fitted or loaded, so a missing scaler cannot go unnoticed
        self.register_buffer("mean", torch.full((in_features,), torch.nan))
        self.register_buffer("scale", torch.full((in_features,), torch.nan))
        self.criterion = nn.BCEWithLogitsLoss(pos_weight=torch.ones(1))
        self.val_metrics = MetricCollection(
            {"AUROC": BinaryAUROC(), "AUPRC": BinaryAveragePrecision()},
            prefix="validation/",
        )

    def setup(self, stage: str) -> None:
        if stage != "fit":
            return
        # Lightning sets trainer.datamodule at run time, it is not typed
        data = cast("DataModule", self.trainer.datamodule)  # type: ignore[attr-defined]
        train = cast("list[SlideEmbeddings]", data.train.datasets)
        scaler = fit_scaler(train, data.batch_size, self.min_std)
        self.mean.copy_(torch.from_numpy(scaler.mean_))
        self.scale.copy_(torch.from_numpy(scaler.scale_))
        if self.class_weighting:
            w_neg, w_pos = class_weights(train)
            cast("Tensor", self.criterion.pos_weight).fill_(w_pos / w_neg)

    def _train_config(self) -> Any:
        """``data.train`` of the attached DataModule."""
        data = cast("DataModule", self.trainer.datamodule)  # type: ignore[attr-defined]
        return data.datasets["train"]

    def _shuffle_seed(self) -> int | None:
        """``data.train.shuffle_seed``; missing is null."""
        seed = self._train_config().get("shuffle_seed")
        # an int, not an OmegaConf node: the checkpoint loads with weights_only
        return None if seed is None else int(seed)

    def _val_fold(self) -> int:
        """``data.train.val_fold``, the fold the model was not trained on."""
        return int(self._train_config()["val_fold"])

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        checkpoint["shuffle_seed"] = self._shuffle_seed()
        checkpoint["val_fold"] = self._val_fold()

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        # called before the weights load, so nothing runs on a mismatch
        saved, configured = checkpoint.get("shuffle_seed"), self._shuffle_seed()
        if saved != configured:
            raise ValueError(
                f"the checkpoint was trained with shuffle_seed={_yaml(saved)}, "
                f"the config has data.train.shuffle_seed={_yaml(configured)}: "
                f"set data.train.shuffle_seed={_yaml(saved)} to use this checkpoint"
            )
        if "val_fold" not in checkpoint:
            raise ValueError(
                "the checkpoint does not record its val_fold, so its fold is "
                "unknown: use a checkpoint that records it"
            )
        saved_fold, fold = checkpoint["val_fold"], self._val_fold()
        if saved_fold != fold:
            raise ValueError(
                f"the checkpoint was trained with val_fold={saved_fold}, "
                f"the config has data.train.val_fold={fold}: "
                f"set data.train.val_fold={saved_fold} to use this checkpoint"
            )

    def _check_scaler(self) -> None:
        if self.mean.isnan().any() or self.scale.isnan().any():
            raise RuntimeError(
                "no scaler: run fit, or load a checkpoint of a fitted model"
            )

    def on_validation_start(self) -> None:
        self._check_scaler()

    def on_predict_start(self) -> None:
        self._check_scaler()

    def forward(self, x: Tensor) -> Outputs:
        return self.decode_head((x - self.mean) / self.scale)

    def training_step(self, batch: Input) -> Tensor:
        inputs, targets, _ = batch
        loss = self.criterion(self(inputs), targets)
        self.log(
            "train/loss", loss, batch_size=len(inputs), on_step=True, prog_bar=True
        )
        return loss

    def validation_step(self, batch: Input) -> None:
        inputs, targets, _ = batch
        logits = self(inputs)
        loss = self.criterion(logits, targets)
        self.log(
            "validation/loss",
            loss,
            batch_size=len(inputs),
            on_epoch=True,
            prog_bar=True,
        )
        self.val_metrics.update(logits.sigmoid().squeeze(1), targets.squeeze(1).int())

    def on_validation_epoch_end(self) -> None:
        self.log_dict(self.val_metrics.compute())
        self.val_metrics.reset()

    def predict_step(
        self, batch: PredictInput, batch_idx: int, dataloader_idx: int = 0
    ) -> Outputs:
        # one loader per slide: Lightning requires dataloader_idx here
        return self(batch[0]).sigmoid().squeeze(1)

    def configure_optimizers(self) -> AdamW:
        return AdamW(
            self.decode_head.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )


class UntrainedHeads(TileClassifier):
    """``n_heads`` untrained decode heads over the scaler of a real checkpoint.

    The null of the shuffled-label check (protocol §9). Head k is
    ``decode_head()`` built after ``torch.manual_seed(k)`` in a forked CPU RNG,
    so it depends on k alone, not on ``seed_everything``, and the CPU generator
    is left as it was. ``torch.manual_seed`` also seeds CUDA and the other
    accelerators, which the fork does not restore: their generators end
    seeded with ``n_heads - 1``. The heads live in ``heads``; ``decode_head``
    is empty.
    Loading is not strict, because the checkpoint's learned ``decode_head``
    has no counterpart: only ``mean``, ``scale`` and the unused ``pos_weight``
    load, the heads keep their initial weights, and without a scaler in the
    checkpoint ``_check_scaler`` refuses to predict. The scaler must be a real
    run's: a checkpoint with a ``shuffle_seed`` is refused whatever the config
    says. Predict only; one pass gives an ``(N, n_heads)`` score per tile,
    which ``TilePredictions`` writes as ``head_0``..``head_<n_heads - 1>``.
    """

    def __init__(
        self, decode_head: Callable[[], nn.Module], n_heads: int, **kwargs: Any
    ) -> None:
        super().__init__(decode_head=nn.Identity(), **kwargs)
        self.strict_loading = False
        heads = []
        for seed in range(n_heads):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                heads.append(decode_head())
        self.heads = nn.ModuleList(heads)

    def setup(self, stage: str) -> None:
        if stage != "predict":
            raise ValueError("untrained heads only predict, with checkpoint=<real run>")

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        saved = checkpoint.get("shuffle_seed")
        if saved is not None:
            raise ValueError(
                "untrained heads need the scaler of a real run, the checkpoint "
                f"was trained with shuffle_seed={saved}"
            )
        super().on_load_checkpoint(checkpoint)

    def forward(self, x: Tensor) -> Outputs:
        x = (x - self.mean) / self.scale
        return torch.cat([head(x) for head in self.heads], dim=1)

    def predict_step(
        self, batch: PredictInput, batch_idx: int, dataloader_idx: int = 0
    ) -> Outputs:
        return self(batch[0]).sigmoid()  # (N, n_heads), also for one head
