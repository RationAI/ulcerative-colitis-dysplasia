"""The DataModule of one validation fold over HunCRC tile embeddings."""

from typing import Any, cast

import torch
from omegaconf import DictConfig
from torch import Tensor

from ml.data.data_module import DataModule
from ml.data.datasets.embeddings import SlideEmbeddings, class_weights, fit_scaler
from ml.typing import Input


class TileDataModule(DataModule):
    """``DataModule`` that standardises embeddings with a scaler fitted on train.

    ``setup("fit")`` fits the scaler and the class weights on the training
    tiles after the negative cap. Both are part of ``state_dict``, so a
    standalone ``validate`` takes them from the checkpoint. Lightning restores
    the state only after ``setup``, so the scaler is applied, and its absence
    detected, in ``on_after_batch_transfer``.
    """

    def __init__(
        self,
        batch_size: int,
        num_workers: int = 0,
        *,
        min_std: float,
        **datasets: DictConfig,
    ) -> None:
        super().__init__(batch_size, num_workers, **datasets)
        self.min_std = min_std
        self.mean: Tensor | None = None
        self.scale: Tensor | None = None
        self.class_weights: tuple[float, float] | None = None

    def setup(self, stage: str) -> None:
        super().setup(stage)
        if stage == "fit":
            train = cast("list[SlideEmbeddings]", self.train.datasets)
            scaler = fit_scaler(train, self.batch_size, self.min_std)
            self.mean = torch.from_numpy(scaler.mean_).float()
            self.scale = torch.from_numpy(scaler.scale_).float()
            self.class_weights = class_weights(train)

    def on_after_batch_transfer(self, batch: Input, dataloader_idx: int) -> Input:
        if self.mean is None or self.scale is None:
            raise RuntimeError(
                "no scaler: run fit, or load a checkpoint that holds the "
                f"{type(self).__qualname__} state"
            )
        embedding, label, metadata = batch
        if self.mean.device != embedding.device:
            self.mean = self.mean.to(embedding.device)
            self.scale = self.scale.to(embedding.device)
        # applied by hand, not with StandardScaler.transform(): with_mean and
        # with_std of the scaler have no effect here
        return (embedding - self.mean) / self.scale, label, metadata

    def state_dict(self) -> dict[str, Any]:
        if self.mean is None or self.scale is None:
            return {}
        return {
            "mean": self.mean.cpu(),
            "scale": self.scale.cpu(),
            "class_weights": self.class_weights,
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.mean = state_dict["mean"]
        self.scale = state_dict["scale"]
        self.class_weights = state_dict["class_weights"]
