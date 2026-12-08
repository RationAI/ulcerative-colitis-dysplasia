"""The DataModule of one validation fold over HunCRC tile embeddings."""

from collections.abc import Iterable
from typing import Any, cast

import torch
from hydra.utils import instantiate
from lightning import LightningDataModule
from omegaconf import DictConfig
from torch import Tensor
from torch.utils.data import DataLoader

from ml.data.datasets.embeddings import SlideEmbeddings, class_weights, fit_scaler
from ml.typing import Input, PredictInput


class DataModule(LightningDataModule):
    """Train, val and predict datasets, standardised with a scaler fitted on train.

    ``setup("fit")`` fits the scaler and the class weights on the training
    tiles after the negative cap. Both are part of ``state_dict``, so a
    standalone ``validate`` or ``predict`` takes them from the checkpoint.
    Lightning restores the state only after ``setup``, so the scaler is
    applied, and its absence detected, in ``on_after_batch_transfer``.
    ``predict`` gives one loader per slide with ``predict_num_workers``
    workers. There is no test stage: the evaluation runs on the predictions.
    ``embedding_model`` only selects the split URIs in the config.
    """

    def __init__(
        self,
        batch_size: int,
        num_workers: int = 0,
        *,
        embedding_model: str,
        min_std: float,
        predict_num_workers: int,
        **datasets: DictConfig,
    ) -> None:
        super().__init__()
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.embedding_model = embedding_model
        self.min_std = min_std
        self.predict_num_workers = predict_num_workers
        self.datasets = datasets
        self.mean: Tensor | None = None
        self.scale: Tensor | None = None
        self.class_weights: tuple[float, float] | None = None

    def setup(self, stage: str) -> None:
        match stage:
            case "fit":
                self.train = instantiate(self.datasets["train"])
                self.val = instantiate(self.datasets["val"])
                train = cast("list[SlideEmbeddings]", self.train.datasets)
                scaler = fit_scaler(train, self.batch_size, self.min_std)
                self.mean = torch.from_numpy(scaler.mean_).float()
                self.scale = torch.from_numpy(scaler.scale_).float()
                self.class_weights = class_weights(train)
            case "validate":
                self.val = instantiate(self.datasets["val"])
            case "predict":
                self.predict = instantiate(self.datasets["predict"])

    def train_dataloader(self) -> Iterable[Input]:
        return DataLoader(
            self.train,
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
        )

    def val_dataloader(self) -> Iterable[Input]:
        return DataLoader(
            self.val,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
        )

    def predict_dataloader(self) -> list[DataLoader[Any]]:
        # one loader per slide, as in the reference repos; with a loader per
        # slide, workers are not kept alive between them
        return [
            DataLoader(
                dataset,
                batch_size=self.batch_size,
                num_workers=self.predict_num_workers,
                persistent_workers=False,
            )
            for dataset in self.predict.datasets
        ]

    def on_after_batch_transfer[B: (Input, PredictInput)](
        self, batch: B, dataloader_idx: int
    ) -> B:
        if self.mean is None or self.scale is None:
            raise RuntimeError(
                "no scaler: run fit, or load a checkpoint that holds the "
                f"{type(self).__qualname__} state"
            )
        embedding = batch[0]
        if self.mean.device != embedding.device:
            self.mean = self.mean.to(embedding.device)
            self.scale = self.scale.to(embedding.device)
        # applied by hand, not with StandardScaler.transform(): with_mean and
        # with_std of the scaler have no effect here
        scaled = (embedding - self.mean) / self.scale
        return cast("B", (scaled, *batch[1:]))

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
