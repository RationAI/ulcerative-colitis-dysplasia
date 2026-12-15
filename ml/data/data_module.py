"""The DataModule of one validation fold over HunCRC tile embeddings."""

from collections.abc import Iterable
from typing import Any

from hydra.utils import instantiate
from lightning import LightningDataModule
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from ml.typing import Input


class DataModule(LightningDataModule):
    """Train, val and predict datasets of one validation fold; holds no state.

    The scaler and the class weights belong to the model (``TileClassifier``),
    which fits them on ``train`` after the negative cap. ``predict`` gives
    one loader per slide with ``predict_num_workers`` workers. There is no
    test stage: the evaluation runs on the predictions. ``embedding_model``
    only selects the split URIs in the config.
    """

    def __init__(
        self,
        batch_size: int,
        num_workers: int = 0,
        *,
        embedding_model: str,
        predict_num_workers: int,
        **datasets: DictConfig,
    ) -> None:
        super().__init__()
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.embedding_model = embedding_model
        self.predict_num_workers = predict_num_workers
        self.datasets = datasets

    def setup(self, stage: str) -> None:
        match stage:
            case "fit":
                self.train = instantiate(self.datasets["train"])
                self.val = instantiate(self.datasets["val"])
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
