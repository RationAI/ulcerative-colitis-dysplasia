import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, cast

import pandas as pd
import torch
from lightning import LightningModule, Trainer
from rationai.mlkit.lightning.loggers import MLFlowLogger
from ratiopath.lightning.callbacks import MultiloaderLifecycle
from torch import Tensor

from ml.typing import Outputs, PredictInput


if TYPE_CHECKING:
    from ml.data import DataModule
    from ml.data.datasets.embeddings import SlidePredictEmbeddings


log = logging.getLogger(__name__)


class TilePredictions(MultiloaderLifecycle):  # type: ignore[misc]  # ratiopath has no py.typed
    """Writes one ``<slide>.parquet`` (x, y, prediction) per predicted slide.

    The rows keep the dataset's ``(x, y)`` order; the files are logged to the
    MLflow run under ``artifact_path`` at the end of the predict epoch. A slide
    without tiles gets no loader batch and so no file, with a warning: the
    evaluation reads a missing file as a slide with no tiles. Consumers join
    the files on ``(slide, x, y)``, never by row position.

    A model with a 2-D output (``UntrainedHeads``) gets one column per head in
    place of ``prediction``: x, y, ``head_0``, ``head_1``, ... Such files are
    not prediction files: ``read_predictions`` refuses them.
    """

    def __init__(self, artifact_path: str = "predictions") -> None:
        super().__init__()
        self.artifact_path = artifact_path
        self._dir: TemporaryDirectory[str] | None = None
        self._slide = ""
        self._columns: dict[str, list[Tensor]] = {}

    @staticmethod
    def _datasets(trainer: Trainer) -> "list[SlidePredictEmbeddings]":
        data = cast("DataModule", trainer.datamodule)  # type: ignore[attr-defined]
        return cast("list[SlidePredictEmbeddings]", data.predict.datasets)

    def on_predict_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self._dir = TemporaryDirectory()
        for dataset in self._datasets(trainer):
            if len(dataset) == 0:
                log.warning("Slide %s has no tiles: no prediction file", dataset.slide)

    def on_predict_dataloader_start(
        self, trainer: Trainer, pl_module: LightningModule, dataloader_idx: int
    ) -> None:
        # the loaders are the predicted slides only (e.g. one fold), not
        # every slide of the split, so not predict.slides[dataloader_idx]
        self._slide = self._datasets(trainer)[dataloader_idx].slide
        self._columns = {"x": [], "y": [], "prediction": []}

    def on_predict_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: Outputs,
        batch: PredictInput,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        _, metadata = batch
        self._columns["x"].append(metadata["x"].cpu())
        self._columns["y"].append(metadata["y"].cpu())
        self._columns["prediction"].append(outputs.detach().float().cpu())

    def on_predict_dataloader_end(
        self, trainer: Trainer, pl_module: LightningModule, dataloader_idx: int
    ) -> None:
        assert self._dir is not None
        columns = {k: torch.cat(v).numpy() for k, v in self._columns.items()}
        if columns["prediction"].ndim == 2:
            heads = columns.pop("prediction")
            columns |= {f"head_{k}": heads[:, k] for k in range(heads.shape[1])}
        table = pd.DataFrame(columns)
        table.to_parquet(Path(self._dir.name, f"{self._slide}.parquet"), index=False)

    def on_predict_epoch_end(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        super().on_predict_epoch_end(trainer, pl_module)  # writes the last slide
        assert self._dir is not None
        assert isinstance(trainer.logger, MLFlowLogger)
        trainer.logger.log_artifacts(self._dir.name, self.artifact_path)
        self._dir.cleanup()
        self._dir = None
