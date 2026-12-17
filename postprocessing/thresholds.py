"""The operating threshold of each fold: Youden's J on its validation tiles.

A stage of its own: the thresholds are chosen once, on the validation fold
of each fold model (``data/predict=val_fold``), saved, and read back as a
recorded result by everything that applies them (``frac_above_thr``). They
are never chosen on test_preliminary or test_final (protocol §8).

The threshold is the distinct tile prediction with the largest J =
sensitivity + specificity - 1 at ``prediction >= t``, kept in the stored
dtype of the predictions and saved so that it reads back to the same value.
It is a function of the data, not of rounding:

- J is compared exactly on the counts (``tp * n_neg - fp * n_pos``), so a tie
  is a true tie, not a tie in the last bit;
- every distinct prediction is a candidate; nothing is pruned.

On an exact tie the HIGHEST threshold wins. That is a chosen rule, not a
derived truth: the model's known weakness is over-calling (68 % of the
unannotated tiles of positive slides are above the threshold), so at equal
J the more specific operating point is the right side to err on. When no
threshold beats J = 0 (predict nothing), the threshold is 1.0, as in B-E.

DEVIATION from B-E (``youden_threshold``, ``ml/huncrc_eval.py:22``): B-E took
``argmax(tpr - fpr)`` on floats over the thresholds sklearn's ``roc_curve``
keeps after ``drop_intermediate``. On an exact tie, rounding in ``tpr - fpr``
and the pruning decided which threshold came out: 4 of 20 000 random small
sets with ties gave another threshold with ``drop_intermediate`` on or off.
Comparability with B-E thresholds is gone anyway (IBD-45 tile filter, new
labels), so nothing is lost.

Run: ``python -m postprocessing.thresholds embedding_model=<model>
cache_dir=<dir> predictions='{0: <uri>, ...}'``, one ``val_fold``
prediction run per fold of the split (``configs/postprocessing/thresholds.yaml``).
"""

import hashlib
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path

import hydra
import mlflow
import numpy as np
import pandas as pd
import yaml
from omegaconf import DictConfig
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.data.datasets import SlidesTilesLoader
from rationai.mlkit.lightning.loggers import MLFlowLogger

from ml._mlflow_compat import apply_mlflow_compat_patch
from ml.data.datasets.embeddings import label_tile_table
from ml.data.datasets.labels import NEGATIVE, POSITIVE
from ml.data.splits import check_splits
from ml.environment import environment
from postprocessing.predictions import join_predictions, read_predictions
from postprocessing.roc import roc_counts


#: the only split whose folds may choose a threshold (its validation folds)
VALIDATION_SPLIT = "train"


def youden_threshold(target: np.ndarray, score: np.ndarray) -> np.generic:
    """The threshold with the largest exact J (module docstring), in ``score``'s dtype.

    Raises:
        ValueError: If a class is missing; no threshold can be chosen then.
    """
    target = np.asarray(target)
    score = np.asarray(score)
    n_pos, n_neg = int((target == 1).sum()), int((target == 0).sum())
    if not n_pos or not n_neg:
        raise ValueError(f"both classes are needed, got {n_pos} pos, {n_neg} neg")
    thresholds, true_pos, false_pos = roc_counts(target, score)
    # J * n_pos * n_neg, in integers: exact
    j = true_pos * n_neg - false_pos * n_pos
    if j.max() <= 0:  # predicting nothing (J = 0) is as good: the top
        return score.dtype.type(1.0)
    return thresholds[np.flatnonzero(j == j.max())[0]]  # highest first


def _check_validation_split(split: str) -> None:
    check_splits([split])
    if split != VALIDATION_SPLIT:
        raise ValueError(
            f"thresholds are chosen on the validation folds ({VALIDATION_SPLIT}),"
            f" never on {split}"
        )


def fold_thresholds(folds: Mapping[int, pd.DataFrame], split: str) -> pd.DataFrame:
    """The Youden threshold of every fold, one row per fold.

    ``folds`` maps a fold to its joined validation tiles (``join_predictions``
    of the fold model's ``val_fold`` predictions); only tiles labelled 1 or 0
    count. ``split`` names where the tiles come from and must be the
    validation split. Next to each threshold: its dtype, J, sensitivity and
    specificity at ``prediction >= threshold``, and n.

    Raises:
        PermissionError: If ``split`` is test_final.
        ValueError: If ``split`` is any other split than the validation one.
    """
    _check_validation_split(split)
    rows = {}
    for fold, joined in folds.items():
        labelled = joined[joined["label"].isin([POSITIVE, NEGATIVE])]
        target = (labelled["label"] == POSITIVE).to_numpy()
        score = labelled["prediction"].to_numpy()
        threshold = youden_threshold(target.astype(int), score)
        sensitivity = float((score[target] >= threshold).mean())
        specificity = float((score[~target] < threshold).mean())
        rows[fold] = {
            "threshold": threshold,
            "dtype": str(score.dtype),
            "youden_j": sensitivity + specificity - 1,
            "sensitivity": sensitivity,
            "specificity": specificity,
            "n_pos": int(target.sum()),
            "n_neg": int((~target).sum()),
        }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("fold")


def write_thresholds(thresholds: pd.DataFrame, path: Path) -> None:
    """Saves ``fold_thresholds`` as YAML, atomically: a partial file never exists.

    The threshold is written as the shortest decimal of its float64 value,
    which reads back to the same value in the recorded dtype.
    """
    # to_dict gives Python scalars: a float32 threshold widens to float exactly
    records = {int(fold): row for fold, row in thresholds.to_dict("index").items()}
    partial = path.with_name(f".{path.name}.partial")
    partial.write_text(yaml.safe_dump(records, sort_keys=True))
    os.replace(partial, path)


def read_thresholds(path: Path) -> dict[int, np.generic]:
    """The threshold of every fold saved by ``write_thresholds``, in its dtype."""
    records = yaml.safe_load(path.read_text())
    return {
        int(fold): np.dtype(record["dtype"]).type(record["threshold"])
        for fold, record in records.items()
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@with_cli_args(["+postprocessing=thresholds"])
@hydra.main(config_path="../configs", config_name="postprocessing", version_base=None)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    _check_validation_split(config.split)  # before anything is downloaded
    apply_mlflow_compat_patch()
    logger.log_hyperparams(environment())
    slides, tiles = SlidesTilesLoader.load_slides_and_tiles(
        [],
        [config.uri],
        {"path": "parquet", "split": "train", "cache_dir": config.cache_dir},
    )
    labels = hydra.utils.instantiate(config.labels)
    tiles = label_tile_table(config.split, tiles, slides, labels)
    tiles = tiles.select_columns(["slide_id", "x", "y", "label"]).to_pandas()
    slides = slides.select_columns(["id", "path", "fold"]).to_pandas()
    if set(config.predictions) != set(slides["fold"]):
        raise ValueError(
            f"one prediction run per fold of {config.split} is needed:"
            f" folds {sorted(set(slides['fold']))}, runs for {sorted(config.predictions)}"
        )
    fold_of = tiles["slide_id"].map(slides.set_index("id")["fold"])
    folds, inputs = {}, []
    with tempfile.TemporaryDirectory() as tmp:
        for fold, uri in config.predictions.items():
            directory = Path(
                mlflow.artifacts.download_artifacts(uri, dst_path=f"{tmp}/{fold}")
            )
            folds[fold] = join_predictions(
                tiles[fold_of == fold], slides, read_predictions(directory)
            )
            inputs += [
                {"fold": fold, "uri": uri, "file": path.name, "sha256": _sha256(path)}
                for path in sorted(directory.glob("*.parquet"))
            ]
        out = Path(tmp, "thresholds")
        out.mkdir()
        write_thresholds(fold_thresholds(folds, config.split), out / "thresholds.yaml")
        pd.DataFrame(inputs).to_csv(out / "inputs.csv", index=False)
        logger.log_artifacts(str(out), "thresholds")


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
