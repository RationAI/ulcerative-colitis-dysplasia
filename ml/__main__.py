from random import randint

import hydra
from lightning import seed_everything
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import Trainer, autolog
from rationai.mlkit.lightning.loggers import MLFlowLogger

from ml._mlflow_compat import apply_mlflow_compat_patch
from ml.environment import environment
from preprocessing.mlflow_status import fail_run_on_error


# replace=True: the tests import this module and also run it as python -m ml
OmegaConf.register_new_resolver(
    "random_seed", lambda: randint(0, 2**31), use_cache=True, replace=True
)


def shuffled_labels(seed: int | None) -> str:
    """What a run name and description add for a shuffled-label run (§9)."""
    return "" if seed is None else f", shuffled labels seed {seed}"


OmegaConf.register_new_resolver("shuffled_labels", shuffled_labels, replace=True)


@hydra.main(config_path="../configs", config_name="ml", version_base=None)
@fail_run_on_error  # a run that raises ends FAILED, not FINISHED by MLflow's exit hook
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    # checkpoint: ??? in ml/predict.yaml cannot override ml.yaml's null, so a
    # predict run without one would die in lightning's checkpoint connector,
    # with a message that says nothing about the config. Falsy, not just None,
    # because a shell substitution (`$(cat ...)`) can also give an empty string
    if config.mode == "predict" and not config.checkpoint:
        raise ValueError("predict needs a trained model: set checkpoint=<path or URI>")
    apply_mlflow_compat_patch()
    run_environment = environment()
    print(run_environment)  # in the job log before training
    logger.log_hyperparams(run_environment)
    seed_everything(config.seed, workers=True)

    data = hydra.utils.instantiate(
        config.data,
        _recursive_=False,  # to avoid instantiating all the datasets
    )
    model = hydra.utils.instantiate(config.model)

    trainer = hydra.utils.instantiate(config.trainer, _target_=Trainer, logger=logger)
    getattr(trainer, config.mode)(model, datamodule=data, ckpt_path=config.checkpoint)


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
