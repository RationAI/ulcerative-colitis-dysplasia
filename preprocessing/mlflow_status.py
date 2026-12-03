from collections.abc import Callable
from functools import wraps

import mlflow
from omegaconf import DictConfig


def fail_run_on_error(
    main: Callable[[DictConfig], None],
) -> Callable[[DictConfig], None]:
    """End the MLflow run as FAILED when ``main`` raises.

    Hydra turns the exception into ``sys.exit(1)``, and MLflow's exit hook then
    ends any active run as FINISHED. Use this between ``hydra.main`` and
    ``autolog``, so errors inside ``autolog`` are covered too.
    """

    @wraps(main)
    def wrapper(config: DictConfig) -> None:
        try:
            main(config)
        except BaseException:  # also KeyboardInterrupt and SystemExit
            mlflow.end_run("FAILED")
            raise

    return wrapper
