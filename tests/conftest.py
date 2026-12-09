from collections.abc import Iterator

import mlflow
import pytest


@pytest.fixture(autouse=True)
def _end_mlflow_run(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Ends a run a test left active in this process.

    The mlkit logger and autolog start the run in-process; a second in-process
    run in a later test would fail with "Run ... is already active". Taking
    ``monkeypatch`` ends the run before a test's tracking URI and working
    directory are restored.
    """
    yield
    if mlflow.active_run() is not None:
        mlflow.end_run()
