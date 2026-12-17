import inspect
import os
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import urlparse

import mlflow
import pytest


#: tracking URI schemes that stay on this machine
LOCAL_SCHEMES = ("file", "sqlite")
_ORIGINAL = "_ucd_original_tracking_uri"


def is_local(uri: str | None) -> bool:
    """Whether MLflow would track to this machine; no URI means ``./mlruns``."""
    return not uri or urlparse(uri).scheme in LOCAL_SCHEMES


def pytest_configure(config: pytest.Config) -> None:
    """Points MLflow at a fresh local store before any test module is imported.

    Lightning's ``MLFlowLogger`` reads ``MLFLOW_TRACKING_URI`` in a default
    argument, once, when it is imported. A test that sets the variable later
    cannot change it, so a session with a server URI (the trusted Jupyter
    session) would log a smoke run from an in-process ``python -m ml`` into
    the real experiment. Hooks run before collection, so before Lightning.
    """
    directory = tempfile.mkdtemp(prefix="ucd-mlflow-")
    setattr(config, _ORIGINAL, (directory, os.environ.get("MLFLOW_TRACKING_URI")))
    os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{Path(directory) / 'mlflow.db'}"


def pytest_unconfigure(config: pytest.Config) -> None:
    directory, original = getattr(config, _ORIGINAL)
    if original is None:
        os.environ.pop("MLFLOW_TRACKING_URI", None)
    else:
        os.environ["MLFLOW_TRACKING_URI"] = original
    shutil.rmtree(directory, ignore_errors=True)


def tracking_uris() -> dict[str, str | None]:
    """Every tracking URI an in-process run could use."""
    from lightning.pytorch.loggers import MLFlowLogger

    frozen = inspect.signature(MLFlowLogger).parameters["tracking_uri"].default
    return {
        "MLFLOW_TRACKING_URI": os.environ.get("MLFLOW_TRACKING_URI"),
        "Lightning MLFlowLogger default": frozen,
    }


def remote_uris(uris: dict[str, str | None]) -> dict[str, str]:
    """The URIs that are not local, as scheme and host only (a URI can carry a login)."""
    return {
        name: f"{urlparse(uri).scheme}://{urlparse(uri).hostname}"
        for name, uri in uris.items()
        if uri and not is_local(uri)
    }


def check_local() -> None:
    """Fails the current test when ``tracking_uris`` holds a remote URI."""
    remote = remote_uris(tracking_uris())
    if remote:
        pytest.fail(f"MLflow tracking URI is not local: {remote}", pytrace=False)


@pytest.fixture(autouse=True)
def _local_tracking_uri() -> None:
    """Fails a test that could reach a tracking server instead of running it."""
    check_local()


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
