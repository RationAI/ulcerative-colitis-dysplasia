"""The tests never track to an MLflow server."""

import os

import pytest

from tests.conftest import check_local, is_local, remote_uris, tracking_uris


@pytest.mark.parametrize(
    "uri", [None, "", "sqlite:////tmp/m/mlflow.db", "file:///tmp/mlruns"]
)
def test_a_file_or_sqlite_uri_or_none_is_local(uri: str | None) -> None:
    assert is_local(uri)


@pytest.mark.parametrize(
    "uri",
    [
        "http://mlflow.rationai-mlflow:5000/",
        "https://mlflow.rationai.cloud.e-infra.cz/",
        "databricks",
        "databricks://profile",
    ],
)
def test_a_server_uri_is_not_local(uri: str) -> None:
    assert not is_local(uri)


def test_the_session_tracks_to_a_local_store_lightning_also_sees() -> None:
    from lightning.pytorch.loggers import MLFlowLogger

    uri = os.environ["MLFLOW_TRACKING_URI"]
    assert uri.startswith("sqlite:///") and "ucd-mlflow-" in uri
    assert MLFlowLogger(experiment_name="e")._tracking_uri == uri
    assert tracking_uris() == {
        "MLFLOW_TRACKING_URI": uri,
        "Lightning MLFlowLogger default": uri,
    }
    assert remote_uris(tracking_uris()) == {}


def test_a_remote_uri_is_named_without_its_login() -> None:
    uris = {
        "a": "https://user:secret-token@mlflow.example.org/",
        "b": "sqlite:////tmp/m.db",
        "c": None,
    }
    assert remote_uris(uris) == {"a": "https://mlflow.example.org"}


def test_a_remote_uri_in_the_environment_fails_the_test(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://user:token@mlflow.example.org/")
    with pytest.raises(pytest.fail.Exception) as failure:
        check_local()
    assert "https://mlflow.example.org" in str(failure.value)
    assert "token" not in str(failure.value)
