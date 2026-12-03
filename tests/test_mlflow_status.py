"""A crashed run must end as FAILED; every run uses a local MLflow database.

The status is written when the process exits, so each case is a subprocess.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from mlflow import MlflowClient


REPO = Path(__file__).resolve().parents[1]

SCRIPT = """
import hydra, mlflow
from preprocessing.mlflow_status import fail_run_on_error

@hydra.main(config_path=None, version_base=None)
@fail_run_on_error
def main(config):
    mlflow.start_run()
    {body}

main()
"""


def _run(code: str, tmp_path: Path, *args: str) -> tuple[int, list[str]]:
    """Exit code of the process and the status of every MLflow run it made."""
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    env = {k: v for k, v in os.environ.items() if not k.startswith("MLFLOW_")}
    env |= {"MLFLOW_TRACKING_URI": uri, "PYTHONPATH": str(REPO)}
    script = tmp_path / "script.py"
    script.write_text(code)
    process = subprocess.run(
        [sys.executable, str(script), *args], cwd=tmp_path, env=env, check=False
    )
    client = MlflowClient(uri)
    experiments = [e.experiment_id for e in client.search_experiments()]
    return process.returncode, [
        run.info.status for run in client.search_runs(experiments)
    ]


@pytest.mark.parametrize(
    ("body", "status"),
    [
        ("pass", "FINISHED"),
        ("raise ValueError('crash')", "FAILED"),
        ("raise KeyboardInterrupt", "FAILED"),
        ("raise SystemExit(1)", "FAILED"),
    ],
)
def test_run_status(body: str, status: str, tmp_path: Path) -> None:
    exit_code, statuses = _run(SCRIPT.format(body=body), tmp_path)
    assert statuses == [status]
    assert (exit_code == 0) == (status == "FINISHED")
