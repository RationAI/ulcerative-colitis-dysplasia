import subprocess
from pathlib import Path
from typing import Any

import lightning
import numpy
import pytest
import sklearn
import torch

from ml import environment as env


PROC = (
    "NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  610.57.04  "
    "Release Build  (dvs-builder@U22)  Wed Jul 29 02:45:17 UTC 2026\n"
    "GCC version:  gcc version 13.3.0\n"
)


def _no_smi(*_: Any, **__: Any) -> subprocess.CompletedProcess[str]:
    raise FileNotFoundError("nvidia-smi")


def test_the_driver_comes_from_nvidia_smi(monkeypatch: pytest.MonkeyPatch) -> None:
    def smi(args: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        assert args[0] == "nvidia-smi"
        return subprocess.CompletedProcess(args, 0, stdout="610.57.04\n610.57.04\n")

    monkeypatch.setattr(subprocess, "run", smi)
    assert env.nvidia_driver() == "610.57.04"


def test_without_smi_the_driver_comes_from_the_kernel_module(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "version").write_text(PROC)
    monkeypatch.setattr(subprocess, "run", _no_smi)
    monkeypatch.setattr(env, "DRIVER_FILE", tmp_path / "version")
    assert env.nvidia_driver() == "610.57.04 (kernel module)"


def test_without_a_driver_there_is_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(subprocess, "run", _no_smi)
    monkeypatch.setattr(env, "DRIVER_FILE", tmp_path / "missing")
    assert env.nvidia_driver() == "none"


def test_the_environment_names_what_the_run_ran_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(env, "nvidia_driver", lambda: "610.57.04")
    assert env.environment() == {
        "env/torch": torch.__version__,
        "env/torch_cuda": str(torch.version.cuda),
        "env/cuda_available": str(torch.cuda.is_available()),
        "env/cuda_device_count": str(torch.cuda.device_count()),
        "env/nvidia_driver": "610.57.04",
        "env/lightning": lightning.__version__,
        "env/numpy": numpy.__version__,
        "env/scikit_learn": sklearn.__version__,
    }
