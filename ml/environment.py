"""What a run ran on, logged as MLflow parameters at the start of every run."""

import re
import subprocess
from pathlib import Path

import lightning
import numpy
import sklearn
import torch


#: the loaded NVIDIA kernel module, visible even in a pod without a GPU
DRIVER_FILE = Path("/proc/driver/nvidia/version")


def nvidia_driver() -> str:
    """The NVIDIA driver version from nvidia-smi, else the kernel module, else "none"."""
    try:
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        return smi.stdout.splitlines()[0].strip()
    except (OSError, subprocess.SubprocessError, IndexError):
        pass
    try:
        version = DRIVER_FILE.read_text()
    except OSError:
        return "none"
    match = re.search(r"Kernel Module\s.*?\s(\d+(?:\.\d+)+)\s", version)
    return f"{match.group(1)} (kernel module)" if match else "unknown"


def environment() -> dict[str, str]:
    return {
        "env/torch": torch.__version__,
        "env/torch_cuda": str(torch.version.cuda),
        "env/cuda_available": str(torch.cuda.is_available()),
        "env/cuda_device_count": str(torch.cuda.device_count()),
        "env/nvidia_driver": nvidia_driver(),
        "env/lightning": lightning.__version__,
        "env/numpy": numpy.__version__,
        "env/scikit_learn": sklearn.__version__,
    }
