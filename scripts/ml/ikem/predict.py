from kube_jobs import storage, submit_job


# As scripts/ml/predict.py, for IKEM.
submit_job(
    job_name="ulcerative-colitis-dysplasia-ml-ikem-predict-...",
    username="adryana-kachalavova",
    image="cerit.io/rationai/base:3.0.0-cuda",
    public=False,  # IKEM is sensitive: secure cluster and storage only
    gpu="mig-1g.10gb",
    cpu=8,
    memory="32Gi",
    shm="16Gi",
    script=[
        (
            "git clone --branch diploma-thesis "  # or: git checkout <commit>
            "https://github.com/RationAI/ulcerative-colitis-dysplasia.git workdir"
        ),
        "cd workdir",
        # the MLflow that may hold IKEM runs, never the public one
        "export MLFLOW_TRACKING_URI='...'",
        "git log -1 --format='%H %s'",
        "export UV_HTTP_TIMEOUT=600",  # the default 30s dropped imagecodecs mid-download once
        "uv sync --frozen",
        "nvidia-smi || cat /proc/driver/nvidia/version || echo 'no NVIDIA driver'",
        (
            "uv run -m ml +experiment=ml/predict/... "
            "cohort=ikem "
            "checkpoint=... "
            "data.train.val_fold=... "
            "data.train.cache_dir=/mnt/projects/... "
            "data.num_workers=..."
        ),
    ],
    storage=[storage.secure.PROJECTS],
)
