from kube_jobs import storage, submit_job


# Tile predictions of one trained model (one checkpoint per model variant);
# add data/predict=test_preliminary to predict test_preliminary instead of
# the model's validation fold. A shuffled-label checkpoint needs
# data.train.shuffle_seed=<n> of its training. +experiment=ml/predict/untrained
# with a real linear checkpoint scores the untrained heads (protocol §9).
submit_job(
    job_name="ulcerative-colitis-dysplasia-ml-predict-...",
    username="adryana-kachalavova",
    public=True,  # HunCRC is public data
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
        "export MLFLOW_TRACKING_USERNAME='...'",
        # an MLflow API access token, never the account password
        "export MLFLOW_TRACKING_PASSWORD='...'",
        "export MLFLOW_TRACKING_URI='https://mlflow.rationai.cloud.e-infra.cz/'",
        "git log -1 --format='%H %s'",
        "export UV_HTTP_TIMEOUT=600",  # the default 30s dropped imagecodecs mid-download once
        "uv sync --frozen",
        "nvidia-smi || cat /proc/driver/nvidia/version || echo 'no NVIDIA driver'",
        (
            "uv run -m ml +experiment=ml/predict/... "
            "checkpoint=... "
            "data.train.val_fold=... "
            "data.train.cache_dir=/mnt/projects/... "
            "data.num_workers=..."
        ),
    ],
    storage=[storage.public.PROJECTS],
)
