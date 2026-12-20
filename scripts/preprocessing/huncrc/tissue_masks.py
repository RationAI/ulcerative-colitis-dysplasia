import os

from kube_jobs import storage, submit_job


#: Public MLflow (kuba) identity -- same as the other huncrc submitters.
MLFLOW_USER = "519192@mail.muni.cz"
MLFLOW_URI = "https://mlflow.rationai.cloud.e-infra.cz"
MLFLOW_TOKEN = os.environ.get("MLFLOW_TRACKING_PASSWORD")

if not MLFLOW_TOKEN:
    raise SystemExit("MLFLOW_TRACKING_PASSWORD is unset.")


submit_job(
    job_name="ulcerative-colitis-dysplasia-tissue-masks-huncrc",
    username="borisim",
    image="cerit.io/rationai/base:3.0.0-cuda",
    public=False,
    cpu="8",
    memory="16Gi",
    shm="16Gi",
    script=[
        "git clone https://github.com/RationAI/ulcerative-colitis-dysplasia.git workdir",
        "cd workdir",
        (
            f"set +x; export MLFLOW_TRACKING_URI='{MLFLOW_URI}'; "
            f"export MLFLOW_TRACKING_USERNAME='{MLFLOW_USER}'; "
            f"export MLFLOW_TRACKING_PASSWORD='{MLFLOW_TOKEN}'; set -x"
        ),
        "uv sync --frozen",
        #: HunCRC .mrxs: level 3 is ~5 Gpx per slide (~2 days for 200 slides);
        #: level 5 gives the same tissue coverage in ~14 min.
        (
            "uv run python -m preprocessing.tissue_masks +dataset=huncrc/processed "
            "level=5 max_concurrent=8"
        ),
    ],
    storage=[storage.secure.DATA, storage.secure.PROJECTS],
)
