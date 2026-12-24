import os

from kube_jobs import storage, submit_job


#: Public MLflow (kuba) identity.
MLFLOW_USER = "519192@mail.muni.cz"
MLFLOW_URI = "https://mlflow.rationai.cloud.e-infra.cz"
MLFLOW_TOKEN = os.environ.get("MLFLOW_TRACKING_PASSWORD")

run_name = "📂 Dataset Creation"

if not MLFLOW_TOKEN:
    raise SystemExit("MLFLOW_TRACKING_PASSWORD is unset.")


submit_job(
    job_name="ulcerative-colitis-dysplasia-create-dataset-huncrc",
    username="borisim",
    public=False,
    image="cerit.io/rationai/base:3.0.0-cuda",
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
        f"uv run python -m preprocessing.create_dataset +dataset=huncrc/raw metadata.run_name=\"'{run_name}'\"",
    ],
    storage=[storage.secure.DATA],
)
