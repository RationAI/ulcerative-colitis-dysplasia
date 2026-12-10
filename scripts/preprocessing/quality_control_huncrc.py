import os

from kube_jobs import storage, submit_job


#: Public MLflow (kuba) identity -- same as the other huncrc submitters.
MLFLOW_USER = "519192@mail.muni.cz"
MLFLOW_URI = "https://mlflow.rationai.cloud.e-infra.cz"
MLFLOW_TOKEN = os.environ.get("MLFLOW_TRACKING_PASSWORD")

#: 0 = all slides; set to e.g. 5 to smoke-test with a few slides.
test_limit = 0

if not MLFLOW_TOKEN:
    raise SystemExit("MLFLOW_TRACKING_PASSWORD is unset.")

stage = "uv run python -m preprocessing.quality_control +dataset=huncrc/processed"
if test_limit:
    stage += f" max_slides={test_limit}"


submit_job(
    job_name="ulcerative-colitis-dysplasia-quality-control-huncrc",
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
        stage,
    ],
    storage=[storage.secure.DATA, storage.secure.PROJECTS],
)
