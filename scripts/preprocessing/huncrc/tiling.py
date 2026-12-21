import os

from kube_jobs import storage, submit_job


#: Public MLflow (kuba) identity -- same as the other huncrc submitters.
MLFLOW_USER = "519192@mail.muni.cz"
MLFLOW_URI = "https://mlflow.rationai.cloud.e-infra.cz"
MLFLOW_TOKEN = os.environ.get("MLFLOW_TRACKING_PASSWORD")

if not MLFLOW_TOKEN:
    raise SystemExit("MLFLOW_TRACKING_PASSWORD is unset.")


#: Native pyramid levels of the TCIA_HunCRC slides (0.1213 um/px at level 0).
for mpp in ("mpp024", "mpp049", "mpp097", "mpp194"):
    submit_job(
        job_name=f"ulcerative-colitis-dysplasia-tiling-huncrc-{mpp}",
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
            (
                "uv run python -m preprocessing.tiling "
                "+dataset=huncrc/processed_w_masks "
                f"+experiment/preprocessing/tiling/huncrc={mpp}"
            ),
        ],
        storage=[storage.secure.DATA, storage.secure.PROJECTS],
    )
