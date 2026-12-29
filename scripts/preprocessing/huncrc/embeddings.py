import os

from kube_jobs import storage, submit_job


#: Public MLflow (kuba) identity -- same as the other huncrc submitters.
MLFLOW_USER = "519192@mail.muni.cz"
MLFLOW_URI = "https://mlflow.rationai.cloud.e-infra.cz"
MLFLOW_TOKEN = os.environ.get("MLFLOW_TRACKING_PASSWORD")

if not MLFLOW_TOKEN:
    raise SystemExit("MLFLOW_TRACKING_PASSWORD is unset.")


#: Virchow2 at every tiled level (~0.25 to ~2 mpp); prov-gigapath at 20x only.
for mpp, model in (
    ("mpp024", "virchow2"),
    ("mpp049", "virchow2"),
    ("mpp097", "virchow2"),
    ("mpp194", "virchow2"),
    ("mpp049", "prov-gigapath"),
):
    submit_job(
        #: "emb", not "embeddings": Kubernetes names are capped at 63 characters
        #: and prov-gigapath would not fit.
        job_name=f"ulcerative-colitis-dysplasia-emb-huncrc-{model}-{mpp}",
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
                "uv run python -m preprocessing.embeddings "
                f"+dataset=huncrc/tiled_filtered/{mpp} "
                f"+experiment/preprocessing/embeddings={model}"
            ),
        ],
        storage=[storage.secure.DATA, storage.secure.PROJECTS],
    )
