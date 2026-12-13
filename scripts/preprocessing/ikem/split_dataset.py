from kube_jobs import storage, submit_job


submit_job(
    job_name="ulcerative-colitis-dysplasia-split-dataset-ikem",
    username="borisim",
    image="cerit.io/rationai/base:3.0.0-cuda",
    public=False,
    cpu="2",
    memory="4Gi",
    script=[
        "git clone https://github.com/RationAI/ulcerative-colitis-dysplasia.git workdir",
        "cd workdir",
        "export MLFLOW_TRACKING_URI=http://mlflow-s3.rationai-mlflow",
        "uv sync --frozen",
        (
            "uv run python -m preprocessing.split_dataset "
            "+dataset=ikem/processed "
            "+experiment/preprocessing/split=ikem"
        ),
    ],
    storage=[storage.secure.DATA],
)
