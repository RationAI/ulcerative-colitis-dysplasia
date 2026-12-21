from kube_jobs import storage, submit_job


run_name = "📂 Dataset Creation"


submit_job(
    job_name="ulcerative-colitis-dysplasia-create-dataset-ikem",
    username="borisim",
    public=False,
    image="cerit.io/rationai/base:3.0.0-cuda",
    cpu="8",
    memory="16Gi",
    shm="16Gi",
    script=[
        "git clone https://github.com/RationAI/ulcerative-colitis-dysplasia.git workdir",
        "cd workdir",
        "uv sync --frozen",
        "export MLFLOW_TRACKING_URI=http://mlflow-s3.rationai-mlflow",
        f"uv run python -m preprocessing.create_dataset +dataset=ikem/raw metadata.run_name=\"'{run_name}'\"",
    ],
    storage=[storage.secure.DATA],
)
