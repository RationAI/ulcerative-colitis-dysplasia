from kube_jobs import storage, submit_job


#: 0 = all slides; set to e.g. 5 to smoke-test with a few slides.
test_limit = 0

stage = "uv run python -m preprocessing.quality_control +dataset=ikem/processed"
if test_limit:
    stage += f" max_slides={test_limit}"


submit_job(
    job_name="ulcerative-colitis-dysplasia-quality-control-ikem",
    username="borisim",
    image="cerit.io/rationai/base:3.0.0-cuda",
    public=False,
    cpu="8",
    memory="16Gi",
    shm="16Gi",
    script=[
        "git clone https://github.com/RationAI/ulcerative-colitis-dysplasia.git workdir",
        "cd workdir",
        "export MLFLOW_TRACKING_URI=http://mlflow-s3.rationai-mlflow",
        "uv sync --frozen",
        stage,
    ],
    storage=[storage.secure.DATA, storage.secure.PROJECTS],
)
