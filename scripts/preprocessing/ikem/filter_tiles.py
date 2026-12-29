from kube_jobs import storage, submit_job


for mpp in ("mpp052", "mpp155"):
    submit_job(
        job_name=f"ulcerative-colitis-dysplasia-filter-tiles-ikem-{mpp}",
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
            (
                "uv run python -m preprocessing.filter_tiles "
                f"+dataset=ikem/tiled/{mpp} "
                "+experiment/preprocessing/filter=ikem"
            ),
        ],
        storage=[storage.secure.DATA, storage.secure.PROJECTS],
    )
