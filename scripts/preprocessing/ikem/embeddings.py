from kube_jobs import storage, submit_job


#: IBD-28: Virchow2 at 0.52 and 1.55, prov-gigapath at 0.52 only.
for mpp, model in (
    ("mpp052", "virchow2"),
    ("mpp155", "virchow2"),
    ("mpp052", "prov-gigapath"),
):
    submit_job(
        #: "emb", not "embeddings": Kubernetes names are capped at 63 characters
        #: and prov-gigapath would not fit.
        job_name=f"ulcerative-colitis-dysplasia-emb-ikem-{model}-{mpp}",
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
                "uv run python -m preprocessing.embeddings "
                f"+dataset=ikem/tiled_filtered/{mpp} "
                f"+experiment/preprocessing/embeddings={model}"
            ),
        ],
        storage=[storage.secure.DATA, storage.secure.PROJECTS],
    )
