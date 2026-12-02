from kube_jobs import storage, submit_job

#: Virchow2 was trained at 5x-40x -- both IKEM tiling levels.
for mpp in ("mpp052", "mpp155"):
    submit_job(
        job_name=f"ulcerative-colitis-dysplasia-embeddings-ikem-{mpp}",
        username=...,
        public=False,
        cpu=8,
        memory="16Gi",
        shm="16Gi",
        script=[
            "git clone https://github.com/RationAI/ulcerative-colitis-dysplasia.git workdir",
            "cd workdir",
            "uv sync --frozen",
            (
                "uv run python -m preprocessing.embeddings "
                f"+dataset=ikem/tiled_filtered/{mpp} "
                "+experiment/preprocessing/embeddings=ikem"
            ),
        ],
        storage=[storage.secure.DATA, storage.secure.PROJECTS],
    )
