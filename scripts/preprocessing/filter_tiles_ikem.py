from kube_jobs import storage, submit_job

#: One job per tiling level.
for mpp in ("mpp052", "mpp155"):
    submit_job(
        job_name=f"ulcerative-colitis-dysplasia-filter-tiles-ikem-{mpp}",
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
                "uv run python -m preprocessing.filter_tiles "
                f"+dataset=ikem/tiled/{mpp} "
                "+experiment/preprocessing/filter=ikem"
            ),
        ],
        storage=[storage.secure.DATA],
    )
