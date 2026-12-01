from kube_jobs import storage, submit_job

#: One job per native pyramid level (tiled/<mpp> carries the tiling inputs).
for mpp in ("mpp024", "mpp049", "mpp097", "mpp194"):
    submit_job(
        job_name=f"ulcerative-colitis-dysplasia-filter-tiles-huncrc-{mpp}",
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
                f"+dataset=huncrc/tiled/{mpp} "
                "+experiment/preprocessing/filter=huncrc"
            ),
        ],
        storage=[storage.secure.DATA],
    )
