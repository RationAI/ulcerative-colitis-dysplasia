from kube_jobs import storage, submit_job


#: IBD-44: prov-gigapath at 20x only (~0.5 mpp) -- one level.
for mpp, model in (("mpp049", "prov-gigapath"),):
    submit_job(
        job_name=f"ulcerative-colitis-dysplasia-embeddings-huncrc-{model}-{mpp}",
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
                f"+dataset=huncrc/tiled_filtered/{mpp} "
                f"+experiment/preprocessing/embeddings={model}"
            ),
        ],
        storage=[storage.secure.DATA, storage.secure.PROJECTS],
    )
