from kube_jobs import storage, submit_job


#: Annotation JSONs live under the projects mount.
submit_job(
    job_name="ulcerative-colitis-dysplasia-annotation-masks-huncrc",
    username=...,
    public=False,
    cpu=8,
    memory="16Gi",
    shm="16Gi",
    script=[
        "git clone https://github.com/RationAI/ulcerative-colitis-dysplasia.git workdir",
        "cd workdir",
        "uv sync --frozen",
        "uv run python -m preprocessing.annotation_masks +dataset=huncrc/processed",
    ],
    storage=[storage.secure.DATA, storage.secure.PROJECTS],
)
