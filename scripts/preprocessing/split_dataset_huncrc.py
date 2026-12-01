from kube_jobs import storage, submit_job


submit_job(
    job_name="ulcerative-colitis-dysplasia-split-dataset-huncrc",
    username=...,
    public=False,
    cpu=2,
    memory="4Gi",
    script=[
        "git clone https://github.com/RationAI/ulcerative-colitis-dysplasia.git workdir",
        "cd workdir",
        "uv sync --frozen",
        (
            "uv run python -m preprocessing.split_dataset "
            "+dataset=huncrc/processed "
            "+experiment/preprocessing/split=huncrc"
        ),
    ],
    storage=[storage.secure.DATA, storage.secure.PROJECTS],
)
