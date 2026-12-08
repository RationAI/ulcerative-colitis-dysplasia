"""Standalone data-prep utilities (annotation generation, downloads, conversions).

Run as ``uv run python dataprep/<name>.py``; unlike preprocessing/ stages these
take plain CLI args, no hydra config and no MLflow logging. Job submitters for
them live in scripts/dataprep/.
"""
