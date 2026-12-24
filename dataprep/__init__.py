"""Standalone data-prep utilities (annotation generation, downloads, conversions).

Run as ``uv run python dataprep/<name>.py``; unlike preprocessing/ stages these
take plain CLI args and no hydra config. Some log an MLflow run when
MLFLOW_TRACKING_URI is set (see make_huncrc_annotations.py). Job submitters for
them live in scripts/dataprep/.
"""
