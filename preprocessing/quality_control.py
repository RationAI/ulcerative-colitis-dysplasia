import asyncio
from collections.abc import Generator
from pathlib import Path
from typing import TypedDict

import hydra
import pandas as pd
from mlflow.artifacts import download_artifacts
from omegaconf import DictConfig
from rationai.client import AsyncClient
from rationai.mlkit import with_cli_args
from rationai.mlkit.autolog import _log_config
from rationai.types import SlideCheckConfig
from tqdm.asyncio import tqdm


class QCParameters(TypedDict):
    mask_level: int
    sample_level: int
    check_residual: bool
    check_folding: bool
    check_focus: bool
    wb_correction: bool


def get_qc_masks(qc_parameters: QCParameters) -> Generator[tuple[str, str], None, None]:
    if qc_parameters["check_focus"]:
        yield ("Piqe_focus_score_piqe_median", "blur_per_tile")
        yield ("Piqe_piqe_median_activity_mask", "blur_per_pixel")

    if qc_parameters["check_residual"]:
        yield ("ResidualArtifactsAndCoverage_cov_percent_heatmap", "artifacts_per_tile")
        yield ("ResidualArtifactsAndCoverage_coverage_mask", "artifacts_per_pixel")

    if qc_parameters["check_folding"]:
        yield ("FoldingFunction_folding_test", "folds_per_pixel")


def organize_masks(output_path: Path, subdir: str, mask_prefix: str) -> None:
    prefix_dir = output_path / subdir
    prefix_dir.mkdir(parents=True, exist_ok=True)

    for file in list(output_path.glob(f"{mask_prefix}_*.tiff")):
        slide_name = file.name.replace(f"{mask_prefix}_", "")
        destination = prefix_dir / slide_name
        file.rename(destination)


def append_error_log(output_path: Path, message: str) -> None:
    with open(output_path / "qc_errors.log", "a") as log_file:
        log_file.write(message)


def completed_stems(output_path: Path) -> set[str]:
    """Slide stems that already have organized masks on disk.

    The organized layout is output_path/<check_subdir>/<slide>.tiff; a slide only
    gets there after check_slides fully succeeded for it.
    """
    return {f.stem for f in output_path.glob("*/*.tiff")}


async def qc_main(
    output_path: Path,
    slides: list[str],
    request_timeout: int,
    max_concurrent: int,
    qc_parameters: QCParameters,
) -> None:
    async with AsyncClient() as client:
        async for result in tqdm(
            client.qc.check_slides(
                slides,
                output_path,
                config=SlideCheckConfig(**qc_parameters),
                timeout=request_timeout,
                max_concurrent=max_concurrent,
            ),
            total=len(slides),
        ):
            if not result.success:
                await asyncio.to_thread(
                    append_error_log,
                    output_path,
                    f"Failed to process {result.wsi_path}: {result.error}\n",
                )

        for prefix, artifact_name in get_qc_masks(qc_parameters):
            organize_masks(output_path, artifact_name, prefix)

        #: New per-slide csvs only — merge into the cumulative qc_metrics.csv
        #: (which survives across reruns), then drop the per-slide files.
        csvs = [f for f in output_path.glob("*.csv") if f.name != "qc_metrics.csv"]
        frames = [pd.read_csv(f) for f in csvs]
        metrics_path = output_path / "qc_metrics.csv"
        if metrics_path.exists():
            frames.append(pd.read_csv(metrics_path))
        pd.concat(frames).to_csv(metrics_path, index=False)

        for f in csvs:
            f.unlink()


@with_cli_args(["+preprocessing=qc"])
@hydra.main(config_path="../configs", config_name="preprocessing", version_base=None)
def main(config: DictConfig) -> None:
    dataset = pd.read_csv(
        download_artifacts(artifact_uri=config.dataset.mlflow_uris.dataset)
    )
    all_slides = dataset["slide_path"].to_list()
    slides = all_slides[: config.max_slides] if config.max_slides else all_slides

    output_path = Path(config.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    #: Rerun-safe: slides already on disk are skipped, so failed slides can be
    #: retried in a fresh job without redoing the whole cohort.
    done = completed_stems(output_path)
    todo = [s for s in slides if Path(s).stem not in done]

    if todo:
        print(
            f"Processing {len(todo)} of {len(all_slides)} slides "
            f"({len(done)} already on disk)."
        )
        asyncio.run(
            qc_main(
                output_path=output_path,
                slides=todo,
                request_timeout=config.request_timeout,
                max_concurrent=config.max_concurrent,
                qc_parameters=config.qc_parameters,
            )
        )
    else:
        print("All requested slides already on disk; nothing to process.")

    done = completed_stems(output_path)
    missing = [s for s in all_slides if Path(s).stem not in done]

    if missing:
        print(
            f"QC incomplete: {len(missing)} of {len(all_slides)} slides still missing. "
            "Rerun the job to process the rest — done slides are skipped and nothing "
            "is logged to MLflow yet."
        )
        return

    #: Every slide on disk — one MLflow run for the complete output. The
    #: logger is instantiated only here (it starts the run lazily), so
    #: partial runs leave no MLflow trace.
    logger = hydra.utils.instantiate(config.logger)
    _log_config(config, logger)
    logger.log_artifacts(str(output_path), "qc_output")


if __name__ == "__main__":
    main()
