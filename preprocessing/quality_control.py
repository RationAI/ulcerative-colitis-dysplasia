import asyncio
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


def append_error_log(output_path: Path, message: str) -> None:
    with open(output_path / "qc_errors.log", "a") as log_file:
        log_file.write(message)


def completed_stems(output_path: Path) -> set[str]:
    """Slide stems that already have masks on disk.

    The QC service writes masks itself, nested as
    output_path/<Check>/<mask_kind>/<slide>.tiff (e.g. Piqe/blur_score_per_pixel),
    so any depth counts. A slide only gets there after check_slides succeeded.
    """
    return {f.stem for f in output_path.rglob("*.tiff")}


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
