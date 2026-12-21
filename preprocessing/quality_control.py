import asyncio
from pathlib import Path
from typing import TypedDict

import hydra
import pandas as pd
from mlflow.artifacts import download_artifacts
from omegaconf import DictConfig
from rationai.client import AsyncClient
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from rationai.types import SlideCheckConfig
from tqdm.asyncio import tqdm


class QCParameters(TypedDict):
    check_residual: bool
    check_folding: bool
    check_blur: bool
    wb_correction: bool


def append_error_log(output_path: Path, message: str) -> None:
    with open(output_path / "qc_errors.log", "a") as log_file:
        log_file.write(message)


def _slide_key(name: str) -> str:
    """Normalise a slide name for comparison across the pipeline.

    The QC service reads qc_metrics.csv back without dtype, so numeric
    HunCRC names lose their leading zeros ("002" -> 2) every time another
    slide is merged in; normalising both sides handles that.
    """
    return name.lstrip("0") or "0" if name.isdigit() else name


def completed_stems(output_path: Path) -> set[str]:
    """Slide stems the QC service finished, normalised by _slide_key.

    The service saves a slide's masks one check at a time (Residual ->
    Folding -> Piqe), so a slide that failed partway can already have some
    masks on disk. It writes the slide's row to qc_metrics.csv only after
    all of its masks are saved, so that file is the reliable finished list.
    """
    metrics_path = output_path / "qc_metrics.csv"
    if not metrics_path.exists():
        return set()
    names = pd.read_csv(metrics_path, dtype={"slide_name": str})["slide_name"]
    return {_slide_key(name) for name in names}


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


@with_cli_args(["+preprocessing=qc"])
@hydra.main(config_path="../configs", config_name="preprocessing", version_base=None)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    dataset = pd.read_csv(
        download_artifacts(artifact_uri=config.dataset.mlflow_uris.dataset)
    )
    all_slides = dataset["slide_path"].to_list()

    output_path = Path(config.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    #: Rerun-safe: slides the QC service already finished (row in
    #: qc_metrics.csv) are skipped, so failed slides can be retried in a
    #: fresh job without redoing the whole cohort.
    done = completed_stems(output_path)
    todo = [s for s in all_slides if _slide_key(Path(s).stem) not in done]

    if todo:
        print(
            f"Processing {len(todo)} of {len(all_slides)} slides "
            f"({len(done)} already finished)."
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
        print("All requested slides already finished; nothing to process.")

    done = completed_stems(output_path)
    missing = [s for s in all_slides if _slide_key(Path(s).stem) not in done]

    if missing:
        print(
            f"QC incomplete: {len(missing)} of {len(all_slides)} slides still missing. "
            "Rerun the job to process the rest — done slides are skipped."
        )
        #: Move the partial run out of the way (recoverable under "Deleted")
        #: so only the complete rerun stays visible in MLflow.
        logger.experiment.delete_run(logger.run_id)
        #: Exit non-zero so schedulers (pipeline-runner) see the step as
        #: incomplete instead of successful; a rerun resumes the rest.
        raise SystemExit(
            f"QC incomplete: {len(missing)} of {len(all_slides)} slides missing"
        )

    #: Every slide finished — log the complete output as one MLflow run.
    logger.log_artifacts(str(output_path), "qc_output")


if __name__ == "__main__":
    main()
