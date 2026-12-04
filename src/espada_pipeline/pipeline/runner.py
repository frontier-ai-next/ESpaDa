"""Composes and runs the production ESpaDa pipeline."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import logging
from pathlib import Path
import time

from ..configuration.runtime import RuntimeConfig
from ..dataset.io import image_paths
from .contracts import PipelineSample, RunSummary
from .handlers.production import ProductionStageHandler
from .gpu_pool import (
    GpuPoolStageHandler,
    GpuWorkerPool,
    configure_torch_runtime,
)
from .orchestrator import AsyncDagRunner, StageSpec
from .progress import PipelineProgress
from .registry import BATCH_HANDLER_METHODS
from .spec import REGENERATION_SCOPES, STAGE_DEPENDENCIES
from .state import PipelineStateStore


LOGGER = logging.getLogger(__name__)


def build_stage_specs(runtime: RuntimeConfig) -> tuple[StageSpec, ...]:
    """Builds the configured production DAG in declaration order."""

    missing = set(STAGE_DEPENDENCIES) - set(runtime.stages)
    if missing:
        raise ValueError(
            f"runtime configuration is missing stages: {sorted(missing)}"
        )
    specs = []
    for name, dependencies in STAGE_DEPENDENCIES.items():
        stage_runtime = runtime.stages[name]
        if name in BATCH_HANDLER_METHODS and runtime.gpu_devices:
            stage_runtime = replace(
                stage_runtime,
                worker_concurrency=max(
                    stage_runtime.worker_concurrency,
                    len(runtime.gpu_devices),
                ),
            )
        specs.append(StageSpec(name, dependencies, stage_runtime))
    return tuple(specs)


def discover_samples(
    images_root: Path,
    state: PipelineStateStore,
) -> list[PipelineSample]:
    """Discovers canonical images and registers stable dataset indices."""

    return state.register_images(images_root, image_paths(images_root))


async def run_production_pipeline(
    project_root: Path,
    pipeline_config: dict[str, object],
    data_config: dict[str, object],
    runtime: RuntimeConfig,
    images_root: Path,
    regeneration_scope: str | None = None,
    logger: logging.Logger | None = None,
    progress: PipelineProgress | None = None,
    log_queue: object | None = None,
) -> RunSummary:
    """Runs or resumes the complete production pipeline for discovered images."""

    active_logger = logger or LOGGER
    if runtime.thread_pool_workers is not None:
        loop = asyncio.get_running_loop()
        loop.set_default_executor(
            ThreadPoolExecutor(
                max_workers=runtime.thread_pool_workers,
                thread_name_prefix="espada-stage",
            )
        )
        active_logger.info(
            "pipeline thread pool configured: workers=%d",
            runtime.thread_pool_workers,
        )
    pipeline_started_at = time.monotonic()
    active_logger.info(
        "pipeline started: images_root=%s state_root=%s",
        images_root,
        runtime.state_root,
    )
    state = PipelineStateStore(runtime.state_root)
    discovery_started_at = time.monotonic()
    active_logger.info("sample discovery started: images_root=%s", images_root)
    samples = discover_samples(images_root, state)
    if progress is not None:
        progress.discovery_completed(len(samples))
    active_logger.info(
        "sample discovery completed: samples=%d elapsed=%.3fs",
        len(samples),
        time.monotonic() - discovery_started_at,
    )
    pool = None
    local_handler = ProductionStageHandler(
        project_root,
        pipeline_config,
        data_config,
        runtime,
        active_logger,
        progress,
    )
    if runtime.gpu_devices:
        if progress is not None:
            progress.workers_starting(runtime.gpu_devices)
        pool = GpuWorkerPool(
            project_root,
            pipeline_config,
            data_config,
            runtime,
            active_logger,
            progress,
            log_queue,
        )
        handler = GpuPoolStageHandler(local_handler, pool)
    else:
        configure_torch_runtime(runtime)
        handler = local_handler
    try:
        runner = AsyncDagRunner(
            build_stage_specs(runtime),
            handler,
            state,
            active_logger,
            progress,
        )
        if regeneration_scope is not None:
            if regeneration_scope not in REGENERATION_SCOPES:
                raise ValueError(
                    f"unknown regeneration scope: {regeneration_scope}"
                )
            stage = REGENERATION_SCOPES[regeneration_scope]
            requested_stages = runner.downstream_closure(stage)
            all_stages = set(STAGE_DEPENDENCIES)
            completed_by_sample = state.completed_stage_map(samples)
            invalidated = 0
            for sample in samples:
                stages = requested_stages
                completed_stages = completed_by_sample[sample.sample_id]
                if "validation" in completed_stages:
                    stages = all_stages
                elif (
                    "geometry" in requested_stages
                    and "segmentation" not in requested_stages
                    and "geometry" in completed_stages
                ):
                    stages = runner.downstream_closure("segmentation")
                invalidated += state.invalidate([sample], stages)
            active_logger.info(
                "pipeline state invalidated: scope=%s stages=%d",
                regeneration_scope,
                invalidated,
            )
        summary = await runner.run(samples, runtime.max_in_flight_samples)
    finally:
        if pool is not None:
            pool.close()
        state.close()
    active_logger.info(
        "pipeline completed: samples=%d completed=%d skipped=%d failed=%d "
        "blocked_samples=%d elapsed=%.3fs",
        summary.sample_count,
        summary.completed_stage_count,
        summary.skipped_stage_count,
        summary.failed_stage_count,
        summary.blocked_sample_count,
        time.monotonic() - pipeline_started_at,
    )
    if progress is not None:
        progress.finish(summary)
    return summary


def run_production_pipeline_sync(
    project_root: Path,
    pipeline_config: dict[str, object],
    data_config: dict[str, object],
    runtime: RuntimeConfig,
    images_root: Path,
    regeneration_scope: str | None = None,
    logger: logging.Logger | None = None,
    progress: PipelineProgress | None = None,
    log_queue: object | None = None,
) -> RunSummary:
    """Runs the asynchronous production pipeline from a synchronous CLI."""

    return asyncio.run(
        run_production_pipeline(
            project_root,
            pipeline_config,
            data_config,
            runtime,
            images_root,
            regeneration_scope,
            logger,
            progress,
            log_queue,
        )
    )
