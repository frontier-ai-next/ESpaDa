"""Execution logic for the ESpaDa command-line interface."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys

from ..configuration.loader import (
    configured_data_path,
    load_json_config,
    load_project_environment,
)
from ..configuration.runtime import RuntimeConfig, load_runtime_config
from ..pipeline.registry import BATCH_HANDLER_METHODS
from ..pipeline.progress import PipelineProgress
from ..pipeline.recipes import Recipe, resolve_recipe
from .logging import PipelineLogManager, diagnostic_log_path
from .parser import build_parser


LOGGER = logging.getLogger(__name__)


def main(arguments: list[str] | None = None) -> int:
    """Runs the selected CLI command and returns its process status."""

    parser = build_parser()
    options = parser.parse_args(arguments)
    try:
        if options.command == 'scene':
            from .scene_cli import run_scene

            return run_scene(options)
        if options.command == 'query':
            from ..scene.query import export_queries, read_queries

            result = export_queries(options.snapshot, read_queries(options.queries), options.output)
            print(f"examples={len(result['examples'])} refused={len(result['refused'])}")
            return 0
        if options.command == 'action':
            from .action import run_action

            return run_action(options)
        if options.command == 'video':
            return options.video_handler(options)
        if options.command == 'dataset':
            from ..dataset.builder import build_dataset

            manifest = build_dataset(options.snapshot, options.recipe, options.output)
            print(json.dumps(manifest['counts'], sort_keys=True))
            return 0
        if options.command == 'refine':
            from ..scene.refinement import refine

            refine(options.snapshot, options.object_id, load_json_config(options.policy),
                   options.output, anchor=options.anchor, predicate=options.predicate)
            print(options.output)
            return 0
        return _run_command(options)
    except (
        KeyError,
        OSError,
        TypeError,
        ValueError,
        RuntimeError,
        json.JSONDecodeError,
    ) as error:
        print(f"{parser.prog}: error: {error}", file=sys.stderr)
        return 2


def _run_command(options: argparse.Namespace) -> int:
    """Validates configuration and runs or describes the production DAG."""

    pipeline_config_path = options.config.expanduser().resolve()
    data_config_path = options.data_config.expanduser().resolve()
    project_root = _project_root(pipeline_config_path)
    load_project_environment(project_root)
    pipeline_config = load_json_config(pipeline_config_path)
    data_config = load_json_config(data_config_path)
    if options.devices is not None:
        _override_gpu_devices(pipeline_config, options.devices)
    requested = tuple(item.strip() for item in options.outputs.split(',')) if options.outputs is not None else ()
    recipe = resolve_recipe(pipeline_config, options.profile, requested)
    if recipe.outputs == ('legacy',):
        _override_api_type(pipeline_config, options.api_type)
    runtime = load_runtime_config(project_root, pipeline_config, data_config)
    images_root = configured_data_path(
        project_root,
        data_config,
        "images_dir",
    ).expanduser().resolve()
    if options.dry_run:
        _print_dry_run(
            pipeline_config_path,
            data_config_path,
            images_root,
            runtime,
            recipe,
        )
        return 0

    if not images_root.is_dir():
        raise ValueError(
            "images directory does not exist or is not a directory: "
            f"{images_root}"
        )

    from ..pipeline.runner import run_production_pipeline_sync

    log_path = diagnostic_log_path(runtime.state_root)
    display_log_path = log_path.relative_to(project_root) if log_path.is_relative_to(project_root) else log_path
    progress = PipelineProgress(display_log_path)
    try:
        with PipelineLogManager(log_path, progress) as log_manager:
            progress.start()
            try:
                summary = run_production_pipeline_sync(
                    project_root,
                    pipeline_config,
                    data_config,
                    runtime,
                    images_root,
                    options.regenerate,
                    progress=progress,
                    log_queue=log_manager.queue,
                    recipe=recipe,
                )
            except Exception:
                LOGGER.exception("pipeline command failed")
                progress.fail()
                raise
    finally:
        progress.close()
    return 1 if summary.failed_stage_count else 0


def _project_root(config_path: Path) -> Path:
    """Finds the repository root containing the supplied configuration."""

    for candidate in (config_path.parent, *config_path.parents):
        if (candidate / "pyproject.toml").is_file() and (
            candidate / "src" / "espada_pipeline"
        ).is_dir():
            return candidate
    raise ValueError(f"could not locate project root from {config_path}")


def _override_gpu_devices(
    pipeline_config: dict[str, object],
    value: str,
) -> None:
    """Applies a CLI GPU-device policy to the in-memory configuration."""

    execution = pipeline_config["execution"]
    if not isinstance(execution, dict):
        raise ValueError("configuration field 'execution' must be an object")
    selected = value.strip()
    if selected == "auto":
        execution["devices"] = selected
        return
    execution["devices"] = [device.strip() for device in selected.split(",")]


def _override_api_type(
    pipeline_config: dict[str, object],
    api_type: str,
) -> None:
    """Selects the reasoning-disable format for all production VLM clients."""

    reasoning_enabled = None if api_type == "local" else False
    for section in ("region_captioning", "vlm_inference", "vlm_judge"):
        values = pipeline_config[section]
        if not isinstance(values, dict):
            raise ValueError(
                f"configuration field '{section}' must be an object"
            )
        values["reasoning_enabled"] = reasoning_enabled


def _print_dry_run(
    pipeline_config_path: Path,
    data_config_path: Path,
    images_root: Path,
    runtime: RuntimeConfig,
    recipe: Recipe,
) -> None:
    """Prints resolved execution settings without initializing resources."""

    discovered = len(_image_paths(images_root))
    print(f"pipeline_config: {pipeline_config_path}")
    print(f"data_config: {data_config_path}")
    print(f"images_root: {images_root}")
    print(f"discovered_samples: {discovered}")
    print(f"device: {runtime.device}")
    gpu_devices = runtime.gpu_devices if recipe.grounding != 'opencv_hog' else ()
    devices = ','.join(gpu_devices) or '-'
    print(f'gpu_devices: {devices}')
    print(f'gpu_worker_count: {len(gpu_devices)}')
    print(f"torch_num_threads: {runtime.torch_num_threads}")
    print(f"torch_num_interop_threads: {runtime.torch_num_interop_threads}")
    thread_pool_workers = runtime.thread_pool_workers or "default"
    print(f"thread_pool_workers: {thread_pool_workers}")
    print(f"vlm_max_concurrency: {runtime.vlm_max_concurrency}")
    print(
        "attribute_object_concurrency: "
        f"{runtime.attribute_object_concurrency}"
    )
    print(f"outputs: {','.join(recipe.outputs)}")
    print('stages:')
    for name, dependency_names in recipe.dependencies.items():
        dependencies = ",".join(dependency_names) or "-"
        stage_runtime = runtime.stage(name)
        worker_concurrency = stage_runtime.worker_concurrency
        if name in BATCH_HANDLER_METHODS and runtime.gpu_devices:
            worker_concurrency = max(
                worker_concurrency,
                len(runtime.gpu_devices),
            )
        print(
            f"  {name}: dependencies={dependencies} "
            f"backends={','.join(recipe.backends(name)) or '-'} "
            f"reuse=verified-checkpoints reason=requested-outputs-or-dependency "
            f"workers={worker_concurrency} "
            f"queue={stage_runtime.queue_capacity} "
            f"batch={stage_runtime.batch_size} "
            f"max_wait={stage_runtime.max_batch_wait_seconds:.3f}s "
            f"retries={stage_runtime.retry_limit}"
        )


def _image_paths(root: Path) -> list[Path]:
    """Returns supported canonical images without numerical dependencies."""

    supported_suffixes = {".jpg", ".jpeg", ".png"}
    if not root.exists():
        return []
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in supported_suffixes
    )
