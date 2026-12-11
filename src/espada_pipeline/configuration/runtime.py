"""Validates runtime settings for queue execution and dataset storage."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path


@dataclass(frozen=True)
class VlmLoadBalancingConfig:
    """Configures endpoint cooldown, recovery, and availability waiting."""

    cooldown_seconds: float = 10.0
    max_recovery_attempts: int = 3
    unavailable_wait_timeout_seconds: float = 120.0


@dataclass(frozen=True)
class StageRuntimeConfig:
    """Configures one bounded stage queue and its workers."""

    queue_capacity: int
    worker_concurrency: int
    batch_size: int
    max_batch_wait_seconds: float
    retry_limit: int


@dataclass(frozen=True)
class RuntimeConfig:
    """Contains production execution, state, and sharding settings."""

    max_in_flight_samples: int
    state_root: Path
    shard_size: int
    stages: dict[str, StageRuntimeConfig]
    vlm_max_concurrency: int = 10
    attribute_object_concurrency: int = 8
    device: str = "auto"
    gpu_devices: tuple[str, ...] = ()
    torch_num_threads: int = 8
    torch_num_interop_threads: int = 1
    gpu_worker_queue_capacity: int = 8
    gpu_worker_timeout_seconds: float = 3600.0
    vlm_load_balancing: VlmLoadBalancingConfig = VlmLoadBalancingConfig()
    thread_pool_workers: int | None = None
    default_stage: StageRuntimeConfig | None = None

    def stage(self, name: str) -> StageRuntimeConfig:
        settings = self.stages.get(name, self.default_stage)
        if settings is None:
            raise ValueError(f'runtime configuration is missing stage {name}')
        return settings


def load_runtime_config(
    project_root: Path,
    pipeline_config: dict[str, object],
    data_config: dict[str, object],
) -> RuntimeConfig:
    """Loads execution policy and storage settings from their configurations."""

    execution = _object(pipeline_config, "execution")
    storage = _object(data_config, "storage")
    paths = _object(data_config, "paths")
    default_stage = _stage_config(_object(execution, "stage_defaults"))
    stage_overrides = _object(execution, "stages")
    stages = {
        name: _stage_config(
            {**_stage_dict(default_stage), **_object(stage_overrides, name)}
        )
        for name in stage_overrides
    }
    max_in_flight = int(execution["max_in_flight_samples"])
    if storage.get('checkpoint_retention', 'keep') not in {'keep', 'compact'}:
        raise ValueError('storage.checkpoint_retention must be keep or compact')
    shard_size = int(storage["shard_size"])
    if max_in_flight <= 0:
        raise ValueError("execution.max_in_flight_samples must be positive")
    thread_pool_workers = execution.get("thread_pool_workers")
    if thread_pool_workers is not None and (
        type(thread_pool_workers) is not int or thread_pool_workers <= 0
    ):
        raise ValueError(
            "execution.thread_pool_workers must be a positive integer or null"
        )
    if shard_size <= 0:
        raise ValueError("storage.shard_size must be positive")
    vlm_max_concurrency = int(execution.get("vlm_max_concurrency", 10))
    attribute_object_concurrency = int(
        execution.get("attribute_object_concurrency", 8)
    )
    if min(vlm_max_concurrency, attribute_object_concurrency) <= 0:
        raise ValueError("VLM and attribute concurrency values must be positive")
    device = str(execution.get("device", "auto")).strip()
    if not _valid_device(device):
        raise ValueError(
            "execution.device must be auto, cpu, cuda, or cuda:<index>"
        )
    gpu_devices = _gpu_devices(execution.get("devices", []))
    torch_num_threads = int(execution.get("torch_num_threads", 8))
    torch_num_interop_threads = int(
        execution.get("torch_num_interop_threads", 1)
    )
    gpu_worker_queue_capacity = int(
        execution.get("gpu_worker_queue_capacity", 8)
    )
    gpu_worker_timeout_seconds = float(
        execution.get("gpu_worker_timeout_seconds", 3600.0)
    )
    if min(
        torch_num_threads,
        torch_num_interop_threads,
        gpu_worker_queue_capacity,
        gpu_worker_timeout_seconds,
    ) <= 0:
        raise ValueError("Torch thread and GPU worker values must be positive")
    return RuntimeConfig(
        max_in_flight_samples=max_in_flight,
        state_root=project_root / str(paths["state_dir"]),
        shard_size=shard_size,
        stages=stages,
        vlm_max_concurrency=vlm_max_concurrency,
        attribute_object_concurrency=attribute_object_concurrency,
        device=device,
        gpu_devices=gpu_devices,
        torch_num_threads=torch_num_threads,
        torch_num_interop_threads=torch_num_interop_threads,
        gpu_worker_queue_capacity=gpu_worker_queue_capacity,
        gpu_worker_timeout_seconds=gpu_worker_timeout_seconds,
        vlm_load_balancing=_vlm_load_balancing_config(execution),
        thread_pool_workers=thread_pool_workers,
        default_stage=default_stage,
    )


def _vlm_load_balancing_config(
    execution: dict[str, object],
) -> VlmLoadBalancingConfig:
    """Validates the required endpoint recovery policy."""

    values = _object(execution, "vlm_load_balancing")
    cooldown = float(values["cooldown_seconds"])
    wait_timeout = float(values["unavailable_wait_timeout_seconds"])
    recovery_attempts = values["max_recovery_attempts"]
    if any(
        not math.isfinite(value) or value <= 0
        for value in (cooldown, wait_timeout)
    ):
        raise ValueError(
            "VLM cooldown and wait timeout must be finite and positive"
        )
    if type(recovery_attempts) is not int or recovery_attempts <= 0:
        raise ValueError(
            "VLM max_recovery_attempts must be a positive integer"
        )
    return VlmLoadBalancingConfig(cooldown, recovery_attempts, wait_timeout)


def _stage_config(value: dict[str, object]) -> StageRuntimeConfig:
    """Validates one stage execution mapping."""

    result = StageRuntimeConfig(
        queue_capacity=int(value["queue_capacity"]),
        worker_concurrency=int(value["worker_concurrency"]),
        batch_size=int(value["batch_size"]),
        max_batch_wait_seconds=float(value["max_batch_wait_seconds"]),
        retry_limit=int(value["retry_limit"]),
    )
    if min(
        result.queue_capacity,
        result.worker_concurrency,
        result.batch_size,
    ) <= 0:
        raise ValueError("stage queue, worker, and batch values must be positive")
    if result.max_batch_wait_seconds < 0 or result.retry_limit < 0:
        raise ValueError("stage wait and retry values must be non-negative")
    return result


def _stage_dict(value: StageRuntimeConfig) -> dict[str, object]:
    """Converts stage defaults into an overrideable mapping."""

    return {
        "queue_capacity": value.queue_capacity,
        "worker_concurrency": value.worker_concurrency,
        "batch_size": value.batch_size,
        "max_batch_wait_seconds": value.max_batch_wait_seconds,
        "retry_limit": value.retry_limit,
    }


def _object(value: dict[str, object], key: str) -> dict[str, object]:
    """Returns one required JSON object from a configuration mapping."""

    item = value[key]
    if not isinstance(item, dict):
        raise ValueError(f"configuration field {key!r} must be an object")
    return item


def _valid_device(value: str) -> bool:
    """Checks a configured Torch device without importing Torch."""

    if value in {"auto", "cpu", "cuda"}:
        return True
    prefix, separator, index = value.partition(":")
    return prefix == "cuda" and separator == ":" and index.isdigit()


def _gpu_devices(value: object) -> tuple[str, ...]:
    """Validates the ordered CUDA devices assigned to worker processes."""

    if value == "auto":
        return tuple(
            f"cuda:{index}" for index in range(_cuda_device_count())
        )
    if not isinstance(value, list):
        raise ValueError("execution.devices must be 'auto' or a list")
    devices = tuple(str(item).strip() for item in value)
    if any(
        not device.startswith("cuda:") or not _valid_device(device)
        for device in devices
    ):
        raise ValueError("execution.devices must contain only cuda:<index>")
    if len(set(devices)) != len(devices):
        raise ValueError("execution.devices must not contain duplicates")
    return devices


def _cuda_device_count() -> int:
    """Returns the number of CUDA devices visible to the current process."""

    try:
        import torch
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        return 0
    return torch.cuda.device_count()
