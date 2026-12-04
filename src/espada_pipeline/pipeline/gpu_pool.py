"""Runs GPU-backed production stages in persistent device processes."""

from __future__ import annotations

import asyncio
from copy import deepcopy
from dataclasses import dataclass, field, replace
import logging
import multiprocessing
from pathlib import Path
import queue
import sys
import threading
import traceback

from ..configuration.runtime import RuntimeConfig
from .contracts import PipelineSample, StageBatchOutcome, StageResult
from .orchestrator import StageHandler
from .progress import PipelineProgress
from .registry import BATCH_HANDLER_METHODS


LOGGER = logging.getLogger(__name__)
_STOP_MESSAGE = {"kind": "stop"}


@dataclass
class _PendingTask:
    """Stores the eventual response for one parent-side GPU submission."""

    event: threading.Event = field(default_factory=threading.Event)
    outcomes: list[StageBatchOutcome] | None = None
    error: str | None = None


class _GpuWorkerProgress:
    """Forwards worker-local model activation through the result queue."""

    device: str
    result_queue: object

    def __init__(self, device: str, result_queue: object) -> None:
        self.device = device
        self.result_queue = result_queue

    def resource_started(self, key: str, device: str) -> None:
        """Reports that one worker started loading a lazy model resource."""

        self._send("resource_started", key)

    def resource_completed(self, key: str, device: str) -> None:
        """Reports that one worker finished loading a lazy model resource."""

        self._send("resource_completed", key)

    def _send(self, action: str, key: str) -> None:
        """Publishes one model activation event to the parent process."""

        self.result_queue.put(
            {
                "kind": "progress",
                "action": action,
                "key": key,
                "device": self.device,
            }
        )


def configure_torch_runtime(runtime: RuntimeConfig) -> None:
    """Applies the configured Torch CPU thread pools before model execution."""

    import torch

    torch.set_num_threads(runtime.torch_num_threads)
    torch.set_num_interop_threads(runtime.torch_num_interop_threads)


def _gpu_worker_main(
    project_root: Path,
    pipeline_config: dict[str, object],
    data_config: dict[str, object],
    runtime: RuntimeConfig,
    device: str,
    task_queue: object,
    result_queue: object,
    log_queue: object | None,
) -> None:
    """Consumes shared GPU tasks with one persistent model handler replica."""

    if log_queue is not None:
        from ..cli.logging import DiagnosticStream, configure_queue_logging

        configure_queue_logging(log_queue)
        sys.stdout = DiagnosticStream(
            logging.getLogger("espada_pipeline.worker.stdout"),
            logging.DEBUG,
        )
        sys.stderr = DiagnosticStream(
            logging.getLogger("espada_pipeline.worker.stderr"),
            logging.DEBUG,
        )

    try:
        import torch

        from .handlers.production import ProductionStageHandler

        worker_runtime = replace(runtime, device=device, gpu_devices=())
        configure_torch_runtime(worker_runtime)
        torch.cuda.set_device(torch.device(device))
        worker_config = deepcopy(pipeline_config)
        worker_config["execution"]["device"] = device
        worker_config["execution"]["devices"] = []
        handler = ProductionStageHandler(
            project_root,
            worker_config,
            data_config,
            worker_runtime,
            progress=_GpuWorkerProgress(device, result_queue),
        )
        result_queue.put({"kind": "ready", "device": device})
    except Exception as error:
        result_queue.put(
            {
                "kind": "startup_error",
                "device": device,
                "error": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc(),
            }
        )
        return

    telemetry_stop = threading.Event()
    telemetry_thread = threading.Thread(
        name=f"espada-vram-{device}",
        target=_report_gpu_memory,
        args=(device, result_queue, telemetry_stop),
        daemon=True,
    )
    telemetry_thread.start()
    try:
        while True:
            task = task_queue.get()
            if task is None:
                return
            task_id = int(task["task_id"])
            stage = str(task["stage"])
            samples = task["samples"]
            try:
                torch.cuda.reset_peak_memory_stats(torch.device(device))
                outcomes = asyncio.run(handler.run_batch(stage, samples))
                torch.cuda.synchronize(torch.device(device))
                result_queue.put(
                    {
                        "kind": "result",
                        "task_id": task_id,
                        "device": device,
                        "outcomes": outcomes,
                        "error": None,
                        "traceback": None,
                        "peak_vram_mib": (
                            torch.cuda.max_memory_allocated(torch.device(device))
                            / 1024**2
                        ),
                        "current_reserved_mib": (
                            torch.cuda.memory_reserved(torch.device(device))
                            / 1024**2
                        ),
                        "peak_reserved_mib": (
                            torch.cuda.max_memory_reserved(torch.device(device))
                            / 1024**2
                        ),
                        "total_mib": (
                            torch.cuda.get_device_properties(
                                torch.device(device)
                            ).total_memory
                            / 1024**2
                        ),
                    }
                )
            except Exception as error:
                result_queue.put(
                    {
                        "kind": "result",
                        "task_id": task_id,
                        "device": device,
                        "outcomes": None,
                        "error": f"{type(error).__name__}: {error}",
                        "traceback": traceback.format_exc(),
                        "peak_vram_mib": 0.0,
                        "current_reserved_mib": 0.0,
                        "peak_reserved_mib": 0.0,
                        "total_mib": (
                            torch.cuda.get_device_properties(
                                torch.device(device)
                            ).total_memory
                            / 1024**2
                        ),
                    }
                )
    finally:
        telemetry_stop.set()
        telemetry_thread.join(timeout=2.0)


def _report_gpu_memory(
    device: str,
    result_queue: object,
    stop_event: threading.Event,
) -> None:
    """Reports current and peak PyTorch reserved memory every two seconds."""

    import torch

    torch_device = torch.device(device)
    total_mib = (
        torch.cuda.get_device_properties(torch_device).total_memory / 1024**2
    )
    while True:
        result_queue.put(
            {
                "kind": "telemetry",
                "device": device,
                "current_mib": torch.cuda.memory_reserved(torch_device) / 1024**2,
                "peak_mib": torch.cuda.max_memory_reserved(torch_device) / 1024**2,
                "total_mib": total_mib,
            }
        )
        if stop_event.wait(2.0):
            return


class GpuWorkerPool:
    """Owns one spawned production model process for each configured GPU."""

    project_root: Path
    pipeline_config: dict[str, object]
    data_config: dict[str, object]
    runtime: RuntimeConfig
    logger: logging.Logger
    progress: PipelineProgress | None
    log_queue: object | None
    _context: object
    _task_queue: object
    _result_queue: object
    _processes: list[object]
    _pending: dict[int, _PendingTask]
    _pending_lock: threading.Lock
    _next_task_id: int
    _result_thread: threading.Thread | None
    _task_counts: dict[str, int]
    _peak_vram_mib: dict[str, float]
    _closed: bool
    def __init__(
        self,
        project_root: Path,
        pipeline_config: dict[str, object],
        data_config: dict[str, object],
        runtime: RuntimeConfig,
        logger: logging.Logger | None = None,
        progress: PipelineProgress | None = None,
        log_queue: object | None = None,
    ) -> None:
        if not runtime.gpu_devices:
            raise ValueError("GPU worker pool requires execution.devices")
        self.project_root = project_root
        self.pipeline_config = pipeline_config
        self.data_config = data_config
        self.runtime = runtime
        self.logger = logger or LOGGER
        self.progress = progress
        self.log_queue = log_queue
        self._context = multiprocessing.get_context("spawn")
        self._task_queue = self._context.Queue(
            maxsize=runtime.gpu_worker_queue_capacity
        )
        self._result_queue = self._context.Queue()
        self._processes = []
        self._pending = {}
        self._pending_lock = threading.Lock()
        self._next_task_id = 0
        self._result_thread = None
        self._task_counts = {device: 0 for device in runtime.gpu_devices}
        self._peak_vram_mib = {device: 0.0 for device in runtime.gpu_devices}
        self._closed = False
        try:
            self._start_workers()
        except Exception:
            self._stop_processes()
            raise

    @property
    def task_counts(self) -> dict[str, int]:
        """Returns completed task counts for each GPU replica."""

        with self._pending_lock:
            return dict(self._task_counts)

    @property
    def peak_vram_mib(self) -> dict[str, float]:
        """Returns maximum allocated memory observed by each GPU worker."""

        with self._pending_lock:
            return dict(self._peak_vram_mib)

    def run_batch(
        self,
        stage: str,
        samples: list[PipelineSample],
    ) -> list[StageBatchOutcome]:
        """Submits one batch to the common queue and waits for its result."""

        if stage not in BATCH_HANDLER_METHODS:
            raise ValueError(f"stage {stage!r} is not GPU-pool compatible")
        with self._pending_lock:
            if self._closed:
                raise RuntimeError("GPU worker pool is closed")
            self._next_task_id += 1
            task_id = self._next_task_id
            pending = _PendingTask()
            self._pending[task_id] = pending
        try:
            self._task_queue.put(
                {
                    "task_id": task_id,
                    "stage": stage,
                    "samples": samples,
                },
                timeout=self.runtime.gpu_worker_timeout_seconds,
            )
        except queue.Full as error:
            with self._pending_lock:
                self._pending.pop(task_id, None)
            raise RuntimeError("GPU worker queue submission timed out") from error
        if not pending.event.wait(self.runtime.gpu_worker_timeout_seconds):
            with self._pending_lock:
                self._pending.pop(task_id, None)
            statuses = ", ".join(
                f"{process.name}={process.exitcode}"
                for process in self._processes
            )
            raise RuntimeError(
                f"GPU task {task_id} timed out; worker statuses: {statuses}"
            )
        if pending.error is not None:
            raise RuntimeError(pending.error)
        if pending.outcomes is None:
            raise RuntimeError(f"GPU task {task_id} returned no outcomes")
        return pending.outcomes

    def close(self) -> None:
        """Stops every GPU worker and releases multiprocessing resources."""

        with self._pending_lock:
            if self._closed:
                return
            self._closed = True
        self._stop_processes()
        if self._result_thread is not None:
            self._result_queue.put(_STOP_MESSAGE)
            self._result_thread.join(timeout=10.0)
        self._task_queue.close()
        self._result_queue.close()
        self._task_queue.join_thread()
        self._result_queue.join_thread()
        self.logger.info("GPU worker pool stopped: tasks=%s", self.task_counts)

    def __enter__(self) -> GpuWorkerPool:
        """Returns the initialized worker pool for context-managed use."""

        return self

    def __exit__(self, *args: object) -> None:
        """Closes the worker pool when leaving its context."""

        self.close()

    def _start_workers(self) -> None:
        """Starts workers and waits until every CUDA process is ready."""

        for device in self.runtime.gpu_devices:
            process = self._context.Process(
                name=f"espada-gpu-{device.replace(':', '-')}",
                target=_gpu_worker_main,
                args=(
                    self.project_root,
                    self.pipeline_config,
                    self.data_config,
                    self.runtime,
                    device,
                    self._task_queue,
                    self._result_queue,
                    self.log_queue,
                ),
            )
            process.start()
            self._processes.append(process)
        ready_devices = set()
        while len(ready_devices) < len(self._processes):
            try:
                message = self._result_queue.get(
                    timeout=self.runtime.gpu_worker_timeout_seconds
                )
            except queue.Empty as error:
                raise RuntimeError("GPU worker startup timed out") from error
            if message["kind"] == "startup_error":
                raise RuntimeError(
                    f"GPU worker {message['device']} failed to start: "
                    f"{message['error']}\n{message['traceback']}"
                )
            if self._handle_auxiliary_message(message):
                continue
            if message["kind"] != "ready":
                raise RuntimeError(
                    f"unexpected GPU worker startup message: {message['kind']}"
                )
            ready_devices.add(str(message["device"]))
            if self.progress is not None:
                self.progress.worker_ready(str(message["device"]))
        self._result_thread = threading.Thread(
            name="espada-gpu-results",
            target=self._collect_results,
            daemon=True,
        )
        self._result_thread.start()
        self.logger.info(
            "GPU worker pool ready: devices=%s",
            ",".join(sorted(ready_devices)),
        )

    def _collect_results(self) -> None:
        """Correlates child results with concurrent parent submissions."""

        while True:
            message = self._result_queue.get()
            if message["kind"] == "stop":
                return
            if self._handle_auxiliary_message(message):
                continue
            task_id = int(message["task_id"])
            device = str(message["device"])
            with self._pending_lock:
                pending = self._pending.pop(task_id, None)
                self._task_counts[device] += 1
                self._peak_vram_mib[device] = max(
                    self._peak_vram_mib[device],
                    float(message["peak_vram_mib"]),
                )
            if self.progress is not None:
                self.progress.update_gpu_memory(
                    device,
                    float(message["current_reserved_mib"]),
                    float(message["peak_reserved_mib"]),
                    float(message["total_mib"]),
                )
            if pending is None:
                self.logger.warning(
                    "discarding late GPU result: task=%d device=%s",
                    task_id,
                    device,
                )
                continue
            if message["error"] is not None:
                self.logger.error(
                    "GPU task failed: task=%d device=%s error=%s\n%s",
                    task_id,
                    device,
                    message["error"],
                    message.get("traceback") or "traceback unavailable",
                )
            pending.outcomes = message["outcomes"]
            pending.error = message["error"]
            pending.event.set()

    def _handle_auxiliary_message(self, message: dict[str, object]) -> bool:
        """Applies progress or VRAM messages outside task completion flow."""

        kind = message["kind"]
        if kind == "telemetry":
            if self.progress is not None:
                self.progress.update_gpu_memory(
                    str(message["device"]),
                    float(message["current_mib"]),
                    float(message["peak_mib"]),
                    float(message["total_mib"]),
                )
            return True
        if kind == "progress":
            if self.progress is not None:
                callback = getattr(self.progress, str(message["action"]))
                callback(str(message["key"]), str(message["device"]))
            return True
        return False

    def _stop_processes(self) -> None:
        """Requests graceful worker shutdown and terminates stuck processes."""

        for _ in self._processes:
            self._task_queue.put(None)
        for process in self._processes:
            process.join(timeout=30.0)
            if process.is_alive():
                process.terminate()
                process.join(timeout=10.0)


class GpuPoolStageHandler(StageHandler):
    """Routes GPU batches to processes and retains local non-GPU handlers."""

    local_handler: StageHandler
    pool: GpuWorkerPool

    def __init__(
        self,
        local_handler: StageHandler,
        pool: GpuWorkerPool,
    ) -> None:
        self.local_handler = local_handler
        self.pool = pool

    async def run_batch(
        self,
        stage: str,
        samples: list[PipelineSample],
    ) -> list[StageBatchOutcome]:
        """Routes compatible stages to the common GPU task queue."""

        if stage in BATCH_HANDLER_METHODS:
            return await asyncio.to_thread(self.pool.run_batch, stage, samples)
        return await self.local_handler.run_batch(stage, samples)

    def run_sample(self, stage: str, sample: PipelineSample) -> StageResult:
        """Delegates non-batched work to the parent production handler."""

        return self.local_handler.run_sample(stage, sample)

    def rejection_reason(
        self, stage: str, metadata: dict[str, object]
    ) -> str | None:
        """Applies the parent production policy to GPU stage evidence."""

        return self.local_handler.rejection_reason(stage, metadata)

    def stage_committed(self, stage: str, sample: PipelineSample) -> None:
        """Delegates checkpoint cleanup to the parent production handler."""

        self.local_handler.stage_committed(stage, sample)

    def reconcile_checkpoints(
        self,
        sample: PipelineSample,
        completed_stages: set[str],
    ) -> None:
        """Delegates startup cleanup to the parent production handler."""

        self.local_handler.reconcile_checkpoints(sample, completed_stages)
