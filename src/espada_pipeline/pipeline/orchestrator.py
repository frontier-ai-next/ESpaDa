"""Runs bounded queues for deterministic single-node execution."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
import logging
import time

from .contracts import (
    PipelineSample,
    RunSummary,
    StageBatchOutcome,
    StageResult,
)
from ..configuration.runtime import StageRuntimeConfig
from .state import PipelineStateStore
from .progress import PipelineProgress


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class StageSpec:
    """Defines one executable DAG stage and its direct dependencies."""

    name: str
    dependencies: tuple[str, ...]
    runtime: StageRuntimeConfig


class StageHandler:
    """Executes one production stage for isolated samples or batches."""

    async def run_batch(
        self,
        stage: str,
        samples: list[PipelineSample],
    ) -> list[StageBatchOutcome]:
        """Runs a compatible sample batch and isolates individual errors."""

        outcomes = []
        for sample in samples:
            try:
                result = await asyncio.to_thread(
                    self.run_sample,
                    stage,
                    sample,
                )
            except Exception as error:
                outcomes.append(
                    StageBatchOutcome(
                        sample=sample,
                        result=None,
                        error=f"{type(error).__name__}: {error}",
                    )
                )
                continue
            outcomes.append(
                StageBatchOutcome(
                    sample=sample,
                    result=result,
                    error=None,
                )
            )
        return outcomes

    def run_sample(self, stage: str, sample: PipelineSample) -> StageResult:
        """Runs one blocking sample stage in a worker thread."""

        raise NotImplementedError

    def rejection_reason(
        self, stage: str, metadata: dict[str, object]
    ) -> str | None:
        """Returns why successful stage evidence excludes a sample."""

        return None

    def stage_committed(self, stage: str, sample: PipelineSample) -> None:
        """Reclaims outputs superseded by one durable stage commit."""

    def reconcile_checkpoints(
        self,
        sample: PipelineSample,
        completed_stages: set[str],
    ) -> None:
        """Reclaims checkpoint files left by an interrupted cleanup."""


@dataclass(frozen=True)
class _WorkerEvent:
    """Reports one terminal or retryable worker result to the coordinator."""

    stage: str
    sample: PipelineSample
    result: StageResult | None
    error: str | None
    attempts: int


class AsyncDagRunner:
    """Runs a dependency graph through bounded asynchronous stage queues."""

    specs: tuple[StageSpec, ...]
    handler: StageHandler
    state: PipelineStateStore
    logger: logging.Logger
    progress: PipelineProgress | None
    _spec_by_name: dict[str, StageSpec]

    def __init__(
        self,
        specs: tuple[StageSpec, ...],
        handler: StageHandler,
        state: PipelineStateStore,
        logger: logging.Logger | None = None,
        progress: PipelineProgress | None = None,
    ) -> None:
        self.specs = specs
        self.handler = handler
        self.state = state
        self.logger = logger or LOGGER
        self.progress = progress
        self._spec_by_name = {spec.name: spec for spec in specs}
        self._validate_specs()

    async def run(
        self,
        samples: list[PipelineSample],
        max_in_flight_samples: int | None = None,
    ) -> RunSummary:
        """Processes samples continuously until every reachable stage is terminal."""

        self.logger.info(
            "DAG execution started: samples=%d stages=%d max_in_flight=%s",
            len(samples),
            len(self.specs),
            max_in_flight_samples,
        )
        queues = {
            spec.name: asyncio.Queue(maxsize=spec.runtime.queue_capacity)
            for spec in self.specs
        }
        event_queue: asyncio.Queue[_WorkerEvent] = asyncio.Queue()
        attempts: dict[tuple[str, str], int] = {}
        completed = {sample.sample_id: set() for sample in samples}
        failed = {sample.sample_id: set() for sample in samples}
        blocked_stages = {sample.sample_id: set() for sample in samples}
        scheduled: set[tuple[str, str]] = set()
        rejected: dict[str, str] = {}
        skipped = 0
        final_stage = 'commit' if 'commit' in self._spec_by_name else 'scene_tasks'
        persisted_stages = self.state.completed_stage_map(samples)
        for sample in samples:
            completed[sample.sample_id].update(
                persisted_stages[sample.sample_id]
            )
            skipped += len(completed[sample.sample_id])
            if final_stage not in completed[sample.sample_id]:
                for spec in self.specs:
                    if spec.name not in completed[sample.sample_id]:
                        continue
                    record = self.state.stage_record(
                        sample.sample_id, spec.name
                    )
                    reason = self.handler.rejection_reason(
                        spec.name, record["metadata"]
                    )
                    if reason is not None:
                        rejected[sample.sample_id] = reason
                        break
            try:
                self.handler.reconcile_checkpoints(
                    sample,
                    completed[sample.sample_id],
                )
            except Exception:
                self.logger.exception(
                    "checkpoint reconciliation failed: sample=%s",
                    sample.relative_image_path,
                )

        if self.progress is not None:
            ready_images = sum(
                final_stage in completed[sample.sample_id] for sample in samples
            )
            self.progress.execution_started(
                ready_images,
                tuple(spec.name for spec in self.specs),
                skipped,
            )

        for sample in samples:
            if sample.sample_id in rejected:
                self._record_rejection(
                    sample,
                    rejected[sample.sample_id],
                    completed[sample.sample_id],
                    blocked_stages[sample.sample_id],
                )

        in_flight_limit = max_in_flight_samples or max(1, len(samples))
        if in_flight_limit <= 0:
            raise ValueError("max_in_flight_samples must be positive")
        self.logger.info(
            "DAG scheduling started: active_samples=%d skipped_stages=%d",
            min(in_flight_limit, len(samples)),
            skipped,
        )
        next_sample_index = 0
        active: list[PipelineSample] = []
        completed_during_run = 0
        failed_during_run = 0
        workers = [
            asyncio.create_task(
                self._worker(spec, queues[spec.name], event_queue, attempts)
            )
            for spec in self.specs
            for _ in range(spec.runtime.worker_concurrency)
        ]
        try:
            while True:
                active, next_sample_index = self._replenish_active_samples(
                    active,
                    samples,
                    next_sample_index,
                    in_flight_limit,
                    completed,
                    failed,
                    scheduled,
                    rejected,
                )
                await self._schedule_ready(
                    active,
                    queues,
                    completed,
                    failed,
                    scheduled,
                    rejected,
                )
                if not scheduled:
                    if next_sample_index < len(samples):
                        continue
                    break
                event = await event_queue.get()
                key = (event.sample.sample_id, event.stage)
                scheduled.discard(key)
                runtime = self._spec_by_name[event.stage].runtime
                if event.result is not None:
                    try:
                        self.state.record_success(event.result, event.attempts)
                    except OSError as error:
                        event = replace(event, result=None, error=f'artifact commit: {error}')
                if (
                    event.error is not None
                    and event.attempts <= runtime.retry_limit
                ):
                    if self.progress is not None:
                        self.progress.retry_recorded()
                    self.logger.warning(
                        "stage %s failed for %s on attempt %d; retrying: %s",
                        event.stage,
                        event.sample.relative_image_path,
                        event.attempts,
                        event.error,
                    )
                    continue
                if event.result is not None:
                    completed[event.sample.sample_id].add(event.stage)
                    reason = self.handler.rejection_reason(
                        event.stage, event.result.metadata
                    )
                    if reason is not None:
                        rejected[event.sample.sample_id] = reason
                        self._record_rejection(
                            event.sample,
                            reason,
                            completed[event.sample.sample_id],
                            blocked_stages[event.sample.sample_id],
                        )
                    try:
                        self.handler.stage_committed(
                            event.stage,
                            event.sample,
                        )
                    except Exception:
                        self.logger.exception(
                            "checkpoint cleanup failed: stage=%s sample=%s",
                            event.stage,
                            event.sample.relative_image_path,
                        )
                    completed_during_run += 1
                    if event.stage == final_stage and self.progress is not None:
                        self.progress.image_completed()
                else:
                    self.state.record_failure(
                        event.sample,
                        event.stage,
                        event.attempts,
                        str(event.error),
                    )
                    failed[event.sample.sample_id].add(event.stage)
                    failed_during_run += 1
                    if self.progress is not None:
                        sample_id = event.sample.sample_id
                        if len(failed[sample_id]) == 1:
                            self.progress.image_rejected()
                        newly_blocked = (
                            self.downstream_closure(event.stage)
                            - completed[sample_id]
                            - failed[sample_id]
                            - blocked_stages[sample_id]
                        )
                        blocked_stages[sample_id].update(newly_blocked)
                        self.progress.stages_blocked(len(newly_blocked))
                    self.logger.error(
                        "stage %s permanently failed for %s: %s",
                        event.stage,
                        event.sample.relative_image_path,
                        event.error,
                    )
                if self.progress is not None:
                    self.progress.stage_resolved()
        finally:
            for worker in workers:
                worker.cancel()
            await asyncio.gather(*workers, return_exceptions=True)

        blocked_samples = sum(
            bool(failed[sample.sample_id])
            or len(completed[sample.sample_id]) < len(self.specs)
            for sample in samples
        )
        return RunSummary(
            sample_count=len(samples),
            completed_stage_count=completed_during_run,
            skipped_stage_count=skipped,
            failed_stage_count=failed_during_run,
            blocked_sample_count=blocked_samples,
        )

    def _record_rejection(
        self,
        sample: PipelineSample,
        reason: str,
        completed_stages: set[str],
        blocked_stages: set[str],
    ) -> None:
        """Reports normal filtering and excludes unneeded work from ETA."""

        newly_blocked = (
            set(self._spec_by_name) - completed_stages - blocked_stages
        )
        blocked_stages.update(newly_blocked)
        if self.progress is not None:
            self.progress.image_rejected()
            self.progress.stages_blocked(len(newly_blocked))
        self.logger.info(
            "image rejected: sample=%s reason=%s blocked_stages=%d",
            sample.relative_image_path,
            reason,
            len(newly_blocked),
        )

    def _replenish_active_samples(
        self,
        active: list[PipelineSample],
        samples: list[PipelineSample],
        next_sample_index: int,
        limit: int,
        completed: dict[str, set[str]],
        failed: dict[str, set[str]],
        scheduled: set[tuple[str, str]],
        rejected: dict[str, str],
    ) -> tuple[list[PipelineSample], int]:
        """Replaces terminal samples with the next registered input images."""

        remaining = [
            sample
            for sample in active
            if sample.sample_id not in rejected
            and not self._sample_terminal(
                sample,
                completed,
                failed,
                scheduled,
            )
        ]
        while len(remaining) < limit and next_sample_index < len(samples):
            sample = samples[next_sample_index]
            next_sample_index += 1
            if sample.sample_id in rejected or self._sample_terminal(
                sample, completed, failed, scheduled
            ):
                continue
            remaining.append(sample)
        return remaining, next_sample_index

    def _sample_terminal(
        self,
        sample: PipelineSample,
        completed: dict[str, set[str]],
        failed: dict[str, set[str]],
        scheduled: set[tuple[str, str]],
    ) -> bool:
        """Returns whether no further stage can execute for one sample."""

        sample_id = sample.sample_id
        if any(key[0] == sample_id for key in scheduled):
            return False
        sample_completed = completed[sample_id]
        sample_failed = failed[sample_id]
        for spec in self.specs:
            if spec.name in sample_completed or spec.name in sample_failed:
                continue
            if set(spec.dependencies).issubset(sample_completed):
                return False
        return True

    def downstream_closure(self, stage: str) -> set[str]:
        """Returns a stage and every transitively dependent stage."""

        if stage not in self._spec_by_name:
            raise ValueError(f"unknown regeneration scope: {stage}")
        closure = {stage}
        changed = True
        while changed:
            changed = False
            for spec in self.specs:
                if spec.name in closure:
                    continue
                if any(dependency in closure for dependency in spec.dependencies):
                    closure.add(spec.name)
                    changed = True
        return closure

    async def _schedule_ready(
        self,
        samples: list[PipelineSample],
        queues: dict[str, asyncio.Queue[PipelineSample | None]],
        completed: dict[str, set[str]],
        failed: dict[str, set[str]],
        scheduled: set[tuple[str, str]],
        rejected: dict[str, str],
    ) -> None:
        """Publishes every newly eligible stage while honoring backpressure."""

        for sample in samples:
            if sample.sample_id in rejected:
                continue
            sample_completed = completed[sample.sample_id]
            sample_failed = failed[sample.sample_id]
            for spec in self.specs:
                key = (sample.sample_id, spec.name)
                if (
                    spec.name in sample_completed
                    or spec.name in sample_failed
                    or key in scheduled
                ):
                    continue
                if any(
                    dependency in sample_failed
                    for dependency in spec.dependencies
                ):
                    continue
                if not set(spec.dependencies).issubset(sample_completed):
                    continue
                queue = queues[spec.name]
                if queue.full():
                    await asyncio.sleep(0)
                try:
                    queue.put_nowait(sample)
                except asyncio.QueueFull:
                    self.logger.debug(
                        "stage queue full: stage=%s queued=%d capacity=%d "
                        "deferred_sample=%s",
                        spec.name,
                        queue.qsize(),
                        queue.maxsize,
                        sample.relative_image_path,
                    )
                    continue
                scheduled.add(key)

    async def _worker(
        self,
        spec: StageSpec,
        queue: asyncio.Queue[PipelineSample | None],
        event_queue: asyncio.Queue[_WorkerEvent],
        attempts: dict[tuple[str, str], int],
    ) -> None:
        """Runs batches and reports every attempt to the coordinator."""

        while True:
            first = await queue.get()
            if first is None:
                queue.task_done()
                return
            self.logger.debug(
                "batch collection started: stage=%s first_sample=%s",
                spec.name,
                first.relative_image_path,
            )
            try:
                batch = await self._collect_batch(first, queue, spec.runtime)
            except Exception:
                self.logger.exception(
                    "batch collection failed: stage=%s first_sample=%s",
                    spec.name,
                    first.relative_image_path,
                )
                raise
            batch_started_at = time.monotonic()
            self.logger.debug(
                "batch started: stage=%s size=%d samples=%s",
                spec.name,
                len(batch),
                ",".join(sample.relative_image_path for sample in batch),
            )
            if self.progress is not None:
                self.progress.batch_started(spec.name)
            try:
                outcomes = await self.handler.run_batch(spec.name, batch)
                if len(outcomes) != len(batch):
                    raise RuntimeError(
                        f"stage {spec.name} returned {len(outcomes)} outcomes "
                        f"for a batch of {len(batch)}"
                    )
            except Exception as error:
                self.logger.exception(
                    "batch execution failed: stage=%s size=%d",
                    spec.name,
                    len(batch),
                )
                message = f"{type(error).__name__}: {error}"
                outcomes = [
                    StageBatchOutcome(sample, None, message)
                    for sample in batch
                ]
            finally:
                if self.progress is not None:
                    self.progress.batch_completed(spec.name)
            self.logger.debug(
                "batch completed: stage=%s size=%d failed=%d elapsed=%.3fs",
                spec.name,
                len(batch),
                sum(outcome.error is not None for outcome in outcomes),
                time.monotonic() - batch_started_at,
            )
            for sample in batch:
                queue.task_done()
            for outcome in outcomes:
                key = (outcome.sample.sample_id, spec.name)
                attempts[key] = attempts.get(key, 0) + 1
                attempt_count = attempts[key]
                await event_queue.put(
                    _WorkerEvent(
                        stage=spec.name,
                        sample=outcome.sample,
                        result=outcome.result,
                        error=outcome.error,
                        attempts=attempt_count,
                    )
                )

    async def _collect_batch(
        self,
        first: PipelineSample,
        queue: asyncio.Queue[PipelineSample | None],
        runtime: StageRuntimeConfig,
    ) -> list[PipelineSample]:
        """Collects a batch until its size or maximum wait is reached."""

        batch = [first]
        deadline = time.monotonic() + runtime.max_batch_wait_seconds
        while len(batch) < runtime.batch_size:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                item = await asyncio.wait_for(queue.get(), timeout=remaining)
            except asyncio.TimeoutError:
                break
            if item is None:
                queue.task_done()
                break
            batch.append(item)
        return batch

    def _validate_specs(self) -> None:
        """Rejects duplicate, missing, or cyclic stage dependencies."""

        if len(self._spec_by_name) != len(self.specs):
            raise ValueError("pipeline stage names must be unique")
        known = set(self._spec_by_name)
        for spec in self.specs:
            missing = set(spec.dependencies) - known
            if missing:
                raise ValueError(
                    f"stage {spec.name} has unknown dependencies: {missing}"
                )
        resolved: set[str] = set()
        while len(resolved) < len(self.specs):
            ready = {
                spec.name
                for spec in self.specs
                if spec.name not in resolved
                and set(spec.dependencies).issubset(resolved)
            }
            if not ready:
                raise ValueError("pipeline stage dependencies contain a cycle")
            resolved.update(ready)
