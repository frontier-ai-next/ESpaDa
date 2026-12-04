"""Selects indexed VLM endpoints and coordinates their recovery."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
import threading
import time

from ..configuration.runtime import VlmLoadBalancingConfig


@dataclass
class VlmEndpointState:
    """Tracks availability and consecutive failed recovery probes."""

    model_name: str
    status: str = "ready"
    generation: int = 0
    available_at: float = 0.0
    recovery_failures: int = 0


@dataclass(frozen=True)
class VlmEndpointLease:
    """Identifies an HTTP attempt and its endpoint state generation."""

    index: int
    model_name: str
    generation: int
    recovery_probe: bool


class VlmEndpointPool:
    """Shares a Round Robin cursor and endpoint health across clients."""

    config: VlmLoadBalancingConfig
    logger: logging.Logger
    endpoints: list[VlmEndpointState]
    condition: threading.Condition
    next_index: int

    def __init__(
        self,
        model_names: tuple[str, ...],
        config: VlmLoadBalancingConfig,
        logger: logging.Logger | None = None,
    ) -> None:
        if not model_names:
            raise ValueError("At least one indexed VLM model is required")
        self.config = config
        self.logger = logger or logging.getLogger(__name__)
        self.endpoints = [VlmEndpointState(name) for name in model_names]
        self.condition = threading.Condition()
        self.next_index = 0

    def select(self) -> VlmEndpointLease | None:
        """Reserves the next available endpoint or a single recovery probe."""

        with self.condition:
            self._availability_delay()
            now = time.monotonic()
            for offset in range(len(self.endpoints)):
                index = (self.next_index + offset) % len(self.endpoints)
                endpoint = self.endpoints[index]
                recovery_probe = endpoint.status == "cooldown"
                if endpoint.status != "ready" and not (
                    recovery_probe and endpoint.available_at <= now
                ):
                    continue
                if recovery_probe:
                    endpoint.status = "probe"
                    endpoint.generation += 1
                    self.logger.info(
                        "VLM endpoint recovery probe: model=%s",
                        endpoint.model_name,
                    )
                self.next_index = (index + 1) % len(self.endpoints)
                return VlmEndpointLease(
                    index,
                    endpoint.model_name,
                    endpoint.generation,
                    recovery_probe,
                )
            return None

    def wait_available(self, timeout_seconds: float) -> float:
        """Waits for availability within the caller's remaining budget."""

        started_at = time.monotonic()
        with self.condition:
            while True:
                delay = self._availability_delay()
                elapsed = time.monotonic() - started_at
                if delay == 0:
                    return elapsed
                remaining = timeout_seconds - elapsed
                if remaining <= 0:
                    raise TimeoutError("Timed out waiting for a VLM endpoint")
                self.condition.wait(min(delay, remaining))

    def succeed(self, lease: VlmEndpointLease) -> None:
        """Restores an endpoint while ignoring stale completions."""

        with self.condition:
            endpoint = self.endpoints[lease.index]
            if endpoint.generation != lease.generation:
                return
            if lease.recovery_probe:
                endpoint.status = "ready"
                endpoint.recovery_failures = 0
                endpoint.generation += 1
                self.logger.info(
                    "VLM endpoint recovered: model=%s",
                    endpoint.model_name,
                )
                self.condition.notify_all()

    def fail(
        self,
        lease: VlmEndpointLease,
        reason: str,
        overloaded: bool = False,
        retry_after_seconds: float = 0.0,
    ) -> None:
        """Quarantines an endpoint or disables it after failed probes."""

        with self.condition:
            endpoint = self.endpoints[lease.index]
            if endpoint.generation != lease.generation:
                return
            if lease.recovery_probe and not overloaded:
                endpoint.recovery_failures += 1
            endpoint.generation += 1
            if endpoint.recovery_failures >= self.config.max_recovery_attempts:
                endpoint.status = "disabled"
                self.logger.error(
                    "VLM endpoint disabled until restart: model=%s "
                    "failed_probes=%d reason=%s",
                    endpoint.model_name,
                    endpoint.recovery_failures,
                    reason,
                )
            else:
                delay = max(self.config.cooldown_seconds, retry_after_seconds)
                endpoint.status = "cooldown"
                endpoint.available_at = time.monotonic() + delay
                self.logger.warning(
                    "VLM endpoint cooldown: model=%s seconds=%.1f "
                    "failed_probes=%d reason=%s",
                    endpoint.model_name,
                    delay,
                    endpoint.recovery_failures,
                    reason,
                )
            self.condition.notify_all()

    def _availability_delay(self) -> float:
        """Returns time until selection or raises if all members disabled."""

        if all(item.status == "disabled" for item in self.endpoints):
            raise RuntimeError("All VLM endpoints are disabled until restart")
        now = time.monotonic()
        return min(
            (
                0.0
                if item.status == "ready"
                else max(0.0, item.available_at - now)
                for item in self.endpoints
                if item.status in {"ready", "cooldown"}
            ),
            default=float("inf"),
        )


def model_names_from_environment(environment_prefix: str) -> tuple[str, ...]:
    """Reads distinct model names with contiguous mandatory indices."""

    legacy_name = f"{environment_prefix}_MODEL_NAME"
    if legacy_name in os.environ:
        raise ValueError(
            f"{legacy_name} is no longer supported; "
            f"use {legacy_name}_1, _2, ..."
        )
    prefix = f"{legacy_name}_"
    models: dict[int, str] = {}
    for name, value in os.environ.items():
        if not name.startswith(prefix):
            continue
        suffix = name[len(prefix) :]
        if not suffix.isascii() or not suffix.isdigit() or int(suffix) < 1:
            raise ValueError(f"{name} must have a positive numeric index")
        index = int(suffix)
        if suffix != str(index):
            raise ValueError(f"{name} must not have leading zeros")
        if not value.strip():
            raise ValueError(f"{name} must not be empty")
        models[index] = value.strip()
    if not models:
        raise ValueError(
            f"Set at least {prefix}1 in environments/pipeline.env"
        )
    if sorted(models) != list(range(1, len(models) + 1)):
        raise ValueError(f"{prefix} indices must be contiguous starting at 1")
    ordered = tuple(models[index] for index in sorted(models))
    if len(set(ordered)) != len(ordered):
        raise ValueError(f"{prefix} model names must not contain duplicates")
    return ordered
