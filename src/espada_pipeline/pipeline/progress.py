"""Renders concise user-facing progress for production pipeline runs."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime
import hashlib
import logging
from pathlib import Path
import re
import sys
import threading
import time

from .contracts import RunSummary


_RESOURCE_LABELS = {
    "tagger": "RAM++",
    "grounding_detector": "YOLO-World",
    "segmentation_models": "SAM2, Perspective Fields and DA3",
}


@dataclass(frozen=True)
class _GpuMemory:
    """Stores the latest and peak reserved memory for one GPU worker."""

    current_mib: float
    peak_mib: float
    total_mib: float


@dataclass(frozen=True)
class _RecentError:
    """Stores a bounded display summary and its exact repetition identity."""

    timestamp: str
    level: str
    message: str
    count: int
    key: tuple[str, int, bytes]


class _ProgressDisplay:
    """Fits the progress and error panels to the current terminal size."""

    progress: PipelineProgress

    def __init__(self, progress: PipelineProgress) -> None:
        self.progress = progress

    def __rich_console__(self, console: object, options: object) -> object:
        yield self.progress._rich_panels(console, options)


class PipelineProgress:
    """Tracks pipeline state and presents one compact operator status view."""

    diagnostic_path: Path
    stream: object
    snapshot_interval_seconds: float
    is_tty: bool
    started_at: float
    speed_started_at: float | None
    total_images: int
    ready_images: int
    processed_images: int
    total_stage_jobs: int
    resolved_stage_jobs: int
    processed_stage_jobs: int
    retries: int
    rejected_images: int
    devices: tuple[str, ...]
    ready_devices: set[str]
    active_stages: dict[str, int]
    stage_order: tuple[str, ...]
    loading_resources: dict[str, tuple[set[str], set[str]]]
    gpu_memory: dict[str, _GpuMemory]
    finished: bool
    failed: bool
    recent_errors: deque[_RecentError]
    _lock: threading.RLock
    _stop_event: threading.Event
    _ticker: threading.Thread | None
    _live: object | None
    _last_plain_output_at: float

    def __init__(
        self,
        diagnostic_path: Path,
        stream: object | None = None,
        snapshot_interval_seconds: float = 10.0,
    ) -> None:
        self.diagnostic_path = diagnostic_path
        self.stream = stream or sys.stderr
        self.snapshot_interval_seconds = snapshot_interval_seconds
        self.is_tty = bool(getattr(self.stream, "isatty", lambda: False)())
        self.started_at = time.monotonic()
        self.speed_started_at = None
        self.total_images = 0
        self.ready_images = 0
        self.processed_images = 0
        self.total_stage_jobs = 0
        self.resolved_stage_jobs = 0
        self.processed_stage_jobs = 0
        self.retries = 0
        self.rejected_images = 0
        self.devices = ()
        self.ready_devices = set()
        self.active_stages = {}
        self.stage_order = ()
        self.loading_resources = {}
        self.gpu_memory = {}
        self.finished = False
        self.failed = False
        self.recent_errors = deque(maxlen=20)
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._ticker = None
        self._live = None
        self._last_plain_output_at = 0.0

    def start(self) -> None:
        """Starts the live display and its periodic clock refresh."""

        if self.is_tty:
            self._start_live_display()
        self._ticker = threading.Thread(
            name="espada-progress",
            target=self._tick,
            daemon=True,
        )
        self._ticker.start()
        self._refresh(force=True)

    def close(self) -> None:
        """Stops background refreshing while preserving the final display."""

        self._stop_event.set()
        if self._ticker is not None:
            self._ticker.join(timeout=2.0)
        if self._live is not None:
            self._refresh()
            self._live.stop()

    def error_recorded(self, record: logging.LogRecord) -> None:
        """Retains a bounded error summary without writing to the terminal."""

        timestamp = datetime.fromtimestamp(record.created).strftime("%H:%M:%S")
        original = record.getMessage()
        key = (
            record.name,
            record.levelno,
            hashlib.sha256(original.encode("utf-8")).digest(),
        )
        message = _error_summary(original)
        with self._lock:
            count = 1
            for previous in self.recent_errors:
                if previous.key == key:
                    count = previous.count + 1
                    self.recent_errors.remove(previous)
                    break
            self.recent_errors.append(_RecentError(
                timestamp, record.levelname, message, count, key,
            ))

    def discovery_completed(self, total_images: int) -> None:
        """Records how many canonical input images were discovered."""

        with self._lock:
            self.total_images = total_images
        self._refresh()

    def workers_starting(self, devices: tuple[str, ...]) -> None:
        """Records the GPU workers selected for this run."""

        with self._lock:
            self.devices = devices
        self._refresh()

    def worker_ready(self, device: str) -> None:
        """Marks one configured GPU worker ready for model work."""

        with self._lock:
            self.ready_devices.add(device)
        self._refresh()

    def execution_started(
        self,
        ready_images: int,
        stage_order: tuple[str, ...],
        skipped_stage_jobs: int,
    ) -> None:
        """Initializes resumed-image counts and deterministic stage ordering."""

        with self._lock:
            self.ready_images = ready_images
            self.stage_order = stage_order
            self.total_stage_jobs = self.total_images * len(stage_order)
            self.resolved_stage_jobs = skipped_stage_jobs
        self._refresh()

    def resource_started(self, key: str, device: str) -> None:
        """Reports lazy initialization of one user-visible model resource."""

        label = _RESOURCE_LABELS.get(key)
        if label is None:
            return
        with self._lock:
            started, completed = self.loading_resources.setdefault(
                label,
                (set(), set()),
            )
            started.add(device)
            completed.discard(device)
        self._refresh()

    def resource_completed(self, key: str, device: str) -> None:
        """Reports successful activation of one user-visible model resource."""

        label = _RESOURCE_LABELS.get(key)
        if label is None:
            return
        with self._lock:
            started, completed = self.loading_resources.setdefault(
                label,
                (set(), set()),
            )
            started.add(device)
            completed.add(device)
        self._refresh()

    def batch_started(self, stage: str) -> None:
        """Marks one stage batch active for the current-stage summary."""

        with self._lock:
            self.active_stages[stage] = self.active_stages.get(stage, 0) + 1
        self._refresh()

    def batch_completed(self, stage: str) -> None:
        """Removes one completed batch from the active-stage summary."""

        with self._lock:
            remaining = self.active_stages.get(stage, 0) - 1
            if remaining > 0:
                self.active_stages[stage] = remaining
            else:
                self.active_stages.pop(stage, None)
        self._refresh()

    def retry_recorded(self) -> None:
        """Increments the number of pipeline-level retry attempts."""

        with self._lock:
            self.retries += 1
        self._refresh()

    def stage_resolved(self) -> None:
        """Marks one stage job terminal for the approximate ETA calculation."""

        with self._lock:
            self.resolved_stage_jobs += 1
            self.processed_stage_jobs += 1
        self._refresh()

    def stages_blocked(self, count: int) -> None:
        """Excludes unreachable jobs from ETA without adding executed work."""

        with self._lock:
            self.resolved_stage_jobs += count
        self._refresh()

    def image_rejected(self) -> None:
        """Counts one image that cannot finish after its stage retries."""

        with self._lock:
            self.rejected_images += 1
        self._refresh()

    def image_completed(self) -> None:
        """Marks one image committed by the final pipeline stage."""

        with self._lock:
            if self.speed_started_at is None:
                self.speed_started_at = time.monotonic()
            self.ready_images += 1
            self.processed_images += 1
        self._refresh()

    def update_gpu_memory(
        self,
        device: str,
        current_mib: float,
        peak_mib: float,
        total_mib: float,
    ) -> None:
        """Stores the latest reserved-memory telemetry for one GPU worker."""

        with self._lock:
            previous = self.gpu_memory.get(device)
            run_peak = peak_mib
            if previous is not None:
                run_peak = max(run_peak, previous.peak_mib)
            self.gpu_memory[device] = _GpuMemory(
                current_mib=current_mib,
                peak_mib=run_peak,
                total_mib=total_mib,
            )
        self._refresh()

    def finish(self, summary: RunSummary) -> None:
        """Renders the terminal run state from the authoritative summary."""

        with self._lock:
            self.finished = True
            self.failed = summary.failed_stage_count > 0
            self.rejected_images = summary.blocked_sample_count
            self.active_stages.clear()
        self._refresh(force=True)

    def fail(self) -> None:
        """Marks an unrecoverable command failure for the final display."""

        with self._lock:
            self.finished = True
            self.failed = True
            self.active_stages.clear()
        self._refresh(force=True)

    def render_plain(self) -> str:
        """Returns one control-sequence-free snapshot for redirected output."""

        snapshot = self._snapshot()
        status = self._status_text(snapshot)
        processed = snapshot["ready_images"] + snapshot["rejected_images"]
        elapsed = _format_duration(float(snapshot["elapsed_seconds"]))
        eta = self._eta_text(snapshot)
        speed = self._speed_text(snapshot)
        memory = self._plain_memory(snapshot)
        return (
            f"ESPaDa | {status} | "
            f"Processed {processed}/{snapshot['total_images']} | "
            f"Saved {snapshot['ready_images']} | "
            f"Rejected {snapshot['rejected_images']} | "
            f"Time {elapsed} | ETA {eta} | Speed {speed} | VRAM {memory} | "
            f"Diagnostics {self.diagnostic_path}"
        )

    def _start_live_display(self) -> None:
        """Creates the Rich live renderer when Rich is available."""

        try:
            from rich.console import Console
            from rich.live import Live
        except ModuleNotFoundError:
            self.is_tty = False
            return
        console = Console(file=self.stream)
        self._live = Live(
            self._rich_renderable(),
            console=console,
            refresh_per_second=4,
            transient=False,
        )
        self._live.start(refresh=True)

    def _tick(self) -> None:
        """Refreshes elapsed time and emits bounded non-TTY snapshots."""

        while not self._stop_event.wait(1.0):
            self._refresh()

    def _refresh(self, force: bool = False) -> None:
        """Updates the live panel or emits one throttled plain snapshot."""

        if self._live is not None:
            self._live.update(self._rich_renderable(), refresh=True)
            return
        now = time.monotonic()
        with self._lock:
            if (
                not force
                and now - self._last_plain_output_at
                < self.snapshot_interval_seconds
            ):
                return
            self._last_plain_output_at = now
        print(self.render_plain(), file=self.stream, flush=True)

    def _snapshot(self) -> dict[str, object]:
        """Copies the mutable progress state for consistent rendering."""

        with self._lock:
            now = time.monotonic()
            return {
                "elapsed_seconds": now - self.started_at,
                "speed_elapsed_seconds": (
                    now - self.speed_started_at
                    if self.speed_started_at is not None else 0.0
                ),
                "total_images": self.total_images,
                "ready_images": self.ready_images,
                "processed_images": self.processed_images,
                "total_stage_jobs": self.total_stage_jobs,
                "resolved_stage_jobs": self.resolved_stage_jobs,
                "processed_stage_jobs": self.processed_stage_jobs,
                "retries": self.retries,
                "rejected_images": self.rejected_images,
                "devices": self.devices,
                "ready_devices": set(self.ready_devices),
                "active_stages": dict(self.active_stages),
                "stage_order": self.stage_order,
                "loading_resources": {
                    key: (set(value[0]), set(value[1]))
                    for key, value in self.loading_resources.items()
                },
                "gpu_memory": dict(self.gpu_memory),
                "finished": self.finished,
                "failed": self.failed,
                "recent_errors": list(self.recent_errors),
            }

    def _status_text(self, snapshot: dict[str, object]) -> str:
        """Returns the concise current activity or terminal status."""

        if snapshot["finished"]:
            return "Finished with errors" if snapshot["failed"] else "Completed"
        loading = self._active_resource(snapshot)
        if loading is not None:
            label, completed, expected = loading
            return f"Cold start: loading {label} ({completed}/{expected} GPUs ready)"
        devices = snapshot["devices"]
        ready_devices = snapshot["ready_devices"]
        if devices and len(ready_devices) < len(devices):
            return (
                "Cold start: starting GPU workers "
                f"({len(ready_devices)}/{len(devices)})"
            )
        active_stages = snapshot["active_stages"]
        if active_stages:
            ordered = [
                stage
                for stage in snapshot["stage_order"]
                if stage in active_stages
            ]
            return "Processing: " + " · ".join(ordered)
        return "Starting pipeline"

    def _active_resource(
        self,
        snapshot: dict[str, object],
    ) -> tuple[str, int, int] | None:
        """Returns the most recent model resource still being activated."""

        expected = max(1, len(snapshot["devices"]))
        for label, (_, completed) in reversed(
            list(snapshot["loading_resources"].items())
        ):
            if len(completed) < expected:
                return label, len(completed), expected
        return None

    def _speed(self, snapshot: dict[str, object]) -> float | None:
        """Returns completion throughput after the first newly saved image."""

        processed = int(snapshot["processed_images"]) - 1
        elapsed = float(snapshot["speed_elapsed_seconds"])
        if processed <= 0 or elapsed <= 0:
            return None
        return processed / elapsed

    def _speed_text(self, snapshot: dict[str, object]) -> str:
        """Formats throughput with exactly two decimal places."""

        speed = self._speed(snapshot)
        return "—" if speed is None else f"{speed:.2f} images/s"

    def _eta_text(self, snapshot: dict[str, object]) -> str:
        """Formats approximate remaining time from observed image throughput."""

        if snapshot["finished"]:
            return "—"
        elapsed = float(snapshot["elapsed_seconds"])
        processed_stages = int(snapshot["processed_stage_jobs"])
        if processed_stages > 0 and elapsed > 0:
            stage_rate = processed_stages / elapsed
            remaining_stages = max(
                0,
                int(snapshot["total_stage_jobs"])
                - int(snapshot["resolved_stage_jobs"]),
            )
            return f"~{_format_duration(remaining_stages / stage_rate)}"
        speed = self._speed(snapshot)
        if speed is not None:
            remaining_images = max(
                0,
                int(snapshot["total_images"])
                - int(snapshot["ready_images"])
                - int(snapshot["rejected_images"]),
            )
            return f"~{_format_duration(remaining_images / speed)}"
        return "calculating…"

    def _plain_memory(self, snapshot: dict[str, object]) -> str:
        """Formats all configured GPU memory values on one line."""

        if not snapshot["devices"]:
            return "—"
        values = []
        for device in snapshot["devices"]:
            memory = snapshot["gpu_memory"].get(device)
            if memory is None:
                values.append(f"{device} starting")
                continue
            values.append(
                f"{device} {_mib_to_gb(memory.current_mib):.1f}/"
                f"{_mib_to_gb(memory.total_mib):.1f} GB "
                f"(peak {_mib_to_gb(memory.peak_mib):.1f} GB)"
            )
        return " · ".join(values)

    def _rich_renderable(self) -> object:
        """Returns a live view that adapts to terminal resizing."""

        return _ProgressDisplay(self)

    def _rich_panels(self, console: object, options: object) -> object:
        """Builds the styled Rich panel for the current snapshot."""

        from rich.console import Group
        from rich.panel import Panel
        from rich.table import Table
        from rich.text import Text

        snapshot = self._snapshot()
        status = self._status_text(snapshot)
        if snapshot["finished"]:
            marker = "✗" if snapshot["failed"] else "✓"
            status_style = "bold red" if snapshot["failed"] else "bold green"
        elif status.startswith("Cold start"):
            marker = "◐"
            status_style = "bold cyan"
        else:
            marker = "●"
            status_style = "bold cyan"

        grid = Table.grid(padding=(0, 1))
        grid.add_column(style="bold", width=14)
        grid.add_column()
        grid.add_row(
            Text(f"{marker} Status", style=status_style),
            Text(status),
        )
        processed = snapshot["ready_images"] + snapshot["rejected_images"]
        grid.add_row(
            "Processed",
            (
                f"{processed}/{snapshot['total_images']}"
                f"  ·  Saved {snapshot['ready_images']}"
                f"  ·  Rejected {snapshot['rejected_images']}"
            ),
        )
        grid.add_row(
            "Time",
            (
                f"{_format_duration(float(snapshot['elapsed_seconds']))}"
                f"  ·  ETA {self._eta_text(snapshot)}"
            ),
        )
        grid.add_row("Speed", self._speed_text(snapshot))
        self._add_memory_rows(grid, snapshot)

        border_style = "red" if snapshot["failed"] else "cyan"
        if snapshot["finished"] and not snapshot["failed"]:
            border_style = "green"
        panel = Panel(
            grid,
            title=" ESpaDa Pipeline ",
            border_style=border_style,
            width=options.max_width,
            padding=(0, 1),
        )
        diagnostics = Text.assemble(
            "  Diagnostics    ",
            (str(self.diagnostic_path), "dim"),
            no_wrap=True,
            overflow="ellipsis",
        )
        base = Group(panel, diagnostics)
        base_height = len(console.render_lines(base, options))
        available_rows = options.max_height - base_height - 3
        if available_rows < 1:
            return base
        rows = self._error_rows(
            snapshot["recent_errors"], console,
            max(1, options.max_width - 4), available_rows,
        )
        errors = Panel(
            Group(*rows) if rows else Text("No errors", style="dim"),
            title=" Errors ",
            border_style="cyan",
            width=options.max_width,
            padding=(0, 1),
        )
        return Group(panel, errors, diagnostics)

    def _error_rows(
        self,
        errors: list[_RecentError],
        console: object,
        width: int,
        available_rows: int,
    ) -> list[object]:
        """Fits recent errors in three lines each, retaining their endings."""

        from rich.text import Text

        blocks = []
        for error in reversed(errors):
            style = "red" if error.level in {"ERROR", "CRITICAL"} else "yellow"
            repetitions = f" ×{error.count}" if error.count > 1 else ""
            text = Text.assemble(
                (error.timestamp, "dim"),
                (f" {error.level}{repetitions}  ", style),
                Text.from_ansi(error.message).plain,
            )
            lines = text.wrap(console, width, overflow="fold")
            limit = min(3, available_rows)
            if blocks and len(lines) > limit and available_rows < 3:
                break
            if len(lines) > limit:
                if limit == 1:
                    lines[0].truncate(max(0, width - 1))
                    lines = [lines[0] + Text("…")]
                else:
                    tail = Text("… ") + lines[-1]
                    tail.truncate(width, overflow="ellipsis")
                    lines = lines[:limit - 1] + [tail]
            blocks.append(Text("\n").join(lines))
            available_rows -= len(lines)
            if available_rows == 0:
                break
        return list(reversed(blocks))

    def _add_memory_rows(
        self,
        grid: object,
        snapshot: dict[str, object],
    ) -> None:
        """Adds one aligned VRAM row per configured GPU."""

        if not snapshot["devices"]:
            grid.add_row("VRAM", "—")
            return
        for index, device in enumerate(snapshot["devices"]):
            memory = snapshot["gpu_memory"].get(device)
            if memory is None:
                value = f"{device}  starting…"
            else:
                value = (
                    f"{device}  {_mib_to_gb(memory.current_mib):.1f}/"
                    f"{_mib_to_gb(memory.total_mib):.1f} GB"
                    f"  ·  peak {_mib_to_gb(memory.peak_mib):.1f} GB"
                )
            grid.add_row("VRAM" if index == 0 else "", value)


def _error_summary(message: str) -> str:
    """Puts known error causes first and shortens paths for display only."""

    lines = message.strip().splitlines()
    summary = lines[0] if lines else ""
    warning = re.match(r"^(/.+):(\d+): (\w+Warning): (.*)$", summary)
    if warning is not None:
        path, line, category, reason = warning.groups()
        summary = f"{category}: {reason} · {Path(path).name}:{line}"
    elif "Traceback (most recent call last):" in message:
        summary = f"{lines[-1]} · {summary}"
    elif summary.startswith((
        "rejected VQA group ", "rejected task ",
    )):
        context, separator, reason = summary.partition(": ")
        if separator:
            summary = f"{reason} · {context}"
    summary = re.sub(
        r"(?<![\w:/])/(?:[^/\s:\"'(),;]+/)+([^/\s:\"'(),;]+)",
        r"\1",
        summary,
    )
    summary = " ".join(summary.split())
    if len(summary) > 500:
        summary = summary[:330] + " … " + summary[-167:]
    return summary


def _format_duration(seconds: float) -> str:
    """Formats non-negative seconds as MM:SS or HH:MM:SS."""

    total_seconds = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def _mib_to_gb(value: float) -> float:
    """Converts binary mebibytes to the compact GB display unit."""

    return value / 1024.0
