"""Provides persistent run identity, logging, and lifecycle audit records."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import socket
import sys
import threading
import traceback
from typing import Iterator, TextIO
import warnings

from .contracts import RunSummary
from .storage import atomic_write_json


LOG_FORMAT = "%(asctime)s · %(levelname)s · %(message)s"
PROJECT_LOGGER_PREFIXES = (
    "espada_pipeline",
    "spatial_relations_engine",
)
_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
_OWNED_WARNING_ROOTS = (
    _PACKAGE_ROOT,
    _PACKAGE_ROOT.parent / "spatial_relations_engine",
)
_ORIGINAL_SHOWWARNING = warnings.showwarning
_STDOUT_PROXY_LOCK = threading.Lock()
_ACTIVE_STDOUT_PROXY: _ThreadLocalStdoutProxy | None = None
HASH_HEX_LENGTH = 24


class _ThreadLocalStdoutProxy:
    """Routes stdout from selected threads to the platform null device."""

    def __init__(self, stream: TextIO, sink: TextIO) -> None:
        self.stream = stream
        self.sink = sink
        self.local = threading.local()
        self.users = 0

    def suppress(self) -> None:
        """Starts suppressing writes made by the calling thread."""

        self.local.depth = getattr(self.local, "depth", 0) + 1

    def restore(self) -> None:
        """Stops one suppression scope for the calling thread."""

        depth = getattr(self.local, "depth", 0)
        if depth <= 1:
            self.local.depth = 0
        else:
            self.local.depth = depth - 1

    def write(self, value: str) -> int:
        """Writes to devnull only for threads inside a suppression scope."""

        target = self.sink if getattr(self.local, "depth", 0) else self.stream
        return target.write(value)

    def flush(self) -> None:
        """Flushes the stream selected for the calling thread."""

        target = self.sink if getattr(self.local, "depth", 0) else self.stream
        target.flush()

    def __getattr__(self, name: str) -> object:
        return getattr(self.stream, name)


@contextmanager
def suppress_third_party_stdout() -> Iterator[None]:
    """Redirects Python stdout from the calling thread to ``os.devnull``."""

    global _ACTIVE_STDOUT_PROXY
    with _STDOUT_PROXY_LOCK:
        proxy = _ACTIVE_STDOUT_PROXY
        if proxy is None:
            sink = open(os.devnull, "w", encoding="utf-8")
            proxy = _ThreadLocalStdoutProxy(sys.stdout, sink)
            _ACTIVE_STDOUT_PROXY = proxy
            sys.stdout = proxy
        proxy.users += 1
        proxy.suppress()
    try:
        yield
    finally:
        proxy.restore()
        with _STDOUT_PROXY_LOCK:
            proxy.users -= 1
            if proxy.users == 0:
                if sys.stdout is proxy:
                    sys.stdout = proxy.stream
                proxy.sink.close()
                if _ACTIVE_STDOUT_PROXY is proxy:
                    _ACTIVE_STDOUT_PROXY = None


class ProjectOnlyLogFilter(logging.Filter):
    """Allows maintained pipeline logs and rejects third-party records."""

    def filter(self, record: logging.LogRecord) -> bool:
        return any(
            record.name == prefix or record.name.startswith(f"{prefix}.")
            for prefix in PROJECT_LOGGER_PREFIXES
        )


def create_run_id() -> str:
    """Returns the current UTC second as a human-readable run identifier."""

    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def short_hash(value: str | None, length: int = HASH_HEX_LENGTH) -> str | None:
    """Returns the canonical compact representation of a hexadecimal hash."""

    if value is None:
        return None
    return value[:length]


def is_compact_hex(value: object) -> bool:
    """Returns whether a value is one canonical 24-character hex identifier."""

    if not isinstance(value, str) or len(value) != HASH_HEX_LENGTH:
        return False
    return all(character in "0123456789abcdef" for character in value)


def configuration_fingerprint(config: dict[str, object]) -> str:
    """Hashes output-affecting configuration without runtime queue settings."""

    relevant = {
        key: value
        for key, value in config.items()
        if key not in {"execution", "storage"}
    }
    encoded = json.dumps(
        relevant,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:HASH_HEX_LENGTH]


def configure_run_logging(state_root: Path, run_id: str) -> Path:
    """Configures project-only console, file logging, and warning output."""

    configure_third_party_verbosity()
    run_directory = state_root / "runs" / run_id
    if run_directory.exists():
        raise FileExistsError(
            f"run already exists for this second: run_id={run_id} "
            f"path={run_directory}"
        )
    run_directory.mkdir(parents=True)
    log_path = run_directory / "pipeline.log"
    formatter = logging.Formatter(LOG_FORMAT)
    project_filter = ProjectOnlyLogFilter()
    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(formatter)
    console.addFilter(project_filter)
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    file_handler.addFilter(project_filter)
    logging.basicConfig(
        level=logging.INFO,
        handlers=[console, file_handler],
        force=True,
    )
    suppress_third_party_warnings()
    return log_path


def configure_third_party_verbosity() -> None:
    """Keeps Transformers errors while suppressing its CLI warnings."""

    # Transformers reads these once during import, so configure them before any
    # lazily loaded model imports the package.
    os.environ["TRANSFORMERS_VERBOSITY"] = "error"
    os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
    logging.getLogger("transformers").setLevel(logging.ERROR)


def suppress_third_party_warnings() -> None:
    """Displays warnings only when they originate in maintained packages."""

    warnings.showwarning = _show_project_warning


def _show_project_warning(
    message: Warning | str,
    category: type[Warning],
    filename: str,
    lineno: int,
    file: object = None,
    line: str | None = None,
) -> None:
    source = Path(filename).resolve()
    if any(source.is_relative_to(root) for root in _OWNED_WARNING_ROOTS):
        _ORIGINAL_SHOWWARNING(message, category, filename, lineno, file, line)


class RunRecorder:
    """Atomically maintains the durable lifecycle record for one invocation."""

    def __init__(
        self,
        state_root: Path,
        run_id: str,
        config_path: Path | None,
        config_fingerprint: str,
        images_root: Path,
        regeneration_scope: str | None,
        config: dict[str, object] | None = None,
    ) -> None:
        self.run_id = run_id
        self.path = state_root / "runs" / run_id / "run.json"
        self.value: dict[str, object] = {
            "schema_version": "1.0",
            "run_id": run_id,
            "status": "running",
            "started_at": utc_now(),
            "completed_at": None,
            "pid": os.getpid(),
            "hostname": socket.gethostname(),
            "config_path": config_path.as_posix() if config_path else None,
            "config_fingerprint": config_fingerprint,
            "configuration": config,
            "images_root": images_root.as_posix(),
            "state_root": state_root.as_posix(),
            "regeneration_scope": regeneration_scope,
            "summary": None,
            "error": None,
        }

    def start(self) -> None:
        """Persists running state before discovery or model initialization."""

        if self.path.exists():
            raise FileExistsError(
                f"run record already exists: run_id={self.run_id} path={self.path}"
            )
        self._mark_abandoned_runs()
        atomic_write_json(self.path, self.value)

    def complete(self, summary: RunSummary) -> None:
        """Persists a successful terminal run and its complete statistics."""

        self.value["status"] = "completed"
        self.value["completed_at"] = utc_now()
        self.value["summary"] = asdict(summary)
        atomic_write_json(self.path, self.value)

    def fail(self, error: BaseException) -> None:
        """Persists failed or interrupted state with diagnostic context."""

        interrupted = isinstance(error, (KeyboardInterrupt, SystemExit))
        self.value["status"] = "interrupted" if interrupted else "failed"
        self.value["completed_at"] = utc_now()
        self.value["error"] = {
            "type": type(error).__name__,
            "message": str(error),
            "traceback": "".join(
                traceback.format_exception(type(error), error, error.__traceback__)
            ),
        }
        atomic_write_json(self.path, self.value)

    def _mark_abandoned_runs(self) -> None:
        """Marks dead same-host invocations as interrupted on the next run."""

        runs_root = self.path.parent.parent
        if not runs_root.is_dir():
            return
        local_host = socket.gethostname()
        for path in runs_root.glob("*/run.json"):
            if path == self.path:
                continue
            try:
                with path.open(encoding="utf-8") as source:
                    value = json.load(source)
            except (OSError, UnicodeError, json.JSONDecodeError):
                continue
            if not isinstance(value, dict) or value.get("status") != "running":
                continue
            if value.get("hostname") != local_host:
                continue
            try:
                process_id = int(value.get("pid", -1))
            except (TypeError, ValueError):
                process_id = -1
            if process_is_alive(process_id):
                continue
            value["status"] = "interrupted"
            value["completed_at"] = utc_now()
            value["error"] = {
                "type": "ProcessInterruption",
                "message": "process was not alive when the next run started",
                "traceback": None,
            }
            atomic_write_json(path, value)


def utc_now() -> str:
    """Returns an ISO-8601 UTC timestamp."""

    return datetime.now(timezone.utc).isoformat()


def process_is_alive(process_id: int) -> bool:
    """Returns whether a local process can still be addressed."""

    if process_id <= 0:
        return False
    if os.name == "nt":
        try:
            import psutil
        except ImportError:
            return True
        return bool(psutil.pid_exists(process_id))
    try:
        os.kill(process_id, 0)
    except PermissionError:
        return True
    except OSError:
        return False
    return True
