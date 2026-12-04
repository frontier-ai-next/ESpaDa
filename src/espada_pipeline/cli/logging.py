"""Routes full diagnostics to disk and bounded error summaries to progress."""

from __future__ import annotations

from datetime import datetime
from logging.handlers import QueueHandler, QueueListener
import logging
import multiprocessing
from pathlib import Path
import threading

from ..pipeline.progress import PipelineProgress


class _ProgressLogHandler(logging.Handler):
    """Collects error summaries without producing console log lines."""

    progress: PipelineProgress

    def __init__(self, progress: PipelineProgress) -> None:
        super().__init__(level=logging.WARNING)
        self.progress = progress

    def emit(self, record: logging.LogRecord) -> None:
        self.progress.error_recorded(record)


class PipelineLogManager:
    """Routes parent and GPU-worker diagnostics into one timestamped file."""

    path: Path
    queue: object
    _handler: logging.FileHandler
    _listener: QueueListener
    _previous_handlers: list[logging.Handler]
    _previous_level: int

    def __init__(
        self, path: Path, progress: PipelineProgress | None = None
    ) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.queue = multiprocessing.get_context("spawn").Queue()
        self._handler = logging.FileHandler(path, encoding="utf-8")
        self._handler.setLevel(logging.DEBUG)
        self._handler.setFormatter(
            logging.Formatter(
                "%(asctime)s · %(levelname)s · %(processName)s · "
                "%(threadName)s · %(name)s · %(message)s"
            )
        )
        handlers: list[logging.Handler] = [self._handler]
        if progress is not None:
            handlers.append(_ProgressLogHandler(progress))
        self._listener = QueueListener(
            self.queue,
            *handlers,
            respect_handler_level=True,
        )
        root_logger = logging.getLogger()
        self._previous_handlers = list(root_logger.handlers)
        self._previous_level = root_logger.level

    def __enter__(self) -> PipelineLogManager:
        """Starts centralized diagnostic collection for the current process."""

        self._listener.start()
        configure_queue_logging(self.queue)
        return self

    def __exit__(self, *args: object) -> None:
        """Flushes diagnostics and restores the caller's logging configuration."""

        root_logger = logging.getLogger()
        root_logger.handlers.clear()
        root_logger.handlers.extend(self._previous_handlers)
        root_logger.setLevel(self._previous_level)
        logging.captureWarnings(False)
        self._listener.stop()
        self._handler.close()
        self.queue.close()
        self.queue.join_thread()


class DiagnosticStream:
    """Converts raw dependency stdout or stderr lines into diagnostic records."""

    logger: logging.Logger
    level: int
    encoding: str
    _buffer: str
    _lock: threading.Lock

    def __init__(self, logger: logging.Logger, level: int) -> None:
        self.logger = logger
        self.level = level
        self.encoding = "utf-8"
        self._buffer = ""
        self._lock = threading.Lock()

    def write(self, message: str) -> int:
        """Buffers fragments and logs each complete non-empty output line."""

        with self._lock:
            self._buffer += message
            while "\n" in self._buffer:
                line, self._buffer = self._buffer.split("\n", 1)
                if line.strip():
                    self.logger.log(self.level, "%s", line.rstrip())
        return len(message)

    def flush(self) -> None:
        """Logs any final unterminated output fragment."""

        with self._lock:
            if self._buffer.strip():
                self.logger.log(self.level, "%s", self._buffer.rstrip())
            self._buffer = ""

    def isatty(self) -> bool:
        """Reports that captured dependency output is not interactive."""

        return False


def diagnostic_log_path(state_root: Path) -> Path:
    """Returns a new timestamped path below the pipeline state directory."""

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return state_root / "logs" / f"{timestamp}.log"


def configure_queue_logging(log_queue: object) -> None:
    """Sends all Python logging and warnings to the shared diagnostic queue."""

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(QueueHandler(log_queue))
    root_logger.setLevel(logging.DEBUG)
    logging.captureWarnings(True)
