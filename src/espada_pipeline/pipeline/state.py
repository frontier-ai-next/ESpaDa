"""Stores durable sample registrations and stage outcomes in SQLite."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sqlite3
import threading

from .contracts import PipelineSample, StageResult


class PipelineStateStore:
    """Persists stable sample indices and terminal stage outcomes."""

    root: Path
    database_path: Path
    _connection: sqlite3.Connection
    _lock: threading.Lock

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.database_path = root / "pipeline_state.sqlite3"
        self._connection = sqlite3.connect(
            self.database_path,
            timeout=30.0,
            isolation_level=None,
            check_same_thread=False,
        )
        self._lock = threading.Lock()
        self._configure()
        self._create_schema()

    def register_images(
        self,
        images_root: Path,
        image_paths: list[Path],
    ) -> list[PipelineSample]:
        """Registers new images and preserves indices assigned on prior runs."""

        relative_paths = [
            image_path.relative_to(images_root).as_posix()
            for image_path in image_paths
        ]
        with self._lock:
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                rows = self._connection.execute(
                    "SELECT sample_id, dataset_index, relative_image_path "
                    "FROM samples"
                ).fetchall()
                by_path = {str(row[2]): row for row in rows}
                next_index = max(
                    (int(row[1]) for row in rows),
                    default=-1,
                ) + 1
                for relative_path in relative_paths:
                    if relative_path in by_path:
                        continue
                    sample_id = sample_identifier(relative_path)
                    row = (sample_id, next_index, relative_path)
                    self._connection.execute(
                        "INSERT INTO samples "
                        "(sample_id, dataset_index, relative_image_path) "
                        "VALUES (?, ?, ?)",
                        row,
                    )
                    by_path[relative_path] = row
                    next_index += 1
                self._connection.execute("COMMIT")
            except BaseException:
                self._connection.execute("ROLLBACK")
                raise

        requested = dict(zip(relative_paths, image_paths))
        selected = [by_path[path] for path in relative_paths]
        selected.sort(key=lambda row: int(row[1]))
        return [
            PipelineSample(
                sample_id=str(row[0]),
                dataset_index=int(row[1]),
                image_path=requested[str(row[2])],
                relative_image_path=str(row[2]),
            )
            for row in selected
        ]

    def completed(self, sample: PipelineSample, stage: str) -> bool:
        """Returns whether a stage has a committed success record."""

        with self._lock:
            row = self._connection.execute(
                "SELECT status FROM stage_states "
                "WHERE sample_id = ? AND stage = ?",
                (sample.sample_id, stage),
            ).fetchone()
        return row is not None and row[0] == "completed"

    def completed_stages(self, sample: PipelineSample) -> set[str]:
        """Returns every committed stage name for one sample."""

        with self._lock:
            rows = self._connection.execute(
                "SELECT stage FROM stage_states "
                "WHERE sample_id = ? AND status = 'completed'",
                (sample.sample_id,),
            ).fetchall()
        return {str(row[0]) for row in rows}

    def completed_stage_map(
        self,
        samples: list[PipelineSample],
    ) -> dict[str, set[str]]:
        """Loads committed stages for many samples in bounded SQL batches."""

        result = {sample.sample_id: set() for sample in samples}
        sample_ids = list(result)
        with self._lock:
            for start in range(0, len(sample_ids), 500):
                batch = sample_ids[start : start + 500]
                placeholders = ",".join("?" for _ in batch)
                rows = self._connection.execute(
                    "SELECT sample_id, stage FROM stage_states "
                    "WHERE status = 'completed' "
                    f"AND sample_id IN ({placeholders})",
                    batch,
                ).fetchall()
                for sample_id, stage in rows:
                    result[str(sample_id)].add(str(stage))
        return result

    def stage_record(
        self,
        sample_id: str,
        stage: str,
    ) -> dict[str, object] | None:
        """Returns one stored stage outcome for inspection and tests."""

        with self._lock:
            row = self._connection.execute(
                "SELECT status, attempts, error, metadata_json "
                "FROM stage_states WHERE sample_id = ? AND stage = ?",
                (sample_id, stage),
            ).fetchone()
        if row is None:
            return None
        return {
            "sample_id": sample_id,
            "stage": stage,
            "status": str(row[0]),
            "attempts": int(row[1]),
            "error": row[2],
            "metadata": json.loads(str(row[3])),
        }

    def record_success(self, result: StageResult, attempts: int) -> None:
        """Atomically commits a successful stage outcome."""

        self._record_stage(
            result.sample.sample_id,
            result.stage,
            "completed",
            attempts,
            None,
            result.metadata,
        )

    def record_failure(
        self,
        sample: PipelineSample,
        stage: str,
        attempts: int,
        error: str,
    ) -> None:
        """Atomically records one permanently failed sample stage."""

        self._record_stage(
            sample.sample_id,
            stage,
            "failed",
            attempts,
            error,
            {},
        )

    def invalidate(self, samples: list[PipelineSample], stages: set[str]) -> int:
        """Removes selected stage outcomes so their work is regenerated."""

        if not samples or not stages:
            return 0
        pairs = [
            (sample.sample_id, stage)
            for sample in samples
            for stage in stages
        ]
        with self._lock:
            before = self._connection.total_changes
            self._connection.executemany(
                "DELETE FROM stage_states WHERE sample_id = ? AND stage = ?",
                pairs,
            )
            return self._connection.total_changes - before

    def close(self) -> None:
        """Closes the state database connection."""

        with self._lock:
            self._connection.close()

    def _configure(self) -> None:
        """Applies durable settings compatible with one coordinator writer."""

        self._connection.execute("PRAGMA journal_mode=DELETE")
        self._connection.execute("PRAGMA synchronous=FULL")
        self._connection.execute("PRAGMA busy_timeout=30000")

    def _create_schema(self) -> None:
        """Creates the state schema when the database is first opened."""

        self._connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS samples (
                sample_id TEXT PRIMARY KEY,
                dataset_index INTEGER NOT NULL UNIQUE,
                relative_image_path TEXT NOT NULL UNIQUE
            );

            CREATE TABLE IF NOT EXISTS stage_states (
                sample_id TEXT NOT NULL,
                stage TEXT NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('completed', 'failed')),
                attempts INTEGER NOT NULL,
                error TEXT,
                metadata_json TEXT NOT NULL,
                PRIMARY KEY (sample_id, stage)
            );

            CREATE INDEX IF NOT EXISTS stage_states_status_index
            ON stage_states (status, stage);

            CREATE INDEX IF NOT EXISTS stage_states_sample_status_index
            ON stage_states (sample_id, status);
            """
        )

    def _record_stage(
        self,
        sample_id: str,
        stage: str,
        status: str,
        attempts: int,
        error: str | None,
        metadata: dict[str, object],
    ) -> None:
        """Upserts one stage state in a single SQLite transaction."""

        metadata_json = json.dumps(
            metadata,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        with self._lock:
            self._connection.execute(
                """
                INSERT INTO stage_states (
                    sample_id,
                    stage,
                    status,
                    attempts,
                    error,
                    metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT (sample_id, stage) DO UPDATE SET
                    status = excluded.status,
                    attempts = excluded.attempts,
                    error = excluded.error,
                    metadata_json = excluded.metadata_json
                """,
                (
                    sample_id,
                    stage,
                    status,
                    attempts,
                    error,
                    metadata_json,
                ),
            )


def sample_identifier(relative_image_path: str) -> str:
    """Returns a stable content-independent identifier for an image path."""

    return hashlib.sha256(relative_image_path.encode("utf-8")).hexdigest()
