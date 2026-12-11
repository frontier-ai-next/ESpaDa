"""Provides atomic persistence and final-dataset sharding."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import tempfile

def atomic_write_json(path: Path, value: object, *, normalize: bool = True) -> None:
    """Atomically replaces one UTF-8 JSON artifact."""

    if normalize:
        from ..dataset.io import json_compatible

        value = json_compatible(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8") as target:
            json.dump(
                value,
                target,
                ensure_ascii=False,
                indent=2,
            )
            target.flush()
            os.fsync(target.fileno())
        os.replace(temporary_path, path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def shard_name(dataset_index: int, shard_size: int) -> str:
    """Returns the deterministic shard directory for a dataset index."""

    if shard_size <= 0:
        raise ValueError("shard_size must be positive")
    return f"shard_{dataset_index // shard_size:06d}"


class AtomicDirectory:
    """Builds a directory in a sibling temporary path before replacement."""

    destination: Path
    replace_existing: bool
    temporary_path: Path | None

    def __init__(
        self,
        destination: Path,
        replace_existing: bool = False,
    ) -> None:
        self.destination = destination
        self.replace_existing = replace_existing
        self.temporary_path = None

    def __enter__(self) -> Path:
        self.destination.parent.mkdir(parents=True, exist_ok=True)
        temporary_name = tempfile.mkdtemp(
            prefix=f".{self.destination.name}.",
            dir=self.destination.parent,
        )
        self.temporary_path = Path(temporary_name)
        return self.temporary_path

    def __exit__(
        self,
        exception_type: object,
        exception: object,
        traceback: object,
    ) -> None:
        if self.temporary_path is None:
            return
        if exception_type is not None:
            shutil.rmtree(self.temporary_path, ignore_errors=True)
            return
        if self.destination.exists() and not self.replace_existing:
            shutil.rmtree(self.temporary_path, ignore_errors=True)
            raise FileExistsError(
                f"atomic destination already exists: {self.destination}"
            )
        if not self.destination.exists():
            os.replace(self.temporary_path, self.destination)
            return
        backup = Path(
            tempfile.mkdtemp(
                prefix=f".{self.destination.name}.backup.",
                dir=self.destination.parent,
            )
        )
        backup.rmdir()
        os.replace(self.destination, backup)
        try:
            os.replace(self.temporary_path, self.destination)
        except BaseException:
            os.replace(backup, self.destination)
            raise
        shutil.rmtree(backup)
