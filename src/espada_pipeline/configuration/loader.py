"""Loads project configuration and environment values."""

from __future__ import annotations

import json
import os
import shlex
from pathlib import Path


DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[3]


def project_root(start: Path | None = None) -> Path:
    """Returns the repository root from the root or notebooks directory."""

    current = (start or Path.cwd()).resolve()
    return current.parent if current.name == "notebooks" else current


def load_pipeline_config(root: Path) -> dict[str, object]:
    """Loads the versioned pipeline configuration from the repository."""

    return load_json_config(root / "configs" / "pipeline.json")


def load_data_config(root: Path) -> dict[str, object]:
    """Loads the versioned data layout configuration from the repository."""

    return load_json_config(root / "configs" / "data.json")


def load_json_config(path: Path) -> dict[str, object]:
    """Loads one JSON configuration file and requires an object root."""

    with path.open(encoding="utf-8") as source:
        config = json.load(source)
    if not isinstance(config, dict):
        raise ValueError(f"configuration must be a JSON object: {path}")
    return config


def configured_data_path(
    root: Path,
    config: dict[str, object],
    key: str,
) -> Path:
    """Resolves one repository-relative configured data path."""

    paths = config["paths"]
    return root / str(paths[key])


def load_environment_file(path: Path) -> None:
    """Loads unset environment variables from a dotenv file."""

    assignments = {}
    for number, raw_line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        error = f"{path}:{number}: expected a single NAME=value assignment"
        try:
            parts = shlex.split(line, comments=True)
        except ValueError:
            raise ValueError(error) from None
        if parts[:1] == ["export"]:
            parts = parts[1:]
        if len(parts) != 1 or "=" not in parts[0]:
            raise ValueError(error)

        name, value = parts[0].split("=", maxsplit=1)
        if not name or "\x00" in name or "\x00" in value:
            raise ValueError(error)
        assignments.setdefault(name, value)

    for name, value in assignments.items():
        os.environ.setdefault(name, value)


def load_project_environment(root: Path = DEFAULT_PROJECT_ROOT) -> None:
    """Loads unset variables from the project pipeline environment file."""

    path = root / "environments" / "pipeline.env"
    if path.is_file():
        load_environment_file(path)


def required_environment_path(name: str) -> Path:
    """Returns a path from a required environment variable."""

    load_project_environment(DEFAULT_PROJECT_ROOT)
    if name not in os.environ:
        raise RuntimeError(
            f"required environment variable {name!r} is not set; "
            "add it to "
            f"{DEFAULT_PROJECT_ROOT / 'environments' / 'pipeline.env'}"
        )

    value = os.environ[name]
    if not value.strip():
        raise ValueError(f'required model path {name} is empty')
    path = Path(value).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f'{name} does not exist: {path}')
    return path
