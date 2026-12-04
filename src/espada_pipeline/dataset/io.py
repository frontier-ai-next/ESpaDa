"""Reads and writes ESpaDa intermediate artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def json_compatible(value: object) -> object:
    """Converts nested NumPy values to JSON-compatible values."""

    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_compatible(item) for item in value]
    return value


def read_json(path: Path) -> dict[str, object]:
    """Reads one UTF-8 JSON object from disk."""

    with path.open(encoding="utf-8") as source:
        return json.load(source)


def write_json(path: Path, value: object) -> None:
    """Writes one UTF-8 JSON value and creates its parent directory."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(json_compatible(value), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def find_stage_records(root: Path, filename: str) -> list[Path]:
    """Returns stage records below a root in deterministic path order."""

    return sorted(root.rglob(filename)) if root.exists() else []


def image_paths(root: Path) -> list[Path]:
    """Returns supported source images in deterministic path order."""

    supported_suffixes = {".jpg", ".jpeg", ".png"}
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in supported_suffixes
    )


def stage_directory(root: Path, relative_image_path: str) -> Path:
    """Maps an image path to its stable artifact directory."""

    relative = Path(relative_image_path)
    return root / relative.parent / relative.stem


def save_ply(path: Path, points: np.ndarray) -> None:
    """Saves an XYZ-only ASCII PLY accepted by the relations engine."""

    values = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as destination:
        destination.write("ply\n")
        destination.write("format ascii 1.0\n")
        destination.write(f"element vertex {len(values)}\n")
        destination.write("property float x\n")
        destination.write("property float y\n")
        destination.write("property float z\n")
        destination.write("end_header\n")
        for point in values:
            destination.write(
                f"{point[0]:.6f} {point[1]:.6f} {point[2]:.6f}\n"
            )


def load_ply(path: Path) -> np.ndarray:
    """Loads XYZ coordinates from a PLY file as an N-by-3 float array."""

    from plyfile import PlyData

    vertex = PlyData.read(str(path))["vertex"].data
    return np.column_stack(
        [vertex["x"], vertex["y"], vertex["z"]]
    ).astype(float)
