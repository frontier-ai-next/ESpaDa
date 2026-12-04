"""Canonicalizes scenes and generates spatial relations."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

from spatial_relations_engine import EngineConfig

from ..dataset.io import load_ply, read_json


@dataclass
class Scene:
    """Contains the file-backed geometry required by the relations engine."""

    images: list[str]
    point_clouds: dict[str, np.ndarray]
    boxes: dict[str, dict[str, list[float]]]
    coordinate_frame: dict[str, str]
    gravity: np.ndarray
    region_captions: list[dict[str, object]]


_DIRECTION_TO_CANONICAL: dict[str, np.ndarray] = {
    "right": np.array([1.0, 0.0, 0.0]),
    "left": np.array([-1.0, 0.0, 0.0]),
    "forward": np.array([0.0, 1.0, 0.0]),
    "backward": np.array([0.0, -1.0, 0.0]),
    "back": np.array([0.0, -1.0, 0.0]),
    "up": np.array([0.0, 0.0, 1.0]),
    "down": np.array([0.0, 0.0, -1.0]),
}


def load_scene(manifest_path: Path) -> Scene:
    """Loads one scene from a manifest and referenced files."""

    manifest = read_json(manifest_path)
    scene_dir = manifest_path.parent
    point_clouds = {
        str(item["object_id"]): load_ply(
            scene_dir / str(item["point_cloud_path"])
        )
        for item in manifest["objects"]
    }
    boxes = read_json(scene_dir / str(manifest["bboxes_3d_path"]))
    coordinate_frame = read_json(
        scene_dir / str(manifest["coordinate_system_path"])
    )
    gravity = np.load(
        scene_dir / str(manifest["gravity_path"])
    ).astype(float).reshape(3)
    return Scene(
        images=list(manifest["images"]),
        point_clouds=point_clouds,
        boxes=boxes,
        coordinate_frame=coordinate_frame,
        gravity=gravity,
        region_captions=list(manifest.get("region_captions", [])),
    )


def canonical_rotation(coordinate_frame: dict[str, str]) -> np.ndarray:
    """Builds the rotation from a dataset frame to the canonical ego frame."""

    columns = [
        _DIRECTION_TO_CANONICAL[coordinate_frame[axis]]
        for axis in ("x", "y", "z")
    ]
    return np.column_stack(columns)


def rotate_box(
    box: dict[str, list[float]],
    rotation: np.ndarray,
) -> dict[str, list[float]]:
    """Rotates an axis-aligned box and rebuilds its corners."""

    low = np.asarray(box["min_xyz"], dtype=float)
    high = np.asarray(box["max_xyz"], dtype=float)
    corners = np.array(list(product(*zip(low, high)))) @ rotation.T
    return {
        "min_xyz": corners.min(axis=0).tolist(),
        "max_xyz": corners.max(axis=0).tolist(),
    }


def to_canonical(
    scene: Scene,
) -> tuple[
    dict[str, np.ndarray],
    dict[str, dict[str, list[float]]],
    np.ndarray,
    np.ndarray,
]:
    """Rotates scene clouds, boxes and gravity into the canonical ego frame."""

    rotation = canonical_rotation(scene.coordinate_frame)
    clouds = {
        object_id: points @ rotation.T
        for object_id, points in scene.point_clouds.items()
    }
    boxes = {
        object_id: rotate_box(box, rotation)
        for object_id, box in scene.boxes.items()
    }
    gravity = rotation @ scene.gravity
    return clouds, boxes, gravity, rotation


def deduplicate_unordered_pairs(
    result: dict[str, object],
) -> dict[str, object]:
    """Returns an engine result with one entry per unordered object pair."""

    seen: set[frozenset[str]] = set()
    pairs: list[dict[str, object]] = []
    for pair in result["pairs"]:
        key = frozenset((pair["source_id"], pair["target_id"]))
        if key not in seen:
            seen.add(key)
            pairs.append(pair)
    return {**result, "pairs": pairs}


def generate_scene_geometry(
    scene: Scene,
    top_k: int,
    min_strength: float,
    max_relations_per_pair: int,
    engine_config: EngineConfig | None = None,
) -> dict[str, object]:
    """Canonicalizes a scene and runs the spatial-relations engine."""

    from spatial_relations_engine import make_relations

    clouds, boxes, gravity, rotation = to_canonical(scene)
    active_engine_config = engine_config or EngineConfig(
        min_strength=min_strength,
        max_relations_per_pair=max_relations_per_pair,
    )
    result = make_relations(
        clouds,
        scene.coordinate_frame,
        boxes,
        gravity,
        top_k=top_k,
        config=active_engine_config,
    )
    output = deduplicate_unordered_pairs(result)
    output["images"] = scene.images
    output["canonical_rotation"] = rotation.tolist()
    output["region_captions"] = scene.region_captions
    return output


def engine_config_from_values(
    values: dict[str, object],
    min_strength: float,
    max_relations_per_pair: int,
) -> EngineConfig:
    """Builds spatial-relation thresholds from pipeline configuration."""

    raw_tiers = values["tiers"]
    if not isinstance(raw_tiers, dict):
        raise ValueError("scene_geometry.engine.tiers must be an object")
    return EngineConfig(
        min_extent=float(values["min_extent"]),
        min_points=int(values["min_points"]),
        direction_ambiguity_ratio=float(
            values["direction_ambiguity_ratio"]
        ),
        direction_axis_overlap_max=float(
            values["direction_axis_overlap_max"]
        ),
        direction_min_orthogonal_overlap=float(
            values["direction_min_orthogonal_overlap"]
        ),
        direction_dominance_ratio=float(
            values["direction_dominance_ratio"]
        ),
        direction_full_separation_ratio=float(
            values["direction_full_separation_ratio"]
        ),
        direction_ambiguity_ratio_right=float(
            values["direction_ambiguity_ratio_right"]
        ),
        direction_axis_overlap_max_right=float(
            values["direction_axis_overlap_max_right"]
        ),
        direction_min_orthogonal_overlap_right=float(
            values["direction_min_orthogonal_overlap_right"]
        ),
        direction_ambiguity_ratio_above=float(
            values["direction_ambiguity_ratio_above"]
        ),
        direction_axis_overlap_max_above=float(
            values["direction_axis_overlap_max_above"]
        ),
        direction_min_orthogonal_overlap_above=float(
            values["direction_min_orthogonal_overlap_above"]
        ),
        direction_ambiguity_ratio_behind=float(
            values["direction_ambiguity_ratio_behind"]
        ),
        direction_axis_overlap_max_behind=float(
            values["direction_axis_overlap_max_behind"]
        ),
        direction_min_orthogonal_overlap_behind=float(
            values["direction_min_orthogonal_overlap_behind"]
        ),
        touch_threshold=float(values["touch_threshold"]),
        near_threshold=float(values["near_threshold"]),
        near_size_ratio=float(values["near_size_ratio"]),
        far_threshold=float(values["far_threshold"]),
        proximity_ambiguity_ratio=float(
            values["proximity_ambiguity_ratio"]
        ),
        footprint_threshold=float(values["footprint_threshold"]),
        contact_z_threshold=float(values["contact_z_threshold"]),
        inside_ratio=float(values["inside_ratio"]),
        partial_ratio=float(values["partial_ratio"]),
        occ_overlap_threshold=float(values["occ_overlap_threshold"]),
        occ_depth_margin=float(values["occ_depth_margin"]),
        occ_strength_cap=float(values["occ_strength_cap"]),
        size_margin=float(values["size_margin"]),
        size_strong_ratio=float(values["size_strong_ratio"]),
        min_strength=min_strength,
        max_relations_per_pair=max_relations_per_pair,
        canonical_tolerance_deg=float(values["canonical_tolerance_deg"]),
        tiers={str(name): int(tier) for name, tier in raw_tiers.items()},
    )
