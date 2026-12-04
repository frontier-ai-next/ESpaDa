"""Shared types, coordinate frames, relation semantics, and thresholds."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

CAMERA_CENTRIC_FRAME: dict[str, str | list[str]] = {
    "origin": "camera optical center",
    "x": "right in the camera view",
    "y": "forward along the camera view axis",
    "z": "camera-local up",
    "units": "meters",
    "relations": [
        "left_of",
        "right_of",
        "in_front_of",
        "behind",
        "occludes",
        "occluded_by",
    ],
}

GRAVITY_ALIGNED_FRAME: dict[str, str | list[str]] = {
    "origin": "camera optical center",
    "x": "horizontal right after gravity compensation",
    "y": "horizontal forward after gravity compensation",
    "z": "up, opposite to gravity",
    "units": "meters",
    "relations": [
        "above",
        "below",
        "on",
        "supports",
        "inside",
        "partially_inside",
        "contains",
        "touching",
        "near",
        "far",
        "larger_than",
        "smaller_than",
        "taller_than",
        "shorter_than",
    ],
}

# Kept as the public name used by the first version. New consumers should use
# the relation-specific frames returned under ``coordinate_frames``.
CANONICAL_FRAME: dict[str, str | list[str]] = GRAVITY_ALIGNED_FRAME
GRAVITY_TARGET: np.ndarray = np.array([0.0, 0.0, -1.0])

RELATION_FRAMES: dict[str, str] = {
    "left_of": "camera_centric",
    "right_of": "camera_centric",
    "in_front_of": "camera_centric",
    "behind": "camera_centric",
    "occludes": "camera_centric",
    "occluded_by": "camera_centric",
    "above": "gravity_aligned",
    "below": "gravity_aligned",
    "on": "gravity_aligned",
    "supports": "gravity_aligned",
    "inside": "gravity_aligned",
    "partially_inside": "gravity_aligned",
    "contains": "gravity_aligned",
    "touching": "gravity_aligned",
    "near": "gravity_aligned",
    "far": "gravity_aligned",
    "larger_than": "gravity_aligned",
    "smaller_than": "gravity_aligned",
    "taller_than": "gravity_aligned",
    "shorter_than": "gravity_aligned",
}

RELATION_SEMANTICS: dict[str, str] = {
    "left_of": (
        "The source is dominantly to the camera's left of the target."
    ),
    "right_of": (
        "The source is dominantly to the camera's right of the target."
    ),
    "above": (
        "The source occupies a gravity-aligned vertical interval above the "
        "target and their horizontal footprints align."
    ),
    "below": (
        "The source occupies a gravity-aligned vertical interval below the "
        "target and their horizontal footprints align."
    ),
    "in_front_of": (
        "The source is closer to the egocentric camera along its forward axis "
        "and overlaps the target on the view-orthogonal axes."
    ),
    "behind": (
        "The source is farther from the egocentric camera along its forward "
        "axis and overlaps the target on the view-orthogonal axes."
    ),
    "on": (
        "The source's lower gravity-aligned surface is in contact with the "
        "target's upper surface over an aligned horizontal footprint."
    ),
    "supports": (
        "The source's upper gravity-aligned surface supports the target's "
        "lower surface over an aligned horizontal footprint."
    ),
    "inside": "Most observed source points lie inside the target AABB.",
    "partially_inside": (
        "A substantial fraction of source points is inside the target AABB."
    ),
    "contains": "Most observed target points lie inside the source AABB.",
    "touching": "The gravity-aligned AABB surfaces are within the contact tolerance.",
    "near": "The AABB surface distance is small relative to object size.",
    "far": "The AABB surface distance is beyond the configured far range.",
    "occludes": "The source is nearer and overlaps the target's angular projection.",
    "occluded_by": (
        "The source is farther and overlaps the target's angular projection."
    ),
    "larger_than": "The source gravity-aligned AABB volume is meaningfully larger.",
    "smaller_than": "The source gravity-aligned AABB volume is meaningfully smaller.",
    "taller_than": "The source gravity-aligned AABB height is meaningfully greater.",
    "shorter_than": "The source gravity-aligned AABB height is meaningfully smaller.",
}

SCORING_SEMANTICS: dict[str, str] = {
    "field": "strength",
    "range": "0 to 1",
    "meaning": (
        "Deterministic normalized geometric evidence used for ranking; it is "
        "not a probability or a learned confidence."
    ),
    "evidence": (
        "Each relation exposes the measurements and normalized components "
        "that produced its strength."
    ),
    "selection": (
        "Relations are ordered first by semantic significance and then by "
        "strength; at most one general direction, proximity, and size relation "
        "is retained."
    ),
}


@dataclass
class EngineConfig:
    """Thresholds for interval-aware relations in egocentric indoor scenes."""

    min_extent: float = 1.0e-4
    min_points: int = 20

    direction_ambiguity_ratio: float = 0.10
    direction_axis_overlap_max: float = 0.65
    direction_min_orthogonal_overlap: float = 0.10
    direction_dominance_ratio: float = 1.25
    direction_full_separation_ratio: float = 1.50

    direction_ambiguity_ratio_right: float = 0.20
    direction_axis_overlap_max_right: float = 0.65
    direction_min_orthogonal_overlap_right: float = 0.0

    direction_ambiguity_ratio_above: float = 0.20
    direction_axis_overlap_max_above: float = 0.65
    direction_min_orthogonal_overlap_above: float = 0.0

    direction_ambiguity_ratio_behind: float = 0.20
    direction_axis_overlap_max_behind: float = 0.65
    direction_min_orthogonal_overlap_behind: float = 0.1

    touch_threshold: float = 0.01
    near_threshold: float = 0.20
    near_size_ratio: float = 0.50
    far_threshold: float = 1.50
    proximity_ambiguity_ratio: float = 0.15

    footprint_threshold: float = 0.80
    contact_z_threshold: float = 0.04

    inside_ratio: float = 0.90
    partial_ratio: float = 0.35

    occ_overlap_threshold: float = 0.15
    occ_depth_margin: float = 0.05
    occ_strength_cap: float = 0.75

    size_margin: float = 0.15
    size_strong_ratio: float = 2.00

    min_strength: float = 0.35
    max_relations_per_pair: int = 3
    canonical_tolerance_deg: float = 2.0

    tiers: dict[str, int] = field(
        default_factory=lambda: {
            "on": 4,
            "supports": 4,
            "inside": 4,
            "contains": 4,
            "partially_inside": 4,
            "touching": 4,
            "left_of": 3,
            "right_of": 3,
            "above": 3,
            "below": 3,
            "in_front_of": 3,
            "behind": 3,
            "occludes": 3,
            "occluded_by": 3,
            "near": 2,
            "far": 2,
            "larger_than": 1,
            "smaller_than": 1,
            "taller_than": 1,
            "shorter_than": 1,
        }
    )


CONTRADICTIONS: frozenset[frozenset[str]] = frozenset(
    {
        frozenset({"left_of", "right_of"}),
        frozenset({"above", "below"}),
        frozenset({"in_front_of", "behind"}),
        frozenset({"near", "far"}),
        frozenset({"on", "supports"}),
        frozenset({"inside", "contains"}),
        frozenset({"inside", "partially_inside"}),
        frozenset({"larger_than", "smaller_than"}),
        frozenset({"taller_than", "shorter_than"}),
        frozenset({"occludes", "occluded_by"}),
    }
)

DIRECTION_RELATIONS: frozenset[str] = frozenset(
    {"left_of", "right_of", "above", "below", "in_front_of", "behind"}
)

PROXIMITY_RELATIONS: frozenset[str] = frozenset({"touching", "near", "far"})

SIZE_RELATIONS: frozenset[str] = frozenset(
    {"larger_than", "smaller_than", "taller_than", "shorter_than"}
)


@dataclass
class ObjGeom:
    """One object's AABBs and points in camera and gravity-aligned frames."""

    obj_id: str
    camera_bmin: np.ndarray
    camera_bmax: np.ndarray
    gravity_bmin: np.ndarray
    gravity_bmax: np.ndarray
    camera_points: np.ndarray | None
    gravity_points: np.ndarray | None

    def bounds(self, frame: str) -> tuple[np.ndarray, np.ndarray]:
        """Returns this object's AABB bounds in the requested engine frame."""

        if frame == "camera_centric":
            return self.camera_bmin, self.camera_bmax
        return self.gravity_bmin, self.gravity_bmax

    def center(self, frame: str) -> np.ndarray:
        """Returns this object's AABB centre in the requested engine frame."""

        bmin, bmax = self.bounds(frame)
        return 0.5 * (bmin + bmax)

    def extent(self, frame: str) -> np.ndarray:
        """Returns this object's AABB extent in the requested engine frame."""

        bmin, bmax = self.bounds(frame)
        return bmax - bmin

    @property
    def volume(self) -> float:
        """Returns the gravity-aligned bounding-box volume."""

        return float(np.prod(self.extent("gravity_aligned")))

    @property
    def height(self) -> float:
        """Returns the gravity-aligned bounding-box height."""

        return float(self.extent("gravity_aligned")[2])

    @property
    def n_points(self) -> int:
        """Returns the number of valid camera-frame points."""

        return 0 if self.camera_points is None else int(self.camera_points.shape[0])
