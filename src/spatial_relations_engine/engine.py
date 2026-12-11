"""Deterministic frame-aware geometry, relation rules, and selection."""

from __future__ import annotations

import itertools
import math

import numpy as np

from .schemas import (
    CAMERA_CENTRIC_FRAME,
    CANONICAL_FRAME,
    CONTRADICTIONS,
    DIRECTION_RELATIONS,
    GRAVITY_ALIGNED_FRAME,
    GRAVITY_TARGET,
    PROXIMITY_RELATIONS,
    RELATION_FRAMES,
    RELATION_SEMANTICS,
    SCORING_SEMANTICS,
    SIZE_RELATIONS,
    EngineConfig,
    ObjGeom,
)


# --- Coordinate frames and geometry ----------------------------------------
def _clamp01(value: float) -> float:
    """Clamps a numeric value to the inclusive interval from zero to one."""

    return max(0.0, min(1.0, float(value)))


def _unit_vector(vector: np.ndarray) -> np.ndarray:
    """Returns a unit-length vector, or the input when its norm is near zero."""

    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1.0e-12 else vector


def _rotation_between(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Returns the shortest-arc rotation that maps source onto target."""

    source = _unit_vector(source)
    target = _unit_vector(target)
    axis = np.cross(source, target)
    cos_angle = float(np.dot(source, target))
    sin_angle = float(np.linalg.norm(axis))
    if sin_angle < 1.0e-8:
        if cos_angle > 0.0:
            return np.eye(3)
        seed = np.array([1.0, 0.0, 0.0])
        if abs(source[0]) >= 0.9:
            seed = np.array([0.0, 1.0, 0.0])
        flip_axis = _unit_vector(np.cross(source, seed))
        return 2.0 * np.outer(flip_axis, flip_axis) - np.eye(3)

    skew = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ]
    )
    scale = (1.0 - cos_angle) / (sin_angle**2)
    return np.eye(3) + skew + skew @ skew * scale


def _gravity_alignment(
    gravity: np.ndarray, cfg: EngineConfig
) -> tuple[np.ndarray, bool, bool]:
    """Returns gravity rotation, availability, and whether rotation was applied."""

    gravity = np.asarray(gravity, dtype=float).reshape(3)
    if not np.all(np.isfinite(gravity)) or np.linalg.norm(gravity) < 1.0e-9:
        return np.eye(3), False, False

    gravity = _unit_vector(gravity)
    cos_angle = float(np.clip(np.dot(gravity, GRAVITY_TARGET), -1.0, 1.0))
    angle_deg = math.degrees(math.acos(cos_angle))
    if angle_deg <= cfg.canonical_tolerance_deg:
        return np.eye(3), True, False
    return _rotation_between(gravity, GRAVITY_TARGET), True, True


def _box_from_points(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns the axis-aligned minimum and maximum of a point cloud."""

    return points.min(axis=0), points.max(axis=0)


def _camera_points(raw_points: np.ndarray | None) -> np.ndarray | None:
    """Returns finite camera-frame points shaped as N by 3 when available."""

    if raw_points is None:
        return None
    points = np.asarray(raw_points, dtype=float)
    if points.size == 0 or points.size % 3 != 0:
        return None
    points = points.reshape(-1, 3)
    return points if np.all(np.isfinite(points)) else None


def _camera_box(
    box: dict[str, list[float]] | None, points: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray] | None:
    """Returns a camera-frame AABB from explicit bounds or observed points."""

    if box is not None and "min_xyz" in box and "max_xyz" in box:
        bmin = np.asarray(box["min_xyz"], dtype=float).reshape(-1)
        bmax = np.asarray(box["max_xyz"], dtype=float).reshape(-1)
        if bmin.size == 3 and bmax.size == 3:
            if np.all(np.isfinite(bmin)) and np.all(np.isfinite(bmax)):
                return bmin, bmax
    if points is not None and points.shape[0] >= 4:
        return _box_from_points(points)
    return None


def _box_corners(bmin: np.ndarray, bmax: np.ndarray) -> np.ndarray:
    """Returns the eight corners of an axis-aligned three-dimensional box."""

    return np.array(list(itertools.product(*zip(bmin, bmax))))


def _gravity_box(
    camera_box: tuple[np.ndarray, np.ndarray],
    gravity_points: np.ndarray | None,
    rotation: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns an AABB rebuilt in the gravity-aligned coordinate frame."""

    if gravity_points is not None and gravity_points.shape[0] >= 4:
        return _box_from_points(gravity_points)
    bmin, bmax = camera_box
    rotated_corners = _box_corners(bmin, bmax) @ rotation.T
    return _box_from_points(rotated_corners)


def _box_failure(
    camera_box: tuple[np.ndarray, np.ndarray] | None,
    gravity_box: tuple[np.ndarray, np.ndarray] | None,
    cfg: EngineConfig,
) -> str | None:
    """Returns the reason a pair of frame-specific boxes cannot be resolved."""

    if camera_box is None:
        return "missing_or_malformed_aabb"
    if gravity_box is None:
        return "gravity_aligned_aabb_unavailable"
    for frame_name, (bmin, bmax) in (
        ("camera", camera_box),
        ("gravity_aligned", gravity_box),
    ):
        if np.any((bmax - bmin) <= cfg.min_extent):
            return f"{frame_name}_aabb_has_non_positive_extent"
    return None


def _build_geometry(
    object_point_clouds: dict[str, np.ndarray],
    boxes_3d: dict[str, dict[str, list[float]]],
    rotation: np.ndarray,
    cfg: EngineConfig,
) -> tuple[dict[str, ObjGeom], dict[str, str]]:
    """Builds camera and gravity geometry and records per-object failures."""

    object_ids = sorted(set(boxes_3d) | set(object_point_clouds))
    geometry: dict[str, ObjGeom] = {}
    failures: dict[str, str] = {}
    for object_id in object_ids:
        camera_points = _camera_points(object_point_clouds.get(object_id))
        camera_box = _camera_box(boxes_3d.get(object_id), camera_points)
        if camera_box is None:
            failures[object_id] = "missing_or_malformed_aabb"
            continue

        gravity_points = None
        if camera_points is not None:
            gravity_points = camera_points @ rotation.T
        gravity_box = _gravity_box(camera_box, gravity_points, rotation)
        failure = _box_failure(camera_box, gravity_box, cfg)
        if failure is not None:
            failures[object_id] = failure
            continue

        camera_bmin, camera_bmax = camera_box
        gravity_bmin, gravity_bmax = gravity_box
        geometry[object_id] = ObjGeom(
            obj_id=object_id,
            camera_bmin=camera_bmin,
            camera_bmax=camera_bmax,
            gravity_bmin=gravity_bmin,
            gravity_bmax=gravity_bmax,
            camera_points=camera_points,
            gravity_points=gravity_points,
        )
    return geometry, failures


# --- Geometric evidence -----------------------------------------------------
def _axis_gap(a_min: float, a_max: float, b_min: float, b_max: float) -> float:
    """Returns the non-negative gap between two one-dimensional intervals."""

    return max(0.0, a_min - b_max, b_min - a_max)


def _interval_overlap_ratio(
    a_min: float, a_max: float, b_min: float, b_max: float
) -> float:
    """Returns interval intersection as a fraction of the smaller interval."""

    intersection = max(0.0, min(a_max, b_max) - max(a_min, b_min))
    smaller = min(a_max - a_min, b_max - b_min)
    return float(intersection / smaller) if smaller > 1.0e-12 else 0.0


def _axis_overlap(s: ObjGeom, t: ObjGeom, frame: str, axis: int) -> float:
    """Returns normalized AABB interval overlap on one frame-specific axis."""

    s_min, s_max = s.bounds(frame)
    t_min, t_max = t.bounds(frame)
    return _interval_overlap_ratio(
        s_min[axis], s_max[axis], t_min[axis], t_max[axis]
    )


def _surface_distance(s: ObjGeom, t: ObjGeom, frame: str) -> tuple[float, np.ndarray]:
    """Returns AABB surface distance and per-axis gaps in one frame."""

    s_min, s_max = s.bounds(frame)
    t_min, t_max = t.bounds(frame)
    gaps = np.array(
        [
            _axis_gap(s_min[axis], s_max[axis], t_min[axis], t_max[axis])
            for axis in range(3)
        ]
    )
    return float(np.linalg.norm(gaps)), gaps


def _footprint_overlap(s: ObjGeom, t: ObjGeom) -> float:
    """Returns gravity-horizontal intersection over the smaller footprint."""

    s_min, s_max = s.bounds("gravity_aligned")
    t_min, t_max = t.bounds("gravity_aligned")
    intersection = 1.0
    for axis in (0, 1):
        low = max(s_min[axis], t_min[axis])
        high = min(s_max[axis], t_max[axis])
        if high <= low:
            return 0.0
        intersection *= high - low
    area_s = (s_max[0] - s_min[0]) * (s_max[1] - s_min[1])
    area_t = (t_max[0] - t_min[0]) * (t_max[1] - t_min[1])
    return float(intersection / min(area_s, area_t))


def _points_in_box_ratio(
    points: np.ndarray, bmin: np.ndarray, bmax: np.ndarray
) -> float:
    """Returns the fraction of points inside an inclusive AABB."""

    inside = np.all((points >= bmin) & (points <= bmax), axis=1)
    return float(inside.mean())


def _angular_box(
    points: np.ndarray, cfg: EngineConfig
) -> tuple[float, float, float, float, float] | None:
    """Returns robust angular bounds and median camera depth for visible points."""

    points_in_front = points[points[:, 1] > 1.0e-3]
    if points_in_front.shape[0] < cfg.min_points:
        return None
    horizontal = points_in_front[:, 0] / points_in_front[:, 1]
    vertical = points_in_front[:, 2] / points_in_front[:, 1]
    horizontal_min, horizontal_max = np.percentile(horizontal, [2, 98])
    vertical_min, vertical_max = np.percentile(vertical, [2, 98])
    median_depth = float(np.median(points_in_front[:, 1]))
    return (
        float(horizontal_min),
        float(horizontal_max),
        float(vertical_min),
        float(vertical_max),
        median_depth,
    )


# --- Output values and relation records ------------------------------------
def _format_distance(distance_m: float) -> str:
    """Formats an absolute metric distance as a compact centimetre/metre string."""

    distance_m = abs(distance_m)
    if distance_m < 1.0:
        return f"{round(distance_m * 100)} cm"
    if distance_m <= 10.0:
        return f"{distance_m:.1f} m"
    return f"{round(distance_m)} m"


def _distance_value(distance_m: float) -> dict[str, float | str]:
    """Packs a distance as raw metres and a human-readable string."""

    return {
        "raw_m": round(float(distance_m), 4),
        "human": _format_distance(distance_m),
    }


def _rounded_evidence(
    evidence: dict[str, float | str],
) -> dict[str, float | str]:
    """Rounds floating evidence measurements for stable JSON output."""

    return {
        key: (
            round(float(value), 4)
            if isinstance(value, (float, np.floating))
            else value
        )
        for key, value in evidence.items()
    }


def _relation(
    relation_type: str,
    strength: float,
    evidence: dict[str, float | str],
    value: dict | None = None,
) -> dict:
    """Builds an interpretable relation record for the public output."""

    record: dict = {
        "type": relation_type,
        "strength": round(_clamp01(strength), 3),
        "evidence": _rounded_evidence(evidence),
    }
    if value is not None:
        record["value"] = value
    return record


# --- Directional relations -------------------------------------------------
def _direction_measure(
    s: ObjGeom,
    t: ObjGeom,
    frame: str,
    axis: int,
    orthogonal_overlap: float,
    positive_type: str,
    negative_type: str,
    cfg: EngineConfig,
) -> dict | None:
    """Returns interval-aware evidence for one directional axis when eligible."""

    s_min, s_max = s.bounds(frame)
    t_min, t_max = t.bounds(frame)
    offset = float(s.center(frame)[axis] - t.center(frame)[axis])
    combined_half_extent = 0.5 * (
        (s_max[axis] - s_min[axis]) + (t_max[axis] - t_min[axis])
    )
    normalized_displacement = abs(offset) / (
        combined_half_extent + cfg.min_extent
    )
    axis_overlap = _interval_overlap_ratio(
        s_min[axis], s_max[axis], t_min[axis], t_max[axis]
    )



    if positive_type == "right_of":
        if normalized_displacement <= cfg.direction_ambiguity_ratio_right:
            return None
        if axis_overlap > cfg.direction_axis_overlap_max_right:
            return None
        if orthogonal_overlap < cfg.direction_min_orthogonal_overlap_right:
            return None
    elif positive_type == "above":
        if normalized_displacement <= cfg.direction_ambiguity_ratio_above:
            return None
        if axis_overlap > cfg.direction_axis_overlap_max_above:
            return None
        if orthogonal_overlap < cfg.direction_min_orthogonal_overlap_above:
            return None
    elif positive_type == "behind":
        if normalized_displacement <= cfg.direction_ambiguity_ratio_behind:
            return None
        if axis_overlap > cfg.direction_axis_overlap_max_behind:
            return None
        if orthogonal_overlap < cfg.direction_min_orthogonal_overlap_behind:
            return None

    relation_type = positive_type if offset > 0.0 else negative_type
    return {
        "type": relation_type,
        "frame": frame,
        "axis": ("x", "y", "z")[axis],
        "offset": offset,
        "gap": _axis_gap(
            s_min[axis], s_max[axis], t_min[axis], t_max[axis]
        ),
        "normalized_displacement": normalized_displacement,
        "axis_overlap": axis_overlap,
        "orthogonal_overlap": orthogonal_overlap,
    }


def _direction_relations(
    s: ObjGeom, t: ObjGeom, gravity_available: bool, cfg: EngineConfig
) -> list[dict]:
    """Returns at most one dominant camera or gravity directional relation."""

    vertical_frame = "gravity_aligned" if gravity_available else "camera_centric"
    side_overlap = min(
        _axis_overlap(s, t, "camera_centric", 1),
        _axis_overlap(s, t, vertical_frame, 2),
    )
    depth_overlap = min(
        _axis_overlap(s, t, "camera_centric", 0),
        _axis_overlap(s, t, vertical_frame, 2),
    )

    measures: list[dict | None] = [
        _direction_measure(
            s,
            t,
            "gravity_aligned",
            0,
            side_overlap,
            "right_of",
            "left_of",
            cfg,
        )
    ]
    if gravity_available:
        measures.append(
            _direction_measure(
                s,
                t,
                "gravity_aligned",
                2,
                _footprint_overlap(s, t),
                "above",
                "below",
                cfg,
            )
        )
    s_camera_center = s.center("camera_centric")
    t_camera_center = t.center("camera_centric")
    if s_camera_center[1] > 0.0 and t_camera_center[1] > 0.0:
        measures.append(
            _direction_measure(
                s,
                t,
                "camera_centric",
                1,
                depth_overlap,
                "behind",
                "in_front_of",
                cfg,
            )
        )

    eligible = [measure for measure in measures if measure is not None]
    eligible.sort(key=lambda item: item["normalized_displacement"], reverse=True)
    if not eligible:
        return []

    dominance = math.inf
    if len(eligible) > 1:
        dominance = eligible[0]["normalized_displacement"] / max(
            eligible[1]["normalized_displacement"], cfg.min_extent
        )
        if dominance < cfg.direction_dominance_ratio:
            return []

    strongest = eligible[0]
    separation_component = _clamp01(
        (
            strongest["normalized_displacement"]
            - cfg.direction_ambiguity_ratio
        )
        / (
            cfg.direction_full_separation_ratio
            - cfg.direction_ambiguity_ratio
        )
    )
    ordering_component = 1.0 - strongest["axis_overlap"]
    alignment_component = strongest["orthogonal_overlap"]
    dominance_component = 1.0
    if math.isfinite(dominance):
        dominance_component = _clamp01(
            (dominance - cfg.direction_dominance_ratio)
            / cfg.direction_dominance_ratio
        )
    strength = (
        0.40 * separation_component
        + 0.25 * ordering_component
        + 0.25 * alignment_component
        + 0.10 * dominance_component
    )
    evidence: dict[str, float | str] = {
        "frame": strongest["frame"],
        "axis": strongest["axis"],
        "center_offset_m": strongest["offset"],
        "interval_gap_m": strongest["gap"],
        "normalized_displacement": strongest["normalized_displacement"],
        "axis_overlap": strongest["axis_overlap"],
        "orthogonal_overlap": strongest["orthogonal_overlap"],
        "dominance": dominance if math.isfinite(dominance) else "only_candidate",
        "ambiguity_ratio": cfg.direction_ambiguity_ratio,
        "axis_overlap_limit": cfg.direction_axis_overlap_max,
        "orthogonal_overlap_minimum": cfg.direction_min_orthogonal_overlap,
        "dominance_minimum": cfg.direction_dominance_ratio,
        "separation_component": separation_component,
        "ordering_component": ordering_component,
        "alignment_component": alignment_component,
        "dominance_component": dominance_component,
    }
    value = _distance_value(abs(strongest["offset"]))
    return [_relation(strongest["type"], strength, evidence, value)]


# --- Topology, proximity, inclusion, occlusion, and size -------------------
def _placement_relations(s: ObjGeom, t: ObjGeom, cfg: EngineConfig) -> list[dict]:
    """Returns on or supports from gravity-aligned contact and footprint overlap."""

    footprint = _footprint_overlap(s, t)
    if footprint < cfg.footprint_threshold:
        return []

    s_min, s_max = s.bounds("gravity_aligned")
    t_min, t_max = t.bounds("gravity_aligned")
    s_above_t = s.center("gravity_aligned")[2] > t.center("gravity_aligned")[2]
    source_on_target_gap = float(s_min[2] - t_max[2])
    target_on_source_gap = float(t_min[2] - s_max[2])
    if s_above_t:
        gap = source_on_target_gap
        relation_type = "on"
    else:
        gap = target_on_source_gap
        relation_type = "supports"
    if abs(gap) > cfg.contact_z_threshold:
        return []

    contact_component = _clamp01(1.0 - abs(gap) / cfg.contact_z_threshold)
    strength = 0.60 * contact_component + 0.40 * footprint
    evidence: dict[str, float | str] = {
        "frame": "gravity_aligned",
        "vertical_surface_gap_m": gap,
        "horizontal_footprint_overlap": footprint,
        "contact_tolerance_m": cfg.contact_z_threshold,
        "contact_component": contact_component,
    }
    return [_relation(relation_type, strength, evidence, _distance_value(abs(gap)))]


def _proximity_relations(s: ObjGeom, t: ObjGeom, cfg: EngineConfig) -> list[dict]:
    """Returns one proximity relation using surface distance and relative size."""

    distance, _ = _surface_distance(s, t, "gravity_aligned")
    s_diagonal = float(np.linalg.norm(s.extent("gravity_aligned")))
    t_diagonal = float(np.linalg.norm(t.extent("gravity_aligned")))
    characteristic_size = min(s_diagonal, t_diagonal)
    value = _distance_value(distance)

    if distance <= cfg.touch_threshold:
        contact_component = _clamp01(
            1.0 - distance / max(cfg.touch_threshold, cfg.min_extent)
        )
        strength = 0.50 + 0.50 * contact_component
        evidence: dict[str, float | str] = {
            "frame": "gravity_aligned",
            "surface_distance_m": distance,
            "contact_tolerance_m": cfg.touch_threshold,
            "contact_component": contact_component,
        }
        return [_relation("touching", strength, evidence, value)]

    near_limit = max(
        cfg.near_threshold, cfg.near_size_ratio * characteristic_size
    )
    near_boundary = near_limit * (1.0 - cfg.proximity_ambiguity_ratio)
    if distance <= near_boundary:
        margin_component = _clamp01(
            (near_boundary - distance) / max(near_boundary, cfg.min_extent)
        )
        strength = 0.50 + 0.50 * margin_component
        evidence = {
            "frame": "gravity_aligned",
            "surface_distance_m": distance,
            "near_limit_m": near_limit,
            "smaller_object_diagonal_m": characteristic_size,
            "relative_distance": distance / max(characteristic_size, cfg.min_extent),
            "margin_component": margin_component,
        }
        return [_relation("near", strength, evidence, value)]

    far_boundary = cfg.far_threshold * (1.0 + cfg.proximity_ambiguity_ratio)
    if distance >= far_boundary:
        margin_component = _clamp01(
            (distance - far_boundary) / max(far_boundary, cfg.min_extent)
        )
        strength = 0.50 + 0.50 * margin_component
        evidence = {
            "frame": "gravity_aligned",
            "surface_distance_m": distance,
            "far_limit_m": cfg.far_threshold,
            "relative_distance": distance / max(characteristic_size, cfg.min_extent),
            "margin_component": margin_component,
        }
        return [_relation("far", strength, evidence, value)]
    return []


def _inclusion_relations(
    s: ObjGeom, t: ObjGeom, cfg: EngineConfig
) -> tuple[list[dict], bool]:
    """Returns point-supported inclusion relations and a containment flag."""

    relations: list[dict] = []
    contained = False
    s_points = s.gravity_points
    t_points = t.gravity_points
    s_min, s_max = s.bounds("gravity_aligned")
    t_min, t_max = t.bounds("gravity_aligned")

    if s_points is not None and s.n_points >= cfg.min_points:
        ratio = _points_in_box_ratio(s_points, t_min, t_max)
        evidence: dict[str, float | str] = {
            "frame": "gravity_aligned",
            "points_inside_ratio": ratio,
            "required_inside_ratio": cfg.inside_ratio,
        }
        if ratio >= cfg.inside_ratio:
            relations.append(
                _relation("inside", ratio, evidence, {"ratio": round(ratio, 3)})
            )
            contained = True
        elif ratio >= cfg.partial_ratio:
            strength = 0.50 + 0.50 * _clamp01(
                (ratio - cfg.partial_ratio)
                / (cfg.inside_ratio - cfg.partial_ratio)
            )
            relations.append(
                _relation(
                    "partially_inside",
                    strength,
                    evidence,
                    {"ratio": round(ratio, 3)},
                )
            )

    if t_points is not None and t.n_points >= cfg.min_points:
        ratio = _points_in_box_ratio(t_points, s_min, s_max)
        if ratio >= cfg.inside_ratio:
            evidence = {
                "frame": "gravity_aligned",
                "points_inside_ratio": ratio,
                "required_inside_ratio": cfg.inside_ratio,
            }
            relations.append(
                _relation("contains", ratio, evidence, {"ratio": round(ratio, 3)})
            )
            contained = True
    return relations, contained


def _occlusion_relations(s: ObjGeom, t: ObjGeom, cfg: EngineConfig) -> list[dict]:
    """Returns a mask-free occlusion estimate from angular point projections."""

    if s.camera_points is None or t.camera_points is None:
        return []
    s_box = _angular_box(s.camera_points, cfg)
    t_box = _angular_box(t.camera_points, cfg)
    if s_box is None or t_box is None:
        return []
    s_u_min, s_u_max, s_v_min, s_v_max, s_depth = s_box
    t_u_min, t_u_max, t_v_min, t_v_max, t_depth = t_box

    u_overlap = max(0.0, min(s_u_max, t_u_max) - max(s_u_min, t_u_min))
    v_overlap = max(0.0, min(s_v_max, t_v_max) - max(s_v_min, t_v_min))
    if u_overlap <= 0.0 or v_overlap <= 0.0:
        return []
    intersection = u_overlap * v_overlap
    s_area = (s_u_max - s_u_min) * (s_v_max - s_v_min)
    t_area = (t_u_max - t_u_min) * (t_v_max - t_v_min)
    smaller_area = min(s_area, t_area)
    if smaller_area <= 1.0e-12:
        return []
    overlap = intersection / smaller_area
    depth_difference = abs(s_depth - t_depth)
    if overlap < cfg.occ_overlap_threshold:
        return []
    if depth_difference < cfg.occ_depth_margin:
        return []

    strength = min(cfg.occ_strength_cap, 0.50 + 0.50 * overlap)
    relation_type = "occludes" if s_depth < t_depth else "occluded_by"
    evidence: dict[str, float | str] = {
        "frame": "camera_centric",
        "angular_projection_overlap": overlap,
        "median_depth_difference_m": depth_difference,
        "mask_free_strength_cap": cfg.occ_strength_cap,
    }
    return [
        _relation(relation_type, strength, evidence, {"overlap": round(overlap, 3)})
    ]


def _ratio_relation(
    ratio: float,
    larger: str,
    smaller: str,
    measurement: str,
    cfg: EngineConfig,
) -> dict | None:
    """Returns an interval-separated size relation outside its ambiguity zone."""

    upper = 1.0 + cfg.size_margin
    lower = 1.0 / upper
    if ratio > upper:
        relation_type = larger
        excess_ratio = ratio / upper
    elif ratio < lower:
        relation_type = smaller
        excess_ratio = lower / max(ratio, cfg.min_extent)
    else:
        return None

    full_excess = max(cfg.size_strong_ratio / upper, 1.0 + cfg.min_extent)
    strength_component = _clamp01(
        math.log(excess_ratio) / math.log(full_excess)
    )
    strength = 0.50 + 0.50 * strength_component
    evidence: dict[str, float | str] = {
        "frame": "gravity_aligned",
        "measurement": measurement,
        "ratio": ratio,
        "ambiguity_margin": cfg.size_margin,
        "margin_component": strength_component,
    }
    return _relation(relation_type, strength, evidence, {"ratio": round(ratio, 3)})


def _size_relations(s: ObjGeom, t: ObjGeom, cfg: EngineConfig) -> list[dict]:
    """Returns gravity-aligned AABB volume and height comparisons."""

    relations: list[dict] = []
    if s.volume > 1.0e-9 and t.volume > 1.0e-9:
        volume_relation = _ratio_relation(
            s.volume / t.volume,
            "larger_than",
            "smaller_than",
            "aabb_volume",
            cfg,
        )
        if volume_relation is not None:
            relations.append(volume_relation)
    if s.height > 1.0e-9 and t.height > 1.0e-9:
        height_relation = _ratio_relation(
            s.height / t.height,
            "taller_than",
            "shorter_than",
            "aabb_height",
            cfg,
        )
        if height_relation is not None:
            relations.append(height_relation)
    return relations


# --- Significance-aware selection ------------------------------------------
def _resolve_contradictions(candidates: list[dict]) -> list[dict]:
    """Drops the weaker member of every mutually exclusive relation pair."""

    dropped_ids: set[int] = set()
    for contradiction in CONTRADICTIONS:
        present = [
            (index, candidate)
            for index, candidate in enumerate(candidates)
            if candidate["type"] in contradiction
        ]
        if len(present) >= 2:
            present.sort(key=lambda item: item[1]["strength"], reverse=True)
            dropped_ids.update(index for index, _ in present[1:])
    return [
        candidate
        for index, candidate in enumerate(candidates)
        if index not in dropped_ids
    ]


def _keep_strongest_family(
    candidates: list[dict], relation_types: frozenset[str]
) -> list[dict]:
    """Keeps only the strongest relation in a low-value relation family."""

    family = sorted(
        (candidate for candidate in candidates if candidate["type"] in relation_types),
        key=lambda candidate: candidate["strength"],
        reverse=True,
    )
    if len(family) <= 1:
        return candidates
    strongest_id = id(family[0])
    return [
        candidate
        for candidate in candidates
        if candidate["type"] not in relation_types or id(candidate) == strongest_id
    ]


def _suppress_redundant_relations(candidates: list[dict]) -> list[dict]:
    """Suppresses weaker statements implied by structural relations."""

    relation_types = {candidate["type"] for candidate in candidates}
    if relation_types & {"inside", "contains"}:
        redundant = DIRECTION_RELATIONS | PROXIMITY_RELATIONS | {"on", "supports"}
        candidates = [
            candidate for candidate in candidates if candidate["type"] not in redundant
        ]
        relation_types = {candidate["type"] for candidate in candidates}
    if relation_types & {"on", "supports"}:
        redundant = {"touching", "near", "above", "below"}
        candidates = [
            candidate for candidate in candidates if candidate["type"] not in redundant
        ]
        relation_types = {candidate["type"] for candidate in candidates}
    if "touching" in relation_types:
        candidates = [
            candidate for candidate in candidates if candidate["type"] != "near"
        ]
    return candidates


def _select_relations(
    candidates: list[dict], top_k: int, cfg: EngineConfig
) -> list[dict]:
    """Returns a small, de-conflicted set ranked by semantics and strength."""

    kept = [
        candidate
        for candidate in candidates
        if candidate["strength"] >= cfg.min_strength
    ]
    kept = _resolve_contradictions(kept)
    kept = _suppress_redundant_relations(kept)
    kept = _keep_strongest_family(kept, DIRECTION_RELATIONS)
    kept = _keep_strongest_family(kept, PROXIMITY_RELATIONS)
    kept = _keep_strongest_family(kept, SIZE_RELATIONS)
    kept.sort(
        key=lambda candidate: (
            cfg.tiers.get(candidate["type"], 1),
            candidate["strength"],
        ),
        reverse=True,
    )
    limit = max(1, min(top_k, cfg.max_relations_per_pair))
    return kept[:limit]


# --- Pair assembly and public engine entry point ---------------------------
def _pair_metrics(s: ObjGeom, t: ObjGeom, gravity_available: bool) -> dict:
    """Returns distances labelled by the frame in which they are meaningful."""

    camera_offset = s.center("camera_centric") - t.center("camera_centric")
    metrics: dict = {
        "center_distance": _distance_value(float(np.linalg.norm(camera_offset))),
        "view_axis_distance": _distance_value(abs(float(camera_offset[1]))),
        "view_axis_frame": "camera_centric",
    }
    if not gravity_available:
        unavailable = {
            "resolvable": False,
            "reason": "gravity_vector_unavailable",
        }
        metrics["surface_distance"] = dict(unavailable)
        metrics["horizontal_distance"] = dict(unavailable)
        metrics["vertical_distance"] = dict(unavailable)
        return metrics

    gravity_offset = s.center("gravity_aligned") - t.center("gravity_aligned")
    surface_distance, _ = _surface_distance(s, t, "gravity_aligned")
    horizontal_distance = float(math.hypot(gravity_offset[0], gravity_offset[1]))
    metrics["surface_distance"] = _distance_value(surface_distance)
    metrics["horizontal_distance"] = _distance_value(horizontal_distance)
    metrics["vertical_distance"] = _distance_value(abs(float(gravity_offset[2])))
    metrics["vertical_frame"] = "gravity_aligned"
    return metrics


def _unresolvable_relation_classes(
    s: ObjGeom, t: ObjGeom, gravity_available: bool, cfg: EngineConfig
) -> list[dict[str, str]]:
    """Lists relation classes that lack required measurements for this pair."""

    unresolved: list[dict[str, str]] = []
    if not gravity_available:
        unresolved.append(
            {
                "relation_class": "gravity_aligned_relations",
                "reason": "gravity_vector_unavailable",
            }
        )
    else:
        if s.n_points < cfg.min_points:
            unresolved.append(
                {
                    "relation_class": "inside/partially_inside",
                    "reason": "source_point_cloud_has_insufficient_points",
                }
            )
        if t.n_points < cfg.min_points:
            unresolved.append(
                {
                    "relation_class": "contains",
                    "reason": "target_point_cloud_has_insufficient_points",
                }
            )
    if s.n_points < cfg.min_points or t.n_points < cfg.min_points:
        unresolved.append(
            {
                "relation_class": "occludes/occluded_by",
                "reason": "both_point_clouds_are_required",
            }
        )
    return unresolved


def _pair_relation_candidates(
    s: ObjGeom,
    t: ObjGeom,
    gravity_available: bool,
    cfg: EngineConfig,
) -> list[dict]:
    """Gathers all supported relation candidates before significance selection."""

    inclusion: list[dict] = []
    contained = False
    if gravity_available:
        inclusion, contained = _inclusion_relations(s, t, cfg)
    candidates = _direction_relations(s, t, gravity_available, cfg)
    if gravity_available and not contained:
        candidates += _proximity_relations(s, t, cfg)
        candidates += _placement_relations(s, t, cfg)
    candidates += inclusion
    candidates += _occlusion_relations(s, t, cfg)
    if gravity_available:
        candidates += _size_relations(s, t, cfg)
    return candidates


def _unresolvable_pair(
    source_id: str,
    target_id: str,
    failures: dict[str, str],
) -> dict:
    """Builds a pair record whose required geometry cannot be constructed."""

    unresolved: list[dict[str, str]] = []
    for role, object_id in (("source", source_id), ("target", target_id)):
        if object_id in failures:
            unresolved.append(
                {
                    "relation_class": "all",
                    "reason": f"{role}_{failures[object_id]}",
                }
            )
    return {
        "source_id": source_id,
        "target_id": target_id,
        "status": "unresolvable",
        "resolvable": False,
        "relations": [],
        "metrics": {},
        "unresolvable_relations": unresolved,
    }


def compute_relations(
    object_point_clouds: dict[str, np.ndarray],
    boxes_3d: dict[str, dict[str, list[float]]],
    gravity_vector: np.ndarray,
    top_k: int,
    cfg: EngineConfig,
    input_coordinate_frame: dict[str, str] | None = None,
) -> dict:
    """Computes frame-aware pairwise relations for one egocentric scene."""

    rotation, gravity_available, realigned = _gravity_alignment(
        gravity_vector, cfg
    )
    geometry, failures = _build_geometry(
        object_point_clouds, boxes_3d, rotation, cfg
    )
    object_ids = sorted(set(boxes_3d) | set(object_point_clouds))

    camera_frame = dict(CAMERA_CENTRIC_FRAME)
    gravity_frame = dict(GRAVITY_ALIGNED_FRAME)
    gravity_frame["available"] = gravity_available
    gravity_frame["recanonicalized"] = realigned
    legacy_frame = dict(CANONICAL_FRAME)
    legacy_frame["available"] = gravity_available
    legacy_frame["recanonicalized"] = realigned
    legacy_frame["relation_specific"] = True
    legacy_frame["note"] = "See coordinate_frames and relation_frames."

    relative_depth = (input_coordinate_frame or {}).get("units") == "relative"
    scale_dependent = {"on", "supports", "touching", "near", "far"}
    if relative_depth:
        for frame in (legacy_frame, camera_frame, gravity_frame):
            frame["units"] = "relative"
            frame["relations"] = [
                name for name in frame["relations"] if name not in scale_dependent
            ]
    pairs: list[dict] = []
    for source_id, target_id in itertools.combinations(object_ids, 2):
        if source_id not in geometry or target_id not in geometry:
            pairs.append(_unresolvable_pair(source_id, target_id, failures))
            continue

        source = geometry[source_id]
        target = geometry[target_id]
        candidates = _pair_relation_candidates(
            source, target, gravity_available, cfg
        )
        if relative_depth:
            candidates = [
                candidate for candidate in candidates
                if candidate["type"] not in scale_dependent
            ]
            for candidate in candidates:
                if "raw_m" in candidate.get("value", {}):
                    del candidate["value"]
                evidence = candidate["evidence"]
                candidate["evidence"] = {
                    key.removesuffix("_m") + "_relative" if key.endswith("_m") else key: value
                    for key, value in evidence.items()
                }
        relations = _select_relations(candidates, top_k, cfg)
        unresolved = _unresolvable_relation_classes(
            source, target, gravity_available, cfg
        )
        status = "partially_resolved" if unresolved else "resolved"
        pairs.append(
            {
                "source_id": source_id,
                "target_id": target_id,
                "status": status,
                "resolvable": True,
                "relations": relations,
                "metrics": {} if relative_depth else _pair_metrics(source, target, gravity_available),
                "unresolvable_relations": unresolved,
            }
        )

    result: dict = {
        "coordinate_frame": legacy_frame,
        "coordinate_frames": {
            "camera_centric": camera_frame,
            "gravity_aligned": gravity_frame,
        },
        "relation_frames": dict(RELATION_FRAMES),
        "relation_semantics": dict(RELATION_SEMANTICS),
        "scoring": dict(SCORING_SEMANTICS),
        "objects": object_ids,
        "pairs": pairs,
    }
    if input_coordinate_frame is not None:
        result["input_coordinate_frame"] = dict(input_coordinate_frame)
    return result

