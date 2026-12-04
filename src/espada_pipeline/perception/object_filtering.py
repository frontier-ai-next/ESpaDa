"""Filters lifted 3D objects for the ESpaDa perception pipeline.

The module intentionally contains only the production path needed by the
notebook: nested-mask subtraction, point-cloud cleanup, object quality gates,
quality scoring and final candidate selection.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ObjectFilterConfig:
    """Store the production thresholds copied from the 008b quality path."""

    max_objects: int = 6
    max_objects_per_class: int = 4

    subtract_nested_masks: bool = True
    subtract_same_class_only: bool = True
    mask_containment_threshold: float = 0.50
    mask_min_intersection_pixels: int = 25
    mask_parent_min_area_ratio: float = 1.05
    min_residual_mask_retention: float = 0.35
    min_mask_pixels: int = 24
    min_largest_mask_component_ratio: float = 0.40

    statistical_neighbors: int = 10
    statistical_std_ratio: float = 1.2
    adaptive_voxel_min_m: float = 0.01
    adaptive_voxel_scale_divisor: float = 40.0
    dbscan_eps_scale_divisor: float = 3.6
    dbscan_eps_min_m: float = 0.02
    dbscan_eps_max_m: float = 0.20
    dbscan_min_points: int = 10

    min_valid_depth_points: int = 10
    min_final_points: int = 10
    min_largest_cluster_ratio: float = 0.80
    min_volume_ratio_after_dbscan: float = 0.20

    quality_weight_detection: float = 0.40
    quality_weight_depth_confidence: float = 0.25
    quality_weight_segmentation: float = 0.25
    quality_weight_source_retention: float = 0.075
    quality_weight_point_support: float = 0.025
    final_point_support_cap: int = 200


def object_filter_config_from_values(
    values: dict[str, object],
) -> ObjectFilterConfig:
    """Builds object-selection settings from the pipeline configuration."""

    return ObjectFilterConfig(
        max_objects=int(values["max_objects"]),
        max_objects_per_class=int(values["max_objects_per_class"]),
        subtract_nested_masks=bool(values["subtract_nested_masks"]),
        subtract_same_class_only=bool(values["subtract_same_class_only"]),
        mask_containment_threshold=float(
            values["mask_containment_threshold"]
        ),
        mask_min_intersection_pixels=int(
            values["mask_min_intersection_pixels"]
        ),
        mask_parent_min_area_ratio=float(
            values["mask_parent_min_area_ratio"]
        ),
        min_residual_mask_retention=float(
            values["min_residual_mask_retention"]
        ),
        min_mask_pixels=int(values["min_mask_pixels"]),
        min_largest_mask_component_ratio=float(
            values["min_largest_mask_component_ratio"]
        ),
        statistical_neighbors=int(values["statistical_neighbors"]),
        statistical_std_ratio=float(values["statistical_std_ratio"]),
        adaptive_voxel_min_m=float(values["adaptive_voxel_min_m"]),
        adaptive_voxel_scale_divisor=float(
            values["adaptive_voxel_scale_divisor"]
        ),
        dbscan_eps_scale_divisor=float(
            values["dbscan_eps_scale_divisor"]
        ),
        dbscan_eps_min_m=float(values["dbscan_eps_min_m"]),
        dbscan_eps_max_m=float(values["dbscan_eps_max_m"]),
        dbscan_min_points=int(values["dbscan_min_points"]),
        min_valid_depth_points=int(values["min_valid_depth_points"]),
        min_final_points=int(values["min_final_points"]),
        min_largest_cluster_ratio=float(
            values["min_largest_cluster_ratio"]
        ),
        min_volume_ratio_after_dbscan=float(
            values["min_volume_ratio_after_dbscan"]
        ),
        quality_weight_detection=float(values["quality_weight_detection"]),
        quality_weight_depth_confidence=float(
            values["quality_weight_depth_confidence"]
        ),
        quality_weight_segmentation=float(
            values["quality_weight_segmentation"]
        ),
        quality_weight_source_retention=float(
            values["quality_weight_source_retention"]
        ),
        quality_weight_point_support=float(
            values["quality_weight_point_support"]
        ),
        final_point_support_cap=int(values["final_point_support_cap"]),
    )


@dataclass
class _Cloud:
    """Keep representative points and the number of source points they cover."""

    points: np.ndarray
    source_weights: np.ndarray

    def subset(self, indices: np.ndarray) -> "_Cloud":
        return _Cloud(self.points[indices], self.source_weights[indices])

    @property
    def source_count(self) -> int:
        return int(self.source_weights.sum())


def normalize_confidence_map(confidence: np.ndarray) -> np.ndarray:
    """Convert finite per-image confidence values to percentile ranks."""

    values = np.asarray(confidence, dtype=np.float32)
    finite = np.isfinite(values)
    if not finite.any():
        raise ValueError("confidence map does not contain finite values")
    finite_values = values[finite]
    sorted_values = np.sort(finite_values)
    normalized = np.zeros(values.shape, dtype=np.float32)
    normalized[finite] = (
        np.searchsorted(sorted_values, finite_values, side="right")
        / len(sorted_values)
    )
    return normalized


def detection_class(detection: dict[str, object]) -> str:
    """Return a normalized exact class name used by mask and count limits."""

    for key in ("class_name", "class", "label", "category"):
        value = detection.get(key)
        if value is not None and str(value).strip():
            return str(value).strip().casefold()
    object_id = str(detection.get("object_id", "")).strip().casefold()
    return object_id.rsplit("_", 1)[0] if "_" in object_id else object_id


def subtract_contained_masks(
    detections: list[dict[str, object]],
    config: ObjectFilterConfig,
) -> None:
    """Subtract strongly contained same-class masks from larger masks in place."""

    if not detections:
        return
    masks = [np.asarray(item["mask"], dtype=bool).copy() for item in detections]
    areas = [int(mask.sum()) for mask in masks]
    classes = [detection_class(item) for item in detections]

    for parent_index, detection in enumerate(detections):
        parent = masks[parent_index]
        parent_area = areas[parent_index]
        residual = parent.copy()
        subtracted_ids: list[str] = []

        for child_index, child in enumerate(masks):
            if parent_index == child_index or parent_area <= areas[child_index]:
                continue
            if (
                config.subtract_same_class_only
                and classes[parent_index] != classes[child_index]
            ):
                continue
            if parent.shape != child.shape:
                raise ValueError("SAM2 masks have different shapes inside one image")

            intersection = parent & child
            intersection_pixels = int(intersection.sum())
            child_area = areas[child_index]
            should_subtract = (
                config.subtract_nested_masks
                and parent_area >= child_area * config.mask_parent_min_area_ratio
                and intersection_pixels >= config.mask_min_intersection_pixels
                and intersection_pixels / max(child_area, 1)
                >= config.mask_containment_threshold
            )
            if should_subtract:
                residual &= ~intersection
                subtracted_ids.append(str(detections[child_index].get("object_id")))

        residual_area = int(residual.sum())
        detection["mask"] = residual
        detection["mask_subtraction"] = {
            "original_pixels": parent_area,
            "residual_pixels": residual_area,
            "retention": round(residual_area / parent_area, 4) if parent_area else 0.0,
            "subtracted_object_ids": subtracted_ids,
        }


def filter_object_cloud(
    detection: dict[str, object],
    *,
    points_xyz_camera: np.ndarray,
    valid_depth_count: int,
    mean_normalized_depth_confidence: float,
    config: ObjectFilterConfig,
) -> dict[str, object]:
    """Clean one lifted cloud and return its final geometry and quality fields."""

    points = np.asarray(points_xyz_camera, dtype=np.float32).reshape(-1, 3)
    finite = np.isfinite(points).all(axis=1) & (points[:, 2] > 0)
    points = points[finite]
    raw = _Cloud(points, np.ones(len(points), dtype=np.int64))
    cloud_scale_m = _cloud_scale(points)

    statistical = _statistical_filter(raw, config)
    voxel_size_m = max(
        config.adaptive_voxel_min_m,
        cloud_scale_m / config.adaptive_voxel_scale_divisor,
    )
    voxel = _voxel_downsample(statistical, voxel_size_m)
    geometry_before_dbscan = _geometry(voxel.points)
    final, cluster_metrics = _largest_dbscan_cluster(
        voxel,
        cloud_scale_m,
        config,
    )
    geometry = (
        _geometry(final.points)
        if len(final.points) >= config.min_final_points
        else _null_geometry()
    )

    mask_metrics = _mask_metrics(detection.get("mask"))
    residual_retention = float(
        (detection.get("mask_subtraction") or {}).get("retention", 1.0)
    )
    source_retention = (
        final.source_count / raw.source_count
        if raw.source_count
        else 0.0
    )
    volume_ratio = _volume_ratio(geometry, geometry_before_dbscan)

    failure_reasons: list[str] = []
    if mask_metrics["pixels"] < config.min_mask_pixels:
        failure_reasons.append("mask_area_too_small")
    if (
        mask_metrics["components"] > 1
        and mask_metrics["largest_component_ratio"]
        < config.min_largest_mask_component_ratio
    ):
        failure_reasons.append("disconnected_mask")
    if residual_retention < config.min_residual_mask_retention:
        failure_reasons.append("mask_explained_by_children")
    if valid_depth_count < config.min_valid_depth_points:
        failure_reasons.append("insufficient_valid_depth")
    if len(final.points) < config.min_final_points:
        failure_reasons.append(
            "disconnected_point_cloud"
            if cluster_metrics["cluster_count"] == 0
            else "insufficient_point_cloud"
        )
    if (
        cluster_metrics["cluster_count"] > 1
        and cluster_metrics["largest_cluster_ratio"]
        < config.min_largest_cluster_ratio
    ):
        failure_reasons.append("disconnected_point_cloud")
    if (
        volume_ratio is not None
        and volume_ratio <= config.min_volume_ratio_after_dbscan
    ):
        failure_reasons.append("dbscan_volume_collapse")
    failure_reasons = list(dict.fromkeys(failure_reasons))

    valid_3d = not failure_reasons
    if not valid_3d:
        geometry = _null_geometry()
    quality_metrics = {
        "mask_pixels": mask_metrics["pixels"],
        "mask_component_count": mask_metrics["components"],
        "largest_mask_component_ratio": mask_metrics["largest_component_ratio"],
        "mask_residual_retention": residual_retention,
        "valid_depth_points": int(valid_depth_count),
        "mean_normalized_depth_confidence": float(
            np.clip(mean_normalized_depth_confidence, 0.0, 1.0)
        ),
        "raw_points": len(raw.points),
        "statistical_points": len(statistical.points),
        "final_points": len(final.points),
        "final_source_retention": source_retention,
        "voxel_size_m": voxel_size_m,
        "dbscan_eps_m": cluster_metrics["eps_m"],
        "n_clusters": cluster_metrics["cluster_count"],
        "largest_cluster_ratio": cluster_metrics["largest_cluster_ratio"],
        "volume_ratio_dbscan_only": volume_ratio,
    }
    quality_score = _quality_score(
        detection,
        quality_metrics,
        valid_3d,
        config,
    )
    return {
        "points_xyz": final.points,
        "points_xyz_camera": final.points,
        "points_rgb": None,
        "valid_3d": valid_3d,
        "failure_reasons": failure_reasons,
        "quality_score": quality_score,
        "quality_metrics": quality_metrics,
        "geometry_3d": geometry,
    }


def select_objects(
    candidates: list[dict[str, object]],
    config: ObjectFilterConfig,
) -> list[dict[str, object]]:
    """Select the best valid candidates with total and per-class limits."""

    for candidate in candidates:
        candidate["selected"] = False
        candidate["selection_rank"] = None
        candidate["selection_exclusion_reason"] = None
        candidate["selection_class_count_before"] = None

    ordered = sorted(
        (item for item in candidates if item.get("valid_3d")),
        key=lambda item: (
            -float(item.get("quality_score", 0.0)),
            -float(item.get("detection_score", 0.0)),
            int(item.get("rank_2d", 0)),
        ),
    )
    selected: list[dict[str, object]] = []
    class_counts: dict[str, int] = {}
    for candidate in ordered:
        class_name = detection_class(candidate)
        class_count = class_counts.get(class_name, 0)
        candidate["selection_class_count_before"] = class_count
        if class_count >= config.max_objects_per_class:
            candidate["selection_exclusion_reason"] = "class_limit_reached"
            continue
        if len(selected) >= config.max_objects:
            candidate["selection_exclusion_reason"] = "max_final_objects_reached"
            continue
        candidate["selected"] = True
        candidate["selection_rank"] = len(selected) + 1
        selected.append(candidate)
        class_counts[class_name] = class_count + 1
    return selected


def _statistical_filter(cloud: _Cloud, config: ObjectFilterConfig) -> _Cloud:
    """Remove points beyond the configured mean-neighbour distance threshold."""

    if len(cloud.points) <= config.statistical_neighbors:
        return cloud
    from scipy.spatial import cKDTree

    distances, _ = cKDTree(cloud.points).query(
        cloud.points,
        k=config.statistical_neighbors + 1,
    )
    mean_distance = distances[:, 1:].mean(axis=1)
    threshold = (
        mean_distance.mean()
        + config.statistical_std_ratio * mean_distance.std()
    )
    return cloud.subset(np.flatnonzero(mean_distance <= threshold))


def _voxel_downsample(cloud: _Cloud, voxel_size_m: float) -> _Cloud:
    """Average points per voxel while retaining their source-point weights."""

    if not len(cloud.points):
        return cloud
    keys = np.floor(cloud.points / voxel_size_m).astype(np.int64)
    _, inverse, counts = np.unique(
        keys,
        axis=0,
        return_inverse=True,
        return_counts=True,
    )
    sums = np.zeros((len(counts), 3), dtype=np.float64)
    np.add.at(sums, inverse, cloud.points)
    weights = np.zeros(len(counts), dtype=np.int64)
    np.add.at(weights, inverse, cloud.source_weights)
    return _Cloud((sums / counts[:, None]).astype(np.float32), weights)


def _largest_dbscan_cluster(
    cloud: _Cloud,
    cloud_scale_m: float,
    config: ObjectFilterConfig,
) -> tuple[_Cloud, dict[str, float | int]]:
    """Keep the largest DBSCAN component and report its connectivity metrics."""

    eps_m = float(
        np.clip(
            cloud_scale_m / config.dbscan_eps_scale_divisor,
            config.dbscan_eps_min_m,
            config.dbscan_eps_max_m,
        )
    )
    if not len(cloud.points):
        return cloud, {
            "eps_m": eps_m,
            "cluster_count": 0,
            "largest_cluster_ratio": 0.0,
        }

    from sklearn.cluster import DBSCAN

    labels = DBSCAN(
        eps=eps_m,
        min_samples=config.dbscan_min_points,
        algorithm="kd_tree",
        n_jobs=1,
    ).fit_predict(cloud.points)
    cluster_ids, counts = np.unique(labels[labels >= 0], return_counts=True)
    if not len(cluster_ids):
        empty = cloud.subset(np.empty(0, dtype=np.int64))
        return empty, {
            "eps_m": eps_m,
            "cluster_count": 0,
            "largest_cluster_ratio": 0.0,
        }

    largest_count = int(counts.max())
    tied = cluster_ids[counts == largest_count]
    if len(tied) > 1:
        source_counts = [cloud.source_weights[labels == item].sum() for item in tied]
        largest_id = int(tied[int(np.argmax(source_counts))])
    else:
        largest_id = int(tied[0])
    non_noise_count = int(np.count_nonzero(labels >= 0))
    selected = cloud.subset(np.flatnonzero(labels == largest_id))
    return selected, {
        "eps_m": eps_m,
        "cluster_count": int(len(cluster_ids)),
        "largest_cluster_ratio": largest_count / non_noise_count,
    }


def _mask_metrics(mask: object) -> dict[str, int | float]:
    """Measure the area and 8-connected components of a residual mask."""

    binary = (
        np.asarray(mask, dtype=bool)
        if mask is not None
        else np.zeros((0, 0), bool)
    )
    pixels = int(binary.sum())
    if not pixels:
        return {"pixels": 0, "components": 0, "largest_component_ratio": 0.0}
    from scipy import ndimage

    labels, count = ndimage.label(binary, structure=np.ones((3, 3), dtype=np.uint8))
    sizes = np.bincount(labels.ravel())[1:]
    return {
        "pixels": pixels,
        "components": int(count),
        "largest_component_ratio": float(sizes.max() / pixels),
    }


def _cloud_scale(points: np.ndarray) -> float:
    """Estimate the adaptive scale used by voxel and DBSCAN parameters."""

    if not len(points):
        return 1e-6
    return float(np.linalg.norm(np.std(points, axis=0)) * 3.0 + 1e-6)


def _geometry(points: np.ndarray) -> dict[str, object]:
    """Return the axis-aligned geometry and depth summary of a point cloud."""

    if not len(points):
        return _null_geometry()
    values = np.asarray(points, dtype=np.float64)
    minimum = values.min(axis=0)
    maximum = values.max(axis=0)
    size = maximum - minimum
    centroid = values.mean(axis=0)
    depth = values[:, 2]
    return {
        "bbox_3d": {
            "min_xyz_m": minimum.tolist(),
            "max_xyz_m": maximum.tolist(),
        },
        "centroid_3d": centroid.tolist(),
        "centroid_3d_m": centroid.tolist(),
        "size_3d": size.tolist(),
        "size_3d_m": size.tolist(),
        "volume_m3": float(np.prod(size)),
        "depth": {
            "median_m": float(np.median(depth)),
            "mean_m": float(np.mean(depth)),
            "min_m": float(np.min(depth)),
            "max_m": float(np.max(depth)),
            "p10_m": float(np.percentile(depth, 10)),
            "p90_m": float(np.percentile(depth, 90)),
        },
    }


def _null_geometry() -> dict[str, object]:
    """Return the geometry schema for an invalid or empty cloud."""

    return {
        "bbox_3d": None,
        "centroid_3d": None,
        "centroid_3d_m": None,
        "size_3d": None,
        "size_3d_m": None,
        "volume_m3": None,
        "depth": {
            "median_m": None,
            "mean_m": None,
            "min_m": None,
            "max_m": None,
            "p10_m": None,
            "p90_m": None,
        },
    }


def _volume_ratio(
    after: dict[str, object],
    before: dict[str, object],
) -> float | None:
    """Return the positive volume ratio after and before DBSCAN."""

    numerator = after.get("volume_m3")
    denominator = before.get("volume_m3")
    if numerator is None or denominator is None or denominator <= 0:
        return None
    return float(numerator / denominator)


def _quality_score(
    detection: dict[str, object],
    metrics: dict[str, object],
    valid_3d: bool,
    config: ObjectFilterConfig,
) -> float:
    """Compute the exact weighted quality score used by 008b."""

    if not valid_3d:
        return 0.0
    support = np.log1p(metrics["final_points"]) / np.log1p(
        config.final_point_support_cap
    )
    score = (
        config.quality_weight_detection
        * np.clip(float(detection.get("detection_score", 0.0)), 0.0, 1.0)
        + config.quality_weight_depth_confidence
        * float(metrics["mean_normalized_depth_confidence"])
        + config.quality_weight_segmentation
        * np.clip(float(detection.get("segmentation_score", 0.0)), 0.0, 1.0)
        + config.quality_weight_source_retention
        * float(metrics["final_source_retention"])
        + config.quality_weight_point_support * np.clip(support, 0.0, 1.0)
    )
    return round(float(score), 6)


__all__ = [
    "ObjectFilterConfig",
    "filter_object_cloud",
    "normalize_confidence_map",
    "select_objects",
    "subtract_contained_masks",
]
