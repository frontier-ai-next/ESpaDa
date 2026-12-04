"""Public entry point for the spatial relations engine."""

from __future__ import annotations

import numpy as np

from .engine import compute_relations
from .schemas import EngineConfig

_MAX_TOP_K: int = 5


def make_relations(
    object_point_clouds: dict[str, np.ndarray],
    coordinate_frame: dict[str, str],
    boxes_3d: dict[str, dict[str, list[float]]],
    gravity_vector: np.ndarray,
    top_k: int = 5,
    config: EngineConfig | None = None,
) -> dict:
    """Computes significant pairwise relations for one egocentric scene.

    The input geometry must use camera-centric x-right, y-forward coordinates;
    ``coordinate_frame`` is preserved as caller-provided metadata.
    """
    gravity = np.asarray(gravity_vector, dtype=float).reshape(3)
    engine_config = config or EngineConfig()
    effective_top_k = max(1, min(int(top_k), _MAX_TOP_K))
    return compute_relations(
        object_point_clouds=object_point_clouds,
        boxes_3d=boxes_3d,
        gravity_vector=gravity,
        top_k=effective_top_k,
        cfg=engine_config,
        input_coordinate_frame=coordinate_frame,
    )

