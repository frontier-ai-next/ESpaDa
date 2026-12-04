"""Configuration contract for segmentation and metric lifting models."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SegmentationConfig:
    """Stores source model identifiers and precision modes."""

    sam2_model_id: str
    depth_model_id: str
    perspective_fields_model_id: str
    sam2_use_amp: bool
    depth_use_amp: bool
    perspective_fields_use_amp: bool
    point_mask_padding: int
    depth_process_resolution: int = 504
    depth_process_resolution_method: str = "upper_bound_resize"
