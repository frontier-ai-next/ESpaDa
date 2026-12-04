"""Segmentation, metric lifting, and artifact generation."""

from .config import SegmentationConfig
from .core import (
    Da3Lifter,
    PerspectiveFieldsEstimator,
    Sam2Segmenter,
    _mask_inner_point,
    _run_da3_unary_per_sample,
    add_mask_padding,
    lift_grounding_record,
    lift_grounding_records,
    remove_padding_from_point,
    save_segmentation_artifacts,
)


__all__ = [
    "Da3Lifter",
    "PerspectiveFieldsEstimator",
    "Sam2Segmenter",
    "SegmentationConfig",
    "_mask_inner_point",
    "_run_da3_unary_per_sample",
    "add_mask_padding",
    "lift_grounding_record",
    "lift_grounding_records",
    "remove_padding_from_point",
    "save_segmentation_artifacts",
]
