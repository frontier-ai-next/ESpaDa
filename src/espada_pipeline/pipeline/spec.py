"""Defines the production DAG and partial-regeneration scopes."""

from __future__ import annotations


STAGE_DEPENDENCIES: dict[str, tuple[str, ...]] = {
    "tagging": (),
    "grounding": ("tagging",),
    "segmentation": ("grounding",),
    "attributes": ("segmentation",),
    "geometry": ("attributes",),
    "general_robotics_vqa": ("geometry",),
    "spatial_combined_vqa": ("geometry",),
    "general_captioning": (),
    "judge": (
        "general_robotics_vqa",
        "spatial_combined_vqa",
        "general_captioning",
    ),
    "validation": ("judge",),
    "commit": ("validation",),
}


REGENERATION_SCOPES: dict[str, str] = {
    "frame": "tagging",
    "perception": "tagging",
    "geometry": "segmentation",
    "attributes": "attributes",
    "general_vqa": "general_robotics_vqa",
    "robotics_vqa": "general_robotics_vqa",
    "spatial_vqa": "spatial_combined_vqa",
    "combined_vqa": "spatial_combined_vqa",
}
