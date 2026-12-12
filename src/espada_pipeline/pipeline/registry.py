"""Maps configured DAG stages to production handler methods."""

from __future__ import annotations


SAMPLE_HANDLER_METHODS: dict[str, str] = {
    "tagging": "_run_tagging",
    "grounding": "_run_grounding",
    "segmentation": "_run_segmentation",
    "attributes": "_run_attributes",
    "geometry": "_run_geometry",
    "general_robotics_vqa": "_run_vqa_group",
    "spatial_combined_vqa": "_run_vqa_group",
    "general_captioning": "_run_vlm_task",
    "judge": "_run_judge",
    "validation": "_run_validation",
    "commit": "_run_commit",
}

BATCH_HANDLER_METHODS: dict[str, str] = {
    "tagging": "_run_tagging_batch",
    "grounding": "_run_grounding_batch",
    "segmentation": "_run_segmentation_batch",
    "masks": "_run_recipe_masks_batch",
}
