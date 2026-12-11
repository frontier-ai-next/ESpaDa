"""Cache keys for the existing production stage records."""

from __future__ import annotations

import os
from pathlib import Path

from ..scene.store import digest_json, file_digest

_STAGE_SECTIONS = {
    "opencv_grounding": ("image_grounding", "task_recipes"),
    "masks": ("task_recipes",),
    "qualitative": ("task_recipes",),
    "scene_tasks": ("task_recipes",),
    "tagging": ("image_tagging",),
    "grounding": ("image_grounding",),
    "segmentation": ("segmentation",),
    "attributes": ("region_captioning",),
    "geometry": ("scene_geometry",),
    "general_robotics_vqa": ("vlm_inference",),
    "spatial_combined_vqa": ("vlm_inference",),
    "general_captioning": ("vlm_inference",),
    "judge": ("vlm_judge",),
}
_STAGE_ALGORITHM_VERSIONS = {
    "scene_tasks": 3,
    "opencv_grounding": 2,
    "segmentation": 2,
    "attributes": 3,
    "geometry": 2,
    "general_robotics_vqa": 3,
    "spatial_combined_vqa": 3,
    "judge": 2,
}
_CHECKPOINTS = {
    "tagging": ("RAM",),
    "grounding": ("YOLO_WORLD",),
    "segmentation": ("PERSPECTIVE_FIELDS",),
}
_VLM_STAGES = {"attributes", "general_robotics_vqa", "spatial_combined_vqa", "general_captioning", "judge"}
_OPERATIONAL = {
    "request_timeout_seconds", "max_attempts", "retry_backoff_seconds",
    "max_concurrency", "backend_max_concurrency",
}


def artifact_digests(paths) -> dict:
    entries = {}
    for path in paths:
        path = Path(path)
        files = sorted(child for child in path.rglob("*") if child.is_file()) if path.is_dir() else [path]
        if not files:
            raise OSError(f"stage output is empty: {path}")
        for child in files:
            entries[str(child)] = file_digest(child)
    return entries


def stage_configurations(root, config, data, stages) -> tuple[dict, set]:
    """Capture semantic inputs without persisting endpoint credentials."""
    signatures = {}
    volatile = set()
    policy = data.get("storage", {})
    revisions = config.get("model_revisions", {})
    revision_policy = policy.get("unversioned_vlm_cache", "reuse")
    if revision_policy not in {"reuse", "refresh"}:
        raise ValueError(f"unknown unversioned_vlm_cache policy: {revision_policy}")
    for stage in stages:
        settings = {}
        prompts = {}
        for section in _STAGE_SECTIONS.get(stage, ()):
            values = config.get(section, {}) if section == 'task_recipes' else config[section]
            for name, value in values.items():
                if name in _OPERATIONAL:
                    continue
                if name == 'prompt_paths':
                    for prompt_name, path in value.items():
                        if _prompt_used(stage, prompt_name):
                            prompts[prompt_name] = file_digest(root / path)
                elif isinstance(value, str) and value.endswith(".txt"):
                    if not _prompt_used(stage, name):
                        continue
                    prompts[name] = file_digest(root / value)
                else:
                    settings[name] = value
        if stage == "scene_tasks":
            settings["outputs"] = config["_recipe_outputs"]
        if stage == "masks":
            for key in ("sam2_model_id", "sam2_use_amp", "point_mask_padding"):
                settings[key] = config["segmentation"][key]
            settings["min_mask_pixels"] = config["segmentation"]["object_filtering"]["min_mask_pixels"]
        if stage in _VLM_STAGES:
            prefix = "ESPADA_JUDGE_VLM" if stage == "judge" else "ESPADA_VLM"
            settings["endpoints"] = digest_json({
                key: value for key, value in os.environ.items()
                if key.startswith(prefix + "_") and ("MODEL_NAME" in key or "BASE_URL" in key)
            })
            if revision_policy == "refresh" and not revisions.get(stage):
                volatile.add(stage)
        for name in _CHECKPOINTS.get(stage, ()):
            checkpoint = os.environ.get(f"ESPADA_{name}_CHECKPOINT")
            if checkpoint and Path(checkpoint).is_file():
                settings[name] = file_digest(Path(checkpoint))
        signatures[stage] = digest_json({
            "algorithm": _STAGE_ALGORITHM_VERSIONS.get(stage, 1),
            "configuration": settings,
            "prompts": prompts,
            "model_revision": revisions.get(stage),
            "artifacts": data.get("artifacts", {}),
            "layout": data.get("final_dataset", {}) if stage in {"validation", "commit"} else {},
            "shard_size": policy.get("shard_size"),
            "retain_scene_artifacts": policy.get("retain_scene_artifacts", False) if stage == "commit" else None,
        })
    return signatures, volatile


def _prompt_used(stage: str, name: str) -> bool:
    if stage == "general_captioning":
        return "caption" in name
    if stage == "general_robotics_vqa":
        return "caption" not in name and "spatial" not in name and "combined" not in name
    if stage == "spatial_combined_vqa":
        return "system" in name or "spatial" in name or "combined" in name
    return True
