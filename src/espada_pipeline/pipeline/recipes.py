"""Resolve requested annotations to the existing execution DAG."""

from __future__ import annotations

from dataclasses import dataclass

from .spec import STAGE_DEPENDENCIES

DEFAULT_PROFILES = {
    "full": ["legacy"],
    "2d": ["box", "point"],
    "spatial": ["spatial"],
}
OUTPUTS = {"box", "point", "mask", "spatial"}
BACKENDS = {
    "tagging": ("RAM",),
    "grounding": ("YOLO-World",),
    "opencv_grounding": ("OpenCV default people detector",),
    "segmentation": ("SAM2", "Depth Anything 3", "Perspective Fields"),
    "attributes": ("generation VLM",),
    "general_robotics_vqa": ("generation VLM",),
    "spatial_combined_vqa": ("generation VLM",),
    "general_captioning": ("generation VLM",),
    "judge": ("judge VLM",),
}


@dataclass(frozen=True)
class Recipe:
    dependencies: dict[str, tuple[str, ...]]
    outputs: tuple[str, ...]
    grounding: str = "production"

    def backends(self, stage):
        if stage == "masks":
            return ("GrabCut",) if self.grounding == "opencv_hog" else ("SAM2",)
        return BACKENDS.get(stage, ())


def resolve_recipe(config, profile, outputs=()):
    values = config.get("task_recipes", {})
    profiles = {**DEFAULT_PROFILES, **values.get("profiles", {})}
    if not outputs:
        if profile not in profiles:
            raise ValueError(f"unknown execution profile: {profile}")
        outputs = profiles[profile]
    if not isinstance(outputs, (list, tuple)) or not outputs or not all(
        isinstance(output, str) for output in outputs
    ):
        raise ValueError("execution profile must request a nonempty output list")
    if set(outputs) == {"legacy"}:
        return Recipe(STAGE_DEPENDENCIES, ("legacy",))
    unknown = set(outputs) - OUTPUTS
    if unknown:
        raise ValueError(f"unknown or incompatible task outputs: {sorted(unknown)}")
    backend = values.get("grounding_backend", "production")
    if backend == "production":
        dependencies = {"tagging": (), "grounding": ("tagging",)}
        ground = "grounding"
    elif backend == "opencv_hog":
        dependencies = {"opencv_grounding": ()}
        ground = "opencv_grounding"
    else:
        raise ValueError(f"unknown grounding backend: {backend}")
    parents = [ground]
    if {"point", "mask"} & set(outputs):
        dependencies["masks"] = (ground,)
        parents.append("masks")
    if "spatial" in outputs:
        dependencies["qualitative"] = (ground,)
        parents.append("qualitative")
    dependencies["scene_tasks"] = tuple(parents)
    return Recipe(dependencies, tuple(sorted(set(outputs))), backend)
