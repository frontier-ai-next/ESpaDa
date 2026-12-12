"""Builds and validates per-object region captions."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import json
import os
from pathlib import Path

from ..dataset.io import read_json


@dataclass(frozen=True)
class RegionCaptioningSource:
    """Contains joined selected objects and the stage 003 scene manifest."""

    relative_scene_dir: Path
    image_relative_path: str
    segmentation_scene_dir: Path
    scene_manifest: dict[str, object]
    objects: list[dict[str, object]]


_RESPONSE_KEYS = {
    "canonical_class",
    "detailed_caption",
    "dominant_color",
    "material",
    "state",
    "hand_interaction",
    "occlusion",
    "truncation",
    "visibility",
}
_ENUM_VALUES: dict[str, set[str]] = {
    "hand_interaction": {"none", "touching", "holding"},
    "occlusion": {"none", "partial", "heavy"},
    "truncation": {"none", "partial"},
    "visibility": {"fully", "mostly", "partial", "barely"},
}
_ATTRIBUTE_KEYS = (
    "dominant_color",
    "material",
    "state",
    "hand_interaction",
    "occlusion",
    "truncation",
    "visibility",
)
_MANIFEST_PATH_KEYS = (
    "bboxes_3d_path",
    "intrinsics_path",
    "coordinate_system_path",
    "gravity_path",
)
_OBJECT_PATH_KEYS = ("point_cloud_path",)


def load_region_captioning_source(
    segmentation_path: Path,
    segmentation_root: Path,
    grounding_root: Path,
    input_filenames: dict[str, object],
    *,
    include_grounding_alternatives: bool = False,
) -> RegionCaptioningSource:
    """Loads selected objects and joins their trusted grounding boxes by ID."""

    relative_scene_dir = segmentation_path.parent.relative_to(
        segmentation_root
    )
    segmentation = read_json(segmentation_path)
    scene_manifest = read_json(
        segmentation_path.parent / str(input_filenames["scene_input"])
    )
    grounding = read_json(
        grounding_root
        / relative_scene_dir
        / str(input_filenames["bboxing"])
    )
    detections_by_id = {
        str(item["object_id"]): item
        for item in grounding["metadata"]["detections"]
    }
    suppressed = {}
    if include_grounding_alternatives:
        suppressed = {
            str(item["object_id"]): str(item["label"])
            for item in grounding["metadata"].get("inventory", [])
            if item.get("grounding_exclusion_reason") == "nms_overlap"
        }
    objects: list[dict[str, object]] = []
    for selected in segmentation["selected_objects"]:
        object_id = str(selected["object_id"])
        detection = detections_by_id[object_id]
        target = {
            "object_id": object_id,
            "detected_label": str(detection["label"]),
            "bbox_xyxy": list(detection["bbox_xyxy"]),
        }
        alternatives = {
            suppressed[ident] for ident in detection.get("possible_duplicates", [])
            if ident in suppressed
        } - {target["detected_label"]}
        if alternatives:
            target["grounding_alternative_labels"] = sorted(alternatives)
        objects.append(target)
    return RegionCaptioningSource(
        relative_scene_dir=relative_scene_dir,
        image_relative_path=str(segmentation["images"][0]),
        segmentation_scene_dir=segmentation_path.parent,
        scene_manifest=scene_manifest,
        objects=objects,
    )


def render_region_captioning_prompt(
    template: str,
    target_object: dict[str, object],
) -> str:
    """Inserts one target object's trusted metadata into the prompt."""

    metadata = json.dumps(target_object, ensure_ascii=False, indent=2)
    return template.replace("{{OBJECT_METADATA_JSON}}", metadata)


def region_caption_response_schema() -> dict[str, object]:
    """Shares required fields and visibility enums with the response parser."""

    from .structured import object_schema, TEXT

    fields = {key: {'type': ['string', 'null']} for key in _ATTRIBUTE_KEYS}
    for key, values in _ENUM_VALUES.items():
        fields[key] = {'enum': [*sorted(values), None]}
    return object_schema({'canonical_class': TEXT, 'detailed_caption': TEXT, **fields})


def parse_region_captioning_response(
    raw_response: str,
    object_id: str,
) -> dict[str, object]:
    """Parses and validates one region-captioning response."""

    value = json.loads(_without_code_fence(raw_response))
    if not isinstance(value, dict):
        raise ValueError("region-captioning response must be a JSON object")
    keys = set(value)
    if keys != _RESPONSE_KEYS:
        missing = sorted(_RESPONSE_KEYS - keys)
        extra = sorted(keys - _RESPONSE_KEYS)
        raise ValueError(
            "region-captioning response has invalid keys: "
            f"missing={missing}, extra={extra}"
        )
    parsed = dict(value)
    for key in ("canonical_class", "detailed_caption"):
        parsed[key] = _required_text(parsed[key], key)
    for key in (
        "dominant_color",
        "material",
        "state",
    ):
        parsed[key] = _nullable_text(parsed[key], key)
    for key, allowed_values in _ENUM_VALUES.items():
        parsed[key] = _nullable_enum(parsed[key], key, allowed_values)
    return {"object_id": object_id, **parsed}


def build_region_captioning_artifacts(
    source: RegionCaptioningSource,
    annotations: list[dict[str, object]],
    output_scene_dir: Path,
    *,
    preserve_grounding_labels: bool = False,
) -> dict[str, object]:
    """Builds sidecars and a rebased enriched scene manifest."""

    annotation_by_id = {
        str(item["object_id"]): item for item in annotations
    }
    object_attributes: dict[str, dict[str, object]] = {}
    region_caption_objects: dict[str, dict[str, object]] = {}
    manifest_captions: list[dict[str, object]] = []
    label_conflicts: dict[str, str] = {}
    label_refinements: dict[str, str] = {}
    if not isinstance(preserve_grounding_labels, bool):
        raise ValueError("preserve_grounding_labels must be a boolean")
    for target in source.objects:
        object_id = str(target["object_id"])
        annotation = annotation_by_id[object_id]
        if preserve_grounding_labels:
            detected = str(target["detected_label"])
            proposed = str(annotation["canonical_class"])
            supported = {
                " ".join(label.casefold().split()): label
                for label in target.get("grounding_alternative_labels", [])
            }
            detected_key = " ".join(detected.casefold().split())
            proposed_key = " ".join(proposed.casefold().split())
            if proposed_key == detected_key:
                annotation = {**annotation, "canonical_class": detected}
            elif proposed_key in supported:
                label_refinements[object_id] = supported[proposed_key]
                annotation = {**annotation, "canonical_class": supported[proposed_key]}
            else:
                label_conflicts[object_id] = proposed
                object_attributes[object_id] = {"canonical_class": detected, "attributes": {}}
                continue
        object_attributes[object_id] = {
            "canonical_class": annotation["canonical_class"],
            "attributes": {
                key: annotation[key] for key in _ATTRIBUTE_KEYS
            },
        }
        caption_record = {
            "object_id": object_id,
            "caption": annotation["detailed_caption"],
        }
        region_caption_objects[object_id] = caption_record
        manifest_captions.append(caption_record)

    manifest = _rebase_scene_manifest(
        source.scene_manifest,
        source.segmentation_scene_dir,
        output_scene_dir,
    )
    manifest["region_captions"] = manifest_captions
    return {
        "object_attributes": {
            "schema_version": "1.0",
            "images": [source.image_relative_path],
            "objects": object_attributes,
            **({"label_conflicts": label_conflicts} if label_conflicts else {}),
            **({"grounding_label_refinements": label_refinements} if label_refinements else {}),
        },
        "region_captions": {
            "schema_version": "1.0",
            "images": [source.image_relative_path],
            "objects": region_caption_objects,
        },
        "scene_input": manifest,
    }


def _rebase_scene_manifest(
    manifest: dict[str, object],
    source_scene_dir: Path,
    output_scene_dir: Path,
) -> dict[str, object]:
    """Rewrites scene artifact references for the new manifest directory."""

    rebased = deepcopy(manifest)
    for key in _MANIFEST_PATH_KEYS:
        rebased[key] = _relative_artifact_path(
            source_scene_dir / str(rebased[key]),
            output_scene_dir,
        )
    rebased_objects = []
    for value in rebased["objects"]:
        item = dict(value)
        for key in _OBJECT_PATH_KEYS:
            if key in item:
                item[key] = _relative_artifact_path(
                    source_scene_dir / str(item[key]),
                    output_scene_dir,
                )
        rebased_objects.append(item)
    rebased["objects"] = rebased_objects
    return rebased


def _relative_artifact_path(path: Path, start: Path) -> str:
    """Returns a portable relative path from a new manifest directory."""

    return Path(os.path.relpath(path, start=start)).as_posix()


def _without_code_fence(value: str) -> str:
    """Removes one optional Markdown code fence around a JSON response."""

    stripped = value.strip()
    if not stripped.startswith("```"):
        return stripped
    lines = stripped.splitlines()
    if len(lines) < 3 or lines[-1].strip() != "```":
        return stripped
    return "\n".join(lines[1:-1]).strip()


def _required_text(value: object, field: str) -> str:
    """Returns a required non-empty response string."""

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def _nullable_text(value: object, field: str) -> str | None:
    """Returns a nullable non-empty response string."""

    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string or null")
    return value.strip()


def _nullable_enum(
    value: object,
    field: str,
    allowed_values: set[str],
) -> str | None:
    """Returns a nullable response value from one fixed vocabulary."""

    if value is None:
        return None
    if not isinstance(value, str) or value not in allowed_values:
        allowed = ", ".join(sorted(allowed_values))
        raise ValueError(f"{field} must be one of {allowed} or null")
    return value
