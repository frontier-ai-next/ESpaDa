"""Contracts for observed candidates, task scopes, and evidence."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import isfinite
from numbers import Real


class Status(str, Enum):
    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class QueryScope:
    kind: str
    object_ids: tuple[str, ...] = ()
    region: tuple[float, ...] | None = None
    complete: bool = False
    basis: str = ""

    def __post_init__(self):
        if self.kind not in {"frame", "region", "objects"}:
            raise ValueError(f"unknown scope kind: {self.kind}")
        if (self.kind == "objects") != bool(self.object_ids):
            raise ValueError("object scope requires an explicit set of targets")
        if len(set(self.object_ids)) != len(self.object_ids):
            raise ValueError("duplicate object IDs in scope")
        if (self.kind == "region") != (self.region is not None):
            raise ValueError("region scope requires a pixel rectangle")
        if self.region is not None and not valid_box(self.region):
            raise ValueError("invalid scope rectangle")
        if self.complete and not self.basis.strip():
            raise ValueError("a complete scope requires a coverage basis")

    def members(self, inventory: dict) -> list[dict]:
        objects = inventory["objects"]
        if self.kind == "objects":
            by_id = {obj["id"]: obj for obj in objects}
            unknown = set(self.object_ids) - by_id.keys()
            if unknown:
                raise ValueError(f"unknown scene object IDs: {sorted(unknown)}")
            return [by_id[ident] for ident in self.object_ids]
        if self.region is not None:
            x1, y1, x2, y2 = self.region
            if not valid_box(self.region, inventory["image_size"]):
                raise ValueError("scope rectangle extends outside the image")
            return [obj for obj in objects if obj["bbox"] is None or (
                x1 <= center(obj["bbox"])[0] < x2
                and y1 <= center(obj["bbox"])[1] < y2
            )]
        return objects


@dataclass(frozen=True)
class TaskTargets:
    scope: QueryScope
    object_ids: tuple[str, ...]
    requires: tuple[str, ...]

    def validate(self, inventory: dict) -> None:
        candidates = {obj["id"]: obj for obj in self.scope.members(inventory)}
        if not self.object_ids or len(set(self.object_ids)) != len(self.object_ids):
            raise ValueError("targets must be nonempty and distinct")
        for ident in self.object_ids:
            if ident not in candidates:
                raise ValueError(f"target outside scope: {ident}")
            lacking = set(self.requires) - set(candidates[ident]["capabilities"])
            if lacking:
                raise ValueError(f"target {ident} lacks {sorted(lacking)}")


@dataclass(frozen=True)
class Evidence:
    id: str
    object_ids: tuple[str, ...]
    predicate: str
    frame: str
    units: str
    source: str
    version: str
    basis: str
    status: Status
    value: object = None
    frame_index: int | None = None
    timestamp: float | None = None

    def __post_init__(self):
        if not all((self.id, self.object_ids, self.predicate, self.source,
                    self.version, self.basis)):
            raise ValueError("incomplete evidence")
        if len(set(self.object_ids)) != len(self.object_ids):
            raise ValueError("evidence object IDs must be distinct")
        allowed = {
            "image": {"px", "unitless"},
            "camera_relative": {"rank", "unitless"},
            "camera_opencv": {"m", "cm", "unitless"},
            "camera_centric": {"m", "cm", "unitless"},
            "gravity_aligned": {"m", "cm", "unitless"},
            "semantic": {"unitless"},
        }
        if self.units not in allowed.get(self.frame, set()):
            raise ValueError(f"invalid units {self.units} for frame {self.frame}")
        if self.frame_index is not None and self.frame_index < 0:
            raise ValueError("negative frame index")
        if self.timestamp is not None and not isfinite(self.timestamp):
            raise ValueError("nonfinite timestamp")
        Status(self.status)


def resolve(evidence: list[Evidence]) -> tuple[Status, bool]:
    """Resolve matching evidence and retain whether it explicitly conflicts."""
    statuses = {Status(item.status) for item in evidence} - {Status.UNKNOWN}
    if len(statuses) != 1:
        return Status.UNKNOWN, len(statuses) > 1
    return statuses.pop(), False


def valid_box(box, size=None) -> bool:
    if not isinstance(box, (list, tuple)) or len(box) != 4 or not all(
        isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)
        for value in box
    ):
        return False
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 and 0 <= y1 < y2):
        return False
    return size is None or (x2 <= size[0] and y2 <= size[1])


def center(box) -> tuple[float, float]:
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def localization_question(targets: list[dict], action: str) -> str:
    references = []
    for target in targets:
        x, y = center(target["bbox_2d"])
        references.append(f"{target['label']} centered near ({x:g}, {y:g})")
    if not references:
        return f"{action} the empty target list. Return an empty JSON array."
    return (
        f"{action} these targets using the listed approximate center pixels: "
        + "; ".join(references)
        + ". Return the answer in JSON."
    )


def build_inventory(
    image_size, candidates, masks: dict, points: dict, *, source: str, version: str
) -> dict:
    objects = []
    for item in candidates:
        ident = str(item["object_id"])
        box = item.get('bbox_xyxy')
        box = list(box) if valid_box(box, image_size) else None
        reasons = dict.fromkeys(item.get("failure_reasons", []))
        for key in ("grounding_exclusion_reason", "selection_exclusion_reason"):
            if item.get(key):
                reasons[item[key]] = None
        capabilities = []
        if box and item.get("grounding_exclusion_reason") in {
            None, "grounding_quota", "nms_overlap",
        }:
            capabilities.append("box")
        if masks.get(ident):
            capabilities.append("mask")
        if points.get(ident) is not None:
            capabilities.append("point")
        if item.get("valid_3d"):
            capabilities.append("relative_depth")
        objects.append({
            "id": ident,
            "label": str(item["label"]),
            "bbox": box,
            "point": points.get(ident),
            "mask": masks.get(ident),
            "capabilities": capabilities,
            "attributes": {},
            "exclusions": sorted(reasons),
            "possible_duplicates": list(item.get("possible_duplicates", [])),
            "source": {"name": source, "version": version},
            "detection_score": item.get("detection_score"),
            "observation": "partial" if box and (
                0 in box[:2] or box[2] == image_size[0] or box[3] == image_size[1]
            ) else "extent_unknown",
        })
    return {
        "schema_version": 1,
        "image_size": list(image_size),
        "coordinate_frame": "image",
        "units": "px",
        "coverage": {"status": "unknown", "basis": "detector proposals"},
        "objects": objects,
    }
