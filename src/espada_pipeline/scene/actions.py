"""Ground functional parts and constrain candidate placements in image coordinates."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image, ImageDraw

from ..annotations.vlm_client import VlmClient
from ..pipeline.storage import AtomicDirectory, atomic_write_json


RELATIONS = ("left of", "right of", "above", "below", "near")


@dataclass(frozen=True)
class ActionPolicy:
    max_crop_side: int = 768
    jpeg_quality: int = 94
    ownership_overlap: float = 0.5
    max_part_area_fraction: float = 0.95
    near_distance_px: float = 64.0

    def __post_init__(self) -> None:
        if type(self.max_crop_side) is not int or self.max_crop_side < 1:
            raise ValueError("max_crop_side must be a positive integer")
        if type(self.jpeg_quality) is not int or not 1 <= self.jpeg_quality <= 100:
            raise ValueError("jpeg_quality must be an integer in [1, 100]")
        if not 0 < self.ownership_overlap <= 1:
            raise ValueError("ownership_overlap must be in (0, 1]")
        if not 0 < self.max_part_area_fraction <= 1:
            raise ValueError('max_part_area_fraction must be in (0, 1]')
        if not math.isfinite(self.near_distance_px) or self.near_distance_px <= 0:
            raise ValueError("near_distance_px must be finite and positive")


@dataclass(frozen=True)
class SceneView:
    """The original pixels and object inventory of one saved revision."""

    snapshot: dict
    root: Path

    @property
    def image_path(self) -> Path:
        return (self.root / self.snapshot["image"]["path"]).resolve()

    def image(self) -> Image.Image:
        source_bytes = self.image_path.read_bytes()
        expected = self.snapshot["image"]["sha256"]
        if hashlib.sha256(source_bytes).hexdigest() != expected:
            raise ValueError(f"source content does not match the saved revision: {self.image_path}")
        with Image.open(BytesIO(source_bytes)) as source:
            image = source.convert("RGB")
        expected_size = tuple(self.snapshot["inventory"]["image_size"])
        if image.size != expected_size:
            raise ValueError(f"image size {image.size} differs from scene size {expected_size}")
        return image

    @property
    def objects(self) -> dict[str, dict]:
        objects = self.snapshot["inventory"]["objects"]
        indexed = {item["id"]: item for item in objects}
        if len(indexed) != len(objects):
            raise ValueError("scene inventory has duplicate object IDs")
        return indexed

    def mask(self, obj: dict, size: tuple[int, int]) -> np.ndarray | None:
        ref = obj.get("mask")
        if not ref:
            return None
        payload = (self.root / ref).read_bytes()
        expected = obj.get('mask_sha256')
        if expected is not None and hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(f'object {obj["id"]!r} mask hash differs from the saved revision')
        with Image.open(BytesIO(payload)) as image:
            if image.size != size:
                raise ValueError(f"mask for {obj['id']} differs from the original image size")
            return np.asarray(image.convert("L")) > 0

    def result(self, kind: str) -> dict:
        return {
            "schema_version": 1,
            "kind": kind,
            "scene_id": self.snapshot["scene_id"],
            "scene_revision": self.snapshot["revision"],
            "source_image_sha256": self.snapshot["image"]["sha256"],
            "coordinate_system": "original_image_xy",
            "units": "px",
        }


class PartGrounder(Protocol):
    def predict(self, crop_jpeg: bytes, query: str, request_label: str) -> tuple[dict, dict]:
        """Return a structured visual observation and backend provenance."""


@dataclass(frozen=True)
class VlmPartGrounder:
    """Use the pipeline's existing multimodal client for crop grounding."""

    client: VlmClient
    prompt_template: str
    revision: str | None = None

    def __post_init__(self) -> None:
        if len(self.client.config.model_names) != 1:
            raise ValueError("action grounding requires exactly one model for provenance")

    def predict(self, crop_jpeg: bytes, query: str, request_label: str) -> tuple[dict, dict]:
        prompt = self.prompt_template.replace("{query}", json.dumps(query, ensure_ascii=False))
        reply = self.client.complete(
            None, prompt, crop_jpeg, request_label, json_object_on_truncation=True
        ).strip()
        if reply.startswith("```json\n") and reply.endswith("\n```"):
            reply = reply[8:-4]
        return json.loads(reply), {
            "backend": "vlm",
            "model": self.client.config.model_names[0],
            "revision": self.revision,
            "prompt_sha256": hashlib.sha256(self.prompt_template.encode()).hexdigest(),
        }


def _box(value: object, size: tuple[int, int], description: str) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != 4 or any(
        type(item) not in (int, float) or not math.isfinite(item) for item in value
    ):
        raise ValueError(f"{description} must contain four finite xyxy coordinates")
    x0, y0, x1, y1 = value
    width, height = size
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError(f"{description} is outside coordinate bounds {size}: {value}")
    return tuple(value)


def _pixel_box(box: tuple[float, ...]) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = box
    return math.floor(x0), math.floor(y0), math.ceil(x1), math.ceil(y1)


def _object(objects: dict[str, dict], object_id: str) -> dict:
    try:
        return objects[object_id]
    except KeyError:
        raise ValueError(f"object ID {object_id!r} is absent from the saved scene") from None


def localize_part(
    scene: SceneView,
    object_id: str,
    query: str,
    backend: PartGrounder,
    policy: ActionPolicy = ActionPolicy(),
) -> tuple[dict, Image.Image]:
    """Propose a region while treating backend observations as unreviewed."""
    if not query.strip():
        raise ValueError("part query must be nonempty")
    image = scene.image()
    objects = scene.objects
    obj = _object(objects, object_id)
    parent = _pixel_box(_box(obj.get("bbox"), image.size, f"bbox for {object_id!r}"))
    crop = image.crop(parent)
    crop.thumbnail((policy.max_crop_side,) * 2, Image.Resampling.LANCZOS)
    encoded = BytesIO()
    media_format = getattr(backend, 'crop_format', 'JPEG')
    crop.save(encoded, media_format, **({'quality': policy.jpeg_quality} if media_format == 'JPEG' else {}))
    request_label = f"action-part:{scene.snapshot['scene_id']}:{object_id}"
    reply, source = backend.predict(encoded.getvalue(), query, request_label)
    if not isinstance(reply, dict):
        raise ValueError("part grounder must return a JSON object")
    observation = reply.get("observation")
    if observation not in ("visible", "not_visible", "absent", "uncertain"):
        raise ValueError(f"invalid part observation: {observation!r}")
    reason = reply.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("part observation must include a visual reason")
    result = {
        **scene.result("functional_part"),
        "object_id": object_id,
        "query": query,
        "source": source,
        "basis": [reason],
        "observation": observation,
        "status": "unknown",
        "part_bbox": None,
        "verification": "unreviewed_backend_output",
        "crop_xyxy": list(parent),
        "crop_input_size": list(crop.size),
        "scope": "visible_appearance_of_selected_instance",
    }
    overlay = image.copy()
    draw = ImageDraw.Draw(overlay)
    draw.rectangle((parent[0], parent[1], parent[2] - 1, parent[3] - 1), outline="gold", width=2)
    if observation == "visible":
        normalized = _box(reply.get("bbox_1000"), (1000, 1000), "model part bbox")
        size = (parent[2] - parent[0], parent[3] - parent[1])
        part = tuple(
            parent[axis % 2] + value * size[axis % 2] / 1000
            for axis, value in enumerate(normalized)
        )
        x0, y0, x1, y1 = _pixel_box(part)
        result["candidate_bbox"] = list(part)
        region = np.ones((y1 - y0, x1 - x0), dtype=bool)
        vertices = _candidate_polygon(reply.get("polygon_1000"), normalized, parent)
        if vertices is not None:
            raster = Image.new("1", (x1 - x0, y1 - y0))
            ImageDraw.Draw(raster).polygon([(x - x0, y - y0) for x, y in vertices], fill=1)
            region = np.asarray(raster, dtype=bool)
            result["candidate_polygon"] = vertices
        area = np.count_nonzero(region)
        if not area:
            raise ValueError("model region covers no original-image pixels")
        checks = []
        if part[2] - part[0] < 1 or part[3] - part[1] < 1:
            checks.append("Predicted region is smaller than one original-image pixel.")
        if (part[2] - part[0]) * (part[3] - part[1]) > policy.max_part_area_fraction * size[0] * size[1]:
            checks.append("Predicted region covers too much of the crop to isolate the part.")
        if (parent_mask := scene.mask(obj, image.size)) is not None:
            if np.count_nonzero(region & parent_mask[y0:y1, x0:x1]) / area < policy.ownership_overlap:
                checks.append("Predicted region has insufficient support from the selected mask.")
        for candidate in objects.values():
            if candidate["id"] == object_id or candidate.get("label") != obj.get("label"):
                continue
            other_mask = scene.mask(candidate, image.size)
            if other_mask is not None:
                overlap = np.count_nonzero(region & other_mask[y0:y1, x0:x1])
            elif candidate.get("bbox") is not None:
                left, top, right, bottom = _box(candidate["bbox"], image.size, "competing bbox")
                ys, xs = np.ogrid[y0:y1, x0:x1]
                overlap = np.count_nonzero(region & (left <= xs) & (xs < right) & (top <= ys) & (ys < bottom))
            else:
                continue
            if overlap / area >= policy.ownership_overlap:
                checks.append(f"Competing instance {candidate['id']!r} overlaps the predicted part.")
        result["candidate_checks_passed"] = not checks
        result["basis"].extend(checks)
        color = "orange" if checks else "cyan"
        if vertices is not None:
            draw.polygon(vertices, outline=color, width=2)
        else:
            draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline=color, width=2)
    elif reply.get("bbox_1000") is not None or reply.get("polygon_1000") is not None:
        raise ValueError("only a visible observation may contain a region")
    draw.text((parent[0], max(0, parent[1] - 12)), "Unreviewed part", fill="gold", stroke_width=1, stroke_fill="black")
    return result, overlay


def _candidate_polygon(
    values: object, box: tuple[float, ...], parent: tuple[int, ...],
) -> list[tuple[float, float]] | None:
    if values is None:
        return None
    if not isinstance(values, (list, tuple)) or len(values) < 6 or len(values) % 2 or any(
        type(value) not in (int, float) or not 0 <= value <= 1000
        for value in values
    ):
        raise ValueError("invalid normalized polygon")
    xs, ys = values[::2], values[1::2]
    envelope = (min(xs), min(ys), max(xs), max(ys))
    if any(not math.isclose(edge, expected, abs_tol=1e-6) for edge, expected in zip(envelope, box)):
        raise ValueError("model polygon envelope differs from the model bbox")
    vertices = list(zip(xs, ys))
    double_area = sum(x * next_y - y * next_x for (x, y), (next_x, next_y) in
                      zip(vertices, vertices[1:] + vertices[:1]))
    if not double_area:
        raise ValueError("model polygon encloses no area")
    left, top, right, bottom = parent
    return [(left + x * (right - left) / 1000, top + y * (bottom - top) / 1000) for x, y in vertices]


def _fits(region: np.ndarray, footprint: tuple[int, int]) -> np.ndarray:
    """Test full-footprint containment with a summed-area table."""
    width, height = footprint
    image_height, image_width = region.shape
    if width > image_width or height > image_height:
        return np.zeros_like(region)
    left, top = width // 2, height // 2
    padded = np.pad(region, ((top + 1, height - top - 1), (left + 1, width - left - 1)))
    integral = padded.cumsum(axis=0).cumsum(axis=1)
    count = integral[height:, width:] - integral[:-height, width:] - integral[height:, :-width] + integral[:-height, :-width]
    return count == width * height


def placement_regions(
    scene: SceneView,
    surface_id: str,
    constraints: list[tuple[str, str]],
    *,
    footprint_px: tuple[int, int] | None = None,
    size_mm: tuple[float, float] | None = None,
    mm_per_pixel: float | None = None,
    policy: ActionPolicy = ActionPolicy(),
) -> tuple[dict, Image.Image, dict[str, np.ndarray]]:
    """Find image-plane centers satisfying the selected support and anchor constraints."""
    if not constraints or any(relation not in RELATIONS for relation, _ in constraints):
        raise ValueError(f"at least one supported anchor constraint is required: {RELATIONS}")
    if footprint_px is not None and (
        len(footprint_px) != 2 or any(type(value) is not int or value < 1 for value in footprint_px)
    ):
        raise ValueError("footprint_px must be two positive integers")
    if size_mm is not None and (
        len(size_mm) != 2 or any(not math.isfinite(value) or value <= 0 for value in size_mm)
    ):
        raise ValueError("size_mm must be two finite positive dimensions")
    if mm_per_pixel is not None and (
        size_mm is None or not math.isfinite(mm_per_pixel) or mm_per_pixel <= 0
    ):
        raise ValueError("mm_per_pixel requires size_mm and a finite positive scale")
    if footprint_px is not None and size_mm is not None:
        raise ValueError("supply footprint_px or size_mm")
    if mm_per_pixel is not None:
        projected = [value / mm_per_pixel for value in size_mm]
        if any(not math.isfinite(value) for value in projected):
            raise ValueError('the metric footprint exceeds finite image coordinates')
        footprint_px = tuple(math.ceil(value) for value in projected)
    footprint = footprint_px or (1, 1)

    image = scene.image()
    width, height = image.size
    objects = scene.objects
    surface = _object(objects, surface_id)
    y, x = np.ogrid[:height, :width]
    supported = scene.mask(surface, image.size)
    has_surface_mask = supported is not None and bool(supported.any())
    if not has_surface_mask:
        left, top, right, bottom = _box(surface.get("bbox"), image.size, "support surface bbox")
        supported = (left <= x) & (x < right) & (top <= y) & (y < bottom)
    visible_obstacles = np.zeros_like(supported)
    possible_obstacles = np.zeros_like(supported)
    mask_ids, bbox_ids, unlocalized_ids = [], [], []
    for object_id, obj in objects.items():
        if object_id == surface_id:
            continue
        if (mask := scene.mask(obj, image.size)) is not None and mask.any():
            visible_obstacles |= mask
            mask_ids.append(object_id)
        elif obj.get("bbox") is not None:
            left, top, right, bottom = _box(obj["bbox"], image.size, f"bbox for {object_id!r}")
            possible_obstacles |= (left <= x) & (x < right) & (top <= y) & (y < bottom)
            bbox_ids.append(object_id)
        else:
            unlocalized_ids.append(object_id)
    if unlocalized_ids:
        possible_obstacles |= supported

    eligible = supported.copy()
    for relation, anchor_id in constraints:
        if anchor_id == surface_id:
            raise ValueError("the anchor must be distinct from the support surface")
        anchor = _object(objects, anchor_id)
        left, top, right, bottom = _box(anchor.get("bbox"), image.size, f"anchor {anchor_id!r} bbox")
        if relation == "near":
            dx = np.maximum(0, np.maximum(left - x, x - right))
            dy = np.maximum(0, np.maximum(top - y, y - bottom))
            eligible &= dx ** 2 + dy ** 2 <= policy.near_distance_px ** 2
        else:
            eligible &= {
                "left of": x < left,
                "right of": x >= right,
                "above": y < top,
                "below": y >= bottom,
            }[relation]
    feasible = eligible & _fits(supported & ~visible_obstacles, footprint)
    candidates = feasible & _fits(~possible_obstacles, footprint) if has_surface_mask else np.zeros_like(feasible)
    uncertain = feasible & ~candidates
    excluded = ~feasible

    overlay_rgb = np.asarray(image).copy()
    for area, color in ((candidates, (40, 242, 110)), (uncertain, (255, 190, 25)), (excluded & supported, (232, 60, 65))):
        overlay_rgb[area] = (overlay_rgb[area].astype(np.uint16) + color) // 2
    result = {
        **scene.result("placement_region"),
        "surface_id": surface_id,
        "constraints": [{"relation": relation, "anchor_id": anchor_id} for relation, anchor_id in constraints],
        "status": "supported" if candidates.any() else "unknown" if uncertain.any() or not has_surface_mask else "contradicted",
        "scope": "visual_candidate_centers",
        "source": {"backend": "image_plane_occupancy", "revision": "1"},
        "basis": {
            "surface": "mask" if has_surface_mask else "bbox",
            "obstacle_masks": sorted(mask_ids),
            "obstacle_boxes": sorted(bbox_ids),
            "unlocalized_obstacles": sorted(unlocalized_ids),
            "near_distance_px": policy.near_distance_px,
        },
        "applicability": {
            "size_mm": size_mm,
            "footprint_px": list(footprint) if footprint_px is not None else None,
            "mm_per_pixel": mm_per_pixel,
            "footprint_checked": footprint_px is not None,
            "physical_fit_verified": False,
        },
    }
    return result, Image.fromarray(overlay_rgb), {
        "candidates": candidates, "uncertain": uncertain, "excluded": excluded,
    }


def export_action(
    output_dir: Path,
    result: dict,
    overlay: Image.Image,
    masks: dict[str, np.ndarray] | None = None,
) -> Path:
    """Publish one action result and its overlays as a complete directory."""
    with AtomicDirectory(output_dir) as temporary:
        overlay.save(temporary / "overlay.png")
        regions = {}
        for name, mask in (masks or {}).items():
            filename = f"{name}.png"
            Image.fromarray(mask).convert("L").save(temporary / filename)
            regions[name] = {"mask": filename, "pixels": int(mask.sum())}
        atomic_write_json(temporary / "action.json", {**result, "overlay": "overlay.png", "regions": regions})
    return output_dir / "action.json"
