"""Lightweight image-only perception for narrowly scoped task recipes."""

from __future__ import annotations

from dataclasses import asdict
from itertools import permutations
from math import isfinite
from pathlib import Path

from ..scene.inventory import Evidence, Status, build_inventory, center
from ..scene.store import digest_json


def opencv_proposals(image, settings):
    """Run the OpenCV pretrained pedestrian detector on original pixels."""
    import cv2
    import numpy as np

    pixels = np.asarray(image)
    if pixels.shape[0] < 128 or pixels.shape[1] < 64:
        return []
    descriptor = cv2.HOGDescriptor()
    descriptor.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    boxes, scores = descriptor.detectMultiScale(
        pixels, hitThreshold=float(settings["hit_threshold"]),
        winStride=(8, 8), padding=(8, 8), scale=float(settings["scale"]),
    )
    return [
        {"label": "person", "bbox_xyxy": [int(x), int(y), int(x+w), int(y+h)],
         "detection_score": float(score)}
        for (x, y, w, h), score in zip(boxes, scores)
    ]


def grabcut_masks(image, boxes, iterations):
    import cv2
    import numpy as np

    pixels = np.asarray(image)
    height, width = pixels.shape[:2]
    for box in boxes:
        x1, y1, x2, y2 = (int(value) for value in box)
        x1, y1 = max(1, x1), max(1, y1)
        x2, y2 = min(width-1, x2), min(height-1, y2)
        mask = np.zeros((height, width), dtype=np.uint8)
        if x1 >= x2 or y1 >= y2:
            yield mask.astype(bool)
            continue
        cv2.grabCut(
            pixels, mask, (x1, y1, x2-x1, y2-y1),
            np.zeros((1, 65), dtype=np.float64), np.zeros((1, 65), dtype=np.float64),
            iterations, cv2.GC_INIT_WITH_RECT,
        )
        yield (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)


def save_image_inventory(root: Path, grounding, masks, padding, source, version, minimum_pixels):
    from PIL import Image

    from .pointing import mask_inner_point

    candidates = grounding["metadata"]["inventory"]
    observed = grounding["metadata"]["detections"]
    mask_refs, points = {}, {}
    root.mkdir(parents=True, exist_ok=True)
    for index, (candidate, mask) in enumerate(zip(observed, masks)):
        if mask.sum() < minimum_pixels:
            continue
        point = mask_inner_point(mask, pad=padding)
        if point is None:
            continue
        path = root / f"mask-{index:04d}.png"
        Image.fromarray(mask).save(path)
        ident = candidate["object_id"]
        mask_refs[ident] = path.name
        points[ident] = list(point)
    return build_inventory(
        grounding["metadata"]["image_size"], candidates, mask_refs, points,
        source=source, version=version,
    )


def qualitative_facts(inventory, margin):
    """Record image-plane left/right/above/below relations with explicit opposites."""
    if not isfinite(margin) or margin <= 0:
        raise ValueError("qualitative margin must be positive pixels")
    facts = []
    objects = [obj for obj in inventory["objects"] if "box" in obj["capabilities"]
               and not obj["possible_duplicates"]]
    for source, target in permutations(objects, 2):
        sx, sy = center(source["bbox"])
        tx, ty = center(target["bbox"])
        for axis, delta, negative, positive in (
            ("x", tx-sx, "left_of", "right_of"),
            ("y", ty-sy, "above", "below"),
        ):
            if abs(delta) < margin:
                continue
            true, false = (negative, positive) if delta > 0 else (positive, negative)
            ids = (source["id"], target["id"])
            for predicate, status in ((true, Status.SUPPORTED), (false, Status.CONTRADICTED)):
                fact = Evidence(
                    digest_json([ids, predicate, delta, margin]), ids, predicate,
                    "image", "unitless", "image_box_centers", "1",
                    f"{axis} center delta {delta:g} px; threshold {margin:g} px", status,
                )
                facts.append(asdict(fact))
    return facts
