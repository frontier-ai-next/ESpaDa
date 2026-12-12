"""Bounded review suggestions for image-plane objects and relations."""

from __future__ import annotations

from .store import load_snapshot
from ..pipeline.storage import atomic_write_json


def refine(snapshot, object_id, policy, output, *, anchor=None, predicate=None):
    """Check one relation or rerun a local detector on one crop."""
    from ..perception.recipe_2d import opencv_proposals, qualitative_facts

    scene = load_snapshot(snapshot)
    inventory = scene["inventory"]
    by_id = {obj["id"]: obj for obj in inventory["objects"]}
    if object_id not in by_id:
        raise ValueError(f"unknown review object: {object_id}")
    report = {
        "scene_id": scene["scene_id"], "revision": scene["revision"],
        "object_id": object_id, "status": "needs_review",
    }
    if anchor is not None:
        if anchor not in by_id or anchor == object_id or not predicate:
            raise ValueError("relation refinement needs a distinct anchor and predicate")
        working = {**inventory, "objects": [by_id[object_id], by_id[anchor]]}
        report["evidence"] = [fact for fact in qualitative_facts(
            working, float(policy["margin_px"]),
        ) if fact["object_ids"] == (object_id, anchor) and fact["predicate"] == predicate]
        report.update({"anchor": anchor, "predicate": predicate})
    else:
        from PIL import Image

        original = by_id[object_id]
        if original["bbox"] is None:
            raise ValueError("object has no pixel region to refine")
        padding, limit = int(policy["padding_px"]), int(policy["max_proposals"])
        if padding < 0 or limit <= 0:
            raise ValueError("refinement padding and proposal limit are invalid")
        with Image.open(snapshot.parent / scene["image"]["path"]) as source:
            x1, y1, x2, y2 = original["bbox"]
            left, top = max(0, int(x1) - padding), max(0, int(y1) - padding)
            right, bottom = min(source.width, int(x2) + padding + 1), min(
                source.height, int(y2) + padding + 1,
            )
            image = source.crop((left, top, right, bottom)).convert("RGB")
        candidates = sorted(
            opencv_proposals(image, policy["opencv_hog"]),
            key=lambda item: -item["detection_score"],
        )[:limit]
        for item in candidates:
            a, b, c, d = item["bbox_xyxy"]
            item["bbox_xyxy"] = [a+left, b+top, c+left, d+top]
        report.update({"crop": [left, top, right, bottom], "proposals": candidates,
                       "backend": "OpenCV default people detector"})
    atomic_write_json(output, report, normalize=False)
    return report
