"""Behavioral tests for visible part grounding and image-plane occupancy."""

from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw

from espada_pipeline.cli.action import register_action, run_action
from espada_pipeline.scene.store import SceneStore
from espada_pipeline.scene.actions import (
    ActionPolicy, SceneView, export_action, localize_part, placement_regions,
)


class FixedPartGrounder:
    """Controlled backend response for orchestration and coordinate tests."""

    def __init__(self, observation="visible", bbox=(200, 200, 400, 600)):
        self.reply = {
            "observation": observation, "bbox_1000": bbox, "reason": "Controlled response",
        }

    def predict(self, crop_jpeg, query, request_label):
        with Image.open(BytesIO(crop_jpeg)) as image:
            self.input_size = image.size
        self.request_label = request_label
        return self.reply, {"backend": "test_only", "model": "none", "revision": None}


class SceneActionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.size = (120, 80)
        image_path = self.root / "frame.png"
        Image.new("RGB", self.size, "white").save(image_path)
        self.objects = [
            {"id": "surface", "label": "table", "bbox": [10, 10, 110, 75], "mask": "surface.png"},
            {"id": "one", "label": "cup", "bbox": [20, 20, 60, 60], "mask": None},
            {"id": "two", "label": "cup", "bbox": [80, 20, 100, 40], "mask": "obstacle.png"},
        ]
        self.snapshot = {
            "scene_id": "test-scene", "revision": "test-revision",
            "image": {"path": "frame.png", "sha256": sha256(image_path.read_bytes()).hexdigest()},
            "inventory": {"image_size": list(self.size), "objects": self.objects},
        }
        self.view = SceneView(self.snapshot, self.root)
        self.save_mask("surface.png", (10, 10, 109, 74))
        self.save_mask("obstacle.png", (80, 20, 99, 39))

    def save_mask(self, name, box):
        image = Image.new("1", self.size)
        ImageDraw.Draw(image).rectangle(box, fill=1)
        image.save(self.root / name)

    def test_part_bbox_maps_resized_crop_to_source(self):
        backend = FixedPartGrounder()
        result, overlay = localize_part(
            self.view, "one", "handle", backend, ActionPolicy(max_crop_side=20),
        )
        self.assertEqual(backend.input_size, (20, 20))
        self.assertEqual(backend.request_label, "action-part:test-scene:one")
        self.assertEqual(result["candidate_bbox"], [28, 28, 36, 44])
        self.assertTrue(result["candidate_checks_passed"])
        self.assertIsNone(result["part_bbox"])
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["scene_revision"], "test-revision")
        self.assertEqual(overlay.getpixel((28, 28)), (0, 255, 255))

    def test_polygon_maps_to_original_coordinates(self):
        backend = FixedPartGrounder()
        backend.reply['polygon_1000'] = [200, 200, 400, 200, 400, 600, 200, 600]
        result, overlay = localize_part(self.view, 'one', 'handle', backend)
        self.assertEqual(result["candidate_polygon"], [(28, 28), (36, 28), (36, 44), (28, 44)])
        self.assertTrue(result["candidate_checks_passed"])
        self.assertEqual(overlay.getpixel((28, 36)), (0, 255, 255))

    def test_polygon_outside_model_box_is_rejected(self):
        backend = FixedPartGrounder()
        backend.reply["polygon_1000"] = [450, 450, 700, 450, 700, 650, 450, 650]
        with self.assertRaisesRegex(ValueError, "polygon envelope differs"):
            localize_part(self.view, "one", "handle", backend)

    def test_polygon_ownership_uses_pixels_inside_polygon(self):
        self.objects[1]["mask"] = "object.png"
        mask = Image.new("1", self.size)
        ImageDraw.Draw(mask).polygon([(28, 28), (36, 28), (28, 44)], fill=1)
        mask.save(self.root / "object.png")
        backend = FixedPartGrounder()
        backend.reply["polygon_1000"] = [200, 200, 400, 200, 200, 600]
        result, _ = localize_part(self.view, "one", "handle", backend,
                                  ActionPolicy(ownership_overlap=0.8))
        self.assertTrue(result["candidate_checks_passed"])
        self.assertEqual(result["status"], "unknown")
        self.assertIsNone(result["part_bbox"])

    def test_same_class_competitor_and_mask_can_withhold_part(self):
        self.objects[2].update({"bbox": [25, 25, 44, 44], "mask": None})
        result, _ = localize_part(self.view, "one", "handle", FixedPartGrounder())
        self.assertEqual(result["status"], "unknown")
        self.assertIsNone(result["part_bbox"])
        self.assertFalse(result["candidate_checks_passed"])
        self.assertTrue(any("two" in reason for reason in result["basis"]))
        self.objects.pop()
        self.objects[1]["mask"] = "object.png"
        self.save_mask("object.png", (40, 40, 59, 59))
        result, _ = localize_part(self.view, "one", "handle", FixedPartGrounder())
        self.assertEqual(result["status"], "unknown")

    def test_crop_predictions_cannot_assert_absence_or_visibility(self):
        for observation in ("not_visible", "absent", "uncertain"):
            with self.subTest(observation=observation):
                result, _ = localize_part(
                    self.view, "one", "handle", FixedPartGrounder(observation, None),
                )
                self.assertEqual(result["status"], "unknown")
                self.assertEqual(result["observation"], observation)
                self.assertIsNone(result["part_bbox"])
        with self.assertRaisesRegex(ValueError, "outside coordinate bounds"):
            localize_part(self.view, "one", "handle", FixedPartGrounder(bbox=(10, 20, 1010, 500)))
        with self.assertRaisesRegex(ValueError, "absent from the saved scene"):
            localize_part(self.view, "missing", "handle", FixedPartGrounder())

    def test_subpixel_region_does_not_ground_a_visible_part(self):
        result, _ = localize_part(
            self.view, "one", "handle", FixedPartGrounder(bbox=(0, 0, 0.9, 0.9)),
        )
        self.assertEqual(result["status"], "unknown")
        self.assertIsNone(result["part_bbox"])
        self.assertIn("pixel", result["basis"][1])

    def test_whole_crop_does_not_localize_a_part(self):
        result, _ = localize_part(
            self.view, "one", "handle", FixedPartGrounder(bbox=(0, 0, 1000, 1000)),
        )
        self.assertEqual(result["status"], "unknown")
        self.assertIsNone(result["part_bbox"])
        self.assertIn("isolate", result["basis"][1])

    def test_multi_anchor_placement_and_footprint_bounds(self):
        result, _, regions = placement_regions(
            self.view, "surface", [("left of", "two"), ("below", "one")],
            footprint_px=(5, 5),
        )
        allowed = regions["candidates"]
        self.assertTrue(allowed[60, 75])
        self.assertTrue(allowed[72, 12])
        self.assertFalse(allowed[73, 12])
        self.assertFalse(allowed[65, 80])
        self.assertFalse(allowed[59, 76])
        self.assertEqual(result["status"], "supported")
        self.assertTrue(result["applicability"]["footprint_checked"])
        np.testing.assert_array_equal(
            sum(mask.astype(int) for mask in regions.values()), np.ones((80, 120))
        )

    def test_footprint_visibly_blocked_and_unknown_near_obstacles(self):
        result, _, regions = placement_regions(
            self.view, "surface", [("near", "two")], footprint_px=(5, 5),
        )
        self.assertTrue(regions["uncertain"][30, 60])
        self.assertTrue(regions["excluded"][30, 78])
        self.assertTrue(regions["candidates"][30, 75])
        self.save_mask("obstacle.png", (10, 10, 109, 74))
        result, _, regions = placement_regions(self.view, "surface", [("near", "two")])
        self.assertFalse(regions["candidates"].any())
        self.assertFalse(regions["uncertain"].any())
        self.assertEqual(result["status"], "contradicted")

    def test_missing_scale_and_missing_surface_mask(self):
        result, _, regions = placement_regions(
            self.view, "surface", [("right of", "one")], size_mm=(25, 40),
        )
        self.assertTrue(regions["candidates"].any())
        self.assertIsNone(result["applicability"]["footprint_px"])
        self.assertFalse(result["applicability"]["physical_fit_verified"])
        scaled, _, _ = placement_regions(
            self.view, "surface", [("right of", "one")], size_mm=(25, 40), mm_per_pixel=2,
        )
        self.assertEqual(scaled["applicability"]["footprint_px"], [13, 20])
        self.objects[0]["mask"] = None
        result, _, regions = placement_regions(self.view, "surface", [("right of", "one")])
        self.assertFalse(regions["candidates"].any())
        self.assertTrue(regions["uncertain"].any())
        self.assertEqual(result["status"], "unknown")

    def test_action_cli_exports_revision_overlay_and_region_masks(self):
        parser = argparse.ArgumentParser()
        register_action(parser.add_subparsers(dest="command", required=True))
        snapshot_path = SceneStore(self.root).publish(
            self.snapshot['scene_id'], self.view.image_path, self.snapshot['inventory'], self.root,
        )
        output = self.root / "placement"
        args = parser.parse_args([
            "action", "placement", str(snapshot_path), "--surface", "surface",
            "--relative", "right of", "one", "--output", str(output),
        ])
        self.assertEqual(run_action(args), 0)
        record = json.loads((output / "action.json").read_text(encoding="utf-8"))
        self.assertEqual(record["scene_revision"], snapshot_path.stem)
        self.assertTrue((output / record["overlay"]).is_file())
        for data in record["regions"].values():
            with Image.open(output / data["mask"]) as mask:
                self.assertEqual(mask.size, self.size)
                self.assertEqual(np.count_nonzero(np.asarray(mask)), data["pixels"])
        with self.assertRaises(FileExistsError):
            export_action(output, record, self.view.image())
        self.assertTrue((output / "action.json").is_file())

    def test_source_change_rejects_stale_scene(self):
        Image.new("RGB", self.size, "green").save(self.view.image_path)
        with self.assertRaisesRegex(ValueError, "source content"):
            self.view.image()


if __name__ == "__main__":
    unittest.main()
