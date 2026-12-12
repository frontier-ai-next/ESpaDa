from dataclasses import replace
import unittest

from espada_pipeline.scene.inventory import (
    Evidence, QueryScope, Status, TaskTargets, build_inventory,
    localization_question, resolve,
)


class InventoryTests(unittest.TestCase):
    def test_quota_and_bad_depth_keep_candidates(self):
        items = [
            {"object_id": str(i), "label": "cup", "bbox_xyxy": [i * 10, 0, i * 10 + 5, 5]}
            for i in range(5)
        ]
        items[-1]["selection_exclusion_reason"] = "class_limit_reached"
        items[-1]["failure_reasons"] = ["insufficient_valid_depth"]
        inventory = build_inventory([50, 20], items, {"4": "mask.png"},
                                    {"4": [41, 2]}, source="detector", version="a")
        scope = QueryScope("frame")
        self.assertEqual(len(scope.members(inventory)), 5)
        self.assertFalse(scope.complete)
        TaskTargets(scope, ("4",), ("point", "mask")).validate(inventory)
        with self.assertRaisesRegex(ValueError, "relative_depth"):
            TaskTargets(scope, ("4",), ("relative_depth",)).validate(inventory)
        question = localization_question([
            {"label": item["label"], "bbox_2d": item["bbox_xyxy"]}
            for item in items[:4]
        ], "Locate")
        self.assertIn("(32.5, 2.5)", question)
        self.assertNotIn("(42.5, 2.5)", question)
        self.assertNotIn("every instance", question)

    def test_absence_unit_validation_and_conflict(self):
        fact = Evidence("f", ("a", "b"), "aabb_overlap", "camera_opencv",
                        "unitless", "geometry", "1", "axes intersect", Status.SUPPORTED)
        self.assertEqual(resolve([]), (Status.UNKNOWN, False))
        self.assertEqual(resolve([fact]), (Status.SUPPORTED, False))
        self.assertEqual(resolve([fact, replace(fact, status=Status.CONTRADICTED)]),
                         (Status.UNKNOWN, True))
        with self.assertRaisesRegex(ValueError, "invalid units"):
            replace(fact, frame="camera_relative", units="cm")
