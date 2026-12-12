
import unittest
from itertools import product

import numpy as np

from spatial_relations_engine import make_relations


class RelativeDepthTest(unittest.TestCase):
    def test_relative_depth_keeps_direction_without_metric_evidence(self):
        points = np.array(list(product(np.linspace(0, 0.3, 5), repeat=3)))
        clouds = {"a": points, "b": points + [1.4, 0.0, 0.0]}
        boxes = {
            name: {"min_xyz": cloud.min(axis=0).tolist(), "max_xyz": cloud.max(axis=0).tolist()}
            for name, cloud in clouds.items()
        }

        def relations(units):
            return make_relations(clouds, {"units": units}, boxes, np.array([0.0, 0.0, -1.0]))

        metric = relations("meters")
        self.assertAlmostEqual(metric["pairs"][0]["metrics"]["center_distance"]["raw_m"], 1.4)

        relative = relations("relative")
        self.assertTrue(all(
            frame["units"] == "relative" for frame in relative["coordinate_frames"].values()
        ))
        pair = relative["pairs"][0]
        self.assertEqual(pair["metrics"], {})
        direction, = [item for item in pair["relations"] if item["type"] == "left_of"]
        self.assertNotIn("value", direction)
        self.assertAlmostEqual(direction["evidence"]["center_offset_relative"], -1.4)
        self.assertFalse(any(
            item["type"] in {"on", "supports", "touching", "near", "far"} for item in pair["relations"]
        ))
