"""Regression tests for validated external repository patches."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scripts.setup.patch_yolo_world import (
    BROKEN_REPARAMETERIZE,
    FIXED_REPARAMETERIZE,
    patch_yolo_world_source,
)


class YoloWorldPatchTest(unittest.TestCase):
    """Verifies the YOLO-World syntax repair is safe and idempotent."""

    def test_repairs_known_assignment_and_is_idempotent(self) -> None:
        """Replaces the invalid target once and accepts the repaired source."""

        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "yolo_world.py"
            path.write_text(
                "def reparameterize(self, texts):\n"
                f"{BROKEN_REPARAMETERIZE}\n",
                encoding="utf-8",
            )

            self.assertTrue(patch_yolo_world_source(path))
            self.assertFalse(patch_yolo_world_source(path))
            self.assertIn(FIXED_REPARAMETERIZE, path.read_text(encoding="utf-8"))

    def test_rejects_unknown_source(self) -> None:
        """Raises instead of guessing when the expected assignment is absent."""

        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "yolo_world.py"
            path.write_text("value = 1\n", encoding="utf-8")

            with self.assertRaises(RuntimeError):
                patch_yolo_world_source(path)
