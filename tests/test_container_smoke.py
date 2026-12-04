"""Regression checks for the public container's paired rollout acceptance criteria."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


spec = importlib.util.spec_from_file_location("container_smoke", Path(__file__).resolve().parents[1] / "docker/smoke.py")
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)


class ContainerSmokeTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.evaluation = Path(temporary.name)
        summary = {}
        for policy in ("base", "sft"):
            for suite in ("libero", "libero_plus"):
                directory = self.evaluation / policy / suite
                directory.mkdir(parents=True)
                rows = [{"task": str(i), "variant": f"{suite}-{i}", "success": False} for i in range(10)]
                (directory / "episodes.json").write_text(json.dumps(rows))
                summary[f"{policy}/{suite}"] = {"successes": 0, "episodes": 10, "success_rate": 0.0}
        (self.evaluation / "summary.json").write_text(json.dumps(summary))

    def test_completed_zero_success_smoke(self):
        self.assertEqual(len(smoke.verify_rollouts(self.evaluation)), 4)

    def test_different_perturbation_fails(self):
        path = self.evaluation / "base/libero_plus/episodes.json"
        rows = json.loads(path.read_text())
        rows[-1]["variant"] = "different"
        path.write_text(json.dumps(rows))
        with self.assertRaisesRegex(ValueError, "different tasks or variants"):
            smoke.verify_rollouts(self.evaluation)

    def test_stale_summary_fails(self):
        path = self.evaluation / "sft/libero/episodes.json"
        rows = json.loads(path.read_text())
        rows[0]["success"] = True
        path.write_text(json.dumps(rows))
        with self.assertRaisesRegex(ValueError, "Summary does not match"):
            smoke.verify_rollouts(self.evaluation)
