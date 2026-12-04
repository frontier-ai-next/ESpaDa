"""Tests CLI project discovery independently of agent instructions."""

from __future__ import annotations

import io
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from espada_pipeline.cli import main
from espada_pipeline.cli.app import _project_root

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ProjectRootTest(unittest.TestCase):
    """Verifies project metadata identifies the runtime project root."""

    def test_dry_run_without_agent_instructions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / "src/espada_pipeline").mkdir(parents=True)
            (root / "configs").mkdir()
            shutil.copyfile(PROJECT_ROOT / "pyproject.toml", root / "pyproject.toml")
            for filename in ("pipeline.json", "data.json"):
                shutil.copyfile(
                    PROJECT_ROOT / "configs" / filename,
                    root / "configs" / filename,
                )
            output = io.StringIO()
            with redirect_stdout(output):
                status = main([
                    "run", "--dry-run",
                    "--config", str(root / "configs/pipeline.json"),
                    "--data-config", str(root / "configs/data.json"),
                ])
            self.assertEqual(status, 0)
            self.assertIn(f"images_root: {root / 'images'}", output.getvalue())

    def test_agent_instructions_do_not_identify_project(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "src/espada_pipeline").mkdir(parents=True)
            (root / "AGENTS.md").write_text("Instructions", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "could not locate"):
                _project_root(root / "configs/pipeline.json")

    def test_project_metadata_requires_pipeline_sources(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "pyproject.toml").write_text("", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "could not locate"):
                _project_root(root / "configs/pipeline.json")


if __name__ == "__main__":
    unittest.main()
