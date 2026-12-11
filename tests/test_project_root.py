"""Tests CLI project discovery independently of agent instructions."""

from __future__ import annotations

import io
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout
from pathlib import Path

from espada_pipeline.cli import main
from espada_pipeline.cli.app import _project_root
from espada_pipeline.configuration.loader import load_environment_file, required_environment_path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class EnvironmentFileTest(unittest.TestCase):
    def test_reads_windows_utf8_bom_and_keeps_shell_overrides(self):
        with tempfile.TemporaryDirectory() as work, patch.dict(os.environ, {}, clear=True):
            path = Path(work) / "pipeline.env"
            path.write_text(
                'ESPADA_VLM_BASE_URL="http://127.0.0.1:18500/v1"\n'
                'export ESPADA_RAM_ROOT="C:/Model cache/recognize-anything"\n',
                encoding="utf-8-sig",
            )
            os.environ["ESPADA_RAM_ROOT"] = "D:/existing/models"
            load_environment_file(path)
            self.assertEqual(os.environ["ESPADA_VLM_BASE_URL"], "http://127.0.0.1:18500/v1")
            self.assertEqual(os.environ["ESPADA_RAM_ROOT"], "D:/existing/models")

    def test_invalid_assignment_does_not_expose_values_or_partially_load(self):
        with tempfile.TemporaryDirectory() as work, patch.dict(os.environ, {}, clear=True):
            path = Path(work) / "pipeline.env"
            for bad in ('ESPADA_VLM_API_KEY="test-value', 'ESPADA_VLM_API_KEY=test-value trailing'):
                with self.subTest(bad=bad):
                    path.write_text("ESPADA_RAM_ROOT=valid\n" + bad)
                    with self.assertRaisesRegex(ValueError, r"pipeline.env:2:") as captured:
                        load_environment_file(path)
                    self.assertNotIn("test-value", str(captured.exception))
                    self.assertNotIn("ESPADA_RAM_ROOT", os.environ)


    def test_required_model_path_fails_before_backend_initialization(self):
        with tempfile.TemporaryDirectory() as work, patch.dict(os.environ, {}, clear=True):
            with patch("espada_pipeline.configuration.loader.DEFAULT_PROJECT_ROOT", Path(work)):
                os.environ["ESPADA_RAM_ROOT"] = ""
                with self.assertRaisesRegex(ValueError, "ESPADA_RAM_ROOT is empty"):
                    required_environment_path("ESPADA_RAM_ROOT")
                os.environ["ESPADA_RAM_ROOT"] = str(Path(work) / "missing")
                with self.assertRaisesRegex(FileNotFoundError, "ESPADA_RAM_ROOT does not exist"):
                    required_environment_path("ESPADA_RAM_ROOT")
                os.environ["ESPADA_RAM_ROOT"] = work
                self.assertEqual(required_environment_path("ESPADA_RAM_ROOT"), Path(work).resolve())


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
