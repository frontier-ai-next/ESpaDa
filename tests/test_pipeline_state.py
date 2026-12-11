"""Tests compact state persistence and checkpoint lifecycle cleanup."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from espada_pipeline.configuration.loader import load_data_config
from espada_pipeline.configuration.runtime import (
    RuntimeConfig,
)
from espada_pipeline.pipeline.contracts import PipelineSample, StageResult
from espada_pipeline.pipeline.handlers import ProductionStageHandler
from espada_pipeline.pipeline.state import PipelineStateStore
from espada_pipeline.pipeline.storage import atomic_write_json


PROJECT_ROOT = Path(__file__).resolve().parents[1]

try:
    import cv2  # noqa: F401
except ModuleNotFoundError:
    cv2 = None
    save_segmentation_artifacts = None
else:
    from espada_pipeline.perception.segmentation import (
        save_segmentation_artifacts,
    )


class AtomicArtifactTest(unittest.TestCase):
    def test_long_artifact_name_keeps_temporary_name_under_path_limit(self) -> None:
        create_tempfile = tempfile.mkstemp

        def create_checked_tempfile(*, prefix, suffix, dir):
            if len(str(dir / (prefix + "12345678" + suffix))) >= 260:
                raise FileNotFoundError("temporary path exceeds the legacy Windows limit")
            return create_tempfile(prefix=prefix, suffix=suffix, dir=dir)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            path = root / ("a" * (252 - len(str(root)) - 1 - len(".json")) + ".json")
            self.assertEqual(len(str(path)), 252)
            with patch("espada_pipeline.pipeline.storage.tempfile.mkstemp", create_checked_tempfile):
                atomic_write_json(path, {"annotation": 1})
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"annotation": 1})


class PipelineStateStoreTest(unittest.TestCase):
    """Verifies stable registration and transactional stage state."""

    def test_registers_stable_indices_in_sqlite(self) -> None:
        """Preserves an existing index when an earlier path is added later."""

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images = root / "images"
            images.mkdir()
            first_image = images / "b.jpg"
            second_image = images / "a.jpg"
            first_image.touch()
            second_image.touch()
            state = PipelineStateStore(root / "state")

            first = state.register_images(images, [first_image])
            resumed = state.register_images(
                images,
                [second_image, first_image],
            )

            self.assertEqual(first[0].dataset_index, 0)
            self.assertEqual(
                [sample.relative_image_path for sample in resumed],
                ["b.jpg", "a.jpg"],
            )
            self.assertEqual(
                [sample.dataset_index for sample in resumed],
                [0, 1],
            )
            self.assertTrue(state.database_path.is_file())
            self.assertFalse((state.root / "samples.json").exists())
            state.close()

    def test_stage_outcome_survives_reopening(self) -> None:
        """Loads a committed stage after closing and reopening the database."""

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sample = _sample(root)
            state = PipelineStateStore(root / "state")
            state.record_success(
                StageResult(sample, "tagging", metadata={"tag_count": 3}),
                attempts=2,
            )
            state.close()

            resumed = PipelineStateStore(root / "state")
            record = resumed.stage_record(sample.sample_id, "tagging")

            self.assertTrue(resumed.completed(sample, "tagging"))
            self.assertEqual(record["attempts"], 2)
            self.assertEqual(record["metadata"], {"tag_count": 3})
            resumed.close()

@unittest.skipIf(cv2 is None, "OpenCV is not installed")
class SegmentationCheckpointTest(unittest.TestCase):
    """Verifies masks are referenced in the separate inventory contract."""

    def test_persists_candidate_masks_in_inventory(self) -> None:

        with tempfile.TemporaryDirectory() as directory:
            scene_dir = Path(directory) / "checkpoint"
            detection = _segmentation_detection()
            record = _segmentation_record(detection)
            filenames = load_data_config(PROJECT_ROOT)["artifacts"][
                "segmentation"
            ]

            save_segmentation_artifacts(
                record,
                Path(directory),
                0,
                filenames,
                scene_dir,
            )

            segmentation = json.loads(
                (scene_dir / "segmentation.json").read_text(encoding="utf-8")
            )
            scene_input = json.loads(
                (scene_dir / "scene_input.json").read_text(encoding="utf-8")
            )
            inventory = json.loads((scene_dir / 'inventory.json').read_text(encoding='utf-8'))
            self.assertTrue((scene_dir / inventory['objects'][0]['mask']).is_file())
            self.assertIn('point', inventory['objects'][0]['capabilities'])
            self.assertNotIn("mask_path", json.dumps(segmentation))
            self.assertNotIn("mask_path", json.dumps(scene_input))
            self.assertTrue((scene_dir / "point_clouds/object_000.ply").is_file())
            self.assertEqual(len(segmentation["selected_objects"]), 1)


class CheckpointLifecycleTest(unittest.TestCase):
    """Verifies retention keeps or compacts full-profile checkpoints."""

    def test_compacts_only_after_snapshot_publish_when_configured(self) -> None:

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            handler = _production_handler(root)
            sample = _sample(root)
            scene_dir = handler._checkpoint_scene_dir(sample)
            _populate_checkpoint(scene_dir)

            handler.stage_committed("grounding", sample)

            self.assertTrue((scene_dir / "image_tags.json").exists())
            self.assertTrue((scene_dir / "bboxing.json").is_file())

            handler.stage_committed("geometry", sample)

            self.assertTrue((scene_dir / "point_clouds").exists())
            self.assertTrue((scene_dir / "gravity_vec.npy").exists())
            self.assertTrue((scene_dir / "segmentation.json").is_file())
            self.assertTrue((scene_dir / "scene_geometry.json").is_file())

            handler.stage_committed("validation", sample)

            self.assertTrue((scene_dir / 'records.json').is_file())
            handler.stage_committed('commit', sample)
            self.assertTrue(scene_dir.exists())
            handler.data_config['storage']['checkpoint_retention'] = 'compact'
            handler.stage_committed('commit', sample)
            self.assertFalse(scene_dir.exists())


def _sample(root: Path) -> PipelineSample:
    """Builds one deterministic sample rooted in a temporary directory."""

    return PipelineSample(
        sample_id="a" * 64,
        dataset_index=0,
        image_path=root / "images" / "image.jpg",
        relative_image_path="image.jpg",
    )


def _production_handler(root: Path) -> ProductionStageHandler:
    """Builds a production handler whose paths stay under a temporary root."""

    data_config = deepcopy(load_data_config(PROJECT_ROOT))
    data_config["paths"]["checkpoints_dir"] = "data/checkpoints"
    data_config["paths"]["final_dataset_dir"] = "final"
    runtime = RuntimeConfig(
        max_in_flight_samples=1,
        state_root=root / "data/state",
        shard_size=1000,
        stages={},
    )
    return ProductionStageHandler(root, {}, data_config, runtime)


def _populate_checkpoint(scene_dir: Path) -> None:
    """Creates representative files from every checkpoint generation."""

    files = (
        "image_tags.json",
        "bboxing.json",
        "segmentation.json",
        "pointing.json",
        "object_attributes.json",
        "region_captions.json",
        "scene_geometry.json",
        "scene_input.json",
        "intrinsics.json",
        "bboxes_3d.json",
        "coord_sys.json",
        "gravity_vec.npy",
        "captioning.json",
        "corrections.json",
        "records.json",
    )
    for name in files:
        path = scene_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")
    cloud = scene_dir / "point_clouds/object_000.ply"
    cloud.parent.mkdir()
    cloud.write_text("ply", encoding="utf-8")
    qa = scene_dir / "general_vqa/general_vqa0.json"
    qa.parent.mkdir()
    qa.write_text("{}", encoding="utf-8")


def _segmentation_detection() -> dict[str, object]:
    """Builds one selected segmentation candidate with valid geometry."""

    return {
        "object_id": "cup_0",
        "label": "cup",
        "bbox_xyxy": [0, 0, 2, 2],
        "mask": np.array([[False, False], [False, True]], dtype=bool),
        "points_xyz_camera": np.array(
            [[0.0, 0.0, 1.0], [0.1, 0.1, 1.1]],
            dtype=np.float32,
        ),
        "points_xyz": np.zeros((2, 3), dtype=np.float32),
        "points_rgb": np.zeros((2, 3), dtype=np.uint8),
        "quality_score": 1.0,
    }


def _segmentation_record(
    detection: dict[str, object],
) -> dict[str, object]:
    """Builds the minimal record accepted by segmentation persistence."""

    return {
        "images": ["image.jpg"],
        "image_size": [2, 2],
        "processed_size": [2, 2],
        "candidates": [detection],
        "detections": [detection],
        "timings": {},
        "gpu_peaks": {},
        "pf_intrinsics_original": np.eye(3, dtype=np.float32),
        "intrinsics": np.eye(3, dtype=np.float32),
        "gravity_vector_camera": np.array([0.0, 1.0, 0.0]),
        "intrinsics_source": "perspective_fields",
    }


if __name__ == "__main__":
    unittest.main()
