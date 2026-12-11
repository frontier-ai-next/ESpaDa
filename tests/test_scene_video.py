import importlib.util
import json
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest

from espada_pipeline.scene.video import VideoPolicy, process_video


HAS_VIDEO = all(importlib.util.find_spec(name) for name in ("av", "cv2", "numpy"))


@unittest.skipUnless(HAS_VIDEO, "requires the optional PyAV and OpenCV video dependencies")
class VideoTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()

    def clip(self, timestamps):
        import av
        import numpy as np

        path = self.root / "source.mkv"
        time_base = Fraction(1, 1000)
        with av.open(str(path), mode="w") as container:
            stream = container.add_stream("ffv1", rate=25)
            stream.width = 96
            stream.height = 64
            stream.pix_fmt = "yuv420p"
            stream.time_base = time_base
            stream.codec_context.time_base = time_base
            for index, timestamp in enumerate(timestamps):
                pixels = np.zeros((64, 96, 3), dtype="uint8")
                pixels[30:44, 3 + index:14 + index] = (16, 200, 125)
                frame = av.VideoFrame.from_ndarray(pixels, format="bgr24")
                frame.time_base = time_base
                frame.pts = timestamp
                container.mux(stream.encode(frame))
            container.mux(stream.encode())
        return path

    @staticmethod
    def detection(x, label="region", state=None):
        entry = {
            "label": label,
            "bbox_xyxy": [x, 30, x + 8, 41],
            "source": "fixture",
            "version": "1",
            "basis": "Recorded fixture box.",
        }
        if state:
            entry["state"] = {
                "value": state,
                "source": "fixture",
                "version": "1",
                "basis": "Observed fixture state.",
                "status": "supported",
            }
        return entry

    def process(self, timestamps, observations=None, cuts=(), **policy):
        video_path = self.clip(timestamps)
        options = {}
        if observations is not None:
            observations_path = self.root / "observations.json"
            observations_path.write_text(json.dumps({
                "frames": [
                    {"frame_index": index, "detections": detections}
                    for index, detections in enumerate(observations)
                ],
            }), encoding="utf-8")
            options["observations_path"] = observations_path
        robot_path = self.root / "robot.json"
        robot_path.write_text(json.dumps({"records": [
            {"timestamp_seconds": timestamps[0] / 1000, "action": ["external action"]},
            {"timestamp_seconds": 999, "state": {"original": 1}},
        ]}), encoding="utf-8")
        path = process_video(
            video_path, self.root / "episode",
            video_id="clip", episode_id="episode",
            settings=VideoPolicy(**policy), cuts=cuts,
            robot_state=robot_path, **options,
        )
        return json.loads(path.read_text(encoding="utf-8")), path.parent

    def test_exact_timestamps_movement_facts_and_complete_examples(self):
        detect = self.detection
        times = [100, 145, 231, 450, 480, 530]
        episode, root = self.process(times, [
            [detect(12, "hinge", "closed"), detect(55, "anchor")],
            [detect(21, "hinge", "open"), detect(50, "anchor")],
            [detect(33, "hinge", "open"), detect(42, "anchor")],
            [detect(42, "hinge", "open"), detect(32, "anchor")],
            [detect(51, "hinge", "open"), detect(23, "anchor")],
            [detect(63, "hinge", "open"), detect(16, "anchor")],
        ], relation_margin_px=12)
        self.assertEqual([
            frame["pts"] * Fraction(*frame["time_base"]) for frame in episode["frames"]
        ], [Fraction(time, 1000) for time in times])
        self.assertEqual(len(episode["tracks"]), 2)
        self.assertEqual(len(episode["tracks"][0]["observations"]), len(times))
        predicates = {event["predicate"] for event in episode["events"]}
        self.assertEqual(predicates, {"image_position_changed", "image_horizontal_order_changed", "opened"})
        frames = {frame["frame_id"]: frame for frame in episode["frames"]}
        facts = {fact["id"]: fact for fact in episode["facts"]}
        self.assertGreater(len(episode["examples"]), 0)
        for example in episode["examples"]:
            evidence = example["provenance"]
            self.assertEqual(example["images"], [frames[key]["image"] for key in evidence["frame_ids"]])
            self.assertGreaterEqual(len(example["images"]), 2)
            self.assertTrue(all((root / image).is_file() for image in example["images"]))
            fact = facts[evidence["fact_ids"][0]]
            self.assertEqual(fact["frame_ids"], evidence["frame_ids"])
            self.assertEqual(fact["status"], "supported")
        self.assertTrue(all((root / frame["overlay"]).is_file() for frame in episode["frames"]))
        self.assertEqual(episode["robot_records"][0]["segment_id"], "segment-0000")
        self.assertEqual(episode["robot_records"][0]["source_record"]["action"], ["external action"])
        self.assertIsNone(episode["robot_records"][1]["segment_id"])

    def test_merge_and_reappearance_end_preexisting_identities(self):
        detect = self.detection
        episode, _ = self.process([0, 40, 80, 120, 160, 200], [
            [detect(10), detect(40)],
            [detect(18), detect(32)],
            [detect(25)],
            [],
            [detect(26)],
            [detect(27)],
        ], association_distance_px=13, reappearance_window_frames=3)
        first, second, merged, reappeared = episode["tracks"]
        self.assertEqual(first["observations"][-1]["visibility"], "unknown")
        self.assertEqual(second["end_reason"], "ambiguous_association")
        self.assertEqual(merged["observations"][0]["identity_candidates"], [first["track_id"], second["track_id"]])
        self.assertEqual(reappeared["observations"][0]["identity"], "unknown")
        self.assertEqual(reappeared["observations"][1]["identity"], "supported")
        self.assertEqual(episode["examples"], [])

    def test_recently_lost_region_blocks_identity_and_training_examples(self):
        detect = self.detection
        episode, _ = self.process([0, 40, 80, 120, 160, 200], [
            [detect(10), detect(42)],
            [detect(19)],
            [detect(32)],
            [detect(32)],
            [detect(32)],
            [detect(44)],
        ], association_distance_px=15, reappearance_window_frames=2)
        tracks = episode["tracks"]
        first, lost, contested = tracks[:3]
        observation = contested["observations"][0]
        self.assertEqual(observation["frame_id"], "frame-000002")
        self.assertEqual(observation["identity"], "unknown")
        self.assertEqual(observation["identity_candidates"], [first["track_id"], lost["track_id"]])
        self.assertEqual(first["observations"][-1]["visibility"], "unknown")
        self.assertEqual(len(episode["examples"]), 1)
        self.assertEqual(episode["examples"][0]["provenance"]["frame_ids"], [
            "frame-000004", "frame-000005",
        ])

    def test_declared_cut_and_pts_gap_break_continuity(self):
        detect = self.detection
        episode, _ = self.process([0, 40, 80, 1000, 1040], [
            [detect(11)], [detect(12)], [detect(11)], [detect(12)], [detect(11)],
        ], cuts=(2,), maximum_gap_seconds=0.25)
        self.assertEqual([segment["start_reason"] for segment in episode["segments"]],
                         ["clip_start", "declared_cut", "timestamp_discontinuity"])
        self.assertEqual(len(episode["tracks"]), 3)
        self.assertEqual(episode["events"], [])
        self.assertEqual(episode["examples"], [])

    def test_opencv_section_writes_an_interior_mask_point(self):
        times = [40 * ix for ix in range(10)]
        episode, root = self.process(times, warmup_frames=2, min_area_fraction=0.00005)
        import cv2
        import numpy as np

        self.assertEqual(episode["backend"], "opencv_mog2")
        masks = [
            item for track in episode["tracks"] for item in track["observations"]
            if item.get("mask")
        ]
        self.assertTrue(masks)
        for item in masks:
            data = np.frombuffer((root / item["mask"]).read_bytes(), dtype="uint8")
            mask = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
            x, y = item["point_xy"]
            self.assertGreater(mask[y, x], 0)
            self.assertEqual(item["mask_sha256"], sha256(data.tobytes()).hexdigest())

    def test_video_can_track_a_versioned_frame_scene(self):
        import av
        from PIL import Image
        from espada_pipeline.scene.store import SceneStore

        source = self.clip([0, 40])
        frame_path = self.root / "decoded.png"
        with av.open(str(source)) as clip:
            frame = next(clip.decode(video=0))
            Image.fromarray(frame.to_ndarray(format="rgb24")).save(frame_path)
        store = SceneStore(self.root / "scenes")
        snapshot = store.publish("frame-0", frame_path, {
            "objects": [{
                "id": "candidate-0",
                "label": "foreground",
                "bbox": [3, 30, 14, 44],
                "point": [8, 36],
                "capabilities": ["box", "point"],
                "source": {"name": "review", "version": "1"},
                "mask": None,
            }],
        }, self.root)
        observations_path = self.root / "observations.json"
        observations_path.write_text(json.dumps({"frames": [{
            "frame_index": 0, "scene": snapshot.relative_to(self.root).as_posix(),
        }]}), encoding="utf-8")
        output = process_video(source, self.root / "episode", episode_id="ep",
                               video_id="clip", observations_path=observations_path)
        episode = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(episode["observation_scene_revisions"], {"0": snapshot.stem})
        observation = episode["tracks"][0]["observations"][0]
        self.assertEqual(observation["scene_object_id"], "candidate-0")
        self.assertEqual(observation["scene_revision"], snapshot.stem)
        self.assertEqual(observation["point_xy"], [8, 36])
        self.assertEqual(episode["examples"], [])

    def test_versioned_scene_point_must_be_inside_mask(self):
        import cv2
        import numpy as np
        from espada_pipeline.scene.video import _scene_observations

        pixels = np.zeros((64, 96, 3), dtype="uint8")
        image_path = self.root / "frame.png"
        self.assertTrue(cv2.imwrite(str(image_path), pixels))
        mask = np.zeros((64, 96), dtype="uint8")
        mask[35:38, 12:15] = 255
        mask_path = self.root / "mask.png"
        self.assertTrue(cv2.imwrite(str(mask_path), mask))
        obj = {
            "id": "candidate-0", "label": "region", "bbox": [3, 30, 15, 44],
            "source": {"name": "review", "version": "1"}, "capabilities": ["box", "mask"],
            "mask": "mask.png", "mask_sha256": sha256(mask_path.read_bytes()).hexdigest(),
            "point": [8, 36],
        }
        scene = {
            "revision": "controlled",
            "image": {"path": "frame.png", "sha256": sha256(image_path.read_bytes()).hexdigest()},
            "inventory": {"objects": [obj]},
        }
        with self.assertRaisesRegex(ValueError, "pointing is outside its mask"):
            _scene_observations(self.root, scene, pixels, cv2)
        del obj["point"]
        observation, = _scene_observations(self.root, scene, pixels, cv2)
        x, y = observation["point_xy"]
        self.assertGreater(mask[y, x], 0)

    def test_widespread_camera_change_remains_uncertain(self):
        import cv2
        import numpy as np
        from espada_pipeline.scene.video import MotionSegmentation

        camera = MotionSegmentation(cv2, VideoPolicy(warmup_frames=2))
        random = np.random.default_rng(59)
        image = random.integers(0, 255, (120, 200, 3), dtype="uint8")
        camera.observe(image)
        camera.observe(image)
        self.assertEqual(camera.observe(image), ([], "observed"))
        self.assertEqual(camera.observe(np.roll(image, 24, axis=1)),
                         ([], "widespread_image_change"))
    def test_failed_input_does_not_publish_an_episode(self):
        destination = self.root / "incomplete"
        with self.assertRaisesRegex(RuntimeError, "declared frame cuts"):
            process_video(self.clip([0, 40]), destination, video_id="clip",
                          episode_id="episode", cuts=(9,))
        self.assertFalse(destination.exists())


if __name__ == "__main__":
    unittest.main()
