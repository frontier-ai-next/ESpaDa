"""Exercise portable exports, task quotas, and connected source groups."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image, ImageDraw

from espada_pipeline.dataset.builder import build_dataset
from espada_pipeline.scene.inventory import QueryScope, build_inventory
from espada_pipeline.scene.query import QuerySpec, export_queries
from espada_pipeline.scene.store import SceneStore


def _write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def _row(source, scene, media, *, task="qa", suffix="0", status="supported", **extras):
    return {
        "id": f"{task}-{suffix}", "scene_id": scene, "version": "rev-1", "source_id": source,
        "images": media, "question": f"Question {scene} {task} {suffix}?",
        "answer": "An answer" if status == "supported" else "Cannot determine",
        "task": task, "status": status, "evidence": [{"source": "query", "id": f"{scene}:{task}:{suffix}"}],
        **extras,
    }


class DatasetBuilderTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def image(self, name, index):
        path = self.root / f"{name}.png"
        img = Image.new("RGB", (48, 32), (240, 240, 240))
        draw = ImageDraw.Draw(img)
        for column in range(8):
            if index & (1 << column):
                draw.rectangle((column * 6, 8, column * 6 + 2, 24), fill="black")
        img.save(path)
        return path.name

    def written_rows(self, output):
        rows = {}
        for file in sorted(output.glob("*.jsonl")):
            rows[file.stem] = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]
        return rows

    def test_exact_and_declared_groups_and_episode_connect_transitively(self):
        first = self.image("first", 1)
        second = self.image("second", 3)
        third = self.image("third", 11)
        fourth = self.image("fourth", 13)
        copied = self.root / "copied.png"
        copied.write_bytes((self.root / first).read_bytes())
        episode = _write(self.root / "episode.json", {
            "episode_id": "clip", "video_id": "video", "revision": "rv",
            "events": [{"event_id": "appearance", "status": "supported", "frame_ids": ["f0", "f1"],
                        "segment_id": "s1"}],
            "frames": [
                {"frame_id": f"f{i}", "image": image, "segment_id": "s1", "timestamp_seconds": i,
                 "image_sha256": sha256((self.root / image).read_bytes()).hexdigest()}
                for i, image in enumerate([second, third])
            ],
            "examples": [{"example_id": "time-a", "category": "temporal", "event_id": "appearance",
                          "images": [second, third], "question": "Did the item appear?", "answer": "Yes",
                          "provenance": {"frame_ids": ["f0", "f1"]}}],
        })
        snapshot = _write(self.root / "snapshot.json", {
            "documents": [{"path": episode.name, "sha256": sha256(episode.read_bytes()).hexdigest()}],
            "known_duplicate_groups": [["source-a", "source-b"]],
            "examples": [_row("source-a", "a", [first]), _row("source-b", "b", [second]),
                         _row("source-c", "c", [copied.name]), _row("source-d", "d", [third]),
                         _row("source-e", "e", [fourth])],
        })
        recipe = _write(self.root / "recipe.json", {"task_mix": {"qa": 1},
                        "split_weights": {"train": 1, "validation": 1}})
        result = build_dataset(snapshot, recipe, self.root / "export")
        provenance = {example["scene_id"]: (split, example["group"])
                      for split, rows in result["splits"].items() for example in rows}
        self.assertEqual(len({provenance[key] for key in "abcd"}), 1)
        self.assertNotEqual(provenance["a"][0], provenance["e"][0])
        self.assertEqual([item["reason"] for item in result["exclusions"]], ["task"])

    def test_mixture_limits_and_replay_from_two_recipes(self):
        rows = []
        for index in range(9):
            image = self.image(f"image-{index}", index)
            for task in ("qa", "localization", "caption"):
                rows.append(_row(str(index), str(index), [image], task=task))
        rows += [
            _row("extra", "extra", [self.image("unknown", 224)], status="unknown"),
            _row("other", "other", [self.image("manual", 226)], evidence=[{"source": "review", "id": "manual"}]),
        ]
        snapshot = _write(self.root / "snapshot.json", {"examples": list(reversed(rows))})
        settings = {"count": 8, "max_per_scene": 1, "max_per_prompt": 1, "seed": 51,
                    "task_mix": {"qa": 2, "caption": 1, "localization": 1}, "evidence_sources": ["query"]}
        recipe = _write(self.root / "recipe.json", settings)
        output = self.root / "mixed"
        result = build_dataset(snapshot, recipe, output)
        repeat = build_dataset(snapshot, recipe, self.root / "repeat")
        self.assertEqual(result, repeat)
        self.assertEqual(self.written_rows(output), self.written_rows(self.root / "repeat"))
        used = [item for entries in result["splits"].values() for item in entries]
        self.assertEqual(len(used), len({e["scene_id"] for e in used}))
        self.assertEqual(sorted(e["task"] for e in used), ["caption"] * 2 + ["localization"] * 2 + ["qa"] * 4)
        reasons = {e["scene_id"]: e["reason"] for e in result["exclusions"]}
        self.assertEqual(reasons["extra"], "status")
        self.assertEqual(reasons["other"], "evidence_source")
        emitted = self.written_rows(output)
        for records in emitted.values():
            for record in records:
                self.assertEqual(set(record), {"images", "question", "answer"})
                for image in record["images"]:
                    self.assertTrue((output / image).is_file())

        alternate = _write(self.root / "alternate.json", {**settings, "task_mix": {"caption": 1}, "count": 20})
        second = build_dataset(snapshot, alternate, self.root / "captions")
        self.assertEqual(second["shortfall"], {"caption": 11})
        self.assertEqual(sum(sum(counts.values()) for counts in second["counts"].values()), 9)

    def test_episode_without_examples_still_groups_its_frames(self):
        first = self.image("first", 1)
        second = self.image("second", 3)
        independent = self.image("independent", 18)
        episode = _write(self.root / "episode.json", {
            "episode_id": "clip", "video_id": "video", "revision": "rv", "events": [], "examples": [],
            "frames": [
                {"frame_id": f"f{i}", "image": image,
                 "image_sha256": sha256((self.root / image).read_bytes()).hexdigest()}
                for i, image in enumerate((first, second))
            ],
        })
        snapshot = _write(self.root / "snapshot.json", {
            "documents": [episode.name],
            "examples": [_row("a", "a", [first]), _row("b", "b", [second]), _row("c", "c", [independent])],
        })
        recipe = _write(self.root / "recipe.json", {"split_weights": {"train": 1, "test": 1}})
        result = build_dataset(snapshot, recipe, self.root / "export")
        splits = {row["scene_id"]: split for split, rows in result["splits"].items() for row in rows}
        self.assertEqual(splits["a"], splits["b"])
        self.assertNotEqual(splits["a"], splits["c"])
        (self.root / first).write_bytes((self.root / independent).read_bytes())
        with self.assertRaisesRegex(ValueError, "pinned media content changed"):
            build_dataset(snapshot, recipe, self.root / "changed")

    def test_episode_rejects_frames_outside_event_evidence(self):
        images = [self.image(f"frame-{i}", i) for i in range(3)]
        episode = _write(self.root / "episode.json", {
            "episode_id": "clip", "video_id": "video", "revision": "rv",
            "events": [{"event_id": "appearance", "status": "supported", "frame_ids": ["f0", "f1"],
                        "segment_id": "s1"}],
            "frames": [
                {"frame_id": f"f{i}", "image": image, "segment_id": "s1", "timestamp_seconds": i,
                 "image_sha256": sha256((self.root / image).read_bytes()).hexdigest()}
                for i, image in enumerate(images)
            ],
            "examples": [{"example_id": "time-a", "category": "temporal", "event_id": "appearance",
                          "images": images, "question": "Did it appear?", "answer": "Yes",
                          "provenance": {"frame_ids": ["f0", "f1", "f2"]}}],
        })
        snapshot = _write(self.root / "snapshot.json", {"documents": [episode.name]})
        recipe = _write(self.root / "recipe.json", {})
        with self.assertRaisesRegex(ValueError, "exactly the ordered evidence frames"):
            build_dataset(snapshot, recipe, self.root / "export")

    def test_approximate_duplicates_are_opt_in_and_pin_rejects_changed_doc(self):
        first = self.image("same-shape-a", 90)
        second = "same-shape-b.png"
        with Image.open(self.root / first) as image:
            image.resize((96, 64), Image.Resampling.NEAREST).save(self.root / second)
        distinct = self.image("different-shape", 165)
        doc = _write(self.root / "doc.json", {
            "examples": [_row("1", "1", [first]), _row("2", "2", [second]), _row("3", "3", [distinct])],
        })
        pin = sha256(doc.read_bytes()).hexdigest()
        snapshot = _write(self.root / "snapshot.json", {"documents": [{"path": doc.name, "sha256": pin}]})
        recipe = _write(self.root / "recipe.json", {"near_duplicate_bits": 4,
                        "split_weights": {"train": 1, "test": 1}})
        manifest = build_dataset(snapshot, recipe, self.root / "near")
        groups = {item["scene_id"]: item["group"] for split in manifest["splits"].values() for item in split}
        self.assertEqual(groups["1"], groups["2"])
        self.assertNotEqual(groups["1"], groups["3"])
        doc.write_bytes(doc.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "changed snapshot document"):
            build_dataset(snapshot, recipe, self.root / "invalid")
        self.assertFalse((self.root / "invalid").exists())

    def test_smolvlm_loader_reads_portable_single_image_records(self):
        from datasets import load_from_disk

        first = self.image("first", 94)
        second = self.image("second", 65)
        third = self.image("third", 11)
        fourth = self.image("fourth", 39)
        snapshot = _write(self.root / "snapshot.json", {"examples": [
            _row("a", "a", [first]), _row("b", "b", [second]), _row("c", "c", [third]),
            _row("d", "d", [fourth], task="localization", answer=[{"label": "item", "point_2d": [1, 2]}]),
            _row("z", "z", [first, fourth], task="temporal", episode_id="clip"),
        ]})
        recipe = _write(self.root / "recipe.json", {"format": "smolvlm", "split_weights": {"train": 1, "validation": 1}})
        output = self.root / "smolvlm"
        manifest = build_dataset(snapshot, recipe, output)
        self.assertEqual([record["reason"] for record in manifest["exclusions"]], ["unsupported_media"])
        for name in (first, second, third, fourth):
            (self.root / name).unlink()
        data = load_from_disk(str(output))
        self.assertEqual(len(data["train"]), 2)
        self.assertEqual(len(data["validation"]), 2)
        for dataset in data.values():
            row = dataset[0]
            self.assertEqual(row["image"].size, (48, 32))
            self.assertEqual(set(row), {"prompt", "caption", "image"})

    def test_smolvlm_exports_two_groups_when_the_optional_test_split_is_empty(self):
        from datasets import load_from_disk

        first = self.image("first", 94)
        second = self.image("second", 65)
        snapshot = _write(self.root / "snapshot.json", {
            "examples": [_row("a", "a", [first]), _row("b", "b", [second])],
        })
        recipe = _write(self.root / "recipe.json", {
            "format": "smolvlm", "split_weights": {"train": 8, "validation": 1, "test": 1},
        })
        output = self.root / "smolvlm"
        manifest = build_dataset(snapshot, recipe, output)
        self.assertEqual(manifest["splits"]["test"], [])
        self.assertEqual((output / "test.jsonl").read_bytes(), b"")
        data = load_from_disk(str(output))
        self.assertEqual({name: len(split) for name, split in data.items()}, {
            "train": 1, "validation": 1,
        })

    def test_smolvlm_keeps_scene_pixel_coordinates_for_exif_images(self):
        from datasets import load_from_disk

        exif = Image.Exif()
        exif[274] = 6  # Decode must keep the original (40, 20) scene raster.
        original = self.root / "orientation.jpg"
        Image.new("RGB", (40, 20), "red").save(original, exif=exif)
        plain = self.image("plain", 20)
        box = [{"bbox_2d": [20, 2, 30, 9], "label": "item"}]
        snapshot = _write(self.root / "snapshot.json", {"examples": [
            _row("a", "oriented", [original.name], task="localization", answer=box),
            _row("b", "plain", [plain]),
        ]})
        recipe = _write(self.root / "recipe.json", {"format": "smolvlm", "split_weights": {"train": 1, "validation": 1}})
        output = self.root / "export"
        build_dataset(snapshot, recipe, output)
        dataset = load_from_disk(str(output))
        oriented = next(entry for split in dataset.values() for entry in split if "oriented" in entry["prompt"])
        self.assertEqual(oriented["image"].size, (40, 20))
        with Image.open(original) as decoded:
            self.assertEqual(oriented["image"].tobytes(), decoded.tobytes())
        self.assertEqual(json.loads(oriented["caption"]), box)

    def test_linked_query_masks_are_bound_to_the_scene_revision(self):
        image = self.root / self.image("source", 61)
        mask = self.image("mask", 70)
        inventory = build_inventory([48, 32], [
            {"object_id": "cup", "label": "cup", "bbox_xyxy": [1, 1, 20, 20]},
        ], {"cup": mask}, {}, source="fixture", version="1")
        store = SceneStore(self.root / "store")
        scene = store.publish("image-scene", image, inventory, self.root)
        document = self.root / "strict.json"
        query = QuerySpec("localize", QueryScope("objects", object_ids=("cup",)),
                          targets=("cup",), formats=("mask",))
        export_queries(scene, [query], document)
        recipe = _write(self.root / "recipe.json", {})
        snapshot = _write(self.root / "snapshot.json", {"documents": [document.name]})
        build_dataset(snapshot, recipe, self.root / "original")

        artifact = json.loads(document.read_text(encoding="utf-8"))
        row = artifact["examples"][0]
        row["images"] = [mask]
        _write(document, artifact)
        with self.assertRaisesRegex(ValueError, "does not reference the saved image"):
            build_dataset(snapshot, recipe, self.root / "other-image")

        export_queries(scene, [query], document)
        original_scene = scene.read_bytes()
        altered = json.loads(original_scene)
        altered["inventory"]["objects"][0]["label"] = "bottle"
        _write(scene, altered)
        with self.assertRaisesRegex(ValueError, "invalid or incomplete scene snapshot"):
            build_dataset(snapshot, recipe, self.root / "changed-scene")
        scene.write_bytes(original_scene)

        (self.root / row["answer"][0]["mask"]).write_bytes(image.read_bytes())
        with self.assertRaisesRegex(ValueError, "pinned media content changed"):
            build_dataset(snapshot, recipe, self.root / "changed-mask")

    def test_mask_references_and_verified_negative_provenance(self):
        image = self.image("source", 61)
        mask = self.image("mask", 70)
        rows = [
            _row("a", "a", [image], task="localization", answer=[{"label": "item", "mask": mask}]),
            _row("a", "a", [image], execution={"negative_options": [{
                "candidate": "visible competitor", "object_id": "b", "status": "contradicted",
                "evidence": [{"source": "query", "id": "proof"}],
            }]}),
        ]
        snapshot = _write(self.root / "snapshot.json", {"examples": rows})
        recipe = _write(self.root / "recipe.json", {})
        output = self.root / "output"
        result = build_dataset(snapshot, recipe, output)
        all_rows = [row for rows_out in self.written_rows(output).values() for row in rows_out]
        mask_ref = next(row["answer"][0]["mask"] for row in all_rows if isinstance(row["answer"], list))
        self.assertTrue((output / mask_ref).is_file())
        provenance = [row for rows_out in result["splits"].values() for row in rows_out if row["task"] == "qa"]
        self.assertEqual(provenance[0]["negative_options"][0]["evidence"][0]["id"], "proof")
        rows[-1]["execution"]["negative_options"][0]["evidence"][0]["source"] = "unapproved"
        _write(snapshot, {"examples": rows})
        _write(recipe, {"evidence_sources": ["query"]})
        result = build_dataset(snapshot, recipe, self.root / "allowlisted")
        self.assertEqual([item["reason"] for item in result["exclusions"]], ["evidence_source"])

        rows[-1]["execution"]["negative_options"][0]["status"] = "unknown"
        _write(snapshot, {"examples": rows})
        with self.assertRaisesRegex(ValueError, "require confirmed contradictions"):
            build_dataset(snapshot, recipe, self.root / "unsupported")

    def test_legacy_rows_preserve_unverified_trust_and_original_revision(self):
        image = self.image("caption", 17)
        document = {
            "scene_id": "caption", "revision": "pre-review", "image": {"path": image},
            "judge": {"scene_decision": "accepted"},
            "legacy_records": {"general_captioning": {
                "question": "Describe this frame.", "answer": "A desk."},
                "qa": {"visual": [{"question": "Is the desk brown?", "answer": "Yes"}]}},
        }
        artifact = _write(self.root / "legacy.json", document)
        snapshot = _write(self.root / "snapshot.json", {
            "documents": [{"path": artifact.name, "include_legacy_judge": True}],
        })
        recipe = _write(self.root / "recipe.json", {"task_mix": {"qa": 1, "caption": 1}})
        result = build_dataset(snapshot, recipe, self.root / "strict")
        self.assertEqual([item["reason"] for item in result["exclusions"]], ["status", "status"])
        recipe = _write(recipe, {"task_mix": {"qa": 1, "caption": 1}, "statuses": ["unverified"],
                                "evidence_sources": ["legacy_judge"]})
        result = build_dataset(snapshot, recipe, self.root / "legacy")
        records = [item for split in result["splits"].values() for item in split]
        self.assertEqual({item["status"] for item in records}, {"unverified"})
        self.assertEqual({item["version"] for item in records}, {"pre-review"})
        self.assertEqual({item["upstream"]["trust"] for item in records}, {"legacy_judge"})
        _write(artifact, {**document, "revision": "edited", "edits": [{"kind": "label"}]})
        with self.assertRaisesRegex(ValueError, "precede review edits"):
            build_dataset(snapshot, recipe, self.root / "stale")

    def test_missing_media_does_not_publish_a_dataset(self):
        snapshot = _write(self.root / "snapshot.json", {"examples": [_row("a", "a", ["missing.png"])]})
        recipe = _write(self.root / "recipe.json", {})
        output = self.root / "output"
        with self.assertRaisesRegex(ValueError, "missing.png"):
            build_dataset(snapshot, recipe, output)
        self.assertFalse(output.exists())

    def test_exact_repeats_are_not_used_as_extra_data(self):
        first = self.image("first", 15)
        row = _row("a", "a", [first])
        duplicate = {**deepcopy(row), "id": "same-answer"}
        snapshot = _write(self.root / "snapshot.json", {"examples": [row, duplicate]})
        recipe = _write(self.root / "recipe.json", {"count": 4, "task_mix": {"qa": 1}})
        manifest = build_dataset(snapshot, recipe, self.root / "export")
        self.assertEqual(manifest["shortfall"], {"qa": 3})
        self.assertEqual([record["reason"] for record in manifest["exclusions"]], ["repeat_example"])


if __name__ == "__main__":
    unittest.main()
