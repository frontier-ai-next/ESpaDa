import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from espada_pipeline.pipeline.contracts import StageResult
from espada_pipeline.pipeline.fingerprints import stage_configurations
from espada_pipeline.pipeline.state import PipelineStateStore
from espada_pipeline.pipeline.handlers.production import ProductionStageHandler
from espada_pipeline.configuration.runtime import load_runtime_config, StageRuntimeConfig
from espada_pipeline.pipeline.orchestrator import AsyncDagRunner, StageHandler, StageSpec
from espada_pipeline.scene.inventory import build_inventory
from espada_pipeline.scene.store import SceneStore, load_snapshot


class StoreTests(unittest.TestCase):
    def test_revision_and_conflict_survive_reopen(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            image = root / "input.png"
            image.write_bytes(b"fixture")
            inventory = build_inventory([20, 20], [
                {"object_id": "a", "label": "lid", "bbox_xyxy": [1, 1, 5, 5]},
            ], {}, {}, source="fixture", version="1")
            store = SceneStore(root / "store")
            original = store.publish("id", image, inventory, root)
            changed = store.correct("id", original.stem, {
                "kind": "label", "object_id": "a", "value": "plate", "basis": "manual",
            })
            with self.assertRaisesRegex(ValueError, "review conflict"):
                store.correct("id", original.stem, {})
            reopened = SceneStore(store.root)
            self.assertEqual(reopened.publish("id", image, inventory, root), changed)
            self.assertEqual(load_snapshot(original)["inventory"]["objects"][0]["label"], "lid")
            self.assertEqual(load_snapshot(changed)["inventory"]["objects"][0]["label"], "plate")
            image.write_bytes(b"new content")
            next_path = reopened.publish("id", image, inventory, root)
            self.assertEqual(load_snapshot(next_path)["edits"], [])
            frozen_image = store.root / load_snapshot(changed)["image"]["path"]
            self.assertEqual(frozen_image.read_bytes(), b"fixture")
            original.write_text(json.dumps({"schema_version": 1}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "incomplete"):
                load_snapshot(original)

    def test_coordinator_excludes_concurrent_runs_and_releases_lock(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            first = PipelineStateStore(root, coordinator=True)
            try:
                with self.assertRaisesRegex(RuntimeError, 'already owns'):
                    PipelineStateStore(root, coordinator=True)
            finally:
                first.close()
            second = PipelineStateStore(root, coordinator=True)
            second.close()

    def test_missing_stage_artifact_is_retried_without_aborting_other_samples(self):
        import asyncio

        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for name in ('one.jpg', 'two.jpg'):
                (root / name).write_bytes(b'photo')
            state = PipelineStateStore(root / 'state')
            sample_calls = {}

            class Handler(StageHandler):
                def run_sample(self, stage, sample):
                    calls = sample_calls.get(sample.sample_id, 0) + 1
                    sample_calls[sample.sample_id] = calls
                    output = root / (sample.relative_image_path + '.json')
                    if calls == 2 or sample.relative_image_path == 'two.jpg':
                        output.write_bytes(b'valid')
                    return StageResult(sample, stage, (output,))

            try:
                samples = state.register_images(root, sorted(root.glob('*.jpg')))
                state.configure_cache({'detect': ()}, {'detect': '1'})
                settings = StageRuntimeConfig(2, 1, 1, 0, 1)
                runner = AsyncDagRunner((StageSpec('detect', (), settings),), Handler(), state)
                summary = asyncio.run(runner.run(samples))
                self.assertEqual(summary.completed_stage_count, 2)
                self.assertEqual(summary.failed_stage_count, 0)
                self.assertEqual(state.stage_record(samples[0].sample_id, 'detect')['attempts'], 2)
            finally:
                state.close()

    def test_damaged_current_revision_recovers_review_edits(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            image = root / 'photo.jpg'
            image.write_bytes(b'photo')
            store = SceneStore(root / 'store')
            inventory = build_inventory([30, 30], [
                {'object_id': 'a', 'label': 'lid', 'bbox_xyxy': [1, 1, 5, 5]},
            ], {}, {}, source='fixture', version='1')
            base = store.publish('scene', image, inventory, root)
            changed = store.correct('scene', base.stem, {
                'kind': 'label', 'object_id': 'a', 'value': 'plate', 'basis': 'visible',
            })
            changed.unlink()
            self.assertEqual(SceneStore(store.root).head('scene'), changed)
            self.assertEqual(load_snapshot(changed)['inventory']['objects'][0]['label'], 'plate')
            self.assertEqual(store.publish('scene', image, inventory, root), changed)

    def test_attributes_preserve_segmentation_artifact_for_resume(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            project = Path(__file__).resolve().parents[1]
            config = json.loads((project / 'configs/pipeline.json').read_text())
            data = json.loads((project / 'configs/data.json').read_text())
            runtime = load_runtime_config(root, config, data)
            handler = ProductionStageHandler(root, config, data, runtime)
            image = root / 'photo.jpg'
            image.write_bytes(b'photo')
            state = PipelineStateStore(root / 'state')
            try:
                sample, = state.register_images(root, [image])
                deps = {'segmentation': (), 'attributes': ('segmentation',)}
                state.configure_cache(deps, dict.fromkeys(deps, 'v1'))
                state.completed_stage_map([sample])
                checkpoints = handler._checkpoint_scene_dir(sample)
                checkpoints.mkdir(parents=True)
                source = checkpoints / 'scene_input.json'
                source.write_text('{"objects": []}', encoding='utf-8')
                state.record_success(StageResult(sample, 'segmentation', (source,)), 1)
                with patch('espada_pipeline.annotations.region_captioning.load_region_captioning_source') as load, \
                     patch('espada_pipeline.annotations.region_captioning.build_region_captioning_artifacts') as build, \
                     patch.object(handler, '_prompt'), patch.object(handler, '_vlm_client'):
                    load.return_value.objects = []
                    build.return_value = {'scene_input': {'objects': [{'id': 'captioned'}]}}
                    result = handler._run_attributes(sample, 'attributes')
                self.assertEqual(result.output_paths, (checkpoints / 'region_scene_input.json',))
                self.assertEqual(json.loads(source.read_text()), {'objects': []})
                state.record_success(result, 1)
                self.assertEqual(state.completed_stage_map([sample])[sample.sample_id], set(deps))
            finally:
                state.close()

    def test_full_publish_uses_snapshot_bytes_and_preserves_judge_decisions(self):
        with tempfile.TemporaryDirectory() as work:
            from espada_pipeline.pipeline.storage import atomic_write_json

            root = Path(work)
            project = Path(__file__).resolve().parents[1]
            config = json.loads((project / 'configs/pipeline.json').read_text())
            data = json.loads((project / 'configs/data.json').read_text())
            data['paths']['state_dir'] = str(root / 'state')
            data['paths']['checkpoints_dir'] = str(root / 'checkpoints')
            data['paths']['final_dataset_dir'] = str(root / 'final')
            runtime = load_runtime_config(root, config, data)
            handler = ProductionStageHandler(root, config, data, runtime)
            image = root / 'photo.jpg'
            image.write_bytes(b'original photo')
            state = PipelineStateStore(root / 'state')
            try:
                sample, = state.register_images(root, [image])
                directory = handler._checkpoint_scene_dir(sample)
                directory.mkdir(parents=True)
                inventory = build_inventory([30, 30], [
                    {'object_id': 'a', 'label': 'lid', 'bbox_xyxy': [1, 1, 5, 5]},
                ], {}, {}, source='fixture', version='1')
                record = {'images': ['shard_000000/scene/scene.jpg'], 'question': 'Locate the lid', 'answer': []}
                records = dict.fromkeys(('bboxing', 'pointing', 'general_captioning'), record)
                records['qa'] = {key: [] for key in data['final_dataset']['qa']}
                annotations = {'objects': {'a': {'attributes': {'dominant_color': 'blue'}}}}
                judge = {'object_corrections': {'a': {'canonical_class': 'lid'}}}
                for name, value in {
                    'inventory.json': inventory,
                    'object_attributes.json': annotations,
                    'scene_geometry.json': {'pairs': []},
                    'corrections.json': judge,
                    'records.json': {'shard': 'shard_000000', 'scene_name': 'scene', 'records': records},
                }.items():
                    atomic_write_json(directory / name, value, normalize=False)
                result = handler._run_commit(sample, 'commit')
                final, snapshot, *_ = result.output_paths
                saved = load_snapshot(snapshot, verify_media=True)
                self.assertEqual(saved['judge'], judge)
                self.assertEqual(saved['legacy_records'], records)
                self.assertEqual((final / 'scene.jpg').read_bytes(), b'original photo')
                self.assertTrue(list(final.glob('*.json')))
                with patch.object(SceneStore, 'publish', side_effect=ValueError('review conflict')):
                    image.write_bytes(b'replacement photo')
                    with self.assertRaisesRegex(ValueError, 'review conflict'):
                        handler._run_commit(sample, 'commit')
                self.assertEqual((final / 'scene.jpg').read_bytes(), b'original photo')
            finally:
                state.close()

    def test_compacted_success_can_resume_without_intermediate_files(self):
        with tempfile.TemporaryDirectory() as work:
            from shutil import rmtree

            root = Path(work)
            image = root / 'photo.jpg'
            image.write_bytes(b'photo')
            checkpoints = root / 'checkpoints'
            checkpoints.mkdir()
            stage_file = checkpoints / 'mask.png'
            stage_file.write_bytes(b'mask')
            durable = root / 'export.json'
            durable.write_bytes(b'export')
            state = PipelineStateStore(root / 'state')
            try:
                sample, = state.register_images(root, [image])
                deps = {'segmentation': (), 'commit': ('segmentation',)}
                signatures = dict.fromkeys(deps, 'v1')
                state.configure_cache(deps, signatures)
                state.completed_stage_map([sample])
                state.record_success(StageResult(sample, 'segmentation', (stage_file,)), 1)
                state.record_success(StageResult(sample, 'commit', (durable,), {
                    'compacted_checkpoint': str(checkpoints),
                }), 1)
                rmtree(checkpoints)
                self.assertEqual(state.completed_stage_map([sample])[sample.sample_id], set(deps))
                state.configure_cache(deps, {**signatures, 'commit': 'v2'})
                self.assertEqual(state.completed_stage_map([sample])[sample.sample_id], set())
            finally:
                state.close()

    def test_prompt_content_is_scoped_and_workers_do_not_change_signature(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            prompt = root / 'caption.txt'
            prompt.write_text('one', encoding='utf-8')
            config = {'vlm_inference': {'prompt_paths': {'general_captioning': 'caption.txt'}},
                      'image_tagging': {}, 'execution': {'thread_pool_workers': 2}}
            stages = ('tagging', 'general_captioning', 'general_robotics_vqa')
            first, _ = stage_configurations(root, config, {}, stages)
            config['execution']['thread_pool_workers'] = 8
            self.assertEqual(stage_configurations(root, config, {}, stages)[0], first)
            prompt.write_text('two', encoding='utf-8')
            next_signatures, _ = stage_configurations(root, config, {}, stages)
            self.assertEqual({name for name in stages if first[name] != next_signatures[name]},
                             {'general_captioning'})

    def test_cache_ignores_old_state_and_invalidates_only_dependencies(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            image = root / "photo.jpg"
            image.write_bytes(b"input")
            a, b = root / "a.json", root / "b.json"
            a.write_bytes(b"a")
            b.write_bytes(b"b")
            state = PipelineStateStore(root / "state")
            try:
                self._check_cache(state, root, image, a, b)
            finally:
                state.close()

    def _check_cache(self, state, root, image, a, b):
            sample, = state.register_images(root, [image])
            state.record_success(StageResult(sample, "detect", (a,)), 1)
            deps = {"detect": (), "annotate": ("detect",)}
            state.configure_cache(deps, {"detect": "v1", "annotate": "v1"})
            self.assertEqual(state.completed_stage_map([sample])[sample.sample_id], set())
            state.record_success(StageResult(sample, "detect", (a,)), 1)
            state.record_success(StageResult(sample, "annotate", (b,)), 1)
            self.assertEqual(state.completed_stage_map([sample])[sample.sample_id], set(deps))
            state.configure_cache(deps, {"detect": "v1", "annotate": "v2"})
            self.assertEqual(state.completed_stage_map([sample])[sample.sample_id], {"detect"})
            a.unlink()
            self.assertEqual(state.completed_stage_map([sample])[sample.sample_id], set())
            a.write_bytes(b"a")
            image.write_bytes(b"changed")
            self.assertEqual(state.completed_stage_map([sample])[sample.sample_id], set())
