import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from espada_pipeline.pipeline.recipes import resolve_recipe
from espada_pipeline.configuration.runtime import load_runtime_config
from espada_pipeline.pipeline.handlers.recipes import masks_batch
from espada_pipeline.pipeline.registry import BATCH_HANDLER_METHODS
from espada_pipeline.pipeline.runner import build_stage_specs
from espada_pipeline.perception.recipe_2d import qualitative_facts
from espada_pipeline.scene.inventory import build_inventory


class RecipesTests(unittest.TestCase):
    def test_selects_only_needed_dependencies(self):
        plan = resolve_recipe({}, "2d")
        self.assertEqual(list(plan.dependencies), ["tagging", "grounding", "masks", "scene_tasks"])
        self.assertEqual(plan.backends("masks"), ("SAM2",))
        self.assertNotIn("masks", resolve_recipe({}, "spatial").dependencies)
        self.assertIn("qualitative", resolve_recipe({}, "spatial").dependencies)
        self.assertIn("judge", resolve_recipe({}, "full").dependencies)
        self.assertEqual(list(resolve_recipe(
            {"task_recipes": {"grounding_backend": "opencv_hog"}}, "2d"
        ).dependencies), ["opencv_grounding", "masks", "scene_tasks"])
        with self.assertRaisesRegex(ValueError, "incompatible"):
            resolve_recipe({}, "full", ("box", "legacy"))

    def test_new_stages_inherit_runtime_defaults_without_geometry_override(self):
        root = Path(__file__).resolve().parents[1]
        config = json.loads((root / 'configs/pipeline.json').read_text())
        data = json.loads((root / 'configs/data.json').read_text())
        config['execution']['stages'].pop('geometry')
        config['execution']['stage_defaults']['batch_size'] = 3
        config['execution']['devices'] = []
        runtime = load_runtime_config(root, config, data)
        specs = build_stage_specs(runtime, resolve_recipe(config, '2d'))
        self.assertIn('masks', BATCH_HANDLER_METHODS)
        self.assertEqual(next(stage for stage in specs if stage.name == 'masks').runtime.batch_size, 3)

    def test_sam2_batches_only_samples_with_grounded_boxes(self):
        handler = Mock()
        handler.config = {'_recipe_grounding': 'production',
                          'segmentation': {'sam2_model_id': 'example'}}
        objects = [[1, 1, 3, 3], [2, 2, 5, 5]]
        samples = [Mock(sample_id=ident) for ident in ('a', 'empty', 'b')]
        detections = [
            {'metadata': {'detections': [{'bbox_xyxy': box}] if box else []}}
            for box in (objects[0], None, objects[1])
        ]
        segmenter = handler._resource.return_value
        segmenter.segment_batch.return_value = [(['mask-a'], []), (['mask-b'], [])]
        with patch('PIL.Image.open'), \
             patch('espada_pipeline.pipeline.handlers.recipes._grounding', side_effect=detections), \
             patch('espada_pipeline.pipeline.handlers.recipes._save_masks', side_effect=[
                 'empty result', 'first result', 'last result',
             ]) as save:
            results = masks_batch(handler, samples)
        self.assertEqual([item.result for item in results], ['first result', 'empty result', 'last result'])
        self.assertEqual(segmenter.segment_batch.call_args.args[1], [[objects[0]], [objects[1]]])
        self.assertEqual([call.args[4] for call in save.call_args_list], [[], ['mask-a'], ['mask-b']])

    def test_pixel_predicates_support_and_contradiction(self):
        inventory = build_inventory([100, 100], [
            {"object_id": "a", "label": "cup", "bbox_xyxy": [1, 1, 5, 5]},
            {"object_id": "b", "label": "plate", "bbox_xyxy": [20, 2, 26, 7]},
        ], {}, {}, source="fixture", version="1")
        facts = qualitative_facts(inventory, 10)
        pair = {f["predicate"]: f["status"] for f in facts if f["object_ids"] == ("a", "b")}
        self.assertEqual(pair, {"left_of": "supported", "right_of": "contradicted"})
        self.assertTrue(all(fact["frame"] == "image" for fact in facts))
