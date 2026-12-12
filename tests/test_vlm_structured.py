"""Checks constrained response schemas and grounded references."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from espada_pipeline.annotations.region_captioning import (
    RegionCaptioningSource, build_region_captioning_artifacts, load_region_captioning_source,
    region_caption_response_schema,
)
from espada_pipeline.annotations.structured import compact_qa
from espada_pipeline.annotations.vlm_client import VlmOutputTruncated
from espada_pipeline.annotations.vlm_judge import (
    QA_CATEGORY_LAYOUT_KEYS, _audit_qa_grounding, _changed_trusted_point,
    normalize_judge_corrections, request_judge_response,
)
from espada_pipeline.annotations.vqa.core import (
    _filter_structured_qa, _qa_references, _repair_choice_items,
    generate_task_annotation, generate_vqa_group_annotation,
)
from espada_pipeline.annotations.vqa.specs import TASK_SPECS, VQA_GROUP_SPECS


class StructuredVqaTests(unittest.TestCase):
    def setUp(self):
        self.metadata = {
            'image_path': 'desk.jpg',
            'objects': {
                'mug': {'canonical_class': 'mug', 'attributes': {'dominant_color': 'yellow', 'state': None}},
            },
            'spatial_graph': {'relations': [], 'metric_information': []},
        }
        self.item = {
            'q': 'Which object has a yellow color?', 'a': 'The mug',
            'choices': [], 'ids': ['mug'], 'facts': ['objects.mug.attributes.dominant_color'],
        }

    def test_schema_uses_only_present_grounding_references(self):
        ids, facts = _qa_references(self.metadata)
        props = compact_qa(ids, facts)['properties']
        self.assertEqual(props['ids']['items']['enum'], ['mug'])
        self.assertEqual(props['facts']['items']['enum'], [
            'objects.mug.attributes.dominant_color', 'objects.mug.canonical_class',
        ])
        self.assertIn(None, region_caption_response_schema()['properties']['visibility']['enum'])

    def test_schema_bounds_references_even_in_a_dense_scene(self):
        objects = {f"object_{idx}" for idx in range(10)}
        facts = {f"relations.fact_{idx}" for idx in range(40)}
        properties = compact_qa(objects, facts)["properties"]
        self.assertEqual(properties["ids"]["maxItems"], 6)
        self.assertEqual(properties["facts"]["maxItems"], 8)
        self.assertEqual(properties["facts"]["items"]["enum"], sorted(facts))

    def test_locking_grounding_labels_omits_conflicting_region_semantics(self):
        target = {"object_id": "doorway_0", "detected_label": "doorway"}
        manifest = {
            "objects": [], "bboxes_3d_path": "boxes.json", "intrinsics_path": "intrinsics.json",
            "coordinate_system_path": "frame.json", "gravity_path": "gravity.npy",
        }
        source = RegionCaptioningSource(Path("."), "frame.png", Path("."), manifest, [target])
        proposal = {"object_id": "doorway_0", "canonical_class": "ball", "detailed_caption": "A ball."}
        result = build_region_captioning_artifacts(
            source, [proposal], Path("."), preserve_grounding_labels=True,
        )
        self.assertEqual(result["object_attributes"]["label_conflicts"], {"doorway_0": "ball"})
        self.assertEqual(result["object_attributes"]["objects"]["doorway_0"], {
            "canonical_class": "doorway", "attributes": {},
        })
        self.assertEqual(result["scene_input"]["region_captions"], [])

    def test_locking_labels_accepts_only_grounding_alternatives_linked_by_nms(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            seg, boxes = root / "segmentation", root / "grounding"
            seg.mkdir()
            boxes.mkdir()
            segmentation = {
                "images": ["frame.jpg"], "selected_objects": [{"object_id": "half_0"}],
            }
            manifest = {
                "objects": [], "bboxes_3d_path": "boxes.json", "intrinsics_path": "intrinsics.json",
                "coordinate_system_path": "frame.json", "gravity_path": "gravity.npy",
            }
            detector = {
                "object_id": "half_0", "label": "half", "bbox_xyxy": [1, 2, 20, 25],
                "possible_duplicates": ["sandwich_0", "ball_0"],
            }
            inventory = [
                detector,
                {"object_id": "sandwich_0", "label": "sandwich", "grounding_exclusion_reason": "nms_overlap"},
                {"object_id": "ball_0", "label": "ball", "grounding_exclusion_reason": "box_score"},
                {"object_id": "knife_0", "label": "knife", "grounding_exclusion_reason": "nms_overlap"},
            ]
            files = {
                seg / "segmentation.json": segmentation,
                seg / "scene_input.json": manifest,
                boxes / "bboxing.json": {"metadata": {"detections": [detector], "inventory": inventory}},
            }
            for path, content in files.items():
                path.write_text(json.dumps(content), encoding="utf-8")
            source = load_region_captioning_source(
                seg / "segmentation.json", seg, boxes,
                {"scene_input": "scene_input.json", "bboxing": "bboxing.json"},
                include_grounding_alternatives=True,
            )
            self.assertEqual(source.objects[0]["grounding_alternative_labels"], ["sandwich"])
            proposal = {
                "object_id": "half_0", "canonical_class": "Sandwich", "detailed_caption": "A sandwich.",
                **dict.fromkeys(("dominant_color", "material", "state", "hand_interaction",
                                 "occlusion", "truncation", "visibility")),
            }
            result = build_region_captioning_artifacts(
                source, [proposal], seg, preserve_grounding_labels=True,
            )
            attrs = result["object_attributes"]
            self.assertEqual(attrs["grounding_label_refinements"], {"half_0": "sandwich"})
            self.assertEqual(attrs["objects"]["half_0"]["canonical_class"], "sandwich")
            self.assertEqual(result["scene_input"]["region_captions"][0]["caption"], "A sandwich.")

    def test_judge_does_not_replace_a_locked_grounding_class(self):
        payload = {
            "preserve_grounding_labels": True,
            "object_annotations": {"doorway_0": {"canonical_class": "doorway"}},
            "qa": {name: [] for name in QA_CATEGORY_LAYOUT_KEYS},
        }
        corrections = {
            "object_corrections": {"doorway_0": {"canonical_class": "ball"}},
            "qa_corrections": {name: {} for name in QA_CATEGORY_LAYOUT_KEYS},
        }
        self.assertEqual(normalize_judge_corrections(corrections, payload)["object_corrections"], {})

    def test_judge_can_rephrase_but_cannot_move_a_trusted_point(self):
        original = {'question': 'Point to the mug', 'answer': 'It is at point [10, 20].'}
        self.assertFalse(_changed_trusted_point(original, dict(original, answer='At point [10.0, 20].')))
        self.assertTrue(_changed_trusted_point(original, dict(original, answer='At point [11, 20].')))
        self.assertTrue(_changed_trusted_point(original, dict(original, answer='The mug.')))

    def test_judge_audits_cited_evidence_and_skips_empty_groups(self):
        client = Mock()
        client.config.structured_output = True
        client.complete_with_images.return_value = '{"general_vqa":{"0":"unsupported"}}'
        annotated = {
            'qa': {'question': 'What is the color of the mug?', 'answer': 'Yellow.'},
            'provenance': {'object_ids': ['mug'], 'facts_used': ['objects.mug.canonical_class']},
        }
        payload = {
            'qa': {'general_vqa': []}, 'object_annotations': self.metadata['objects'],
            'spatial_relations': [], 'metric_information': [],
        }
        corrections = {'qa_corrections': {'general_vqa': {}}}
        self.assertEqual(_audit_qa_grounding(client, payload, corrections, b'', None), corrections)
        client.complete_with_images.assert_not_called()
        payload['qa']['general_vqa'].append(annotated)
        reviewed = _audit_qa_grounding(client, payload, corrections, b'', 'desk')
        self.assertEqual(reviewed['qa_corrections']['general_vqa'], {'0': {'discard': True}})
        prompt = client.complete_with_images.call_args.kwargs['user_prompt']
        self.assertIn('objects.mug.canonical_class', prompt)

    def test_truncated_judge_edits_fall_back_to_audit_without_publishing_edits(self):
        client = Mock()
        client.config.structured_output = True
        statuses = {name: {} for name in QA_CATEGORY_LAYOUT_KEYS}
        statuses["general_vqa"]["0"] = "unsupported"
        client.complete_with_images.side_effect = [VlmOutputTruncated("length"), json.dumps(statuses)]
        payload = {
            "qa": {name: [] for name in QA_CATEGORY_LAYOUT_KEYS},
            "object_annotations": self.metadata["objects"], "spatial_relations": [], "metric_information": [],
        }
        payload["qa"]["general_vqa"].append({
            "qa": {"question": "What color is the mug?", "answer": "Yellow."},
            "provenance": {"object_ids": ["mug"], "facts_used": ["objects.mug.canonical_class"]},
        })
        result = json.loads(request_judge_response(client, "full review", b"", "desk", payload))
        self.assertEqual(result["object_corrections"], {})
        self.assertEqual(result["qa_corrections"]["general_vqa"], {"0": {"discard": True}})
        self.assertEqual(client.complete_with_images.call_count, 2)
        self.assertIn("Classify EVERY question", client.complete_with_images.call_args.kwargs["user_prompt"])

    def test_expanded_scope_is_refused_before_any_review_calls(self):
        client = Mock()
        invalid = [self.item] * 6
        for raw in ({'unexpected': invalid}, {'general_vqa': invalid}):
            with self.assertRaises(ValueError):
                _repair_choice_items(client, json.dumps(raw), self.metadata, b'', None,
                                     expected_groups=('general_vqa',))
        client.complete.assert_not_called()

    def test_duplicate_question_is_omitted_in_a_second_family(self):
        client = Mock()
        client.config.structured_output = True
        raw = {'general_vqa': [self.item], 'robotics_related_vqa': [self.item]}
        parsed = json.loads(_repair_choice_items(
            client, json.dumps(raw), self.metadata, b'', None,
            expected_groups=('general_vqa', 'robotics_related_vqa'),
        ))
        self.assertEqual(parsed, {'general_vqa': [self.item], 'robotics_related_vqa': []})
        client.complete.assert_not_called()

    def test_technical_ids_in_one_item_do_not_discard_the_group(self):
        client = Mock()
        client.config.structured_output = True
        group = VQA_GROUP_SPECS[0]
        invalid = dict(self.item, q="Which object is visible?", a="The mug_0.")
        raw = {"general_vqa": [self.item, invalid], "robotics_related_vqa": []}
        client.complete.return_value = json.dumps(raw)
        prompts = {"system": "Write grounded questions.", **dict.fromkeys(group.task_names, "")}
        result = generate_vqa_group_annotation(client, group, prompts, self.metadata, b"")
        self.assertEqual(len(result["general_vqa"]), 1)
        self.assertEqual(result["general_vqa"][0]["qa"]["answer"], "The mug")
        client.complete.assert_called_once()

    def test_qa_rejects_raw_hex_color_values_but_keeps_visible_numbers(self):
        from espada_pipeline.validation.qa import validate_natural_qa_text

        with self.assertRaisesRegex(ValueError, "exposes technical reference '#FF0000'"):
            validate_natural_qa_text("Is the ball smaller than the #FF0000 football player?", "Yes", "qa")
        validate_natural_qa_text("Is the ball next to the player wearing #10?", "Yes", "qa")

    def test_caption_regenerates_with_a_shorter_prompt_after_truncation(self):
        client = Mock()
        client.complete.side_effect = [
            VlmOutputTruncated('length'), '{"answer":"A mug rests on a desk."}',
        ]
        result = generate_task_annotation(
            client, TASK_SPECS[0], {'general_captioning': 'Describe the image.'},
            self.metadata, b'', max_validation_attempts=2,
        )
        self.assertEqual(result['answer'], 'A mug rests on a desk.')
        first, retry = client.complete.call_args_list
        self.assertIn('shorter response', retry.args[1])
        self.assertEqual(first.kwargs['response_schema'], retry.kwargs['response_schema'])

    def test_group_regenerates_with_a_shorter_prompt_after_truncation(self):
        client = Mock()
        client.config.structured_output = True
        group = VQA_GROUP_SPECS[0]
        expected = dict.fromkeys(group.task_names, [])
        client.complete.side_effect = [VlmOutputTruncated('length'), json.dumps(expected)]
        prompts = {'system': 'Write grounded questions.', **dict.fromkeys(group.task_names, '')}
        self.assertEqual(generate_vqa_group_annotation(
            client, group, prompts, self.metadata, b'', max_validation_attempts=2,
        ), expected)
        first, retry = client.complete.call_args_list
        self.assertIn('shorter response', retry.args[1])
        for family in group.task_names:
            initial = first.kwargs['response_schema']['properties'][family]
            shortened = retry.kwargs['response_schema']['properties'][family]
            self.assertEqual(initial["maxItems"], 5)
            self.assertEqual(shortened["maxItems"], 2)
            self.assertEqual(shortened["items"]["properties"]["q"]["maxLength"], 240)
            self.assertEqual(initial["items"]["required"], shortened["items"]["required"])

    def test_failed_focused_review_keeps_the_other_items(self):
        client = Mock()
        client.config.structured_output = True
        malformed = dict(self.item, q='Which color is the mug?', choices=['yellow'])
        raw = {'general_vqa': [self.item, malformed]}
        for reply in [VlmOutputTruncated('length'), '{', '[]']:
            with self.subTest(reply=reply):
                client.complete.side_effect = [reply]
                parsed = json.loads(_repair_choice_items(
                    client, json.dumps(raw), self.metadata, b'', None,
                    expected_groups=('general_vqa',),
                ))
                self.assertEqual(parsed, {'general_vqa': [self.item]})

    def test_decoded_provenance_is_checked_and_duplicate_stems_are_omitted(self):
        ids, facts = _qa_references(self.metadata)
        unsupported = dict(self.item, q='Which object is visible?', ids=['notebook'])
        unknown_fact = dict(self.item, q='Which object is empty?', facts=['objects.mug.attributes.state'])
        self.assertEqual(_filter_structured_qa(
            [unsupported, unknown_fact, self.item, self.item], self.metadata, ids, facts, 'general_vqa',
        ), [self.item])

    def test_combined_item_has_to_point_to_its_cited_instance(self):
        self.metadata['objects']['mug']['point_2d'] = [10, 20]
        relation = 'relations.mug->clock.relations.left_of'
        self.metadata['spatial_graph']['relations'] = [{'path': relation}]
        ids, facts = _qa_references(self.metadata)
        family = 'combined_pointing_spatial_reasoning_qa'
        trusted = dict(self.item, q='Point to the object left of the clock',
                       a='The mug is at point [10, 20].', facts=[relation])
        invalid = dict(trusted, a='The mug is at point [11, 20].')
        pure_pointing = dict(trusted, q='Point to the mug', facts=self.item['facts'])
        self.assertEqual(_filter_structured_qa(
            [self.item, invalid, pure_pointing, trusted], self.metadata, ids, facts, family,
        ), [trusted])

    def test_spatial_family_refuses_an_item_without_spatial_evidence(self):
        ids, facts = _qa_references(self.metadata)
        self.assertEqual(_filter_structured_qa(
            [self.item], self.metadata, ids, facts, 'spatial_reasoning_qa',
        ), [])
