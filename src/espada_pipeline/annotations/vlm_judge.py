"""Prepares and validates annotation packages for VLM judging."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from ..validation.pointing import COORDINATE
from ..validation.qa import (
    validate_natural_qa_field, validate_natural_qa_text,
)
from .structured import object_schema, TEXT
from .vlm_client import VlmClient, VlmOutputTruncated
from .vqa import SceneSource


QA_CATEGORY_LAYOUT_KEYS: dict[str, str] = {
    "general_vqa": "general_vqa",
    "robotics_related_vqa": "robotics_related_vqa",
    "spatial_reasoning": "spatial_reasoning_qa",
    "combined_pointing_spatial": (
        "combined_pointing_spatial_reasoning_qa"
    ),
}
PERMITTED_OBJECT_FIELDS = frozenset(
    {
        "canonical_class",
        "dominant_color",
        "visibility",
        "occlusion",
        "truncation",
        "hand_interaction",
    }
)
PERMITTED_QA_FIELDS = frozenset({"question", "answer"})
LOGGER = logging.getLogger(__name__)


def load_judge_prompt(project_root: Path, prompt_path: object) -> str:
    """Loads the configured Judge prompt as UTF-8 text."""

    return (project_root / str(prompt_path)).read_text(encoding="utf-8")


def load_generated_annotations(
    inference_scene_dir: Path,
    output_layout: dict[str, object],
    qa_count: int,
) -> dict[str, object]:
    """Loads the general caption and ordered QA files for one scene."""

    caption_layout = _as_dict(output_layout["general_captioning"])
    general_caption = _read_json_object(
        inference_scene_dir / str(caption_layout["filename"])
    )
    qa_groups: dict[str, list[dict[str, object]]] = {}
    for category, layout_key in QA_CATEGORY_LAYOUT_KEYS.items():
        layout = _as_dict(output_layout[layout_key])
        directory = inference_scene_dir / str(layout["directory"])
        prefix = str(layout["file_prefix"])
        slots = [
            _read_qa_item(directory / f"{prefix}{index}.json")
            for index in range(qa_count)
        ]
        qa_groups[category] = [item for item in slots if item is not None]
    return {
        "general_caption": general_caption,
        "qa": qa_groups,
    }


def prepare_judge_payload(
    source: SceneSource,
    metadata: dict[str, object],
    generated_annotations: dict[str, object],
) -> dict[str, object]:
    """Builds one complete image annotation package for the Judge."""

    objects = _as_dict(metadata["objects"])
    object_annotations: dict[str, dict[str, object]] = {}
    for index, (object_id, raw_item) in enumerate(objects.items()):
        item = _as_dict(raw_item)
        bounding_box = _as_dict(item["bounding_box"])
        record: dict[str, object] = {
            "object_id": object_id,
            "visual_tag": f"Object {index}",
            "canonical_class": item["canonical_class"],
            "bbox_2d": bounding_box["coordinates"],
            "attributes": _as_dict(item["attributes"]),
        }
        if "point_2d" in item:
            record["point_2d"] = item["point_2d"]
        if "region_caption" in item:
            record["region_caption"] = item["region_caption"]
        object_annotations[object_id] = record

    graph = _as_dict(metadata["spatial_graph"])
    relation_records = _without_descriptions(graph["relations"])
    metric_records = _without_descriptions(graph["metric_information"])
    return {
        "image_path": source.image_relative_path,
        "bboxing": source.bboxing,
        "pointing": source.pointing,
        "object_annotations": object_annotations,
        "region_captioning_results": {
            "scene_geometry": source.scene_geometry.get(
                "region_captions",
                [],
            ),
            "sidecar": source.region_captions,
        },
        "spatial_relations": relation_records,
        "metric_information": metric_records,
        "general_caption": generated_annotations["general_caption"],
        "qa": generated_annotations["qa"],
    }


def judge_visual_objects(
    payload: dict[str, object],
) -> list[dict[str, object]]:
    """Returns trusted boxes with zero-based visual labels for rendering."""

    object_annotations = _as_dict(payload["object_annotations"])
    return [
        {
            "object_id": object_id,
            "bbox_2d": _as_dict(item)["bbox_2d"],
            "display_label": _as_dict(item)["visual_tag"],
        }
        for object_id, item in object_annotations.items()
    ]


def render_judge_prompt(
    template: str,
    payload: dict[str, object],
) -> str:
    """Inserts the annotation package into the configured prompt sections."""

    replacements: dict[str, object] = {
        "ATTRIBUTES_INFO": {
            "bboxing": payload["bboxing"],
            "pointing": payload["pointing"],
            "object_annotations": payload["object_annotations"],
            "region_captioning_results": payload[
                "region_captioning_results"
            ],
        },
        "RELATIONS_INFO": {
            "spatial_relations": payload["spatial_relations"],
            "metric_information": payload["metric_information"],
        },
        "GENERAL_CAPTION_INFO": payload["general_caption"],
        "QA_INFO": payload["qa"],
    }
    prompt = template
    for placeholder, value in replacements.items():
        if placeholder not in prompt:
            raise ValueError(
                f"Judge prompt is missing placeholder {placeholder}"
            )
        prompt = prompt.replace(
            placeholder,
            json.dumps(value, ensure_ascii=False, indent=2),
        )
    return prompt


def request_judge_response(
    client: VlmClient,
    prompt: str,
    annotated_image: bytes,
    request_label: str | None = None,
    grounding_payload: dict[str, object] | None = None,
) -> str:
    """Requests Judge edits and optionally audits final QA for release."""

    response_schema = _judge_response_schema(grounding_payload)
    try:
        response = client.complete_with_images(
            system_prompt=None,
            user_prompt=prompt,
            images=[annotated_image],
            request_label=request_label,
            response_schema=response_schema,
        )
    except VlmOutputTruncated:
        if grounding_payload is None or not client.config.structured_output:
            raise
        # Review original QA without publishing partial edits from the cut-off response.
        LOGGER.warning("Judge edits were truncated; auditing original QA: request=%s", request_label)
        corrections = {
            "object_corrections": {},
            "qa_corrections": {category: {} for category in QA_CATEGORY_LAYOUT_KEYS},
        }
    else:
        if grounding_payload is None:
            return response
        corrections = normalize_judge_corrections(
            parse_judge_response(response), grounding_payload,
        )
    corrections = _audit_qa_grounding(
        client, grounding_payload, corrections, annotated_image, request_label,
    )
    return json.dumps(corrections, ensure_ascii=False)


def _judge_response_schema(payload: dict[str, object] | None) -> dict[str, object] | None:
    if payload is None:
        return None
    object_fields = PERMITTED_OBJECT_FIELDS
    if payload.get("preserve_grounding_labels", False):
        object_fields = object_fields - {"canonical_class"}
    object_patch = object_schema(
        dict.fromkeys(sorted(object_fields), TEXT), require_all=False,
    )
    qa_patch = object_schema(
        {**dict.fromkeys(sorted(PERMITTED_QA_FIELDS), TEXT), 'discard': {'type': 'boolean'}},
        require_all=False,
    )
    categories = {
        family: object_schema(
            {str(index): qa_patch for index, _ in enumerate(payload['qa'][family])},
            require_all=False,
        )
        for family in QA_CATEGORY_LAYOUT_KEYS
    }
    return object_schema({
        'object_corrections': object_schema(
            dict.fromkeys(payload['object_annotations'], object_patch), require_all=False,
        ),
        'qa_corrections': object_schema(categories),
    })


def _audit_qa_grounding(
    client: VlmClient,
    payload: dict[str, object],
    corrections: dict[str, object],
    annotated_image: bytes,
    request_label: str | None,
) -> dict[str, object]:
    """Discards final QA that fail an independent image-grounded review."""

    structured = client.config.structured_output
    questions = {}
    for category, items in payload["qa"].items():
        edits = corrections["qa_corrections"][category]
        questions[category] = {
            str(index): {
                field: edits.get(str(index), {}).get(field, item["qa"][field])
                for field in ("question", "answer")
            }
            for index, item in enumerate(items)
            if edits.get(str(index), {}).get("discard") is not True
        }
        for index, item in list(questions[category].items()):
            try:
                validate_natural_qa_text(
                    item["question"], item["answer"], "final QA audit",
                )
                original = items[int(index)]
                if structured and _changed_trusted_point(original['qa'], item):
                    raise ValueError('Judge edit changed a trusted point')
            except ValueError as error:
                edits[index] = {"discard": True}
                del questions[category][index]
                LOGGER.warning(
                    "QA discarded before grounding audit: request=%s "
                    "%s[%s] reason=%s",
                    request_label, category, index, error,
                )
            else:
                if structured:
                    item['provenance'] = original.get('provenance', {})
    if not any(questions.values()):
        return corrections
    allowed = {'ok', 'transitive', 'leakage', 'choices', 'ambiguous'}
    status_names = 'ok, transitive, leakage, choices, ambiguous'
    evidence_instruction = (
        'Do NOT review or reject supplied geometry, coordinates, distances, metric '
        'comparisons or object classes. They were already reviewed against separate '
        'trusted metadata that you do not have. Mere duplicate questions are also ok '
        'for this check.\n'
    )
    if structured:
        allowed.add('unsupported')
        status_names += ', unsupported'
        evidence_instruction = (
            'Use unsupported if the answer mentions an unselected object or claims an '
            'attribute, interaction, or relation that the question’s cited facts do not '
            'establish. Compare its provenance with the supplied object and spatial records. Visible '
            'objects are not automatically among the selected objects. Do not mark '
            'unsupported for harmless contextual scenery in a question stem. Do not derive '
            'geometry from the image to replace the supplied relations.\n'
            f'SELECTED OBJECTS: {json.dumps(payload["object_annotations"], ensure_ascii=False)}\n'
            f'RELATIONS: {json.dumps(payload["spatial_relations"], ensure_ascii=False)}\n'
            f'METRICS: {json.dumps(payload["metric_information"], ensure_ascii=False)}\n'
        )
    audit_schema = object_schema({
        category: object_schema(dict.fromkeys(items, {'enum': sorted(allowed)}))
        for category, items in questions.items()
    })
    audit = client.complete_with_images(
        system_prompt=None,
        user_prompt=(
            "Classify EVERY question ONLY for these dataset defects. "
            "Return JSON with exactly the same category and index keys as "
            f"QUESTIONS, replacing each item by ONE status string: {status_names}. Example: "
            '{"general_vqa":{"0":"ok","1":"choices"}}. '
            "No explanations, no rewrites, no other fields. Use ok unless "
            "one of these specific defects is present.\n"
            "transitive: the question states two premises and asks for a "
            "third relation deduced through an intermediate object.\n"
            "leakage: the stem gives the requested property or a synonym "
            "or implication. Examples: color of a black mouse; material "
            "of a metallic cup; state of a jar with its lid on; surface "
            "gap to an object it is touching; foreground vs background "
            "when asking which is closer to camera.\n"
            "choices: a non-obvious attribute question lacks four options "
            "and a letter answer, or its options overlap or are not "
            "visually distinguishable, or the chosen letter is incorrect. "
            "For EVERY multiple-choice question, read the selected option "
            "and verify that it is true in the image and each of the other "
            "three is false. If a description fits several visible objects "
            "with different correct answers, mark ambiguous. "
            "Sealed/closed overlap. Empty/full "
            "cannot mix with open/closed. Coffee overlaps dark liquid. "
            "Latex/nitrile cannot be distinguished in a photo. Clean, "
            "broken and stacked can all be true simultaneously.\n"
            "ambiguous: the target cannot be uniquely identified without "
            "using the queried attribute, or material is requested for "
            "a multi-material device without naming a specific component.\n"
            "Otherwise use ok. "
            f"{evidence_instruction}"
            f"QUESTIONS: {json.dumps(questions, ensure_ascii=False)}"
        ),
        images=[annotated_image],
        request_label=f"grounding:{request_label}",
        response_schema=audit_schema,
    )
    statuses = parse_judge_response(audit)
    if set(statuses) != set(questions):
        raise ValueError("QA audit must classify every category")
    for category, items in questions.items():
        reviewed = statuses[category]
        if not isinstance(reviewed, dict) or set(reviewed) != set(items):
            raise ValueError("QA audit must classify every question")
        for index, status in reviewed.items():
            if not isinstance(status, str) or status not in allowed:
                raise ValueError("QA audit returned an unknown status")
            if status == "ok":
                continue
            corrections["qa_corrections"][category][index] = {"discard": True}
            LOGGER.warning(
                "QA discarded by grounding audit: request=%s %s[%s] "
                "reason=%s",
                request_label, category, index, status,
            )
    return corrections


def _changed_trusted_point(
    source: dict[str, str], corrected: dict[str, str],
) -> bool:
    """Detects added, removed, or moved points after evidence validation."""

    def coordinates(value):
        return [(float(x), float(y)) for x, y in COORDINATE.findall(value)]

    return any(coordinates(source[field]) != coordinates(corrected[field])
               for field in ('question', 'answer'))


def parse_judge_response(raw_response: str) -> dict[str, object]:
    """Extracts the first JSON object from a non-empty Judge response."""

    response = raw_response.strip()
    if not response:
        raise ValueError("Judge response is empty")
    decoder = json.JSONDecoder()
    for start, character in enumerate(response):
        if character != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(response[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("Judge response contains no valid JSON object")


def normalize_judge_corrections(
    corrections: dict[str, object],
    payload: dict[str, object],
) -> dict[str, object]:
    """Removes unusable individual edits from a Judge correction response."""

    object_corrections, qa_corrections = _correction_containers(corrections)
    normalization_notes: list[str] = []

    source_objects = _as_dict(payload["object_annotations"])
    normalized_objects: dict[str, dict[str, object]] = {}
    for object_id, raw_fields in object_corrections.items():
        if object_id not in source_objects:
            normalization_notes.append(
                f"unknown corrected object_id: {object_id}"
            )
            continue
        if not isinstance(raw_fields, dict):
            normalization_notes.append(
                f"invalid object correction for {object_id}"
            )
            continue
        fields = raw_fields
        if not fields:
            normalization_notes.append(
                f"empty object correction for {object_id}"
            )
            continue
        for field, value in fields.items():
            if field == "canonical_class" and payload.get("preserve_grounding_labels", False):
                normalization_notes.append(f"grounding class retained for {object_id}")
                continue
            try:
                _validate_object_corrections(
                    {object_id: {field: value}},
                    source_objects,
                )
            except ValueError as error:
                normalization_notes.append(str(error))
                continue
            normalized_objects.setdefault(object_id, {})[field] = value

    source_qa = _as_dict(payload["qa"])
    normalized_qa: dict[str, dict[str, object]] = {
        category: {} for category in QA_CATEGORY_LAYOUT_KEYS
    }
    for category in QA_CATEGORY_LAYOUT_KEYS:
        items = qa_corrections[category]
        source_items = source_qa[category]
        if not isinstance(source_items, list):
            raise ValueError(
                f"source QA category must be a list: {category}"
            )
        for raw_index, raw_fields in items.items():
            try:
                _qa_index(raw_index, len(source_items), category)
            except ValueError as error:
                normalization_notes.append(str(error))
                continue
            if not isinstance(raw_fields, dict):
                normalization_notes.append(
                    f"invalid QA correction for "
                    f"{category}[{raw_index}]"
                )
                continue
            fields = raw_fields
            if not fields:
                normalization_notes.append(
                    f"empty QA correction for {category}[{raw_index}]"
                )
                continue
            if fields.get("discard") is True:
                normalized_qa[category][raw_index] = {"discard": True}
                continue
            for field, value in fields.items():
                try:
                    _validate_qa_corrections(
                        {category: {raw_index: {field: value}}},
                        source_qa,
                    )
                except ValueError as error:
                    normalization_notes.append(str(error))
                    continue
                normalized_qa[category].setdefault(raw_index, {})[
                    field
                ] = value

    _log_normalization_summary(normalization_notes)

    return {
        "object_corrections": normalized_objects,
        "qa_corrections": normalized_qa,
    }


def _log_normalization_summary(notes: list[str]) -> None:
    """Logs discarded Judge response content at debug level."""

    if not notes:
        return
    examples = "; ".join(notes[:3])
    remaining_count = len(notes) - 3
    suffix = (
        f"; and {remaining_count} more"
        if remaining_count > 0
        else ""
    )
    LOGGER.debug(
        "normalized Judge response: %d repairs or discarded edits (%s%s)",
        len(notes),
        examples,
        suffix,
    )


def validate_judge_corrections(
    corrections: dict[str, object],
    payload: dict[str, object],
) -> dict[str, object]:
    """Validates that Judge output is a minimal permitted source diff."""

    object_corrections, qa_corrections = _correction_containers(corrections)
    _validate_object_corrections(
        object_corrections,
        _as_dict(payload["object_annotations"]),
    )
    _validate_qa_corrections(
        qa_corrections,
        _as_dict(payload["qa"]),
    )
    for category, items in qa_corrections.items():
        for raw_index, fields in items.items():
            if set(fields) == {"discard"} and fields["discard"] is True:
                continue
            source = payload["qa"][category][int(raw_index)]["qa"]
            merged = {**source, **fields}
            validate_natural_qa_text(
                merged["question"], merged["answer"],
                f"{category}[{raw_index}]",
            )
    return corrections


def _correction_containers(
    corrections: dict[str, object],
) -> tuple[dict[str, object], dict[str, object]]:
    """Requires complete Judge response containers before processing edits."""

    expected_top_level = {"object_corrections", "qa_corrections"}
    if set(corrections) != expected_top_level:
        raise ValueError(
            "Judge response must contain only object_corrections and "
            "qa_corrections"
        )
    object_corrections = _as_dict(corrections["object_corrections"])
    qa_corrections = _as_dict(corrections["qa_corrections"])
    if set(qa_corrections) != set(QA_CATEGORY_LAYOUT_KEYS):
        raise ValueError(
            "qa_corrections must contain exactly the four configured "
            "categories"
        )
    for items in qa_corrections.values():
        _as_dict(items)
    return object_corrections, qa_corrections


def judge_output_path(
    output_root: Path,
    relative_scene_dir: Path,
    output_filename: object,
) -> Path:
    """Returns the configured correction path for one scene."""

    return output_root / relative_scene_dir / str(output_filename)


def _validate_object_corrections(
    corrections: dict[str, object],
    source_objects: dict[str, object],
) -> None:
    """Checks object corrections against IDs, fields, and source values."""

    for object_id, raw_fields in corrections.items():
        if object_id not in source_objects:
            raise ValueError(f"unknown corrected object_id: {object_id}")
        fields = _as_dict(raw_fields)
        if not fields:
            raise ValueError(f"empty object correction for {object_id}")
        if not set(fields).issubset(PERMITTED_OBJECT_FIELDS):
            raise ValueError(f"prohibited object correction for {object_id}")
        source = _as_dict(source_objects[object_id])
        source_attributes = _as_dict(source["attributes"])
        for field, value in fields.items():
            _require_corrected_text(value, f"{object_id}.{field}")
            source_value = (
                source.get(field)
                if field == "canonical_class"
                else source_attributes.get(field)
            )
            if value == source_value:
                raise ValueError(
                    f"unchanged value returned for {object_id}.{field}"
                )


def _validate_qa_corrections(
    corrections: dict[str, object],
    source_qa: dict[str, object],
) -> None:
    """Checks QA corrections against categories, indices, and source text."""

    for category, raw_items in corrections.items():
        items = _as_dict(raw_items)
        source_items = source_qa[category]
        if not isinstance(source_items, list):
            raise ValueError(f"source QA category must be a list: {category}")
        for raw_index, raw_fields in items.items():
            index = _qa_index(raw_index, len(source_items), category)
            fields = _as_dict(raw_fields)
            if not fields:
                raise ValueError(
                    f"empty QA correction for {category}[{raw_index}]"
                )
            if set(fields) == {"discard"} and fields["discard"] is True:
                continue
            if not set(fields).issubset(PERMITTED_QA_FIELDS):
                raise ValueError(
                    f"prohibited QA correction for {category}[{raw_index}]"
                )
            source_item = _as_dict(source_items[index])
            source_record = _as_dict(source_item["qa"])
            for field, value in fields.items():
                path = f"{category}[{raw_index}].{field}"
                _require_corrected_text(value, path)
                validate_natural_qa_field(value, field, path)
                if value == source_record[field]:
                    raise ValueError(f"unchanged value returned for {path}")


def _qa_index(raw_index: str, count: int, category: str) -> int:
    """Returns a canonical zero-based QA index within one source category."""

    try:
        index = int(raw_index)
    except ValueError as error:
        raise ValueError(
            f"invalid QA index for {category}: {raw_index}"
        ) from error
    if str(index) != raw_index or index < 0 or index >= count:
        raise ValueError(f"invalid QA index for {category}: {raw_index}")
    return index


def _require_corrected_text(value: object, path: str) -> None:
    """Requires one corrected field to contain non-empty text."""

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"corrected value must be non-empty text: {path}")


def _read_qa_item(path: Path) -> dict[str, object] | None:
    """Reads a generated QA record or an explicitly omitted question slot."""

    with path.open(encoding="utf-8") as source:
        item = json.load(source)
    if item is None:
        return None
    item = _as_dict(item)
    qa = _as_dict(item["qa"])
    for field in PERMITTED_QA_FIELDS:
        if not isinstance(qa.get(field), str):
            raise ValueError(f"{path} has no qa.{field} text")
    return item


def _read_json_object(path: Path) -> dict[str, object]:
    """Reads one required UTF-8 JSON object from disk."""

    with path.open(encoding="utf-8") as source:
        value = json.load(source)
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return value


def _without_descriptions(value: object) -> list[dict[str, object]]:
    """Copies structured relation records without marker-specific prose."""

    if not isinstance(value, list):
        raise ValueError("spatial graph records must be a list")
    return [
        {
            str(key): item
            for key, item in _as_dict(record).items()
            if key != "description"
        }
        for record in value
    ]


def _as_dict(value: object) -> dict[str, object]:
    """Returns a JSON object or raises for an incompatible schema value."""

    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value
