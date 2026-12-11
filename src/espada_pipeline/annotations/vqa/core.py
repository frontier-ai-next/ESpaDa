"""Prepares scenes and orchestrates VLM annotation tasks."""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path

from ...validation.pointing import COORDINATE
from ...validation.qa import (
    CHOICE_LABEL_PATTERN, validate_natural_qa_text,
)
from ..vlm_client import VlmClient, VlmOutputTruncated
from ..structured import TEXT, compact_qa, object_schema, qa_family
from .specs import (
    GENERAL_CAPTION_QUESTION,
    TASK_SPECS,
    TaskSpec,
    VqaGroupSpec,
)


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class SceneSource:
    """Contains joined file-backed inputs for one VLM scene."""

    relative_scene_dir: Path
    image_relative_path: str
    bboxing: dict[str, object]
    segmentation: dict[str, object]
    pointing: dict[str, object]
    scene_geometry: dict[str, object]
    object_attributes: object | None
    region_captions: object | None


def load_prompt_templates(
    project_root: Path,
    prompt_paths: dict[str, object],
) -> dict[str, str]:
    """Loads every configured prompt template as UTF-8 text."""

    return {
        key: (project_root / str(relative_path)).read_text(encoding="utf-8")
        for key, relative_path in prompt_paths.items()
    }


def load_scene_source(
    scene_geometry_path: Path,
    scene_geometry_root: Path,
    grounding_root: Path,
    segmentation_root: Path,
    enrichment_root: Path,
    filenames: dict[str, object],
) -> SceneSource:
    """Loads and joins all configured sidecars for one geometry scene."""

    relative_scene_dir = scene_geometry_path.parent.relative_to(
        scene_geometry_root
    )
    bboxing = _read_json_object(
        grounding_root
        / relative_scene_dir
        / str(filenames["bboxing"])
    )
    segmentation = _read_json_object(
        segmentation_root
        / relative_scene_dir
        / str(filenames["segmentation"])
    )
    pointing = _read_json_object(
        segmentation_root
        / relative_scene_dir
        / str(filenames["pointing"])
    )
    scene_geometry = _read_json_object(scene_geometry_path)
    object_attributes = _read_optional_json(
        enrichment_root
        / relative_scene_dir
        / str(filenames["object_attributes"])
    )
    region_captions = _read_optional_json(
        enrichment_root
        / relative_scene_dir
        / str(filenames["region_captions"])
    )
    image_relative_path = str(scene_geometry["images"][0])
    return SceneSource(
        relative_scene_dir=relative_scene_dir,
        image_relative_path=image_relative_path,
        bboxing=bboxing,
        segmentation=segmentation,
        pointing=pointing,
        scene_geometry=scene_geometry,
        object_attributes=object_attributes,
        region_captions=region_captions,
    )


def prepare_scene_metadata(
    source: SceneSource,
    min_object_count: int,
    max_object_count: int,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Builds canonical object metadata and a human-readable spatial graph."""

    selected_objects = [
        dict(item) for item in source.segmentation["selected_objects"]
    ]
    if not min_object_count <= len(selected_objects) <= max_object_count:
        raise ValueError(
            f"scene requires {min_object_count} to {max_object_count} "
            "selected objects, "
            f"found {len(selected_objects)}"
        )
    detections = source.bboxing["metadata"]["detections"]
    detections_by_id = {
        str(item["object_id"]): dict(item) for item in detections
    }
    geometry_objects = _records_by_object_id(
        source.scene_geometry.get("objects")
    )
    attribute_records = _records_by_object_id(
        source.scene_geometry.get("object_attributes")
    )
    attribute_records.update(
        _records_by_object_id(source.object_attributes)
    )
    region_records = _records_by_object_id(
        source.scene_geometry.get("region_captions")
    )
    region_records.update(_records_by_object_id(source.region_captions))
    points_by_id = _trusted_points_by_object_id(
        source.pointing,
        selected_objects,
    )

    objects: dict[str, dict[str, object]] = {}
    visual_objects: list[dict[str, object]] = []
    for selected in selected_objects:
        object_id = str(selected["object_id"])
        detection = detections_by_id[object_id]
        geometry_record = geometry_objects.get(object_id, {})
        attribute_record = attribute_records.get(object_id, {})
        region_record = region_records.get(object_id, {})
        canonical_class = _canonical_class(
            attribute_record,
            region_record,
            geometry_record,
            selected,
            detection,
        )
        bbox = list(detection["bbox_xyxy"])
        attributes = _object_attributes(
            selected,
            geometry_record,
            region_record,
            attribute_record,
        )
        region_caption = _region_caption(region_record)
        metadata: dict[str, object] = {
            "canonical_class": canonical_class,
            "bounding_box": {
                "format": "absolute pixels [x1, y1, x2, y2]",
                "coordinates": bbox,
            },
            "attributes": attributes,
        }
        if region_caption is not None:
            metadata["region_caption"] = region_caption
        if object_id in points_by_id:
            metadata["point_2d"] = points_by_id[object_id]
        objects[object_id] = metadata
        visual_objects.append(
            {
                "object_id": object_id,
                "bbox_2d": bbox,
                "display_label": canonical_class,
            }
        )
    spatial_graph = _human_readable_spatial_graph(
        source.scene_geometry,
        objects,
    )
    return (
        {
            "image_path": source.image_relative_path,
            "objects": objects,
            "spatial_graph": spatial_graph,
        },
        visual_objects,
    )


def payload_for_task(
    metadata: dict[str, object],
    payload_kind: str,
) -> dict[str, object]:
    """Selects only metadata fields required by one VLM task family."""

    if payload_kind == "captioning":
        return {}
    objects = metadata["objects"]
    graph = metadata["spatial_graph"]
    if payload_kind == "spatial":
        task_objects = {
            object_id: {
                key: value
                for key, value in item.items()
                if key != "point_2d"
            }
            for object_id, item in objects.items()
        }
        return {
            "image_path": metadata["image_path"],
            "objects": task_objects,
            "spatial_graph": graph,
        }

    include_points = payload_kind == "combined"
    task_objects = {}
    for object_id, item in objects.items():
        task_item = {
            key: value
            for key, value in item.items()
            if key != "point_2d" or include_points
        }
        if include_points and "point_2d" not in task_item:
            raise ValueError(f"trusted point_2d is missing for {object_id}")
        task_objects[object_id] = task_item
    task_graph: dict[str, object] = {
        "relations": graph["relations"],
    }
    if payload_kind in {"robotics", "combined"}:
        task_graph["metric_information"] = graph["metric_information"]
    return {
        "image_path": metadata["image_path"],
        "objects": task_objects,
        "spatial_graph": task_graph,
    }


def render_task_prompt(
    template: str,
    payload: dict[str, object],
) -> str:
    """Inserts a curated scene payload into one configured prompt template."""

    payload_text = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    placeholder = "{{INPUT_PAYLOAD_JSON}}"
    if placeholder in template:
        return template.replace(placeholder, payload_text)
    return f"{template.rstrip()}\n\nINPUT PAYLOAD\n{payload_text}\n"


def render_vqa_group_prompt(
    prompts: dict[str, str],
    group: VqaGroupSpec,
    metadata: dict[str, object],
) -> str:
    """Builds one prompt containing two task instructions and one scene payload."""

    task_sections = []
    for task_name in group.task_names:
        task = _task_by_name(task_name)
        task_sections.append(
            f"TASK {task.name}\n{prompts[task.prompt_key].strip()}"
        )
    payload = payload_for_task(metadata, group.payload_kind)
    payload_text = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    first_task, second_task = group.task_names
    return (
        "Generate both VQA families below independently. Apply the shared "
        "system rules to each family and produce at most five valid items per "
        "family.\n\n"
        f"{task_sections[0]}\n\n{task_sections[1]}\n\n"
        "Return only one JSON object with exactly these two keys:\n"
        f'{{"{first_task}":[ITEM,ITEM,ITEM,ITEM,ITEM],'
        f'"{second_task}":[ITEM,ITEM,ITEM,ITEM,ITEM]}}\n'
        "Each ITEM must have exactly this compact schema:\n"
        '{"q":"question stem","a":"answer sentence or choice letter",'
        '"choices":[], '
        '"ids":["technical_object_id"],'
        '"facts":["exact.metadata.path"]}\n'
        "For every requested multiple-choice question, including "
        "non-attribute questions, choices must contain exactly four "
        "unlabeled, mutually exclusive option strings in A-to-D order, "
        "with one grounded correct option, and a must be its letter. "
        "Non-obvious attribute questions must use this four-option format. "
        "For non-choice open or yes/no questions, choices is [] and a is the "
        "actual answer, never a letter. Keep q as the stem only; code appends "
        "the labeled choices. "
        "Use technical IDs only in ids and facts, never in q or a. Cite only the "
        "references that support the answer, once each. Do not add Markdown or any other keys.\n\n"
        f"INPUT PAYLOAD\n{payload_text}\n"
    )


def parse_task_response(
    raw_response: str,
    task: TaskSpec,
    image_relative_path: str,
) -> object:
    """Parses and validates one task response against its required schema."""

    parsed = json.loads(_without_code_fence(raw_response))
    if task.response_kind == "captioning":
        return _validate_captioning(parsed, image_relative_path)
    return _expand_compact_qa_array(
        parsed,
        image_relative_path,
        task.name,
    )


def parse_vqa_group_response(
    raw_response: str,
    group: VqaGroupSpec,
    image_relative_path: str,
) -> dict[str, list[dict[str, object]]]:
    """Parses two compact VQA arrays and expands their public records."""

    parsed = json.loads(_without_code_fence(raw_response))
    if not isinstance(parsed, dict) or set(parsed) != set(group.task_names):
        raise ValueError(
            "grouped VQA response must contain the exact requested family keys"
        )
    return {
        task_name: _expand_compact_qa_array(
            parsed[task_name],
            image_relative_path,
            task_name,
        )
        for task_name in group.task_names
    }


def generate_task_annotation(
    client: VlmClient,
    task: TaskSpec,
    prompts: dict[str, str],
    metadata: dict[str, object],
    image_bytes: bytes,
    max_validation_attempts: int = 3,
    request_label: str | None = None,
) -> object:
    """Regenerates one VLM annotation within its validation attempt limit."""

    if max_validation_attempts <= 0:
        raise ValueError("max_validation_attempts must be positive")
    if task.payload_kind == "captioning":
        metadata = {"image_path": metadata["image_path"]}
        base_user_prompt = prompts[task.prompt_key]
    else:
        payload = payload_for_task(metadata, task.payload_kind)
        base_user_prompt = render_task_prompt(prompts[task.prompt_key], payload)
    if task.response_kind == "qa_array":
        base_user_prompt = (
            f"{base_user_prompt.rstrip()}\n\n"
            "Return a JSON array of at most five valid compact items. "
            "Each item "
            "must have exactly this schema: "
            '{"q":"question stem","a":"answer sentence or choice letter",'
            '"choices":[], '
            '"ids":["technical_object_id"],'
            '"facts":["exact.metadata.path"]}. '
            "For every requested multiple-choice question, including "
            "non-attribute questions, put exactly four unlabeled, mutually "
            "exclusive option strings in choices, in A-to-D order, with one "
            "grounded correct option and its letter in a. Non-obvious "
            "attribute questions must use this four-option format. For "
            "non-choice open or yes/no questions use choices=[] and an "
            "actual answer. "
            "Keep q as the stem only; code appends the labeled choices. "
            "Use technical IDs only in ids and facts."
        )
    if task.response_kind == 'qa_array':
        response_schema = qa_family(compact_qa(*_qa_references(metadata)))
    else:
        response_schema = object_schema({'answer': TEXT})
    user_prompt = base_user_prompt
    system_prompt = prompts["system"] if task.use_system_prompt else None
    for attempt in range(1, max_validation_attempts + 1):
        raw_response = ""
        try:
            raw_response = client.complete(
                system_prompt,
                user_prompt,
                image_bytes,
                request_label,
                response_schema=response_schema,
            )
            if task.response_kind == "qa_array":
                raw_response = _repair_choice_items(
                    client, raw_response, metadata, image_bytes, request_label,
                    task_name=task.name,
                )
            return parse_task_response(
                raw_response,
                task,
                str(metadata["image_path"]),
            )
        except ValueError as error:
            if attempt == max_validation_attempts:
                raise ValueError(
                    f"task {task.name} response remained invalid after "
                    f"{max_validation_attempts} attempts: {error}"
                ) from error
            LOGGER.warning(
                "rejected task %s response for %s on attempt %d: %s; "
                "regenerating",
                task.name,
                metadata["image_path"],
                attempt,
                error,
            )
            user_prompt = _regeneration_prompt(
                base_user_prompt,
                error,
                attempt + 1,
                raw_response,
                metadata,
                captioning=task.response_kind == "captioning",
            )
    raise RuntimeError("VLM validation loop ended unexpectedly")


def generate_vqa_group_annotation(
    client: VlmClient,
    group: VqaGroupSpec,
    prompts: dict[str, str],
    metadata: dict[str, object],
    image_bytes: bytes,
    max_validation_attempts: int = 3,
    request_label: str | None = None,
) -> dict[str, list[dict[str, object]]]:
    """Generates and validates two VQA families through one endpoint request."""

    if max_validation_attempts <= 0:
        raise ValueError("maximum validation attempts must be positive")
    base_user_prompt = render_vqa_group_prompt(prompts, group, metadata)
    references = _qa_references(metadata)
    response_schema = object_schema(dict.fromkeys(
        group.task_names, qa_family(compact_qa(*references)),
    ))
    max_items = 5
    user_prompt = base_user_prompt
    for attempt in range(1, max_validation_attempts + 1):
        raw_response = ""
        try:
            raw_response = client.complete(
                prompts["system"],
                user_prompt,
                image_bytes,
                request_label,
                json_object_on_truncation=True,
                response_schema=response_schema,
            )
            raw_response = _repair_choice_items(
                client, raw_response, metadata, image_bytes, request_label,
                expected_groups=group.task_names,
            )
            return parse_vqa_group_response(
                raw_response,
                group,
                str(metadata["image_path"]),
            )
        except ValueError as error:
            if attempt == max_validation_attempts:
                raise ValueError(
                    f"VQA group {group.name} response remained invalid after "
                    f"{max_validation_attempts} attempts: {error}"
                ) from error
            LOGGER.warning(
                "rejected VQA group %s response for %s on attempt %d: %s; "
                "regenerating",
                group.name,
                metadata["image_path"],
                attempt,
                error,
            )
            user_prompt = _regeneration_prompt(
                base_user_prompt,
                error,
                attempt + 1,
                raw_response,
                metadata,
            )
            if isinstance(error, VlmOutputTruncated) and client.config.structured_output:
                max_items = 2 if max_items > 2 else 1
                item = compact_qa(*references, max_text_length=240)
                response_schema = object_schema(dict.fromkeys(
                    group.task_names, qa_family(item, max_items=max_items),
                ))
                user_prompt += f"\nKeep at most {max_items} brief questions per family, or return an empty array."
    raise RuntimeError("VQA group validation loop ended unexpectedly")


def _qa_references(metadata: dict[str, object]) -> tuple[set[str], set[str]]:
    """Lists metadata paths that may supply answer facts for compact QA."""

    objects = metadata['objects']
    graph = metadata['spatial_graph']
    paths = {
        item['path'] for kind in ('relations', 'metric_information')
        for item in graph[kind]
    }
    for ident, value in objects.items():
        prefix = f'objects.{ident}'
        paths.update(
            f'{prefix}.{key}' for key in ('canonical_class', 'region_caption', 'point_2d')
            if value.get(key) is not None
        )
        paths.update(
            f'{prefix}.attributes.{key}' for key, entry in value['attributes'].items()
            if entry is not None
        )
    return set(objects), paths


def _repair_choice_items(
    client: VlmClient,
    raw_response: str,
    metadata: dict[str, object],
    image_bytes: bytes,
    request_label: str | None,
    *,
    expected_groups: tuple[str, ...] | None = None,
    task_name: str | None = None,
) -> str:
    """Reviews at most the configured number of items from valid task containers."""

    parsed = json.loads(_without_code_fence(raw_response))
    if expected_groups is not None:
        if not isinstance(parsed, dict) or set(parsed) != set(expected_groups):
            raise ValueError('grouped VQA response must contain the exact requested family keys')
        groups = [(family, parsed[family]) for family in expected_groups]
    else:
        groups = [(task_name, parsed)]
    if any(not isinstance(items, list) or len(items) > 5 for _, items in groups):
        raise ValueError('compact VQA response must contain at most 5 items per family')
    ids, facts = _qa_references(metadata)
    schema = {'anyOf': [compact_qa(ids, facts), {'type': 'null'}]}
    seen_stems: set[str] = set()
    for family, items in groups:
        rejected = []
        for index, item in enumerate(items):
            required = {"q", "a", "ids", "facts"}
            if not isinstance(item, dict) or not required <= set(item):
                continue
            if not isinstance(item["facts"], list):
                continue
            problem = None
            try:
                question, answer = _compact_qa_text(item)
                validate_natural_qa_text(question, answer, "qa")
            except ValueError as error:
                if not any(term in str(error) for term in (
                    "choice", "answer clue",
                )):
                    continue
                problem = str(error)
            else:
                if len(CHOICE_LABEL_PATTERN.findall(question)) == 4:
                    problem = (
                        "verify that exactly one choice is visibly true, "
                        "the distractors are exclusive and the stem has no "
                        "answer clues"
                    )
            if problem is None:
                continue
            LOGGER.info(
                "repairing choice item: image=%s index=%d reason=%s",
                metadata["image_path"], index, problem,
            )
            graph = metadata["spatial_graph"]
            spatial_facts = [
                fact for fact in (
                    graph["relations"] + graph["metric_information"]
                ) if fact["path"] in item["facts"]
            ]
            prompt = (
                "Fix this ONE question using the image and object evidence. "
                f"Review reason: {problem}\n"
                "Return null if this question cannot be made unambiguous, "
                "visually answerable and free of answer clues. Otherwise "
                "return exactly one JSON object with q, a, choices, ids "
                "and facts. Preserve the intended objects, requested task "
                "and answer fact, including the metric type, relation, "
                "comparison criterion and reference objects. Preserve any "
                "explicitly named counting subset; do not broaden or narrow "
                "the set being counted. Keep every existing trusted point "
                "coordinate exactly as supplied in its original field and "
                "role: q, each choice, or a. Do not remove, round, move or "
                "replace a point with an object description. In multiple "
                "choice, points already in q or choices must remain there "
                "and a must remain the correct letter. Use canonical_class "
                "for any class noun without adding an answer-bearing class, "
                "attribute or relation to an identifier. Keep technical IDs "
                "out of q and a; do not invent object IDs or evidence facts. "
                "Return null if these requirements cannot be supported by "
                "the supplied evidence. "
                "Preserve already valid response formats. Keep requested "
                "four-option multiple-choice questions, including "
                "non-attribute questions, in that format with one grounded "
                "correct option and three mutually exclusive distractors. "
                "For a material, "
                "state or other non-obvious attribute, choices MUST contain "
                "exactly four unlabeled, mutually exclusive options, one "
                "true and three plausible but clearly false here. Set a "
                "to the correct A/B/C/D letter. For a non-choice yes/no or "
                "visible observation use choices=[] and its actual answer. "
                "No unknown or overlapping alternatives (held/grasped, "
                "wet/soaked, or visible/truncated). If four exclusive "
                "values are impossible, return null instead of changing "
                "the requested format or adding another question. "
                "Do not infer motion "
                "or distinguish nitrile/latex from a photo. The stem q "
                "must not include the answer value, synonyms or implied "
                "clues. Identify the object independently by position or "
                "other visible details. No transitive deduction.\n"
                f"ITEM: {json.dumps(item, ensure_ascii=False)}\n"
                "OBJECT EVIDENCE: "
                f"{json.dumps(metadata['objects'], ensure_ascii=False)}\n"
                f"SPATIAL FACTS: {json.dumps(spatial_facts)}"
            )
            try:
                response = client.complete(
                    "Return only one JSON object with exactly the keys q, a, "
                    "choices, ids, facts, or JSON null. Do not include "
                    "explanations, reasoning, Markdown or code fences. Follow "
                    "the supplied evidence and preservation requirements; "
                    "return null when they cannot be satisfied.",
                    prompt, image_bytes, request_label, response_schema=schema,
                )
                corrected = json.loads(_without_code_fence(response))
                if corrected is None:
                    raise ValueError(problem)
                if not isinstance(corrected, dict) or not required <= set(corrected):
                    raise ValueError("QA review must return a compact item or null")
                question, answer = _compact_qa_text(corrected)
                validate_natural_qa_text(question, answer, "reviewed QA")
            except ValueError as error:
                LOGGER.warning(
                    "QA omitted after review: image=%s index=%d reason=%s",
                    metadata["image_path"], index, error,
                )
                rejected.append(index)
            else:
                items[index] = corrected
        for index in reversed(rejected):
            del items[index]
        if client.config.structured_output:
            items[:] = _filter_structured_qa(
                items, metadata, ids, facts, family, seen_stems=seen_stems,
            )
    return json.dumps(parsed, ensure_ascii=False)


def _filter_structured_qa(
    items: list[object], metadata: dict[str, object], object_ids: set[str],
    fact_paths: set[str], family: str | None, *,
    seen_stems: set[str] | None = None,
) -> list[dict[str, object]]:
    """Keeps grounded references and unique stems after model decoding."""

    seen = set() if seen_stems is None else seen_stems
    accepted = []
    commands = {'point', 'find', 'locate', 'name', 'identify', 'count', 'choose'}
    requires_spatial_evidence = family in {
        'spatial_reasoning_qa', 'combined_pointing_spatial_reasoning_qa',
    }
    graph = metadata['spatial_graph']
    spatial_paths = {
        item['path'] for kind in ('relations', 'metric_information')
        for item in graph[kind]
    }
    for item in items:
        if not isinstance(item, dict):
            continue
        question = item.get('q')
        if not isinstance(question, str) or not question.strip():
            continue
        stem = ' '.join(question.casefold().split())
        if stem in seen or ('?' not in stem and stem.split()[0] not in commands):
            continue
        if not all(
            isinstance(item.get(key), list) and item[key]
            and all(isinstance(entry, str) and entry in allowed for entry in item[key])
            for key, allowed in (('ids', object_ids), ('facts', fact_paths))
        ):
            LOGGER.warning(
                'QA omitted with unknown provenance: image=%s', metadata['image_path'],
            )
            continue
        try:
            natural_question, answer = _compact_qa_text(item)
            validate_natural_qa_text(natural_question, answer, "qa")
        except ValueError as error:
            LOGGER.warning(
                "QA omitted after validation: image=%s reason=%s",
                metadata["image_path"], error,
            )
            continue
        citations = list(dict.fromkeys(item['ids']))
        if any(path.startswith('objects.') and not any(
            path.startswith(f'objects.{ident}.') for ident in citations
        ) for path in item['facts']):
            continue
        if requires_spatial_evidence and spatial_paths.isdisjoint(item['facts']):
            LOGGER.warning(
                'QA omitted without spatial evidence: image=%s', metadata['image_path'],
            )
            continue
        if not _has_trusted_points(item, metadata['objects'], family):
            LOGGER.warning(
                'QA omitted with unbound point: image=%s', metadata['image_path'],
            )
            continue
        seen.add(stem)
        accepted.append({
            **item, 'ids': citations, 'facts': list(dict.fromkeys(item['facts'])),
        })
    return accepted


def _has_trusted_points(
    item: dict[str, object], objects: dict[str, dict[str, object]], family: str | None,
) -> bool:
    choices = item.get('choices', [])
    if not isinstance(choices, list):
        return False
    fragments = [item['q'], item.get('a'), *choices]
    coordinates = [
        (float(x), float(y))
        for value in fragments if isinstance(value, str)
        for x, y in COORDINATE.findall(value)
    ]
    if not coordinates:
        return family != 'combined_pointing_spatial_reasoning_qa'
    trusted = {
        tuple(objects[ident]['point_2d']) for ident in item['ids']
        if objects[ident].get('point_2d') is not None
    }
    return set(coordinates) <= trusted


def _regeneration_prompt(
    base_user_prompt: str,
    validation_error: ValueError,
    attempt: int,
    raw_response: str,
    metadata: dict[str, object],
    captioning: bool = False,
) -> str:
    """Requests correction of rejected JSON while retaining prior repairs."""

    feedback = (
        f"{base_user_prompt.rstrip()}\n\n"
        f"REGENERATION ATTEMPT {attempt}\n"
        "The previous response was rejected by output validation for this "
        f"reason: {validation_error}\n"
    )
    if isinstance(validation_error, VlmOutputTruncated):
        return (
            f"{feedback}"
            "Return the complete JSON in a shorter response. Use concise "
            "sentences, omit marginal details, and avoid repetition."
        )
    if captioning:
        return (
            f"{feedback}"
            "Describe the original image and return only a JSON object "
            "with one non-empty answer string. Do not generate a question "
            "or add other fields."
            f"\n\nPREVIOUS RESPONSE TO CORRECT\n{raw_response}\n"
        )
    if any(term in str(validation_error) for term in (
        "attribute question", "choices", "choice answer", "answer clue",
    )):
        return (
            f"{feedback}"
            "Repair ALL affected questions in the previous JSON, not just "
            "the first one. Preserve the original family instructions and "
            "requested response formats. Keep the JSON schema, family keys "
            "and order of retained items. Never add items or pad omitted "
            "slots. "
            "Each item must retain q, a, ids, facts and may add choices. "
            "Every question asking for material, state, visibility, "
            "occlusion, "
            "truncation or interaction type must include a choices array "
            "with exactly four unlabeled option strings. Keep q as the stem. "
            "Put only the correct uppercase "
            "letter in a. Use one supported value and three plausible, "
            "mutually exclusive and clearly false alternatives for this "
            "object. Held/grasped are synonyms, not distinct options; "
            "touching "
            "and holding overlap unless touching explicitly excludes holding. "
            "No unknown, partial yes, or all/none-of-the-above choices. "
            "Keep requested four-option multiple-choice questions, including "
            "non-attribute questions, in that format. Do not convert "
            "non-choice questions to multiple choice unnecessarily. "
            "For non-choice questions set choices=[] and write the actual "
            "answer in a, never a letter without choices. "
            "If four distinct alternatives cannot be justified from the "
            "image, omit that candidate instead of changing the requested "
            "format or adding another question. Do not ask about motion or "
            "distinguish nitrile from latex "
            "from a single frame. Remove the queried value, synonyms and "
            "implied clues from the stem; for color do not name that color "
            "in the object description. Keep independent unique references. "
            "Never use transitive deduction. Preserve already valid items, "
            "coordinates and their evidence. Update ids/facts only if the "
            "candidate changes. Return the entire corrected JSON only.\n\n"
            "OBJECT EVIDENCE\n"
            f"{json.dumps(metadata['objects'], ensure_ascii=False)}\n\n"
            f"PREVIOUS RESPONSE TO CORRECT\n{raw_response}\n"
        )
    if "exposes technical reference" in str(validation_error):
        object_descriptions = {
            object_id: {
                key: value for key, value in item.items()
                if key in {"canonical_class", "region_caption", "point_2d"}
            }
            for object_id, item in metadata["objects"].items()
        }
        return (
            f"REGENERATION ATTEMPT {attempt}\n"
            "You are editing an existing annotation, not generating new QA. "
            f"Validation found: {validation_error}\n"
            "Rewrite the question and answer text in the previous JSON below. "
            "Remove ALL technical object IDs and annotation references "
            "from every q/a (or question/answer) field, including "
            "parenthesized IDs. "
            "Resolve each ID to its own object record and use canonical_class "
            "as the object noun in both question and answer. Use region_caption "
            "only to qualify that noun with supported visible details, never "
            "to replace it with another class. For repeated objects, use "
            "distinctive appearance and position so the intended instance "
            "remains unambiguous; do not merely replace every ID by its "
            "class. Do not reveal the queried property, its synonyms or "
            "implied "
            "clues in the new description. Preserve four-option questions and "
            "their letter-only answers. "
            "Preserve the meaning, coordinates, item order, family keys, ids "
            "and facts fields. Technical IDs must remain only in ids/facts, "
            "never in question or answer text. Check every question and "
            "answer "
            "before returning the complete corrected JSON, with no Markdown."
            "\n\nOBJECT DESCRIPTIONS FOR RESOLVING REFERENCES\n"
            f"{json.dumps(object_descriptions, ensure_ascii=False)}"
            f"\n\nPREVIOUS RESPONSE TO CORRECT\n{raw_response}\n"
        )
    return (
        f"{feedback}"
        "Correct the reported problem in the previous response below and "
        "return the complete JSON with the required schema and item count. "
        "Keep already corrected question and answer text, including visual "
        "descriptions and coordinates. Do not reintroduce technical object "
        "IDs into any question or answer. If provenance facts are missing, "
        "cite the existing input metadata supporting the question and answer; "
        "combined items require at least two distinct facts: the point and "
        "the spatial evidence. Direct spatial questions may cite one fact. "
        "Do not invent facts or change valid items unnecessarily. "
        "Return only the requested JSON."
        f"\n\nPREVIOUS RESPONSE TO CORRECT\n{raw_response}\n"
    )


def output_entries_for_task(
    output_root: Path,
    relative_scene_dir: Path,
    task: TaskSpec,
    output_layout: dict[str, object],
    result: object,
) -> list[tuple[Path, object]]:
    """Maps one validated task result to its configured JSON output files."""

    scene_output_dir = output_root / relative_scene_dir
    layout = output_layout[task.name]
    if task.response_kind == "captioning":
        return [(scene_output_dir / str(layout["filename"]), result)]
    if not isinstance(result, list):
        raise ValueError("VQA task result must be a list before output splitting")
    task_output_dir = scene_output_dir / str(layout["directory"])
    file_prefix = str(layout["file_prefix"])
    return [
        (
            task_output_dir / f"{file_prefix}{index}.json",
            result[index] if index < len(result) else None,
        )
        for index in range(5)
    ]


def output_entries_for_vqa_group(
    output_root: Path,
    relative_scene_dir: Path,
    group: VqaGroupSpec,
    output_layout: dict[str, object],
    results: dict[str, list[dict[str, object]]],
) -> list[tuple[Path, object]]:
    """Maps grouped results to the existing per-family output file layout."""

    entries = []
    for task_name in group.task_names:
        task = _task_by_name(task_name)
        entries.extend(
            output_entries_for_task(
                output_root,
                relative_scene_dir,
                task,
                output_layout,
                results[task_name],
            )
        )
    return entries


def _read_json_object(path: Path) -> dict[str, object]:
    """Reads one required JSON object from disk."""

    with path.open(encoding="utf-8") as source:
        value = json.load(source)
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return value


def _read_optional_json(path: Path) -> object | None:
    """Reads one optional JSON value when its configured sidecar exists."""

    if not path.exists():
        return None
    with path.open(encoding="utf-8") as source:
        return json.load(source)


def _records_by_object_id(value: object) -> dict[str, dict[str, object]]:
    """Indexes common object-record containers by explicit technical ID."""

    if isinstance(value, list):
        records: dict[str, dict[str, object]] = {}
        for item in value:
            if not isinstance(item, dict):
                continue
            object_id = item.get("object_id", item.get("id"))
            if object_id is not None:
                records[str(object_id)] = dict(item)
        return records
    if not isinstance(value, dict):
        return {}
    for key in (
        "objects",
        "attributes",
        "object_attributes",
        "region_captions",
        "results",
        "answer",
    ):
        if key in value:
            nested = _records_by_object_id(value[key])
            if nested:
                return nested
    if "object_id" in value or "id" in value:
        object_id = value.get("object_id", value.get("id"))
        return {str(object_id): dict(value)}
    return {
        str(key): dict(item)
        for key, item in value.items()
        if isinstance(item, dict)
    }


def _trusted_points_by_object_id(
    pointing: dict[str, object],
    selected_objects: list[dict[str, object]],
) -> dict[str, list[object]]:
    """Maps saved trusted points to objects without deriving coordinates."""

    answers = [dict(item) for item in pointing["answer"]]
    explicit = {
        str(item["object_id"]): list(item["point_2d"])
        for item in answers
        if "object_id" in item
    }
    if len(explicit) == len(answers):
        return explicit
    if len(answers) != len(selected_objects):
        return explicit
    return {
        str(selected["object_id"]): list(answer["point_2d"])
        for selected, answer in zip(selected_objects, answers)
    }


def _canonical_class(*records: dict[str, object]) -> str:
    """Returns the first explicit canonical class from ordered metadata."""

    for record in records:
        nested = record.get("attributes")
        candidates = [record.get("canonical_class")]
        if isinstance(nested, dict):
            candidates.append(nested.get("canonical_class"))
        for candidate in candidates:
            if candidate is not None and str(candidate).strip():
                return str(candidate).strip()
    raise ValueError("selected object has no canonical_class")


def _object_attributes(*records: dict[str, object]) -> dict[str, object]:
    """Collects semantic attributes while excluding pipeline bookkeeping."""

    attributes: dict[str, object] = {}
    semantic_keys = {
        "visibility",
        "occlusion",
        "truncation",
        "hand_interaction",
        "dominant_color",
    }
    for record in records:
        nested = record.get("attributes")
        if isinstance(nested, dict):
            attributes.update(
                {
                    str(key): value
                    for key, value in nested.items()
                    if key != "canonical_class"
                }
            )
        for key in semantic_keys:
            if key in record:
                attributes[key] = record[key]
    optional_record = records[-1]
    reserved = {
        "id",
        "object_id",
        "label",
        "canonical_class",
        "attributes",
        "caption",
        "region_caption",
        "description",
        "text",
        "bbox_2d",
        "bbox_xyxy",
        "point_2d",
    }
    attributes.update(
        {
            str(key): value
            for key, value in optional_record.items()
            if key not in reserved
        }
    )
    return attributes


def _region_caption(record: dict[str, object]) -> str | None:
    """Returns one object region caption from common explicit caption fields."""

    for key in ("region_caption", "caption", "description", "text"):
        value = record.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return None


def _human_readable_spatial_graph(
    scene_geometry: dict[str, object],
    objects: dict[str, dict[str, object]],
) -> dict[str, object]:
    """Converts resolved pair records into explained relation and metric facts."""

    relations: list[dict[str, object]] = []
    metrics: list[dict[str, object]] = []
    metric_paths: set[str] = set()
    for pair in scene_geometry.get("pairs", []):
        source_id = str(pair.get("source_id", pair.get("object1")))
        target_id = str(pair.get("target_id", pair.get("object2")))
        if not _pair_is_relevant(source_id, target_id, objects):
            continue
        source_reference = _object_reference(source_id, objects)
        target_reference = _object_reference(target_id, objects)
        pair_status = str(pair.get("status", "resolved"))
        default_status = (
            "resolved" if pair_status == "partially_resolved" else pair_status
        )
        for relation in _relation_records(pair.get("relations", [])):
            status = str(relation.get("status", default_status))
            resolvable = bool(
                relation.get("resolvable", pair.get("resolvable", True))
            )
            if status != "resolved" or not resolvable:
                continue
            relation_type = str(
                relation.get("type", relation.get("relation", ""))
            )
            if not relation_type or relation_type in {
                "on", "supports", "inside", "partially_inside", "contains",
                "touching", "occludes", "occluded_by",
            }:
                continue
            item: dict[str, object] = {
                "path": (
                    f"relations.{source_id}->{target_id}.relations."
                    f"{relation_type}"
                ),
                "relation_type": relation_type,
                "description": _relation_description(
                    source_reference,
                    target_reference,
                    relation_type,
                ),
                "status": "resolved",
                "resolvable": True,
            }
            if "strength" in relation:
                item["strength"] = relation["strength"]
            relations.append(item)
            for metric_name, metric_value in _metric_records(relation):
                _append_metric(
                    metrics,
                    metric_paths,
                    source_id,
                    target_id,
                    source_reference,
                    target_reference,
                    metric_name,
                    metric_value,
                )
        for metric_name, metric_value in _metric_records(pair):
            _append_metric(
                metrics,
                metric_paths,
                source_id,
                target_id,
                source_reference,
                target_reference,
                metric_name,
                metric_value,
            )
    return {"relations": relations, "metric_information": metrics}


def _pair_is_relevant(
    source_id: str,
    target_id: str,
    objects: dict[str, dict[str, object]],
) -> bool:
    """Reports whether a pair joins selected objects or one selected object to ego."""

    ego_names = {"ego", "camera", "viewer", "robot", "humanoid"}
    selected = set(objects)
    return (
        source_id in selected and target_id in selected
    ) or (
        source_id in selected and target_id.casefold() in ego_names
    ) or (
        target_id in selected and source_id.casefold() in ego_names
    )


def _object_reference(
    object_id: str,
    objects: dict[str, dict[str, object]],
) -> str:
    """Names graph endpoints by canonical class and supplied attributes."""

    if object_id in objects:
        item = objects[object_id]
        class_name = str(item["canonical_class"]).strip()
        attributes = item["attributes"]
        descriptors = [
            str(attributes[key]).strip()
            for key in ("dominant_color", "material")
            if _is_reference_descriptor(attributes.get(key))
        ]
        descriptors.append(class_name)
        return f"the {' '.join(descriptors)}"
    return "the humanoid at the camera position"


def _is_reference_descriptor(value: object) -> bool:
    """Reports whether an attribute is useful in a natural object reference."""

    if not isinstance(value, str) or not value.strip():
        return False
    return value.strip().casefold() not in {
        "none",
        "null",
        "unknown",
        "n/a",
        "not visible",
    }


def _relation_records(value: object) -> list[dict[str, object]]:
    """Normalizes list and mapping relation containers into record objects."""

    if isinstance(value, list):
        return [dict(item) for item in value if isinstance(item, dict)]
    if not isinstance(value, dict):
        return []
    records = []
    for relation_type, detail in value.items():
        if isinstance(detail, dict):
            records.append({"type": relation_type, **detail})
        else:
            records.append({"type": relation_type, "strength": detail})
    return records


def _relation_description(
    source_reference: str,
    target_reference: str,
    relation_type: str,
) -> str:
    """Formats one normalized qualitative relation as an English sentence."""

    phrases = {
        "left_of": "is left of",
        "right_of": "is right of",
        "above": "is above",
        "below": "is below",
        "in_front_of": "is in front of",
        "behind": "is behind",
        "near": "is near",
        "far": "is far from",
        "on": "is on",
        "supports": "supports",
        "inside": "is inside",
        "partially_inside": "is partially inside",
        "contains": "contains",
        "touching": "is touching",
        "occludes": "occludes",
        "occluded_by": "is occluded by",
        "larger_than": "is larger than",
        "smaller_than": "is smaller than",
        "taller_than": "is taller than",
        "shorter_than": "is shorter than",
    }
    phrase = phrases.get(relation_type, f"has relation {relation_type} to")
    sentence = f"{source_reference} {phrase} {target_reference}."
    return sentence[0].upper() + sentence[1:]


def _metric_records(container: dict[str, object]) -> list[tuple[str, object]]:
    """Extracts named metric measurements from common relation containers."""

    records: list[tuple[str, object]] = []
    for key in ("metrics", "measurements", "metric_information"):
        nested = container.get(key)
        if isinstance(nested, dict):
            records.extend((str(name), value) for name, value in nested.items())
        elif isinstance(nested, list):
            for item in nested:
                if not isinstance(item, dict):
                    continue
                name = item.get("type", item.get("name"))
                if name is not None:
                    records.append((str(name), item))
    known_names = {
        "center_distance",
        "surface_distance",
        "horizontal_distance",
        "vertical_distance",
        "view_axis_distance",
        "ego_distance",
        "camera_distance",
    }
    records.extend(
        (str(key), value)
        for key, value in container.items()
        if key in known_names
    )
    return records


def _append_metric(
    metrics: list[dict[str, object]],
    metric_paths: set[str],
    source_id: str,
    target_id: str,
    source_reference: str,
    target_reference: str,
    metric_name: str,
    metric_value: object,
) -> None:
    """Appends one deduplicated human-readable metric graph fact."""

    path = f"relations.{source_id}->{target_id}.metrics.{metric_name}"
    if path in metric_paths:
        return
    metric_paths.add(path)
    measurement = _human_readable_measurement(metric_name, metric_value)
    metric_label = metric_name.replace("_", " ")
    metrics.append(
        {
            "path": path,
            "metric_type": metric_name,
            "measurement": measurement,
            "description": (
                f"The {metric_label} between {source_reference} and "
                f"{target_reference} is {measurement}."
            ),
        }
    )


def _human_readable_measurement(
    metric_name: str,
    value: object,
) -> str:
    """Formats one metric value with approximate human-readable units."""

    if isinstance(value, dict):
        for key in ("human_readable", "rounded_value", "display_value"):
            if key in value and isinstance(value[key], str):
                return _approximately(str(value[key]))
        if "meters" in value:
            return _format_distance_meters(float(value["meters"]))
        if "value_m" in value:
            return _format_distance_meters(float(value["value_m"]))
        if "value" in value:
            unit = str(value.get("unit", "meters"))
            numeric_value = value["value"]
            if isinstance(numeric_value, (int, float)):
                if unit in {"m", "meter", "meters"}:
                    return _format_distance_meters(float(numeric_value))
                return _approximately(f"{numeric_value:g} {unit}")
            return _approximately(str(numeric_value))
    if isinstance(value, (int, float)) and "distance" in metric_name:
        return _format_distance_meters(float(value))
    return _approximately(str(value))


def _format_distance_meters(value: float) -> str:
    """Formats a metric distance in centimeters below one meter."""

    if abs(value) < 1.0:
        return f"approximately {value * 100:.0f} cm"
    return f"approximately {value:.2f} m"


def _approximately(value: str) -> str:
    """Adds approximate wording when a supplied display value lacks it."""

    lowered = value.casefold()
    if any(word in lowered for word in ("approx", "about", "rough", "nearly")):
        return value
    return f"approximately {value}"


def _without_code_fence(value: str) -> str:
    """Removes one surrounding Markdown code fence before strict JSON parsing."""

    stripped = value.strip()
    if not stripped.startswith("```"):
        return stripped
    lines = stripped.splitlines()
    if len(lines) < 3 or lines[-1].strip() != "```":
        return stripped
    return "\n".join(lines[1:-1]).strip()


def _task_by_name(task_name: str) -> TaskSpec:
    """Returns the configured task specification for one exact family name."""

    return next(task for task in TASK_SPECS if task.name == task_name)


def _compact_qa_text(item: dict[str, object]) -> tuple[object, object]:
    """Renders compact options and maps an exact option value to its letter."""

    question = item["q"]
    answer = item["a"]
    choices = item.get("choices", [])
    if not isinstance(choices, list) or (
        choices and (
            len(choices) not in {2, 4}
            or not all(
                isinstance(value, str) and value.strip()
                for value in choices
            )
        )
    ):
        raise ValueError("choices must be empty or four non-empty strings")
    if choices:
        choices = [
            value.strip().removeprefix(f"{letter}. ")
            for letter, value in zip("ABCD", choices)
        ]
        options = " ".join(
            f"{letter}. {value.strip()}"
            for letter, value in zip("ABCD", choices)
        )
        if not isinstance(question, str) or not question.strip():
            raise ValueError("choice question must have a non-empty stem")
        question = f"{question.rstrip()} {options}"
        if isinstance(answer, str):
            for letter, choice in zip("ABCD", choices):
                if answer.strip().rstrip(".").casefold() == (
                    choice.strip().rstrip(".").casefold()
                ):
                    answer = letter
                    break
    return question, answer


def _expand_compact_qa_array(
    value: object,
    image_relative_path: str,
    task_name: str,
) -> list[dict[str, object]]:
    """Validates compact QA items and expands them into public records."""

    if not isinstance(value, list) or len(value) > 5:
        raise ValueError("compact VQA response must contain at most 5 items")
    expanded = []
    single_fact_count = 0
    for item in value:
        required_keys = {"q", "a", "ids", "facts"}
        if not isinstance(item, dict) or set(item) not in (
            required_keys, required_keys | {"choices"},
        ):
            raise ValueError(
                "each compact VQA item must contain q, a, ids, and facts"
            )
        if not all(
            isinstance(item[key], list)
            and bool(item[key])
            and all(
                isinstance(entry, str) and bool(entry.strip())
                for entry in item[key]
            )
            for key in ("ids", "facts")
        ):
            raise ValueError(
                "compact ids and facts must be non-empty string arrays"
            )
        question, answer = _compact_qa_text(item)
        facts = item["facts"]
        if (
            task_name == "combined_pointing_spatial_reasoning_qa"
            and len(facts) < 2
        ):
            single_fact_count += 1
        expanded.append(
            {
                "qa": {
                    "images": [image_relative_path],
                    "question": question,
                    "answer": answer,
                },
                "provenance": {
                    "object_ids": item["ids"],
                    "facts_used": item["facts"],
                },
            }
        )
    validated = _validate_qa_array(expanded, image_relative_path)
    if single_fact_count:
        LOGGER.warning(
            "QA accepted with one metadata fact: image=%s task=%s items=%d",
            image_relative_path,
            task_name,
            single_fact_count,
        )
    return validated


def _validate_captioning(
    value: object,
    image_relative_path: str,
) -> dict[str, object]:
    """Validates caption JSON and adds the ESpaDa image field."""

    if not isinstance(value, dict) or set(value) != {"answer"}:
        raise ValueError("caption response must contain only answer")
    if not isinstance(value["answer"], str) or not value["answer"].strip():
        raise ValueError("caption answer must be a non-empty string")
    return {
        "images": [image_relative_path],
        "question": GENERAL_CAPTION_QUESTION,
        "answer": value["answer"],
    }


def _validate_qa_array(
    value: object,
    image_relative_path: str,
) -> list[dict[str, object]]:
    """Validates up to five accepted QA and provenance records."""

    if not isinstance(value, list) or len(value) > 5:
        raise ValueError(
            "VQA response must be a JSON array of at most 5 items"
        )
    for item in value:
        if not isinstance(item, dict) or set(item) != {"qa", "provenance"}:
            raise ValueError("each VQA item must contain qa and provenance")
        qa = item["qa"]
        provenance = item["provenance"]
        if not isinstance(qa, dict) or set(qa) != {
            "images",
            "question",
            "answer",
        }:
            raise ValueError("each qa must contain images, question, and answer")
        if qa["images"] != [image_relative_path]:
            raise ValueError("qa.images must contain the exact input image path")
        validate_natural_qa_text(
            qa["question"],
            qa["answer"],
            "qa",
        )
        if not isinstance(provenance, dict) or set(provenance) != {
            "object_ids",
            "facts_used",
        }:
            raise ValueError(
                "each provenance must contain object_ids and facts_used"
            )
        if not all(
            isinstance(provenance[key], list)
            for key in ("object_ids", "facts_used")
        ):
            raise ValueError("provenance fields must be JSON arrays")
    return value
