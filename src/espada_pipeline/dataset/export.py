"""Builds and writes the final Judge-approved ESpaDa dataset."""

from __future__ import annotations

from pathlib import Path
import shutil

from ..annotations.vqa.specs import GENERAL_CAPTION_QUESTION
from ..validation.qa import shuffle_qa_choices, validate_natural_qa_text
from ..annotations.vlm_judge import QA_CATEGORY_LAYOUT_KEYS
from .io import write_json


def final_scene_name(index: int, layout: dict[str, object]) -> str:
    """Returns the configured one-based directory name for a final scene."""

    prefix = str(layout["scene_prefix"])
    width = int(layout["scene_index_width"])
    return f"{prefix}{index:0{width}d}"


def final_image_relative_path(scene_name: str, image_suffix: str) -> str:
    """Returns the dataset-root-relative path for one copied scene image."""

    normalized_suffix = image_suffix.lower()
    return (Path(scene_name) / f"{scene_name}{normalized_suffix}").as_posix()


def build_final_records(
    payload: dict[str, object],
    corrections: dict[str, object],
    image_relative_path: str,
) -> dict[str, object]:
    """Applies validated Judge corrections and builds public task records."""

    object_annotations = _as_dict(payload["object_annotations"])
    object_corrections = _as_dict(corrections["object_corrections"])
    labels_by_id = {
        object_id: _corrected_class(
            _as_dict(annotation),
            _as_dict(object_corrections.get(object_id, {})),
        )
        for object_id, annotation in object_annotations.items()
    }
    bbox_answers = [
        {
            "bbox_2d": list(_as_dict(annotation)["bbox_2d"]),
            "label": labels_by_id[object_id],
        }
        for object_id, annotation in object_annotations.items()
    ]
    pointing_answers = [
        {
            "point_2d": list(_as_dict(annotation)["point_2d"]),
            "label": labels_by_id[object_id],
        }
        for object_id, annotation in object_annotations.items()
        if "point_2d" in _as_dict(annotation)
    ]
    caption = _as_dict(payload["general_caption"])
    qa_groups = _as_dict(payload["qa"])
    qa_corrections = _as_dict(corrections["qa_corrections"])

    return {
        "bboxing": _task_record(
            image_relative_path,
            _annotation_question(
                [str(answer["label"]) for answer in bbox_answers],
                "Locate",
            ),
            bbox_answers,
        ),
        "pointing": _task_record(
            image_relative_path,
            _annotation_question(
                [str(answer["label"]) for answer in pointing_answers],
                "Point to",
            ),
            pointing_answers,
        ),
        "general_captioning": {
            "images": [image_relative_path],
            "question": GENERAL_CAPTION_QUESTION,
            "answer": caption["answer"],
        },
        "qa": {
            category: _corrected_qa_records(
                _as_list(qa_groups[category]),
                _as_dict(qa_corrections[category]),
                image_relative_path,
            )
            for category in QA_CATEGORY_LAYOUT_KEYS
        },
    }


def final_output_entries(
    scene_name: str,
    records: dict[str, object],
    layout: dict[str, object],
) -> list[tuple[Path, object]]:
    """Maps final task records to configured dataset-relative JSON paths."""

    scene_directory = Path(scene_name)
    entries = [
        (
            scene_directory / str(layout["bboxing_filename"]),
            records["bboxing"],
        ),
        (
            scene_directory / str(layout["pointing_filename"]),
            records["pointing"],
        ),
        (
            scene_directory / str(layout["general_captioning_filename"]),
            records["general_captioning"],
        ),
    ]
    qa_groups = _as_dict(records["qa"])
    qa_layout = _as_dict(layout["qa"])
    for category in QA_CATEGORY_LAYOUT_KEYS:
        category_layout = _as_dict(qa_layout[category])
        directory = scene_directory / str(category_layout["directory"])
        prefix = str(category_layout["file_prefix"])
        entries.extend(
            (directory / f"{prefix}{index}.json", record)
            for index, record in enumerate(_as_list(qa_groups[category]))
        )
    return entries


def export_final_scene(
    dataset_root: Path,
    source_image_path: Path,
    scene_name: str,
    records: dict[str, object],
    layout: dict[str, object],
) -> list[Path]:
    """Copies one image and writes all final annotation files."""

    image_relative_path = Path(
        final_image_relative_path(scene_name, source_image_path.suffix)
    )
    image_output_path = dataset_root / image_relative_path
    image_output_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_image_path, image_output_path)

    written_paths = [image_output_path]
    for relative_path, value in final_output_entries(
        scene_name,
        records,
        layout,
    ):
        output_path = dataset_root / relative_path
        write_json(output_path, value)
        written_paths.append(output_path)
    return written_paths


def _corrected_class(
    annotation: dict[str, object],
    correction: dict[str, object],
) -> str:
    """Returns the Judge-corrected canonical class for one object."""

    return str(
        correction.get("canonical_class", annotation["canonical_class"])
    )


def _annotation_question(labels: list[str], instruction: str) -> str:
    """Builds the standard localization question from final object labels."""

    unique_labels = list(dict.fromkeys(labels))
    return (
        f"{instruction} every instance of {', '.join(unique_labels)}. "
        "Return the answer in JSON."
    )


def _corrected_qa_records(
    items: list[object],
    corrections: dict[str, object],
    image_relative_path: str,
) -> list[dict[str, object]]:
    """Applies indexed Judge edits and removes QA provenance wrappers."""

    records = []
    for index, item in enumerate(items):
        qa = _as_dict(_as_dict(item)["qa"])
        correction = _as_dict(corrections.get(str(index), {}))
        if correction.get("discard") is True:
            continue
        question = str(correction.get("question", qa["question"]))
        answer = correction.get("answer", qa["answer"])
        validate_natural_qa_text(
            question,
            answer,
            f"final QA item {index}",
        )
        question, answer = shuffle_qa_choices(question, answer)
        records.append(
            _task_record(
                image_relative_path,
                question,
                answer,
            )
        )
    return records


def _task_record(
    image_relative_path: str,
    question: str,
    answer: object,
) -> dict[str, object]:
    """Builds the exact public three-field annotation record."""

    return {
        "images": [image_relative_path],
        "question": question,
        "answer": answer,
    }


def _as_dict(value: object) -> dict[str, object]:
    """Returns a JSON object or raises for an incompatible value."""

    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def _as_list(value: object) -> list[object]:
    """Returns a JSON array or raises for an incompatible value."""

    if not isinstance(value, list):
        raise ValueError("expected a JSON array")
    return value
