"""JSON schemas for opt-in constrained annotation decoding."""

from __future__ import annotations


TEXT: dict[str, object] = {"type": "string", "minLength": 1}


def object_schema(
    properties: dict[str, object], *, require_all: bool = True,
) -> dict[str, object]:
    """Returns a closed object schema with required or optional named fields."""

    return {
        "type": "object",
        "properties": properties,
        "required": list(properties) if require_all else [],
        "additionalProperties": False,
    }


def compact_qa(
    response_ids: set[str], fact_paths: set[str], *, max_text_length: int | None = None,
) -> dict[str, object]:
    """Constrains provenance fields to the supplied scene's references."""

    text = TEXT if max_text_length is None else {**TEXT, "maxLength": max_text_length}
    return object_schema({
        "q": text,
        "a": text,
        "choices": {"anyOf": [
            {"type": "array", "items": text, "maxItems": 0},
            {"type": "array", "items": text, "minItems": 4, "maxItems": 4},
        ]},
        "ids": _reference_array(response_ids, limit=6),
        "facts": _reference_array(fact_paths, limit=8),
    })


def _reference_array(values: set[str], *, limit: int) -> dict[str, object]:
    return {
        "type": "array", "items": {"enum": sorted(values)} if values else TEXT,
        "minItems": 1, "maxItems": max(1, min(len(values), limit)),
    }


def qa_family(item: dict[str, object], *, max_items: int = 5) -> dict[str, object]:
    """Allows omissions when the scene cannot support every requested slot."""

    return {"type": "array", "items": item, "maxItems": max_items}
