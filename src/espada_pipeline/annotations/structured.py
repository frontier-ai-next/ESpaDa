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


def compact_qa(response_ids: set[str], fact_paths: set[str]) -> dict[str, object]:
    """Constrains provenance fields to the supplied scene's references."""

    return object_schema({
        "q": TEXT,
        "a": TEXT,
        "choices": {"anyOf": [
            {"type": "array", "items": TEXT, "maxItems": 0},
            {"type": "array", "items": TEXT, "minItems": 4, "maxItems": 4},
        ]},
        "ids": _reference_array(response_ids),
        "facts": _reference_array(fact_paths),
    })


def _reference_array(values: set[str]) -> dict[str, object]:
    return {
        "type": "array", "items": {"enum": sorted(values)} if values else TEXT,
        "minItems": 1, "maxItems": max(1, len(values)),
    }


def qa_family(item: dict[str, object]) -> dict[str, object]:
    """Allows omissions when the scene cannot support every requested slot."""

    return {"type": "array", "items": item, "maxItems": 5}
