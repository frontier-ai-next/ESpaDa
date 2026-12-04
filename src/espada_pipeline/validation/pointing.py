"""Binds generated pointing text to immutable object coordinates."""

import re


POINT_TOKEN = re.compile(r"\{\{point:([^{}\r\n]+)\}\}")
COORDINATE = re.compile(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]")


class AnnotationRejected(RuntimeError):
    """Rejects unsupported annotations without another model request."""


def point_bindings(question: str, answer: str) -> dict[str, list[str]]:
    """Extracts ordered object IDs from internal pointing placeholders."""

    bindings = {
        "question": POINT_TOKEN.findall(question),
        "answer": POINT_TOKEN.findall(answer),
    }
    if not any(bindings.values()):
        raise AnnotationRejected("combined QA has no bound pointing token")
    if COORDINATE.search(question + answer):
        raise AnnotationRejected(
            "combined QA must use bound points, not numbers"
        )
    return bindings


def render_bound_points(
    items: list[dict[str, object]],
    objects: dict[str, dict[str, object]],
) -> None:
    """Replaces internal placeholders with trusted object points."""

    for item in items:
        provenance = item["provenance"]
        bindings = provenance.get("pointing")
        if bindings is None:
            continue
        unknown = set(provenance["object_ids"]) - set(objects)
        if unknown:
            raise AnnotationRejected(f"unknown object IDs: {sorted(unknown)}")
        for field, object_ids in bindings.items():
            for object_id in object_ids:
                if object_id not in objects or (
                    "point_2d" not in objects[object_id]
                ):
                    raise AnnotationRejected(
                        f"unknown trusted point: {object_id}"
                    )
                if object_id not in provenance["object_ids"]:
                    raise AnnotationRejected(
                        "point ID is absent from provenance"
                    )
                point_path = f"objects.{object_id}.point_2d"
                if point_path not in provenance["facts_used"]:
                    provenance["facts_used"].append(point_path)
                x, y = objects[object_id]["point_2d"]
                token = "{{point:" + object_id + "}}"
                item["qa"][field] = item["qa"][field].replace(
                    token, f"point [{x}, {y}]"
                )


def validate_bound_pointing(
    records: list[dict[str, object]],
    sources: list[dict[str, object]],
    objects: dict[str, dict[str, object]],
) -> None:
    """Checks final coordinates and modes against instance bindings."""

    modes = set()
    for index, (record, source) in enumerate(zip(records, sources)):
        bindings = source["provenance"].get("pointing")
        if bindings is None:
            raise AnnotationRejected(
                f"combined QA {index} has no point bindings"
            )
        for field in ("question", "answer"):
            expected = [objects[key]["point_2d"] for key in bindings[field]]
            actual = [
                [float(x), float(y)]
                for x, y in COORDINATE.findall(record[field])
            ]
            if actual != expected or POINT_TOKEN.search(record[field]):
                raise AnnotationRejected(
                    f"combined QA {index}: {field} changed point identity"
                )
        q_point = bool(bindings["question"])
        a_point = bool(bindings["answer"])
        if not q_point and not a_point:
            raise AnnotationRejected(f"combined QA {index} has no point")
        if re.search(r"\bpoint to\b", record["question"], re.IGNORECASE):
            if not a_point:
                raise AnnotationRejected(
                    "point-to request has no target point"
                )
        modes.add((q_point, a_point))
    if modes != {(True, False), (False, True), (True, True)}:
        raise AnnotationRejected(
            "combined QA set must use all three point modes"
        )
