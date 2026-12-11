"""Execute deterministic queries and render evidence-linked training examples."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from math import isclose, isfinite
import os
from pathlib import Path

from .inventory import Evidence, QueryScope, Status, TaskTargets, center, resolve, valid_box
from .store import digest_json, load_snapshot
from ..pipeline.storage import atomic_write_json

_OPERATORS = {
    "localize", "attribute", "relation", "compare", "select", "count", "select_unique",
}
_SELECTION_OPERATORS = {"select", "count", "select_unique"}
_INVERSE_RELATIONS = {
    "left_of": "right_of", "right_of": "left_of",
    "above": "below", "below": "above",
    "in_front_of": "behind", "behind": "in_front_of",
    "larger_than": "smaller_than", "smaller_than": "larger_than",
    "taller_than": "shorter_than", "shorter_than": "taller_than",
    "near": "near", "far": "far",
}


@dataclass(frozen=True)
class QuerySpec:
    operator: str
    scope: QueryScope
    targets: tuple[str, ...] = ()
    predicate: str | None = None
    anchor: str | None = None
    key: str | None = None
    expected: object = None
    fact_ids: tuple[str, ...] = ()
    frame: str | None = None
    requires: tuple[str, ...] = ()
    formats: tuple[str, ...] = ("text", "box", "point", "mask", "multiple_choice")

    def __post_init__(self):
        if self.operator not in _OPERATORS:
            raise ValueError(f"unknown query operator: {self.operator}")
        if len(set(self.targets)) != len(self.targets):
            raise ValueError("duplicate target IDs")
        if set(self.formats) - {"text", "box", "point", "mask", "multiple_choice"}:
            raise ValueError("unknown answer format")
        if len(set(self.fact_ids)) != len(self.fact_ids):
            raise ValueError("duplicate fact IDs")
        if self.operator in _SELECTION_OPERATORS:
            if bool(self.key) == bool(self.predicate):
                raise ValueError("selection needs one attribute key or relation predicate")
            if self.targets:
                raise ValueError("selection candidates are defined by scope")
        if bool(self.predicate) != bool(self.anchor):
            raise ValueError("a relation requires both a predicate and an anchor")
        if self.operator == "compare" and len(set(self.fact_ids)) != 2:
            raise ValueError("comparison requires two distinct measurement facts")

    @classmethod
    def from_dict(cls, data: dict):
        scope = dict(data["scope"])
        if "object_ids" in scope:
            scope["object_ids"] = tuple(scope["object_ids"])
        if scope.get("region") is not None:
            scope["region"] = tuple(scope["region"])
        return cls(**{
            **data, "scope": QueryScope(**scope),
            **{name: tuple(data[name]) for name in (
                "targets", "fact_ids", "requires", "formats",
            ) if name in data},
        })


@dataclass(frozen=True)
class AnswerSpec:
    status: str
    value: object
    object_ids: tuple[str, ...]
    evidence: tuple[dict, ...]
    scope: QueryScope
    reason: str
    alternatives: dict = field(default_factory=dict)
    negative_options: tuple[dict, ...] = ()


def _observed_fact(obj: dict, key: str, value, *, frame="semantic", units="unitless") -> Evidence:
    source = obj["source"]
    return Evidence(digest_json([obj["id"], key, value, source, frame, units]), (obj["id"],),
                    key, frame, units, source["name"], source["version"],
                    "scene observation", Status.SUPPORTED, value)


def _ref(obj: dict, *, show_label=True) -> str:
    if obj["bbox"] is None:
        return obj["label"] if show_label else "object of unknown position"
    x, y = center(obj["bbox"])
    label = obj["label"] if show_label else "object"
    return f"{label} centered near ({x:g}, {y:g})"


def _known_value(value) -> bool:
    return value is not None and not (
        isinstance(value, str) and value.strip().casefold() in {"", "unknown"}
    )


def _temporal_context(fact: Evidence) -> tuple:
    return fact.frame, fact.frame_index, fact.timestamp


class _QueryScene:
    """Parse each fact once and index it by its ordered participants and predicate."""

    def __init__(self, scene: dict):
        self.inventory = scene["inventory"]
        self.objects = {obj["id"]: obj for obj in self.inventory["objects"]}
        if len(self.objects) != len(self.inventory["objects"]):
            raise ValueError("duplicate scene object ID")
        self.facts: dict[str, Evidence] = {}
        for item in scene.get("facts", []):
            fact = Evidence(**item)
            if set(fact.object_ids) - self.objects.keys():
                raise ValueError(f"fact references missing object: {fact.id}")
            previous = self.facts.pop(fact.id, None)
            if previous is not None and previous != fact:
                raise ValueError(f"duplicate fact ID with different content: {fact.id}")
            self.facts[fact.id] = fact
        self.order = {ident: index for index, ident in enumerate(self.facts)}
        self.by_subject: dict[tuple[tuple[str, ...], str], list[Evidence]] = {}
        for fact in self.facts.values():
            self.by_subject.setdefault((tuple(fact.object_ids), fact.predicate), []).append(fact)

    def about(self, subjects, predicate) -> list[Evidence]:
        return self.by_subject.get((tuple(subjects), predicate), [])


def execute(scene: dict, query: QuerySpec) -> AnswerSpec:
    """Execute one query against a stored scene."""
    return _execute(_QueryScene(scene), query)


def _execute(scene: _QueryScene, query: QuerySpec) -> AnswerSpec:
    inventory = scene.inventory
    objects = scene.objects
    members = {obj["id"]: obj for obj in query.scope.members(inventory)}
    if query.anchor and query.anchor not in objects:
        raise ValueError(f"unknown anchor: {query.anchor}")
    if set(query.targets) - members.keys():
        raise ValueError("unknown target or target outside the scope")
    facts = scene.facts
    if set(query.fact_ids) - facts.keys():
        raise ValueError("unknown or superseded fact ID")

    used = []
    matched = []
    negatives = []
    alternatives = {}

    def answer(status, value, reason):
        return AnswerSpec(
            status, value, tuple(matched), tuple(asdict(item) for item in used),
            query.scope, reason, alternatives, tuple(negatives),
        )

    def attribute_records(ident):
        return [
            fact for fact in scene.about((ident,), f"attribute:{query.key}")
            if query.frame is None or fact.frame == query.frame
        ]

    def attr(obj):
        records = attribute_records(obj["id"])
        reviews = [fact for fact in records if fact.source == "review"]
        if reviews:
            # The last explicit human edit supersedes earlier edits of this attribute.
            latest = reviews[-1]
            value = latest.value if latest.status == Status.SUPPORTED else None
            return value if _known_value(value) else None, [latest], False
        if records:
            values = [fact.value for fact in records
                      if fact.status == Status.SUPPORTED and _known_value(fact.value)]
            if not values:
                return None, records, False
            value = values[0]
            conflict = (
                len({_temporal_context(fact) for fact in records}) > 1
                or any(item != value for item in values[1:])
                or any(fact.status == Status.CONTRADICTED and fact.value == value
                       for fact in records)
            )
            return None if conflict else value, records, conflict
        value = obj["label"] if query.key == "label" else obj["attributes"].get(query.key)
        if not _known_value(value) or query.frame not in {None, "semantic"}:
            return None, [], False
        return value, [_observed_fact(obj, f"attribute:{query.key}", value)], False

    def relation_records(ident):
        records = scene.about((ident, query.anchor), query.predicate)
        inverse = _INVERSE_RELATIONS.get(query.predicate)
        if inverse:
            records = sorted(
                records + scene.about((query.anchor, ident), inverse),
                key=lambda fact: scene.order[fact.id],
            )
        return [
            fact for fact in records if fact.units == "unitless"
            and (query.frame is None or fact.frame == query.frame)
        ]

    def relation(ident):
        records = relation_records(ident)
        if len({_temporal_context(fact) for fact in records}) > 1:
            return Status.UNKNOWN, records, True
        status, conflict = resolve(records)
        return status, records, conflict

    def uncertain_region_member(obj):
        return query.scope.kind == "region" and obj["bbox"] is None

    def ambiguous_reference(ident, *, show_label=True):
        obj = objects[ident]
        return bool(obj.get("possible_duplicates")) or any(
            other_id != ident and _ref(other, show_label=show_label)
            == _ref(obj, show_label=show_label) for other_id, other in objects.items()
        )

    if query.fact_ids and query.operator != "compare":
        relevant = relation_records if query.predicate else attribute_records
        relevant_members = members if query.operator in _SELECTION_OPERATORS else query.targets
        evidence_ids = {fact.id for ident in relevant_members for fact in relevant(ident)}
        if set(query.fact_ids) - evidence_ids:
            raise ValueError("fact ID does not match the query's scope, predicate or frame")

    if query.operator == "compare":
        measures = [facts[ident] for ident in query.fact_ids]
        used.extend(measures)
        a, b = measures
        if a.predicate != b.predicate or _temporal_context(a) != _temporal_context(b):
            raise ValueError("incompatible measurement semantics or frame")
        if query.frame is not None and a.frame != query.frame:
            raise ValueError("measurement outside the requested frame")
        participants = tuple(dict.fromkeys(ident for fact in measures for ident in fact.object_ids))
        if set(participants) - members.keys():
            raise ValueError("measurement outside the scope")
        if any(uncertain_region_member(objects[ident]) for ident in participants):
            return answer("unknown", None, "measurement participant has unknown region membership")
        if any(fact.status != Status.SUPPORTED for fact in measures):
            return answer("unknown", None, "measurement is unresolved")

        def measurement(fact):
            units = {"m": ("metric", 1.0), "cm": ("metric", .01),
                     "px": ("pixels", 1.0), "rank": ("rank", 1.0)}
            if fact.units not in units:
                raise ValueError("incompatible measurement units")
            if type(fact.value) not in (int, float) or not isfinite(fact.value):
                raise ValueError("comparison requires finite scalar measurements")
            dimension, factor = units[fact.units]
            return dimension, fact.value * factor

        left_dimension, left = measurement(a)
        right_dimension, right = measurement(b)
        if left_dimension != right_dimension:
            raise ValueError("incompatible measurement units")
        for estimate, expected in ((a, left), (b, right)):
            for fact in scene.about(estimate.object_ids, estimate.predicate):
                if fact.id == estimate.id or _temporal_context(fact) != _temporal_context(estimate):
                    continue
                if fact.status == Status.UNKNOWN:
                    continue
                if fact not in used:
                    used.append(fact)
                if fact.status == Status.CONTRADICTED:
                    return answer("ambiguous", None, "measurement is contradicted")
                dimension, alternative = measurement(fact)
                if dimension != left_dimension or not isclose(alternative, expected):
                    return answer("ambiguous", None, "conflicting measurements")
        if any(ambiguous_reference(ident) for ident in participants):
            return answer("ambiguous", None, "measurement participants lack a unique visual reference")
        matched.extend(participants)
        value = "equal" if isclose(left, right) else ("greater" if left > right else "less")
        return answer("supported", value, "compatible recorded measurements")

    if query.operator in {"localize", "attribute", "relation"}:
        if len(query.targets) != 1:
            raise ValueError(f"{query.operator} requires exactly one target")
        ident = query.targets[0]
        obj = members[ident]
        if uncertain_region_member(obj):
            return answer("unknown", None, "target has unknown region membership")
        required = query.requires or (("box",) if query.operator == "localize" else ())
        try:
            TaskTargets(query.scope, (ident,), required).validate(inventory)
        except ValueError as error:
            return answer("unknown", None, str(error))
        if query.operator == "relation":
            if not query.predicate or ident == query.anchor:
                raise ValueError("relation requires a predicate and a distinct anchor")
            status, records, conflict = relation(ident)
            used.extend(records)
            matched.extend((ident, query.anchor))
            if status == Status.UNKNOWN:
                return answer("ambiguous" if conflict else "unknown", None, "relation unresolved")
            if ambiguous_reference(ident) or ambiguous_reference(query.anchor):
                return answer("ambiguous", None, "relation participants lack a unique visual reference")
            return answer("supported", status == Status.SUPPORTED, "explicit relation evidence")
        if query.operator == "attribute":
            if not query.key:
                raise ValueError("attribute requires a key")
            if obj["bbox"] is None:
                return answer("unknown", None, "attribute target has no pixel reference")
            value, records, conflict = attr(obj)
            used.extend(records)
            matched.append(ident)
            if conflict:
                return answer("ambiguous", None, "conflicting attribute evidence")
            if value is None:
                return answer("unknown", None, "attribute is unobserved")
            if ambiguous_reference(ident, show_label=False):
                return answer("ambiguous", None, "attribute target lacks a unique pixel reference")
            return answer("supported", value, "recorded attribute")
        if obj["bbox"] is None or not valid_box(obj["bbox"], inventory["image_size"]):
            return answer("unknown", None, "target has no valid pixel reference")
        if ambiguous_reference(ident):
            return answer("ambiguous", None, "target lacks a unique visual reference")
        matched.append(ident)
        alternatives.update(_localization_values(obj, inventory["image_size"]))
        if not alternatives:
            return answer("unknown", None, "no localization evidence")
        used.extend(_localization_evidence(obj, alternatives))
        return answer("supported", _ref(obj), "pixel evidence for the selected target")

    if query.anchor and ambiguous_reference(query.anchor):
        return answer("ambiguous", None, "anchor lacks a unique visual reference")
    unknown = []
    show_labels = query.key != "label"
    for ident, obj in sorted(members.items(), key=lambda item: _ref(item[1], show_label=show_labels)):
        if ident == query.anchor:
            continue
        if query.key:
            value, records, conflict = attr(obj)
            status = Status.UNKNOWN if value is None else (
                Status.SUPPORTED if value == query.expected else Status.CONTRADICTED
            )
        else:
            status, records, conflict = relation(ident)
        used.extend(records)
        if status == Status.SUPPORTED:
            if uncertain_region_member(obj) or set(query.requires) - set(obj["capabilities"]):
                unknown.append(ident)
            else:
                matched.append(ident)
        elif status == Status.UNKNOWN:
            unknown.append(ident)
            if conflict:
                return answer("ambiguous", None, "conflicting candidate evidence")
        elif not uncertain_region_member(obj):
            negatives.append({
                "candidate": _ref(obj, show_label=show_labels), "object_id": ident,
                "status": "contradicted",
                "evidence": [{"id": item.id, "source": item.source} for item in records],
            })
    if query.predicate and len({_temporal_context(fact) for fact in used}) > 1:
        return answer("ambiguous", None, "candidate relations use incompatible frames or times")
    if any(ambiguous_reference(ident, show_label=show_labels) for ident in matched):
        return answer("ambiguous", None, "unresolved object identity")
    if query.operator == "select_unique" and len(matched) > 1:
        return answer("ambiguous", None, "multiple matching objects")
    if unknown:
        return answer("unknown", None, "candidate evidence includes unknowns")
    if query.scope.kind != "objects" and not query.scope.complete:
        return answer("unknown", None, "scope coverage is unverified")
    if query.scope.kind == "objects" and any(
        ambiguous_reference(ident, show_label=show_labels)
        for ident in members if ident != query.anchor
    ):
        return answer("ambiguous", None, "candidate set lacks distinct visual references")
    if query.operator == "count":
        return answer("supported", len(matched), "all members evaluated")
    if query.operator == "select_unique":
        if not matched:
            return answer("unknown", None, "no matching object")
        obj = objects[matched[0]]
        alternatives.update(_localization_values(obj, inventory["image_size"]))
        used.extend(_localization_evidence(obj, alternatives))
        return answer("supported", _ref(obj, show_label=show_labels), "one matching object")
    return answer("supported", [_ref(objects[ident], show_label=show_labels) for ident in matched],
                  "all members evaluated")


def _localization_values(obj, image_size):
    values = {}
    if "box" in obj["capabilities"] and obj["bbox"] is not None and valid_box(obj["bbox"], image_size):
        values["bbox"] = obj["bbox"]
    point = obj["point"]
    if "point" in obj["capabilities"] and point is not None and len(point) == 2 and all(
        0 <= coordinate < size for coordinate, size in zip(point, image_size)
    ):
        values["point"] = point
    if "mask" in obj["capabilities"] and obj["mask"]:
        values["mask"] = obj["mask"]
    return values


def _localization_evidence(obj, values):
    return [
        _observed_fact(obj, f"localization:{key}", value, frame="image",
                       units="unitless" if key == "mask" else "px")
        for key, value in values.items()
    ]


def _question(scene: _QueryScene, query: QuerySpec, result: AnswerSpec) -> str:
    objects = scene.objects
    if query.operator == "compare":
        a, b = [scene.facts[key] for key in query.fact_ids]
        refs = [" and ".join(_ref(objects[ident]) for ident in fact.object_ids) for fact in (a, b)]
        return f"Is the {a.predicate} for {refs[0]} greater, less, or equal to that for {refs[1]}?"
    if query.operator == "localize":
        return f"Locate the {_ref(objects[query.targets[0]])}."
    if query.operator == "attribute":
        target = _ref(objects[query.targets[0]], show_label=False)
        return f"What is the {query.key.replace('_', ' ')} of the {target}?"
    condition = f"{query.key} equals {query.expected}"
    if query.predicate:
        relation_text = {
            "left_of": "to the left of", "right_of": "to the right of",
            "far": "far from", "above": "above", "below": "below",
            "near": "near", "in_front_of": "in front of", "behind": "behind",
            "larger_than": "larger than", "smaller_than": "smaller than",
            "taller_than": "taller than", "shorter_than": "shorter than",
        }.get(query.predicate, f"in the {query.predicate.replace('_', ' ')} relation to")
        frame = result.evidence[0]["frame"] if result.evidence else query.frame
        condition = f"{relation_text} {_ref(objects[query.anchor])}"
        if frame not in {None, "semantic"}:
            condition += f" in {frame.replace('_', ' ')} coordinates"
    if query.operator == "relation":
        return f"Is the {_ref(objects[query.targets[0]])} {condition}?"
    if query.scope.kind == "objects":
        scope = ", ".join(sorted(
            _ref(objects[ident], show_label=query.key != "label")
            for ident in query.scope.object_ids if ident != query.anchor
        ))
    elif query.scope.kind == "region":
        scope = f"the pixel region {list(query.scope.region)}"
    else:
        scope = "the visible frame"
    prompt = {"count": "How many objects", "select": "Which objects", "select_unique": "Which single object"}
    return f"{prompt[query.operator]} in {scope} satisfy this condition: {condition}?"


def export_queries(snapshot: Path, queries: list[QuerySpec], output: Path, *, source_path=None):
    scene = load_snapshot(snapshot, verify_media=True)
    path = (snapshot.parent / scene["image"]["path"]).resolve()
    image = os.path.relpath(path, output.parent.resolve()).replace(os.sep, "/")
    examples, refused = [], []
    indexed = _QueryScene(scene)
    objects = indexed.objects
    for query in queries:
        result = _execute(indexed, query)
        encoded = asdict(query)
        identifier = digest_json([scene["scene_id"], encoded])
        if result.status != "supported":
            refused.append({"id": identifier, "query": encoded, "result": asdict(result)})
            continue
        question = _question(indexed, query, result)
        previous_count = len(examples)
        provenance = {
            "status": result.status, "object_ids": list(result.object_ids),
            "evidence": [{"id": item["id"], "source": item["source"]} for item in result.evidence],
            "object_categories": sorted({objects[ident]["label"] for ident in result.object_ids}),
            "relations": [query.predicate] if query.predicate else [],
            "query": encoded, "execution": asdict(result), "images": [image],
        }
        def append(form, prompt, answer, task, **extra):
            examples.append({
                **provenance, **extra, "id": f"{identifier}:{form}", "task": task,
                "question": prompt, "answer": answer,
            })

        if "text" in query.formats and query.operator != "localize":
            append("text", question, result.value, "qa")
        for form, key, label in (("box", "bbox", "bbox_2d"), ("point", "point", "point_2d"),
                                 ("mask", "mask", "mask")):
            if form not in query.formats or key not in result.alternatives:
                continue
            value = result.alternatives[key]
            if key == "mask":
                value = os.path.relpath(snapshot.parent / value, output.parent.resolve()).replace(os.sep, "/")
            target = objects[result.object_ids[0]]
            append(form, f"{question} Return its {form}.",
                   [{label: value, "label": target["label"]}], "localization",
                   **({"mask_paths": [value]} if form == "mask" else {}))
        negatives = result.negative_options
        if query.operator == "select_unique" and "multiple_choice" in query.formats and negatives:
            choices = sorted({result.value, *(item["candidate"] for item in negatives)})
            if len(choices) > 1 and len(choices) == len(negatives) + 1:
                append("multiple_choice", question + "\n" + "\n".join(
                    f"{index + 1}. {choice}" for index, choice in enumerate(choices)),
                    str(choices.index(result.value) + 1), "qa",
                    negative_options=list(negatives))
        if len(examples) == previous_count:
            refused.append({
                "id": identifier, "query": encoded,
                "result": {**asdict(result), "status": "unknown", "value": None,
                           "reason": "requested formats are unavailable for this answer"},
            })
    document = {
        "schema_version": 1, "scene_id": scene["scene_id"], "revision": scene["revision"],
        "source_id": scene["scene_id"], "snapshot": os.path.relpath(
            source_path or snapshot, output.parent.resolve()).replace(os.sep, "/"),
        "image": {"path": image, "sha256": scene["image"]["sha256"]},
        "examples": examples, "refused": refused,
    }
    atomic_write_json(output, document, normalize=False)
    return document


def read_queries(path: Path) -> list[QuerySpec]:
    return [QuerySpec.from_dict(item) for item in json.loads(path.read_text(encoding="utf-8"))]
