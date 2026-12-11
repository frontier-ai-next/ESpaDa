"""Select portable training data from an explicit scene and episode snapshot."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from typing import Any

TASKS = ("qa", "localization", "caption", "temporal")
SPLITS = ("train", "validation", "test")
STATUSES = ("supported", "unknown", "ambiguous", "unverified")
FORMATS = ("jsonl", "smolvlm")


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _digest(value: Any) -> str:
    return sha256(_json(value).encode("utf-8")).hexdigest()


def _read(path: Path, content: bytes | None = None) -> dict:
    value = json.loads(path.read_bytes() if content is None else content)
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return value


def _strings(value: Any, name: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)) or any(not isinstance(item, str) or not item.strip() for item in value):
        raise ValueError(f"{name}: expected an array of non-empty strings")
    return tuple(value)


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name}: expected a non-empty string")
    return value


def _weights(value: Any, names: tuple[str, ...], name: str) -> dict[str, int]:
    if (
        not isinstance(value, dict)
        or set(value) - set(names)
        or any(type(weight) is not int or weight < 0 for weight in value.values())
        or not any(value.values())
    ):
        raise ValueError(f"{name}: expected non-negative integer weights for {', '.join(names)}")
    return {key: value[key] for key in names if value.get(key, 0) > 0}


@dataclass(frozen=True)
class Recipe:
    seed: int
    format: str
    task_mix: dict[str, int]
    split_weights: dict[str, int]
    count: int | None
    max_per_scene: int | None
    max_per_prompt: int | None
    object_categories: tuple[str, ...]
    relations: tuple[str, ...]
    challenges: tuple[str, ...]
    evidence_sources: tuple[str, ...]
    statuses: tuple[str, ...]
    group_by_source: bool
    near_duplicate_bits: int | None

    @classmethod
    def load(cls, path: Path) -> Recipe:
        settings = _read(path)
        unknown = set(settings) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"{path}: unknown recipe fields: {', '.join(sorted(unknown))}")
        seed = settings.get("seed", 42)
        format_name = settings.get("format", "jsonl")
        group_by_source = settings.get("group_by_source", True)
        if type(seed) is not int or type(group_by_source) is not bool or format_name not in FORMATS:
            raise ValueError(f"{path}: invalid seed, group_by_source, or format (expected {', '.join(FORMATS)})")
        for field in ("count", "max_per_scene", "max_per_prompt"):
            value = settings.get(field)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"{path}: {field} must be a positive integer")
        near = settings.get("near_duplicate_bits")
        if near is not None and (type(near) is not int or not 0 <= near <= 8):
            raise ValueError(f"{path}: near_duplicate_bits must be an integer from 0 to 8, or null")
        statuses = _strings(settings.get("statuses", ["supported"]), "statuses")
        if not statuses or set(statuses) - set(STATUSES):
            raise ValueError(f"{path}: statuses must use {', '.join(STATUSES)}")
        split_weights = _weights(settings.get("split_weights", {"train": 8, "validation": 1, "test": 1}),
                                 SPLITS, "split_weights")
        if format_name == "smolvlm" and not {"train", "validation"} <= split_weights.keys():
            raise ValueError(f"{path}: smolvlm requires train and validation splits")
        return cls(
            seed=seed, format=format_name,
            task_mix=_weights(settings.get("task_mix", dict.fromkeys(TASKS, 1)), TASKS, "task_mix"),
            split_weights=split_weights, count=settings.get("count"),
            max_per_scene=settings.get("max_per_scene"), max_per_prompt=settings.get("max_per_prompt"),
            object_categories=_strings(settings.get("object_categories", []), "object_categories"),
            relations=_strings(settings.get("relations", []), "relations"),
            challenges=_strings(settings.get("challenges", []), "challenges"),
            evidence_sources=_strings(settings.get("evidence_sources", []), "evidence_sources"),
            statuses=statuses, group_by_source=group_by_source, near_duplicate_bits=near,
        )


@dataclass(frozen=True)
class Example:
    identity: str
    row: dict
    document: Path
    scene_id: str | None
    episode_id: str | None
    version: str
    source_id: str
    groups: tuple[str, ...]
    task: str
    status: str
    paths: tuple[Path, ...]
    mask_paths: tuple[Path, ...]
    evidence: tuple[dict, ...]
    negative_options: tuple[dict, ...]
    object_categories: tuple[str, ...]
    relations: tuple[str, ...]
    challenges: tuple[str, ...]

    @property
    def scene_key(self) -> tuple[str, str]:
        return ("scene", self.scene_id) if self.scene_id else ("episode", self.episode_id)

    def provenance(self) -> dict:
        return {
            "id": self.identity, "document": str(self.document), "scene_id": self.scene_id,
            "episode_id": self.episode_id, "version": self.version, "source_id": self.source_id,
            "group_ids": self.groups, "task": self.task, "status": self.status, "evidence": self.evidence,
            "object_categories": self.object_categories, "relations": self.relations,
            "challenges": self.challenges, "upstream": self.row.get("provenance", {}),
            "negative_options": self.negative_options, "query": self.row.get("query"),
        }


def _resolve_path(root: Path, value: str) -> Path:
    return (root / value).resolve()


def _inventory_metadata(document: dict) -> tuple[tuple[str, ...], tuple[str, ...]]:
    objects = document.get("inventory", {}).get("objects", [])
    if isinstance(objects, dict):
        objects = objects.values()
    labels = [str(label) for item in objects if (label := item.get("canonical_class") or item.get("label"))]
    challenges = {"same_class"} if len(labels) != len(set(labels)) else set()
    if any(item.get("possible_duplicates") for item in objects):
        challenges.add("identity_ambiguity")

    def box(obj: dict) -> tuple | None:
        coords = obj.get("bbox") or obj.get("bbox_2d") or obj.get("box")
        if isinstance(coords, (list, tuple)) and len(coords) == 4:
            if all(type(value) in (int, float) for value in coords):
                return tuple(coords)
        return None

    boxes = sorted(coords for obj in objects if (coords := box(obj)) is not None)
    if any(
        min(right, other_right) > max(left, other_left)
        and min(bottom, other_bottom) > max(top, other_top)
        for i, (left, top, right, bottom) in enumerate(boxes)
        for other_left, other_top, other_right, other_bottom in boxes[:i]
    ):
        challenges.add("overlapping_boxes")
    return tuple(sorted(set(labels))), tuple(sorted(challenges))


def _validate_evidence(evidence: Any, where: str) -> None:
    if not isinstance(evidence, list) or any(
        not isinstance(item, dict) or any(
            not isinstance(item.get(key), str) or not item[key].strip() for key in ("source", "id")
        )
        for item in evidence
    ):
        raise ValueError(f"{where}: expected evidence with source and id")


def _episode_evidence(row: dict, document: dict, where: str) -> list[dict]:
    event_id = _text(row.get("event_id"), f"{where} event_id")
    event = next((item for item in document.get("events", []) if item.get("event_id") == event_id), None)
    if event is None or event.get("status") != "supported":
        raise ValueError(f"{where}: episode example requires a supported event")
    frames = {entry["frame_id"]: entry for entry in document.get("frames", [])}
    frame_ids = _strings(row.get("provenance", {}).get("frame_ids", []), f"{where} temporal frame IDs")
    if len(frame_ids) < 2 or list(frame_ids) != event.get("frame_ids"):
        raise ValueError(f"{where}: expected exactly the ordered evidence frames for event {event_id!r}")
    if any(ident not in frames for ident in frame_ids):
        raise ValueError(f"{where}: temporal example references unknown frames")
    if [frames[ident]["image"] for ident in frame_ids] != row.get("images"):
        raise ValueError(f"{where}: images differ from the ordered evidence frames")
    ordered_frames = [frames[ident] for ident in frame_ids]
    timeline = [entry["timestamp_seconds"] for entry in ordered_frames]
    if timeline != sorted(set(timeline)) or any(entry["segment_id"] != event["segment_id"] for entry in ordered_frames):
        raise ValueError(f"{where}: temporal evidence must follow time within one segment")
    source = row.get("provenance", {}).get("source", "episode_event")
    return [{"source": source, "id": event_id},
            *({"source": source, "id": ident} for ident in event.get("fact_ids", []))]


def _normalize(document: dict, path: Path, rows: list) -> list[Example]:
    scene_categories, scene_challenges = _inventory_metadata(document)
    examples = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"{path}: each example must be a JSON object")
        where = f"{path}: {row.get('id', row.get('example_id', '<example>'))}"
        scene_id = row.get("scene_id", document.get("scene_id"))
        episode_id = row.get("episode_id", document.get("episode_id"))
        if scene_id is None and episode_id is None:
            raise ValueError(f"{where}: expected scene_id or episode_id")
        if scene_id is not None:
            _text(scene_id, f"{where} scene_id")
        if episode_id is not None:
            _text(episode_id, f"{where} episode_id")
        version = _text(row.get("version", document.get("revision")), f"{where} version")
        source_id = _text(row.get("source_id", document.get("source_id") or document.get("video_id")
                                  or scene_id or episode_id), f"{where} source_id")
        group_ids = tuple(sorted(set(
            _strings(document.get("group_ids", []), f"{where} document group_ids")
            + _strings(row.get("group_ids", []), f"{where} group_ids")
        )))
        local_id = _text(row.get("id", row.get("example_id")), f"{where} id")
        identity = _digest([scene_id, episode_id, version, local_id])
        task = row.get("task", row.get("category"))
        if task not in TASKS:
            raise ValueError(f"{where}: unsupported task {task!r}")
        evidence = row.get("evidence")
        status = row.get("status")
        if task == "temporal" and document.get("events") is not None:
            evidence = _episode_evidence(row, document, where)
            status = "supported"
        _validate_evidence(evidence, where)
        negatives = row.get("negative_options", row.get("execution", {}).get("negative_options", []))
        if not isinstance(negatives, list):
            raise ValueError(f"{where}: negative options must be an array")
        for option in negatives:
            if not isinstance(option, dict) or option.get("status") != "contradicted":
                raise ValueError(f"{where}: negative options require confirmed contradictions")
            _text(option.get("object_id"), f"{where} negative option object_id")
            if not option.get("evidence"):
                raise ValueError(f"{where}: negative option missing evidence")
            _validate_evidence(option["evidence"], f"{where} negative option")
        if status not in STATUSES or (status == "supported" and not evidence):
            raise ValueError(f"{where}: invalid status or supported answer with missing evidence")
        paths = tuple(_resolve_path(path.parent, value) for value in
                      _strings(row.get("images", []), f"{where} images"))
        if not paths or (task == "temporal" and len(set(paths)) < 2):
            raise ValueError(f"{where}: expected images and at least two distinct frames for temporal tasks")
        _text(row.get("question"), f"{where} question")
        answer = row.get("answer")
        if not (isinstance(answer, (bool, int, float)) or isinstance(answer, (list, dict))
                or isinstance(answer, str) and answer.strip()):
            raise ValueError(f"{where}: expected a non-empty answer or a structured answer")
        mask_paths = tuple(
            _resolve_path(path.parent, _text(item["mask"], f"{where} mask"))
            for item in (answer if task == "localization" and isinstance(answer, list) else [])
            if isinstance(item, dict) and "mask" in item
        )
        categories = _strings(row.get("object_categories", scene_categories), f"{where} object_categories")
        relations = _strings(row.get("relations", []), f"{where} relations")
        challenges = _strings(row.get("challenges", []), f"{where} challenges")
        if status == "ambiguous":
            challenges += ("ambiguous",)
        examples.append(Example(
            identity, row, path, scene_id, episode_id, version, source_id, group_ids, task, status,
            paths, mask_paths, tuple(evidence), tuple(negatives), categories, relations,
            tuple(sorted(set(challenges) | set(scene_challenges))),
        ))
    return examples


def _legacy_rows(document: dict, path: Path) -> list[dict]:
    records = document.get("legacy_records")
    if not isinstance(records, dict) or not isinstance(document.get("judge"), dict):
        raise ValueError(f"{path}: legacy import requires the saved judge decisions and accepted records")
    if document.get("edits"):
        raise ValueError(f"{path}: legacy records precede review edits. Choose their original revision.")
    source = "legacy_judge"
    image = document["image"]["path"]
    caption = records.get("general_captioning")
    rows = [("caption", source, caption)] if caption else []
    rows.extend(("qa", category, record) for category, items in records.get("qa", {}).items() for record in items)
    return [
        {"id": f"{source}:{category}:{index}", "images": [image],
         "question": row["question"], "answer": row["answer"], "task": task, "status": "unverified",
         "evidence": [{"source": source, "id": f"{document['revision']}:{category}:{index}"}],
         "provenance": {"trust": source, "legacy_category": category}}
        for index, (task, category, row) in enumerate(rows)
    ]


@dataclass(frozen=True)
class EpisodeGroup:
    episode_id: str
    source_id: str
    video_digest: str | None
    declared_groups: tuple[str, ...]
    frames: tuple[Path, ...]


@dataclass
class Snapshot:
    examples: list[Example]
    sources: dict[str, str]
    duplicates: list[list[str]]
    expected_media: dict[Path, str]
    episodes: list[EpisodeGroup]


def _sha256_digest(digest: Any, where: str) -> str:
    if not isinstance(digest, str) or len(digest) != 64 or any(
        char not in "0123456789abcdef" for char in digest
    ):
        raise ValueError(f"{where}: expected a lowercase SHA-256 digest")
    return digest


def _pin_media(expected: dict[Path, str], path: Path, digest: str) -> None:
    digest = _sha256_digest(digest, str(path))
    if expected.setdefault(path, digest) != digest:
        raise ValueError(f"{path}: conflicting pinned media digests")


def _episode_group(document: dict, path: Path, expected_media: dict[Path, str]) -> EpisodeGroup:
    ident = _text(document.get("episode_id"), f"{path} episode_id")
    frames = document["frames"]
    if not isinstance(frames, list) or not frames:
        raise ValueError(f"{path}: an episode needs a nonempty frame array")
    paths = []
    seen = set()
    for frame in frames:
        if not isinstance(frame, dict):
            raise ValueError(f"{path}: expected frame objects")
        frame_id = _text(frame.get("frame_id"), f"{path} frame_id")
        if frame_id in seen:
            raise ValueError(f"{path}: repeated frame_id {frame_id!r}")
        seen.add(frame_id)
        frame_path = _resolve_path(path.parent, _text(frame.get("image"), f"{path} frame image"))
        _pin_media(expected_media, frame_path, frame.get("image_sha256"))
        paths.append(frame_path)
    source = document.get("source") or {}
    if not isinstance(source, dict):
        raise ValueError(f"{path}: expected an episode source object")
    video_digest = source.get("sha256")
    if video_digest is not None:
        video_digest = _sha256_digest(video_digest, f"{path} source")
    return EpisodeGroup(
        ident, _text(document.get("source_id") or document.get("video_id") or ident, f"{path} source_id"),
        video_digest,
        _strings(document.get("group_ids", []), f"{path} document group_ids"),
        tuple(paths),
    )


def _linked_scene(document: dict, doc_path: Path, sources: dict[str, str]) -> tuple[Path, dict]:
    from ..scene.store import load_snapshot

    linked = _resolve_path(doc_path.parent, _text(document["snapshot"], f"{doc_path} snapshot path"))
    content = linked.read_bytes()
    saved = load_snapshot(linked)
    if saved != _read(linked, content):
        raise ValueError(f"{doc_path}: source snapshot changed while being read")
    if (saved["scene_id"], saved["revision"]) != (document.get("scene_id"), document.get("revision")):
        raise ValueError(f"{doc_path}: source snapshot identity or revision has changed")
    sources[str(linked)] = sha256(content).hexdigest()
    return linked, saved


def _snapshot(path: Path) -> Snapshot:
    spec_bytes = path.read_bytes()
    spec = _read(path, spec_bytes)
    sources = {str(path): sha256(spec_bytes).hexdigest()}
    examples = []
    expected_media = {}
    episodes = []
    documents = spec.get("documents", [])
    if not isinstance(documents, list):
        raise ValueError(f"{path}: documents must be an array")
    for entry in documents:
        pin = entry if isinstance(entry, dict) else {"path": entry}
        doc_path = _resolve_path(path.parent, _text(pin.get("path"), f"{path} document path"))
        content = doc_path.read_bytes()
        digest = sha256(content).hexdigest()
        if pin.get("sha256", digest) != digest:
            raise ValueError(f"{path}: changed snapshot document {doc_path}")
        document = _read(doc_path, content)
        sources[str(doc_path)] = digest
        legacy = pin.get("include_legacy_judge", False)
        if type(legacy) is not bool:
            raise ValueError(f"{path}: include_legacy_judge must be a boolean")
        rows = document.get("examples", [] if legacy else None)
        if not isinstance(rows, list):
            raise ValueError(f"{doc_path}: missing examples array")
        if document.get("snapshot"):
            linked, saved_scene = _linked_scene(document, doc_path, sources)
            document["inventory"] = saved_scene["inventory"]
        else:
            linked, saved_scene = None, None
        image = document.get("image")
        image_path = None
        if image and image.get("sha256"):
            image_path = _resolve_path(doc_path.parent, _text(image.get("path"), f"{doc_path} image path"))
            _pin_media(expected_media, image_path, image["sha256"])
        if saved_scene is not None:
            original = saved_scene["image"]
            if image_path != _resolve_path(linked.parent, original["path"]) or image["sha256"] != original["sha256"]:
                raise ValueError(f"{doc_path}: query image differs from the saved scene")
            masks = {
                _resolve_path(linked.parent, obj["mask"]): obj["mask_sha256"]
                for obj in saved_scene["inventory"]["objects"] if obj["mask"]
            }
        episode = None
        if document.get("episode_id") is not None and "frames" in document:
            episode = _episode_group(document, doc_path, expected_media)
            episodes.append(episode)
        if legacy:
            rows = rows + _legacy_rows(document, doc_path)
        normalized = _normalize(document, doc_path, rows)
        for item in normalized:
            if image_path is not None and item.paths != (image_path,):
                raise ValueError(f"{doc_path}: example does not reference the saved image")
            if saved_scene is not None:
                if (item.scene_id, item.version) != (saved_scene["scene_id"], saved_scene["revision"]):
                    raise ValueError(f"{doc_path}: example identity or revision differs from the saved scene")
                for mask in item.mask_paths:
                    if mask not in masks:
                        raise ValueError(f"{doc_path}: example mask is absent from the saved scene: {mask}")
                    _pin_media(expected_media, mask, masks[mask])
            if episode is not None and (item.episode_id, item.version) != (episode.episode_id, document.get("revision")):
                raise ValueError(f"{doc_path}: example identity or revision differs from the saved episode")
        examples.extend(normalized)
    if "examples" in spec:
        if not isinstance(spec["examples"], list):
            raise ValueError(f"{path}: examples must be an array")
        examples.extend(_normalize(spec, path, spec["examples"]))
    if not examples:
        raise ValueError(f"{path}: no examples in snapshot")
    if len({example.identity for example in examples}) != len(examples):
        raise ValueError(f"{path}: duplicate example IDs for the same scene/episode version")
    known_duplicates = spec.get("known_duplicate_groups", [])
    if not isinstance(known_duplicates, list):
        raise ValueError(f"{path}: known_duplicate_groups must be an array of arrays")
    duplicates = [list(_strings(group, "known_duplicate_groups")) for group in known_duplicates]
    return Snapshot(sorted(examples, key=lambda e: e.identity), sources, duplicates, expected_media, episodes)


@dataclass(frozen=True)
class Media:
    digest: str
    suffix: str
    visual_hash: int | None


def _media(snapshot: Snapshot, use_near_duplicates: bool) -> dict[Path, Media]:
    from PIL import Image, ImageOps

    primary_paths = {path for item in snapshot.examples for path in item.paths}
    primary_paths.update(path for episode in snapshot.episodes for path in episode.frames)
    all_paths = primary_paths | snapshot.expected_media.keys()
    all_paths.update(path for item in snapshot.examples for path in item.mask_paths)
    media = {}
    for path in sorted(all_paths):
        try:
            content = path.read_bytes()
            digest = sha256(content).hexdigest()
            if snapshot.expected_media.get(path, digest) != digest:
                raise ValueError("pinned media content changed")
            with Image.open(BytesIO(content)) as decoded:
                suffix = "." + decoded.format.lower()
                decoded.load()
                visual_hash = None
                if use_near_duplicates and path in primary_paths:
                    small = ImageOps.exif_transpose(decoded).convert("L").resize((9, 8), Image.Resampling.LANCZOS)
                    pixels = small.tobytes()
                    visual_hash = sum(
                        (pixels[y * 9 + x] > pixels[y * 9 + x + 1]) << (y * 8 + x)
                        for y in range(8) for x in range(8)
                    )
        except (OSError, ValueError) as error:
            raise ValueError(f"Dataset input image {path}: {error}") from error
        media[path] = Media(digest, suffix, visual_hash)
    return media


class _Groups:
    def __init__(self) -> None:
        self.parents: dict[tuple[str, str], tuple[str, str]] = {}

    def root(self, key: tuple[str, str]) -> tuple[str, str]:
        path = []
        while (parent := self.parents.get(key, key)) != key:
            path.append(key)
            key = parent
        for child in path:
            self.parents[child] = key
        return key

    def link(self, first: tuple[str, str], second: tuple[str, str]) -> None:
        left, right = sorted((self.root(first), self.root(second)))
        if left != right:
            self.parents[right] = left


def _group_ids(snapshot: Snapshot, media: dict[Path, Media], recipe: Recipe) -> dict[str, str]:
    groups = _Groups()
    examples = snapshot.examples
    known_sources = {source for related in snapshot.duplicates for source in related}
    for episode in snapshot.episodes:
        key = ("episode", episode.episode_id)
        for path in episode.frames:
            groups.link(key, ("sha256", media[path].digest))
        if episode.video_digest:
            groups.link(key, ("video-sha256", episode.video_digest))
        if recipe.group_by_source:
            groups.link(key, ("source", episode.source_id))
        if episode.source_id in known_sources:
            groups.link(key, ("known-source", episode.source_id))
        for declared in episode.declared_groups:
            groups.link(key, ("declared", declared))
    for example in examples:
        keys = [example.scene_key]
        if example.episode_id:
            keys.append(("episode", example.episode_id))
        if recipe.group_by_source:
            keys.append(("source", example.source_id))
        keys.extend(("declared", group) for group in example.groups)
        keys.extend(("sha256", media[path].digest) for path in example.paths)
        for key in keys:
            groups.link(("example", example.identity), key)
    for index, sources in enumerate(snapshot.duplicates):
        for source in sources:
            # Explicit source groups apply even if general source grouping was turned off.
            groups.link(("duplicates", str(index)), ("known-source", source))
    for example in examples:
        if example.source_id in known_sources:
            groups.link(("example", example.identity), ("known-source", example.source_id))
    if recipe.near_duplicate_bits is not None:
        by_hash: dict[int, tuple[str, str]] = {}
        for item in media.values():
            if item.visual_hash is None:
                continue
            key = ("sha256", item.digest)
            previous = by_hash.setdefault(item.visual_hash, key)
            groups.link(previous, key)
        # Shared bands give an exact candidate search for hashes within the Hamming threshold.
        bands = recipe.near_duplicate_bits + 1
        buckets = defaultdict(list)
        for value, key in sorted(by_hash.items()):
            for band in range(bands):
                start, stop = 64 * band // bands, 64 * (band + 1) // bands
                signature = (band, (value >> start) & ((1 << (stop - start)) - 1))
                for other in buckets[signature]:
                    if (value ^ other).bit_count() <= recipe.near_duplicate_bits:
                        groups.link(key, by_hash[other])
                buckets[signature].append(value)
    members = defaultdict(list)
    for example in examples:
        members[groups.root(("example", example.identity))].append(example.identity)
    return {identity: _digest(component) for component in members.values() for identity in component}


def _apportion(total: int, weights: dict[str, int], ensure_each: bool = False) -> dict[str, int]:
    denominator = sum(weights.values())
    counts = {key: total * weight // denominator for key, weight in weights.items()}
    ranked = sorted(weights, key=lambda key: -(total * weights[key] % denominator))
    for key in ranked[:total - sum(counts.values())]:
        counts[key] += 1
    if ensure_each and total >= len(weights):
        for key in (name for name in weights if counts[name] == 0):
            donor = max(counts, key=counts.get)
            counts[donor] -= 1
            counts[key] = 1
    return counts


def _excluded(example: Example, recipe: Recipe) -> str | None:
    if example.task not in recipe.task_mix:
        return "task"
    if recipe.format == "smolvlm" and len(example.paths) != 1:
        return "unsupported_media"
    if recipe.format == "smolvlm" and example.mask_paths:
        return "unsupported_target"
    if example.status not in recipe.statuses:
        return "status"
    if recipe.evidence_sources:
        sources = {item["source"] for item in example.evidence}
        sources.update(item["source"] for option in example.negative_options for item in option["evidence"])
        if not example.evidence or sources.difference(recipe.evidence_sources):
            return "evidence_source"
    for field in ("object_categories", "relations", "challenges"):
        expected = getattr(recipe, field)
        if expected and not set(expected).intersection(getattr(example, field)):
            return field
    return None


def _answer_text(answer: Any) -> str:
    return answer if isinstance(answer, str) else _json(answer)


def _sample(examples: list[Example], media: dict[Path, Media], recipe: Recipe) -> tuple[list[Example], dict, dict]:
    selected = []
    excluded = {}
    seen = set()
    scene_counts: Counter = Counter()
    prompt_counts: Counter = Counter()
    queues: dict[str, list[Example]] = {task: [] for task in recipe.task_mix}
    for example in sorted(examples, key=lambda item: _digest([recipe.seed, item.identity])):
        reason = _excluded(example, recipe)
        if reason:
            excluded[example.identity] = reason
        else:
            queues[example.task].append(example)
    count_by_task = Counter()

    def select(example: Example) -> None:
        prompt = " ".join(example.row["question"].split()).casefold()
        signature_answer = _rebase_answer(example, (media[p].digest for p in example.mask_paths))
        signature = _digest([[media[path].digest for path in example.paths], prompt, signature_answer])
        if signature in seen:
            excluded[example.identity] = "repeat_example"
        elif recipe.max_per_scene is not None and scene_counts[example.scene_key] >= recipe.max_per_scene:
            excluded[example.identity] = "scene_limit"
        elif recipe.max_per_prompt is not None and prompt_counts[prompt] >= recipe.max_per_prompt:
            excluded[example.identity] = "prompt_limit"
        else:
            selected.append(example)
            seen.add(signature)
            scene_counts[example.scene_key] += 1
            prompt_counts[prompt] += 1
            count_by_task[example.task] += 1

    desired = _apportion(recipe.count, recipe.task_mix) if recipe.count is not None else {}
    # Use weighted fair order when items compete for scene and repeat limits.
    cursors = Counter()
    order = {task: index for index, task in enumerate(queues)}
    remaining = set(queues)
    while remaining:
        task = min(remaining, key=lambda key: (count_by_task[key] / recipe.task_mix[key], order[key]))
        if recipe.count is not None and count_by_task[task] >= desired[task]:
            for example in queues[task][cursors[task]:]:
                excluded[example.identity] = "task_quota"
            remaining.remove(task)
        elif cursors[task] < len(queues[task]):
            select(queues[task][cursors[task]])
            cursors[task] += 1
        else:
            remaining.remove(task)
    shortfall = {task: limit - count_by_task[task] for task, limit in desired.items() if count_by_task[task] < limit}
    return selected, excluded, shortfall


def _assign_splits(examples: list[Example], groups: dict[str, str], recipe: Recipe) -> dict[str, list[Example]]:
    grouped = defaultdict(list)
    for example in examples:
        grouped[groups[example.identity]].append(example)
    keys = sorted(grouped, key=lambda key: _digest([recipe.seed, key]))
    counts = _apportion(len(keys), recipe.split_weights, ensure_each=True)
    if recipe.format == "smolvlm" and (counts["train"] < 1 or counts["validation"] < 1):
        if len(keys) < 2:
            raise ValueError("SmolVLM requires at least two independent groups after selection")
        # Prefer the two splits used by the trainer when the optional test split cannot be filled.
        counts = _apportion(len(keys), {key: recipe.split_weights[key] for key in SPLITS[:2]}, ensure_each=True)
        if "test" in recipe.split_weights:
            counts["test"] = 0
    splits = {}
    cursor = 0
    for split, count in counts.items():
        splits[split] = [example for key in keys[cursor:cursor + count] for example in grouped[key]]
        cursor += count
    return splits


def _save_smolvlm(root: Path, records: dict[str, list[dict]], staging: Path) -> None:
    from datasets import Dataset, DatasetDict, Features, Image, Value
    from PIL import Image as PILImage

    features = Features({"image": Image(), "prompt": Value("string"), "caption": Value("string")})
    data = {}
    for split, rows in records.items():
        if not rows:
            continue
        columns = {"image": [], "prompt": [], "caption": []}
        for row in rows:
            image_path = row["images"][0]
            path = staging / image_path
            content = path.read_bytes()
            name = path.name
            # The loader automatically applies EXIF orientation. Scene coordinates use raw pixels.
            with PILImage.open(BytesIO(content)) as decoded:
                if decoded.getexif().get(274, 1) != 1:
                    pixels = BytesIO()
                    decoded.convert("RGB").save(pixels, format="PNG", exif=b"")
                    content = pixels.getvalue()
                    name = path.with_suffix(".png").name
            columns["image"].append({"bytes": content, "path": name})
            columns["prompt"].append(row["question"])
            columns["caption"].append(_answer_text(row["answer"]))
        data[split] = Dataset.from_dict(columns, features=features)
    DatasetDict(data).save_to_disk(str(root))


def _rebase_answer(example: Example, refs) -> Any:
    answer = example.row["answer"]
    if not example.mask_paths:
        return answer
    refs = iter(refs)
    return [
        {**entry, "mask": next(refs)} if isinstance(entry, dict) and "mask" in entry else entry
        for entry in answer
    ]


def _copy_asset(path: Path, folder: Path, item: Media) -> str:
    name = item.digest + item.suffix
    destination = folder / name
    if not destination.exists():
        folder.mkdir(exist_ok=True)
        shutil.copyfile(path, destination)
        if sha256(destination.read_bytes()).hexdigest() != item.digest:
            raise ValueError(f"Source image changed during build: {path}")
    return f"{folder.name}/{name}"


def _export(output: Path, manifest: dict, splits: dict[str, list[Example]], media: dict[Path, Media],
            format_name: str) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp)
        assets, masks = staging / "images", staging / "masks"
        assets.mkdir()
        records = {}
        for split, examples in splits.items():
            records[split] = [
                {
                    "images": [_copy_asset(path, assets, media[path]) for path in example.paths],
                    "question": example.row["question"],
                    "answer": _rebase_answer(
                        example, (_copy_asset(path, masks, media[path]) for path in example.mask_paths),
                    ),
                }
                for example in examples
            ]
        root = staging / "result"
        if format_name == "smolvlm":
            _save_smolvlm(root, records, staging)
        else:
            root.mkdir()
        assets.rename(root / "images")
        if masks.exists():
            masks.rename(root / "masks")
        for split, rows in records.items():
            with (root / f"{split}.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
                handle.writelines(_json(row) + "\n" for row in rows)
        report = json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
        (root / "manifest.json").write_text(report, encoding="utf-8", newline="\n")
        if format_name == "smolvlm":
            (root / "provenance.json").write_text(report, encoding="utf-8", newline="\n")
        root.rename(output)


def build_dataset(snapshot: Path, recipe_path: Path, output: Path) -> dict:
    """Build portable split exports from pinned input documents, without perception."""
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new dataset output directory: {output}")
    recipe = Recipe.load(recipe_path)
    inputs = _snapshot(snapshot.resolve())
    media = _media(inputs, use_near_duplicates=recipe.near_duplicate_bits is not None)
    groups = _group_ids(inputs, media, recipe)
    selected, excluded, shortfall = _sample(inputs.examples, media, recipe)
    splits = _assign_splits(selected, groups, recipe)
    used_groups = set()
    for rows in splits.values():
        assigned = {groups[row.identity] for row in rows}
        if used_groups.intersection(assigned):
            raise RuntimeError("Dataset split assignment divided an input group")
        used_groups.update(assigned)
    manifest = {
        "schema_version": 1, "parameters": vars(recipe), "sources": inputs.sources,
        "known_duplicate_groups": inputs.duplicates,
        "input_media": {str(path): item.digest for path, item in media.items()},
        "shortfall": shortfall,
        "exclusions": [{**e.provenance(), "reason": excluded[e.identity]}
                       for e in inputs.examples if e.identity in excluded],
        "splits": {
            split: [
                {**e.provenance(), "group": groups[e.identity], "media_sha256": [media[p].digest for p in e.paths],
                 "mask_sha256": [media[p].digest for p in e.mask_paths]}
                for e in rows
            ] for split, rows in splits.items()
        },
        "counts": {split: dict(Counter(e.task for e in rows)) for split, rows in splits.items()},
    }
    _export(output, manifest, splits, media, recipe.format)
    return json.loads(_json(manifest))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    print(_json(build_dataset(args.snapshot, args.recipe, args.output)["counts"]))


if __name__ == "__main__":
    main()
