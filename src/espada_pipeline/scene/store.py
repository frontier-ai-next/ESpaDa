"""Versioned scene snapshots with immutable media and optimistic review."""

from __future__ import annotations

from contextlib import contextmanager, closing
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile

from .inventory import Evidence, Status, valid_box
from ..pipeline.storage import atomic_write_json

SCHEMA_VERSION = 1
GEOMETRIC_PREDICATES = {
    "on": "aabb_support_proximity",
    "supports": "aabb_support_proximity_inverse",
    "touching": "aabb_surface_proximity",
    "inside": "points_inside_target_aabb",
    "partially_inside": "points_partially_inside_target_aabb",
    "contains": "target_points_inside_source_aabb",
    "occludes": "projected_overlap_with_depth_order",
    "occluded_by": "projected_overlap_with_depth_order_inverse",
}


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(
            hashlib, "file_digest"
        ) else _digest_stream(stream)


def _digest_stream(stream) -> str:
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def digest_json(value) -> str:
    return hashlib.sha256(json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode()).hexdigest()


def load_snapshot(path: Path, *, verify_media: bool = False) -> dict:
    scene = json.loads(path.read_text(encoding="utf-8"))
    revision = scene.get("revision")
    payload = {key: value for key, value in scene.items() if key != "revision"}
    if scene.get("schema_version") != SCHEMA_VERSION or digest_json(payload) != revision:
        raise ValueError(f"invalid or incomplete scene snapshot: {path}")
    if verify_media:
        for asset, digest in snapshot_assets(path, scene).items():
            if not asset.is_file() or file_digest(asset) != digest:
                raise ValueError(f"missing or changed scene asset: {asset}")
    return scene


def snapshot_assets(path: Path, scene: dict) -> dict[Path, str]:
    root = path.parent
    assets = {root / scene['image']['path']: scene['image']['sha256']}
    for obj in scene['inventory']['objects']:
        if obj['mask']:
            assets[root / obj['mask']] = obj['mask_sha256']
    for item in scene.get('artifacts', []):
        if item['asset']:
            assets[root / item['asset']] = item['sha256']
    return assets


def geometry_evidence(geometry: dict, calibration: str = '') -> list[dict]:
    facts = []
    for pair in geometry.get("pairs", []):
        ids = tuple(pair.get(key, pair.get(fallback)) for key, fallback in (
            ("source_id", "object1"), ("target_id", "object2"),
        ))
        for relation in pair.get("relations", []):
            predicate = relation["type"]
            status = Status.SUPPORTED if relation.get("resolvable", True) and (
                relation.get("status", "resolved") == "resolved"
            ) else Status.UNKNOWN
            frame = relation.get('frame') or geometry.get('relation_frames', {}).get(
                predicate, relation.get('evidence', {}).get('frame', 'camera_centric'),
            )
            basis = json.dumps({
                "measurements": relation.get("evidence", {}),
                "heuristic_strength": relation.get("strength"),
            }, sort_keys=True)
            semantic = GEOMETRIC_PREDICATES.get(predicate, predicate)
            fact = Evidence(
                digest_json([ids, predicate, basis]), ids, semantic,
                frame if frame in {'gravity_aligned', 'camera_opencv'} else 'camera_centric',
                "unitless", "spatial_relations_engine", "1",
                basis, status,
            )
            facts.append(asdict(fact))
        if calibration:
            frames = {
                "center_distance": "camera_centric", "view_axis_distance": "camera_centric",
                "surface_distance": "gravity_aligned", "horizontal_distance": "gravity_aligned",
                "vertical_distance": "gravity_aligned",
            }
            for key, frame in frames.items():
                value = pair.get("metrics", {}).get(key, {}).get("raw_m")
                if value is not None:
                    facts.append(asdict(Evidence(
                        digest_json([ids, key, value, calibration]), ids, key, frame, "m",
                        "spatial_relations_engine", "1",
                        f"Estimated distance; scene calibration: {calibration}",
                        Status.SUPPORTED, value,
                    )))
    return facts


class SceneStore:
    """The SQLite head publishes a JSON revision only after all assets exist."""

    def __init__(self, root: Path):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute('BEGIN IMMEDIATE')
            db.execute('CREATE TABLE IF NOT EXISTS heads (scene TEXT PRIMARY KEY, revision TEXT)')
            columns = {row[1] for row in db.execute('PRAGMA table_info(heads)')}
            if 'payload_json' not in columns:
                db.execute('ALTER TABLE heads ADD COLUMN payload_json TEXT')

    @contextmanager
    def _connect(self):
        with closing(sqlite3.connect(self.root / "scenes.sqlite3", timeout=30)) as db, db:
            yield db

    def head(self, scene_id: str) -> Path:
        with self._connect() as db:
            result = self._head_row(db, scene_id)
            if result is None:
                raise ValueError(f'unknown scene: {scene_id}')
            self._recover_head(result)
            return self._path(result[0])

    @staticmethod
    def _head_row(db, scene_id):
        return db.execute(
            'SELECT revision, payload_json FROM heads WHERE scene=?', (scene_id,),
        ).fetchone()

    def _recover_head(self, row) -> dict:
        revision, backup = row
        path = self._path(revision)
        try:
            return load_snapshot(path)
        except (OSError, ValueError) as error:
            if backup is None:
                raise ValueError(f'scene revision {revision} is damaged and has no recovery record') from error
            payload = json.loads(backup)
            if digest_json(payload) != revision:
                raise ValueError(f'scene revision {revision} and its recovery record are damaged') from error
            snapshot = {**payload, 'revision': revision}
            atomic_write_json(path, snapshot, normalize=False)
            return snapshot

    def _path(self, revision: str) -> Path:
        return self.root / f"{revision}.json"

    def asset(self, path: Path) -> tuple[str, str]:
        digest = file_digest(path)
        name = f"assets/{digest}{path.suffix.lower()}"
        target = self.root / name
        if not target.is_file() or file_digest(target) != digest:
            target.parent.mkdir(exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as handle:
                temporary = Path(handle.name)
            try:
                shutil.copyfile(path, temporary)
                if file_digest(temporary) != digest:
                    raise ValueError(f"media changed during snapshot: {path}")
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
        return name, digest

    def publish(
        self, scene_id: str, image_path: Path, inventory: dict, masks_root: Path,
        *, facts=(), judge=None, records=None, provenance=None, artifact_paths=(),
        retain_artifacts=False,
    ) -> Path:
        image_name, image_hash = self.asset(image_path)
        inventory = json.loads(json.dumps(inventory))
        for obj in inventory["objects"]:
            if obj["mask"]:
                obj["mask"], obj["mask_sha256"] = self.asset(masks_root / obj["mask"])
        artifacts = []
        for path in artifact_paths:
            name, digest = self.asset(path) if retain_artifacts else (None, file_digest(path))
            artifacts.append({"name": path.name, "sha256": digest, "asset": name})
        scene = {
            "schema_version": SCHEMA_VERSION, "scene_id": scene_id,
            "image": {"path": image_name, "sha256": image_hash},
            "inventory": inventory, "facts": list(facts), "judge": judge,
            "legacy_records": records, "provenance": provenance or {},
            "artifacts": artifacts, "edits": [],
        }
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = self._head_row(db, scene_id)
            if row and not (row[1] is None and digest_json(scene) == row[0]):
                previous = self._recover_head(row)
                if previous["image"]["sha256"] == image_hash:
                    for edit in previous["edits"]:
                        self._apply(scene, edit)
            return self._save(db, scene)

    def correct(self, scene_id: str, revision: str, edit: dict) -> Path:
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = self._head_row(db, scene_id)
            if row is None:
                raise ValueError(f"unknown scene: {scene_id}")
            path = self._path(row[0])
            if path.stem != revision:
                raise ValueError(f"review conflict: current revision is {path.stem}")
            scene = self._recover_head(row)
            del scene['revision']
            self._apply(scene, edit)
            return self._save(db, scene)

    def _save(self, db, scene: dict) -> Path:
        revision = digest_json(scene)
        path = self._path(revision)
        snapshot = {**scene, 'revision': revision}
        try:
            load_snapshot(path)
        except (OSError, ValueError):
            atomic_write_json(path, snapshot, normalize=False)
        db.execute(
            'INSERT OR REPLACE INTO heads (scene, revision, payload_json) VALUES (?, ?, ?)',
            (scene['scene_id'], revision, json.dumps(scene, ensure_ascii=False, allow_nan=False)),
        )
        return path

    @staticmethod
    def _apply(scene: dict, edit: dict) -> None:
        kind = edit.get("kind")
        basis = edit.get("basis", "").strip()
        if not basis:
            raise ValueError("review requires a basis")
        objects = {obj["id"]: obj for obj in scene["inventory"]["objects"]}
        ident = edit["object_id"]
        if ident not in objects:
            raise ValueError(f"review target no longer exists: {ident}")
        obj = objects[ident]
        anchor = edit.get("anchor_bbox", obj["bbox"])
        if obj["bbox"] != anchor:
            raise ValueError(f"review cannot be reapplied to a changed proposal: {ident}")
        edit = {**edit, "anchor_bbox": obj["bbox"]}
        if kind == "label":
            value = edit["value"].strip()
            if not value:
                raise ValueError("label cannot be empty")
            obj["label"] = value
            scene["facts"].append(asdict(Evidence(
                digest_json(edit), (ident,), "attribute:label", "semantic", "unitless",
                "review", "1", basis, Status.SUPPORTED, value,
            )))
        elif kind == "attribute":
            key = edit["key"].strip()
            if not key:
                raise ValueError("attribute name cannot be empty")
            obj["attributes"][key] = edit["value"]
            scene["facts"].append(asdict(Evidence(
                digest_json(edit), (ident,), f"attribute:{key}", "semantic",
                "unitless", "review", "1", basis, Status.SUPPORTED, edit["value"],
            )))
        elif kind == "box":
            box = edit["value"]
            if not valid_box(box, scene["inventory"]["image_size"]):
                raise ValueError("invalid review box in image pixels")
            obj["bbox"] = box
            obj["capabilities"] = sorted(set(obj["capabilities"]) - {
                "mask", "point", "relative_depth", "metric_geometry",
            } | {"box"})
            obj["mask"] = obj["point"] = None
            obj.pop("mask_sha256", None)
            scene["facts"] = [
                fact for fact in scene["facts"] if ident not in fact["object_ids"]
            ]
        elif kind == "relation":
            target = edit["target_id"]
            if target not in objects:
                raise ValueError(f"unknown relation target: {target}")
            predicate = edit["predicate"].strip()
            status = Status(edit["value"])
            fact = Evidence(
                digest_json(edit), (ident, target), predicate,
                edit.get("frame", "semantic"), "unitless", "review", "1", basis, status,
            )
            scene["facts"].append(asdict(fact))
        else:
            raise ValueError(f"unknown review kind: {kind}")
        scene["edits"].append(edit)
