"""Segment and track observable regions in a continuous video episode."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
from math import ceil, floor, hypot, isfinite
from pathlib import Path
from typing import Any

from .inventory import Evidence, QueryScope, Status
from .store import digest_json, file_digest, load_snapshot
from ..pipeline.storage import AtomicDirectory, atomic_write_json


ALGORITHM_VERSION = "2"


@dataclass(frozen=True)
class VideoPolicy:
    frame_start: int = 0
    frame_limit: int = 120
    maximum_gap_seconds: float = 0.75
    background_history: int = 200
    background_variance_threshold: float = 16.0
    warmup_frames: int = 6
    min_area_fraction: float = 0.0007
    max_area_fraction: float = 0.15
    max_foreground_fraction: float = 0.45
    association_distance_px: float = 25.0
    reappearance_window_frames: int = 12
    movement_threshold_px: float = 12.0
    relation_margin_px: float = 12.0
    edge_margin_px: float = 12.0
    max_examples: int = 100
    max_example_frames: int = 12

    def __post_init__(self) -> None:
        for name in (
            "frame_start", "frame_limit", "background_history", "warmup_frames",
            "reappearance_window_frames", "max_examples", "max_example_frames",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if not self.frame_limit or not self.background_history:
            raise ValueError("frame_limit and background_history must be positive")
        if self.max_example_frames < 2:
            raise ValueError("max_example_frames must be at least two")
        for name in (
            "maximum_gap_seconds", "background_variance_threshold",
            "association_distance_px", "movement_threshold_px",
            "relation_margin_px", "edge_margin_px",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a number")
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not 0 < self.min_area_fraction < self.max_area_fraction <= self.max_foreground_fraction < 1:
            raise ValueError("require 0 < min_area_fraction < max_area_fraction <= max_foreground_fraction < 1")


def _write_image(cv: Any, path: Path, image: Any) -> None:
    encoded, buffer = cv.imencode(".png", image)
    if not encoded:
        raise OSError(f"could not encode {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buffer.tobytes())


def _pixel_box(values: object, width: int, height: int) -> list[int]:
    if not isinstance(values, list) or len(values) != 4:
        raise ValueError("observation bbox_xyxy must have four pixel coordinates")
    if any(type(value) not in (int, float) or not isfinite(value) for value in values):
        raise ValueError("observation bbox_xyxy must have finite numeric coordinates")
    x1, y1, x2, y2 = values
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError(f"observation bbox_xyxy {values!r} is outside {width}×{height}")
    return [floor(x1), floor(y1), ceil(x2), ceil(y2)]


def _sidecar_observation(record: dict, width: int, height: int) -> dict:
    box = _pixel_box(record["bbox_xyxy"], width, height)
    for field in ("label", "source", "version", "basis"):
        if not isinstance(record.get(field), str) or not record[field].strip():
            raise ValueError(f"observation {field} must be a nonempty string")
    x1, y1, x2, y2 = box
    state = record.get("state")
    if state is not None:
        if not isinstance(state, dict) or state.get("value") not in {"open", "closed"}:
            raise ValueError("observed state must have value open or closed")
        for field in ("source", "version", "basis"):
            if not isinstance(state.get(field), str) or not state[field].strip():
                raise ValueError(f"observed state {field} must be a nonempty string")
        if state.get("status") not in {"supported", "contradicted", "unknown"}:
            raise ValueError("observed state requires supported, contradicted or unknown status")
    return {
        "bbox_xyxy": box,
        "point_xy": [(x1 + x2 - 1) // 2, (y1 + y2 - 1) // 2],
        "label": record["label"],
        "source": record["source"],
        "version": record["version"],
        "basis": record["basis"],
        "state": state,
        "mask": None,
    }


class MotionSegmentation:
    """OpenCV background subtraction on contiguous, fixed-view footage."""

    def __init__(self, cv: Any, policy: VideoPolicy) -> None:
        self.cv = cv
        self.policy = policy
        self.model = cv.createBackgroundSubtractorMOG2(
            history=policy.background_history,
            varThreshold=policy.background_variance_threshold,
            detectShadows=True,
        )
        self.age = 0

    def observe(self, frame: Any) -> tuple[list[dict], str]:
        import numpy as np

        cv = self.cv
        height, width = frame.shape[:2]
        area = width * height
        change_mask = self.model.apply(frame)
        self.age += 1
        if self.age <= self.policy.warmup_frames:
            return [], "background_warmup"
        if cv.countNonZero(change_mask) > self.policy.max_foreground_fraction * area:
            return [], "widespread_image_change"
        foreground = (change_mask == 255).astype("uint8")
        count, regions, stats, centroids = cv.connectedComponentsWithStats(
            foreground, connectivity=8,
        )
        detections = []
        for region in range(1, count):
            x, y, w, h, size = (int(value) for value in stats[region])
            if not self.policy.min_area_fraction * area <= size <= self.policy.max_area_fraction * area:
                continue
            mask = (regions == region).astype("uint8") * 255
            ys, xs = np.nonzero(mask[y:y + h, x:x + w])
            cx, cy = centroids[region]
            nearest = ((xs + x - cx) ** 2 + (ys + y - cy) ** 2).argmin()
            detections.append({
                "bbox_xyxy": [x, y, x + w, y + h],
                "point_xy": [int(xs[nearest] + x), int(ys[nearest] + y)],
                "label": "foreground region",
                "source": "opencv_mog2",
                "version": cv.__version__,
                "basis": "Connected foreground component after shadow exclusion.",
                "state": None,
                "mask": mask,
            })
        return detections, "observed"


def _distance(previous: dict, current: dict) -> float:
    x1, y1 = previous["point_xy"]
    x2, y2 = current["point_xy"]
    return hypot(x1 - x2, y1 - y2)


def _compatible(previous: dict, current: dict, distance: float) -> bool:
    if previous["label"] != current["label"]:
        return False
    if _distance(previous, current) <= distance:
        return True
    ax1, ay1, ax2, ay2 = previous["bbox_xyxy"]
    bx1, by1, bx2, by2 = current["bbox_xyxy"]
    return min(ax2, bx2) > max(ax1, bx1) and min(ay2, by2) > max(ay1, by1)


def _near_edge(box: list[int], size: list[int], margin: float) -> bool:
    x1, y1, x2, y2 = box
    width, height = size
    return min(x1, y1, width - x2, height - y2) <= margin


class EpisodeTracks:
    def __init__(self, policy: VideoPolicy) -> None:
        self.policy = policy
        self.tracks: dict[str, dict] = {}
        self.active: dict[str, dict] = {}
        self.active_masks: dict[str, Any] = {}
        self.lost: dict[str, dict] = {}
        self.origins: dict[str, dict] = {}
        self.relations: dict[tuple[str, str], tuple[dict, dict, dict, bool]] = {}
        self.facts: list[dict] = []
        self.events: list[dict] = []
        self.example_candidates: list[tuple[dict, str, str]] = []
        self.previous: dict | None = None
        self.frame_regions: dict[str, list[dict]] = {}

    def boundary(self, reason: str) -> None:
        for track_id in self.active:
            self.tracks[track_id]["end_reason"] = reason
        self.active.clear()
        self.active_masks.clear()
        self.lost.clear()
        self.origins.clear()
        self.relations.clear()
        self.frame_regions.clear()
        self.previous = None

    def _emit(
        self,
        predicate: str,
        tracks: list[str],
        start: dict,
        end: dict,
        basis: str,
        *,
        units: str = "unitless",
        coordinates: str = "image",
        status: str = "supported",
        value: Any = None,
    ) -> dict:
        if start["segment_id"] != end["segment_id"]:
            raise ValueError("temporal evidence spans a discontinuity")
        frame_ids = [
            f"frame-{index:06d}"
            for index in range(start["frame_index"], end["frame_index"] + 1)
        ]
        seconds = [start["timestamp_seconds"], end["timestamp_seconds"]]
        fact_id = f"fact-{len(self.facts):06d}"
        event = {
            "event_id": f"event-{len(self.events):06d}",
            "predicate": predicate,
            "track_ids": tracks,
            "segment_id": end["segment_id"],
            "frame_ids": frame_ids,
            "interval_seconds": seconds,
            "status": status,
            "fact_ids": [fact_id],
            "conditions": ["same continuous video segment", "coordinates of the source image"],
        }
        evidence = Evidence(
            fact_id, tuple(tracks), predicate, coordinates, units, "espada_video", ALGORITHM_VERSION,
            basis, Status(status), value,
            frame_index=end["frame_index"], timestamp=end["timestamp_seconds"],
        )
        self.facts.append({
            **asdict(evidence),
            "frame_ids": frame_ids,
            "interval_seconds": seconds,
        })
        self.events.append(event)
        return event

    def _unambiguous_pixel(self, observation: dict) -> bool:
        x, y = observation["point_xy"]
        for alternative in self.frame_regions.get(observation["frame_id"], ()):
            if alternative["track_id"] == observation["track_id"]:
                continue
            x1, y1, x2, y2 = alternative["bbox_xyxy"]
            if x1 <= x < x2 and y1 <= y < y2:
                return False
        return True

    def _observe_motion(self, track_id: str, current: dict, frames: dict[str, dict]) -> None:
        origin = self.origins[track_id]
        if _distance(origin, current) < self.policy.movement_threshold_px:
            return
        start = frames[origin["frame_id"]]
        end = frames[current["frame_id"]]
        previous_point = origin["point_xy"]
        current_point = current["point_xy"]
        event = self._emit(
            "image_position_changed", [track_id], start, end,
            "A uniquely associated visible region crossed the configured pixel displacement.",
            units="px",
            value={"start_point_xy": previous_point, "end_point_xy": current_point},
        )
        if self._unambiguous_pixel(origin):
            self.example_candidates.append((
                event,
                f"Where is the visible region at pixel {tuple(previous_point)} in the first "
                "frame located in the last frame? Answer as (x, y) in pixels.",
                str(tuple(current_point)),
            ))
        self.origins[track_id] = current

    def _observe_relative_position(self, current: dict, frame: dict) -> None:
        self.relations = {
            pair: baseline for pair, baseline in self.relations.items()
            if pair[0] in current and pair[1] in current
        }
        for first, second in combinations(sorted(current), 2):
            next_a, next_b = current[first], current[second]
            next_xa, next_xb = next_a["point_xy"][0], next_b["point_xy"][0]
            delta = next_xa - next_xb
            if abs(delta) <= self.policy.relation_margin_px:
                continue
            left = delta < 0
            pair = first, second
            baseline = self.relations.get(pair)
            self.relations[pair] = frame, next_a, next_b, left
            if baseline is None or baseline[3] == left:
                continue
            prior_frame, prior_a, prior_b, _ = baseline
            direction = "left" if left else "right"
            event = self._emit(
                "image_horizontal_order_changed", [first, second], prior_frame, frame,
                "The horizontal order of two mutually unambiguous tracks reversed.",
                units="px",
                value={"first_x": [prior_a["point_xy"][0], next_xa],
                       "second_x": [prior_b["point_xy"][0], next_xb]},
            )
            if self._unambiguous_pixel(prior_a) and self._unambiguous_pixel(prior_b):
                self.example_candidates.append((
                    event,
                    f"In the last frame, is the region starting at {tuple(prior_a['point_xy'])} "
                    f"to the left or right of the region starting at {tuple(prior_b['point_xy'])}?",
                    direction,
                ))

    def _observe_state(self, track_id: str, before: dict, after: dict, frame: dict) -> None:
        earlier = before["state"]
        later = after["state"]
        if not earlier or not later or earlier["status"] != "supported" or later["status"] != "supported":
            return
        if earlier["value"] == later["value"]:
            return
        predicate = "opened" if later["value"] == "open" else "closed"
        event = self._emit(
            predicate, [track_id], self.previous, frame,
            "Both endpoint states are supported observations of the associated object.",
            coordinates="semantic",
            value={"before": earlier, "after": later},
        )
        if self._unambiguous_pixel(before):
            self.example_candidates.append((
                event,
                f"Did the object at {tuple(before['point_xy'])} in the first frame open or close by the last frame?",
                predicate,
            ))

    def update(
        self, frame: dict, detections: list[dict], frames: dict[str, dict],
        root: Path, cv: Any,
    ) -> None:
        previous = self.active
        number = frame["frame_index"]
        distance = self.policy.association_distance_px
        self.lost = {
            track_id: observation for track_id, observation in self.lost.items()
            if number - observation["frame_index"] <= self.policy.reappearance_window_frames
        }
        candidates = [
            [track_id for track_id, previous_observation in previous.items()
             if _compatible(previous_observation, detection, distance)]
            for detection in detections
        ]
        contenders: dict[str, int] = {}
        for match_list in candidates:
            for track_id in match_list:
                contenders[track_id] = contenders.get(track_id, 0) + 1
        self.active = {}
        self.active_masks.clear()
        for detection, match_list in zip(detections, candidates):
            unresolved = [
                track_id for track_id, prior in self.lost.items()
                if _compatible(prior, detection, distance)
            ]
            # A recently lost track can explain this observation just as well as an adjacent one.
            scene_ambiguous = bool(detection.get("scene_possible_duplicates"))
            if (
                len(match_list) == 1 and contenders[match_list[0]] == 1 and not unresolved
                and not scene_ambiguous and not previous[match_list[0]].get("scene_possible_duplicates")
            ):
                track_id = match_list[0]
                prior = previous[track_id]
                observation = self._record(track_id, detection, frame, root, cv, "supported", match_list)
                if prior["identity"] == "unknown":
                    self.origins[track_id] = observation
                else:
                    self._observe_motion(track_id, observation, frames)
                    self._observe_state(track_id, prior, observation, frame)
                continue
            track_id = f"track-{len(self.tracks):06d}"
            self.tracks[track_id] = {
                "track_id": track_id,
                "segment_id": frame["segment_id"],
                "label": detection["label"],
                "observations": [],
                "end_reason": None,
            }
            possible = sorted(set(match_list + unresolved))
            observation = self._record(
                track_id, detection, frame, root, cv,
                "unknown" if possible or scene_ambiguous else "new", possible,
            )
            self.origins[track_id] = observation
            if self.previous and observation["identity"] == "new" and self._view_observed(frame, self.previous):
                if _near_edge(observation["bbox_xyxy"], frame["size_px"], self.policy.edge_margin_px):
                    self._emit(
                        "became_visible_at_image_edge", [track_id], self.previous, frame,
                        "A new visible observation touches the edge margin after an observed frame.",
                    )
        for track_id in sorted(previous.keys() - self.active.keys()):
            prior = previous[track_id]
            # Unresolved tracklets do not renew old alternatives every frame.
            if prior["identity"] != "unknown":
                self.lost[track_id] = prior
            self.origins.pop(track_id)
            contested = track_id in contenders
            reason = "ambiguous_association" if contested else "visibility_unknown"
            self.tracks[track_id]["end_reason"] = reason
            self.tracks[track_id]["observations"].append({
                "frame_id": frame["frame_id"],
                "visibility": "unknown",
                "identity": "unknown",
                "basis": reason,
            })
            if prior["identity"] != "unknown" and not contested and self._view_observed(frame, self.previous):
                if _near_edge(prior["bbox_xyxy"], frame["size_px"], self.policy.edge_margin_px):
                    self._emit(
                        "no_longer_observed_at_image_edge", [track_id], self.previous, frame,
                        "A previously visible edge observation has no current uniquely associated region.",
                        status="unknown",
                    )
        self._observe_relative_position({
            track_id: item for track_id, item in self.active.items() if item["identity"] != "unknown"
        }, frame)
        self.previous = frame
        self.frame_regions[frame["frame_id"]] = list(self.active.values())

    @staticmethod
    def _view_observed(previous: dict, current: dict) -> bool:
        return previous["observation_status"] == current["observation_status"] == "observed"

    def _record(
        self, track_id: str, detection: dict, frame: dict, root: Path, cv: Any,
        identity: str, candidates: list[str],
    ) -> dict:
        mask = detection.pop("mask")
        mask_path = None
        mask_digest = None
        if mask is not None:
            mask_path = f"masks/{frame['frame_id']}/{track_id}.png"
            _write_image(cv, root / mask_path, mask)
            mask_digest = file_digest(root / mask_path)
            self.active_masks[track_id] = mask
        observation = {
            **detection,
            "track_id": track_id,
            "frame_id": frame["frame_id"],
            "frame_index": frame["frame_index"],
            "visibility": "visible",
            "identity": identity,
            "identity_candidates": candidates,
            "association_basis": (
                "Unique mutual label and pixel proximity or box overlap in adjacent frames."
                if identity == "supported" else
                "Prior identity unresolved." if identity == "unknown" else "Start of a visible track."
            ),
            "mask": mask_path,
            "mask_sha256": mask_digest,
            "coordinate_frame": "image",
            "units": "px",
        }
        self.tracks[track_id]["observations"].append(observation)
        self.active[track_id] = observation
        return observation

def _observations(path: Path | None) -> dict[int, list[dict] | tuple[Path, dict]] | None:
    if path is None:
        return None
    content = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(content, dict) or not isinstance(content.get("frames"), list):
        raise ValueError("observations must contain a frames array")
    result = {}
    for entry in content["frames"]:
        index = entry["frame_index"]
        detections = entry.get("detections")
        if type(index) is not int or index < 0 or index in result:
            raise ValueError("observation frame indexes must be unique nonnegative integers")
        if "scene" in entry:
            if detections is not None:
                raise ValueError(f"frame {index}: select either scene or detections")
            snapshot = (path.parent / entry["scene"]).resolve()
            result[index] = (snapshot.parent, load_snapshot(snapshot))
            continue
        if not isinstance(detections, list) or not all(isinstance(item, dict) for item in detections):
            raise ValueError("detections must be an array of observation objects")
        result[index] = detections
    return result


def _scene_observations(root: Path, scene: dict, frame: Any, cv: Any) -> list[dict]:
    import numpy as np

    inventory = scene["inventory"]
    image_path = root / scene["image"]["path"]
    image_payload = image_path.read_bytes()
    if sha256(image_payload).hexdigest() != scene["image"]["sha256"]:
        raise ValueError("stored scene image content changed")
    source = cv.imdecode(np.frombuffer(image_payload, dtype="uint8"), cv.IMREAD_COLOR)
    if not np.array_equal(source, frame):
        raise ValueError("stored scene image differs from the decoded video frame")
    height, width = frame.shape[:2]
    detections = []
    for item in inventory["objects"]:
        if "box" not in item["capabilities"]:
            continue
        detection = _sidecar_observation({
            "bbox_xyxy": item["bbox"],
            "label": item["label"],
            "source": item["source"]["name"],
            "version": item["source"]["version"],
            "basis": f"Stored scene revision {scene['revision']} object {item['id']}.",
        }, width, height)
        point = item.get("point")
        if point is not None:
            x, y = point
            if not (0 <= x < width and 0 <= y < height):
                raise ValueError(f"stored pointing is outside the frame: {item['id']}")
            detection["point_xy"] = [floor(x), floor(y)]
        if item.get("mask"):
            mask_path = root / item["mask"]
            mask_payload = mask_path.read_bytes()
            if sha256(mask_payload).hexdigest() != item["mask_sha256"]:
                raise ValueError(f"stored scene mask changed: {item['id']}")
            mask = cv.imdecode(np.frombuffer(mask_payload, dtype="uint8"), cv.IMREAD_GRAYSCALE)
            if mask is None or mask.shape != (height, width):
                raise ValueError(f"stored scene mask has the wrong dimensions: {item['id']}")
            x, y = detection["point_xy"]
            if not mask[y, x]:
                if point is not None:
                    raise ValueError(f"stored pointing is outside its mask: {item['id']}")
                ys, xs = np.nonzero(mask)
                if not len(xs):
                    raise ValueError(f"stored scene mask is empty: {item['id']}")
                nearest = ((xs - x) ** 2 + (ys - y) ** 2).argmin()
                detection["point_xy"] = [int(xs[nearest]), int(ys[nearest])]
            detection["mask"] = mask
        detection["scene_possible_duplicates"] = list(item.get("possible_duplicates", ()))
        detection["scene_revision"] = scene["revision"]
        detection["scene_object_id"] = item["id"]
        detections.append(detection)
    return detections

def _robot_records(path: Path | None, timeline: list[dict]) -> list[dict]:
    if path is None:
        return []
    content = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(content, dict) or not isinstance(content.get("records"), list):
        raise ValueError("robot state must contain a records array")
    records = []
    for item in content["records"]:
        timestamp = item["timestamp_seconds"]
        if type(timestamp) not in (int, float) or not isfinite(timestamp):
            raise ValueError("robot timestamp_seconds must be finite")
        if "action" not in item and "state" not in item:
            raise ValueError("robot record requires action, state, or both")
        matches = [
            segment for segment in timeline
            if segment["interval_seconds"][0] <= timestamp <= segment["interval_seconds"][1]
        ]
        segment_id = matches[0]["segment_id"] if len(matches) == 1 else None
        records.append({"source_record": item, "segment_id": segment_id})
    return records


def _render_frame(cv: Any, image: Any, frame: dict, tracks: EpisodeTracks) -> Any:
    canvas = image.copy()
    for track_id, observation in tracks.active.items():
        x1, y1, x2, y2 = observation["bbox_xyxy"]
        pixel = tuple(observation["point_xy"])
        color = (0, 180, 255) if observation["identity"] == "unknown" else (0, 230, 0)
        mask = tracks.active_masks.get(track_id)
        if mask is not None:
            inside = mask != 0
            canvas[inside] = canvas[inside] * 0.65 + tuple(channel * 0.35 for channel in color)
        cv.rectangle(canvas, (x1, y1), (x2 - 1, y2 - 1), color, 2)
        cv.circle(canvas, pixel, 3, color, -1)
        cv.putText(canvas, track_id, (x1, max(y1 - 4, 12)), cv.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    label = f"{frame['timestamp_seconds']:.3f}s | {frame['segment_id']} | {frame['observation_status']}"
    cv.putText(canvas, label, (12, 22), cv.FONT_HERSHEY_SIMPLEX, 0.5, (245, 245, 245), 1)
    return canvas


def _decode(
    video: Path, destination: Path, policy: VideoPolicy, cuts: tuple[int, ...],
    observations: dict[int, list[dict] | tuple[Path, dict]] | None, av: Any, cv: Any,
) -> tuple[dict[str, dict], list[dict], EpisodeTracks]:
    frames: dict[str, dict] = {}
    segments: list[dict] = []
    tracks = EpisodeTracks(policy)
    previous_time: Fraction | None = None
    previous_size: list[int] | None = None
    segmenter = None
    seen_cuts = set()
    with av.open(str(video)) as container:
        if not container.streams.video:
            raise ValueError("input has no video stream")
        for index, decoded in enumerate(container.decode(video=0)):
            if index < policy.frame_start:
                continue
            if len(frames) >= policy.frame_limit:
                break
            if decoded.is_corrupt or decoded.pts is None or decoded.time_base is None:
                raise ValueError(f"frame {index} is corrupt or has no presentation timestamp")
            timestamp = decoded.pts * decoded.time_base
            size_px = [decoded.width, decoded.height]
            cut = "clip_start" if previous_time is None else None
            if index in cuts:
                cut = "declared_cut"
                seen_cuts.add(index)
            elif previous_time is not None:
                gap = timestamp - previous_time
                if gap <= 0 or gap > policy.maximum_gap_seconds:
                    cut = "timestamp_discontinuity"
                elif previous_size != size_px:
                    cut = "frame_size_changed"
            frame_id = f"frame-{index:06d}"
            if cut:
                segments.append({
                    "segment_id": f"segment-{len(segments):04d}",
                    "start_reason": cut,
                    "frame_ids": [],
                    "interval_seconds": [float(timestamp), float(timestamp)],
                })
                tracks.boundary(cut)
                if observations is None:
                    segmenter = MotionSegmentation(cv, policy)
            segment = segments[-1]
            segment["frame_ids"].append(frame_id)
            segment["interval_seconds"][1] = float(timestamp)
            previous_time = timestamp
            previous_size = size_px
            frame = {
                "frame_id": frame_id,
                "frame_index": index,
                "pts": decoded.pts,
                "time_base": [decoded.time_base.numerator, decoded.time_base.denominator],
                "timestamp_seconds": float(timestamp),
                "segment_id": segment["segment_id"],
                "size_px": size_px,
                "image": f"frames/{frame_id}.png",
                "overlay": f"overlays/{frame_id}.png",
            }
            image = decoded.to_ndarray(format="bgr24")
            if observations is None:
                detections, quality = segmenter.observe(image)
            elif index in observations:
                entry = observations[index]
                if isinstance(entry, tuple):
                    detections = _scene_observations(*entry, image, cv)
                else:
                    detections = [_sidecar_observation(item, *size_px) for item in entry]
                quality = "observed"
            else:
                detections, quality = [], "no_detector_observations"
            frame["observation_status"] = quality
            frames[frame_id] = frame
            tracks.update(frame, detections, frames, destination, cv)
            _write_image(cv, destination / frame["image"], image)
            frame["image_sha256"] = file_digest(destination / frame["image"])
            _write_image(cv, destination / frame["overlay"], _render_frame(cv, image, frame, tracks))
    if not frames:
        raise ValueError("selected interval has no video frames")
    if set(cuts) != seen_cuts:
        raise ValueError(f"declared frame cuts are outside the selected interval: {sorted(set(cuts) - seen_cuts)}")
    tracks.boundary("end_of_clip")
    return frames, segments, tracks


def process_video(
    video_path: Path,
    output_dir: Path,
    *,
    episode_id: str,
    video_id: str,
    settings: VideoPolicy = VideoPolicy(),
    cuts: tuple[int, ...] = (),
    observations_path: Path | None = None,
    robot_state: Path | None = None,
) -> Path:
    """Process a bounded clip and publish its frames, evidence and examples atomically."""
    if not video_id.strip() or not episode_id.strip():
        raise ValueError("video_id and episode_id must be nonempty")
    if any(type(index) is not int or index < 0 for index in cuts) or len(set(cuts)) != len(cuts):
        raise ValueError("cuts must contain unique nonnegative frame indexes")
    try:
        import av
        import cv2
    except ImportError as error:
        raise RuntimeError(f"video {video_id}: install the optional PyAV and OpenCV video dependencies") from error

    backend = "opencv_mog2" if observations_path is None else "provided_frame_observations"
    try:
        source = {
            "filename": video_path.name,
            "sha256": file_digest(video_path),
            "observations_sha256": file_digest(observations_path) if observations_path else None,
            "robot_state_sha256": file_digest(robot_state) if robot_state else None,
        }
        observations = _observations(observations_path)
        scene_revisions = {
            index: entry[1]["revision"] for index, entry in (observations or {}).items()
            if isinstance(entry, tuple)
        }
        version_inputs = {
            "schema_version": 1,
            "algorithm_version": ALGORITHM_VERSION,
            "episode_id": episode_id,
            "video_id": video_id,
            "source": source,
            "versions": {"opencv": cv2.__version__, "pyav": av.__version__},
            "backend": backend,
            "settings": asdict(settings),
            "cuts": sorted(cuts),
            "observation_scene_revisions": scene_revisions,
        }
        revision = digest_json(version_inputs)
        with AtomicDirectory(output_dir) as destination:
            frames, segments, tracks = _decode(
                video_path, destination, settings, cuts, observations, av, cv2,
            )
            examples = []
            for event, question, answer in tracks.example_candidates:
                if len(examples) >= settings.max_examples:
                    break
                if len(event["frame_ids"]) > settings.max_example_frames:
                    continue
                examples.append({
                    "example_id": f"{revision}:{event['event_id']}",
                    "event_id": event["event_id"],
                    "category": "temporal",
                    "scope": asdict(QueryScope("objects", tuple(event["track_ids"]))),
                    "question": question,
                    "answer": answer,
                    "images": [frames[frame_id]["image"] for frame_id in event["frame_ids"]],
                    "provenance": {
                        "episode_id": episode_id,
                        "video_id": video_id,
                        "revision": revision,
                        "event_id": event["event_id"],
                        "fact_ids": event["fact_ids"],
                        "frame_ids": event["frame_ids"],
                        "source": backend,
                    },
                })
            logs = _robot_records(robot_state, segments)
            for path, digest in (
                (video_path, source["sha256"]),
                (observations_path, source["observations_sha256"]),
                (robot_state, source["robot_state_sha256"]),
            ):
                if path is not None and file_digest(path) != digest:
                    raise ValueError(f"input changed during tracking: {path.name}")
            atomic_write_json(destination / "episode.json", {
                **version_inputs,
                "revision": revision,
                "frames": list(frames.values()),
                "segments": segments,
                "tracks": list(tracks.tracks.values()),
                "facts": tracks.facts,
                "events": tracks.events,
                "examples": examples,
                "robot_records": logs,
            })
    except (
        OSError, RuntimeError, ValueError, TypeError, KeyError,
        cv2.error, av.error.FFmpegError,
    ) as error:
        raise RuntimeError(f"video {video_id}, episode {episode_id}, stage tracking ({backend}): {error}") from error
    return output_dir / "episode.json"
