"""Runs YOLO-World grounding and two-dimensional post-processing."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class GroundingConfig:
    """Stores the grounding thresholds copied from the source notebook."""

    raw_score_threshold: float
    max_raw_detections: int
    box_score_threshold: float
    box_nms_iou: float
    box_min_area_fraction: float
    box_max_area_fraction: float
    box_max_aspect_ratio: float
    max_candidates_per_image: int


def nms_class_agnostic(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float,
) -> list[int]:
    """Returns indices kept by class-agnostic non-maximum suppression."""

    if len(boxes_xyxy) == 0:
        return []
    x1, y1, x2, y2 = (
        boxes_xyxy[:, 0],
        boxes_xyxy[:, 1],
        boxes_xyxy[:, 2],
        boxes_xyxy[:, 3],
    )
    areas = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    order = scores.argsort()[::-1]
    kept: list[int] = []
    while order.size > 0:
        current = int(order[0])
        kept.append(current)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[current], x1[rest])
        yy1 = np.maximum(y1[current], y1[rest])
        xx2 = np.minimum(x2[current], x2[rest])
        yy2 = np.minimum(y2[current], y2[rest])
        intersection = (
            np.clip(xx2 - xx1, 0, None)
            * np.clip(yy2 - yy1, 0, None)
        )
        iou = intersection / (
            areas[current] + areas[rest] - intersection + 1e-9
        )
        order = rest[iou <= iou_threshold]
    return kept


def filter_and_rank_boxes(
    raw_boxes: list[dict[str, object]],
    image_width: int,
    image_height: int,
    stoplist: frozenset[str],
    config: GroundingConfig,
) -> list[dict[str, object]]:
    """Applies the source post-YOLO stoplist and geometric filters."""

    frame_area = float(image_width * image_height)
    survivors: list[dict[str, object]] = []
    for box in raw_boxes:
        if box["label"] in stoplist:
            continue
        x1, y1, x2, y2 = box["bbox_xyxy"]
        x1, x2 = sorted(
            (max(0.0, float(x1)), min(float(image_width), float(x2)))
        )
        y1, y2 = sorted(
            (max(0.0, float(y1)), min(float(image_height), float(y2)))
        )
        width, height = x2 - x1, y2 - y1
        if width <= 1 or height <= 1:
            continue
        area_fraction = (width * height) / frame_area
        if not (
            config.box_min_area_fraction
            <= area_fraction
            <= config.box_max_area_fraction
        ):
            continue
        if max(width / height, height / width) > config.box_max_aspect_ratio:
            continue
        if float(box["detection_score"]) < config.box_score_threshold:
            continue
        survivors.append(
            {
                **box,
                "bbox_xyxy": [
                    round(x1, 2),
                    round(y1, 2),
                    round(x2, 2),
                    round(y2, 2),
                ],
                "area_frac": round(area_fraction, 5),
            }
        )
    if not survivors:
        return []

    boxes = np.asarray(
        [candidate["bbox_xyxy"] for candidate in survivors],
        dtype=float,
    )
    scores = np.asarray(
        [candidate["detection_score"] for candidate in survivors],
        dtype=float,
    )
    kept = [
        survivors[index]
        for index in nms_class_agnostic(boxes, scores, config.box_nms_iou)
    ]
    kept.sort(
        key=lambda candidate: float(candidate["detection_score"]),
        reverse=True,
    )
    for rank_2d, candidate in enumerate(kept, start=1):
        candidate["rank_2d"] = rank_2d
    return kept[: config.max_candidates_per_image]


def assign_object_ids(boxes: list[dict[str, object]]) -> None:
    """Attaches per-label object identifiers to detections in place."""

    counters: dict[str, int] = {}
    for box in boxes:
        label = str(box["label"])
        index = counters.get(label, 0)
        box["object_id"] = f"{label}_{index}"
        counters[label] = index + 1


def annotation_question(labels: list[str]) -> str:
    """Builds the shared question from unique first-seen labels."""

    unique_labels = list(dict.fromkeys(labels))
    return (
        f"Locate every instance of {', '.join(unique_labels)}. "
        "Return the answer in JSON."
    )


def build_bboxing_record(
    tagging_record: dict[str, object],
    detections: list[dict[str, object]],
    detect_elapsed_ms: float,
    detect_peak_mb: float,
) -> dict[str, object]:
    """Builds a bbox artifact with lossless pipeline metadata."""

    labels = [str(detection["label"]) for detection in detections]
    timings = dict(tagging_record.get("timings", {}))
    timings["detect_ms"] = detect_elapsed_ms
    gpu_peaks = dict(tagging_record.get("gpu_peaks", {}))
    gpu_peaks["detect_mb"] = detect_peak_mb
    return {
        "images": list(tagging_record["images"]),
        "question": annotation_question(labels),
        "answer": [
            {
                "bbox_2d": list(detection["bbox_xyxy"]),
                "label": detection["label"],
            }
            for detection in detections
        ],
        "metadata": {
            "schema_version": "1.0",
            "difficulty": tagging_record.get("difficulty", ""),
            "image_size": list(tagging_record["image_size"]),
            "tags": list(tagging_record["tags"]),
            "detections": detections,
            "timings": timings,
            "gpu_peaks": gpu_peaks,
        },
    }


class YoloWorldDetector:
    """Loads YOLO-World and grounds the exact open-vocabulary prompt set."""

    device: object
    model: object
    test_pipeline: object
    raw_score_threshold: float
    max_raw_detections: int

    def __init__(
        self,
        yolo_world_root: Path,
        model_config_path: Path,
        checkpoint_path: Path,
        clip_model_id: str,
        config: GroundingConfig,
        device: object,
    ) -> None:
        from mmengine.config import Config
        from mmengine.dataset import Compose
        from mmengine.registry import init_default_scope
        from mmengine.runner import load_checkpoint
        from mmdet.utils import get_test_pipeline_cfg

        self.device = device
        self.raw_score_threshold = config.raw_score_threshold
        self.max_raw_detections = config.max_raw_detections
        if Path.cwd() != yolo_world_root:
            os.chdir(yolo_world_root)

        model_config = Config.fromfile(model_config_path.as_posix())
        model_config.work_dir = (
            yolo_world_root / "work_dirs" / model_config_path.stem
        ).as_posix()
        model_config.model.backbone.text_model.model_name = clip_model_id
        init_default_scope(model_config.get("default_scope", "mmyolo"))
        from mmdet.registry import MODELS

        model_config.model.setdefault(
            "data_preprocessor",
            model_config.get("data_preprocessor"),
        )
        self.model = MODELS.build(model_config.model)
        load_checkpoint(
            self.model,
            checkpoint_path.as_posix(),
            map_location="cpu",
        )
        self.model.to(device).eval()
        self.model.dataset_meta = {
            "classes": ("object",),
            "palette": [(0, 0, 0)],
        }
        pipeline_config = Config.fromfile(model_config_path.as_posix())
        self.test_pipeline = Compose(
            get_test_pipeline_cfg(cfg=pipeline_config)
        )

    def detect(
        self,
        image_path: Path,
        tags: list[str],
    ) -> list[dict[str, object]]:
        return self.detect_batch([image_path], tags)[0]

    def detect_batch(
        self,
        image_paths: list[Path],
        shared_tags: list[str],
    ) -> list[list[dict[str, object]]]:
        """Grounds images that share one identical ordered prompt in one batch."""

        import torch
        from mmengine.runner.amp import autocast

        texts = [[tag] for tag in shared_tags] + [[" "]]
        self.model.reparameterize(texts)
        processed = [
            self.test_pipeline(
                {
                    "img_id": index,
                    "img_path": image_path.as_posix(),
                    "texts": texts,
                }
            )
            for index, image_path in enumerate(image_paths)
        ]
        data_batch = {
            "inputs": torch.stack([item["inputs"] for item in processed]),
            "data_samples": [item["data_samples"] for item in processed],
        }
        with torch.no_grad(), autocast(enabled=False):
            outputs = self.model.test_step(data_batch)

        return [self._candidates(output, texts) for output in outputs]

    def _candidates(
        self,
        output: object,
        texts: list[list[str]],
    ) -> list[dict[str, object]]:
        """Converts one YOLO-World batch output into ranked detections."""

        predictions = output.pred_instances.cpu().numpy()
        candidates = [
            {
                "label": texts[int(label_index)][0],
                "bbox_xyxy": [float(value) for value in box],
                "detection_score": float(score),
            }
            for box, score, label_index in zip(
                predictions["bboxes"],
                predictions["scores"],
                predictions["labels"],
            )
            if float(score) > self.raw_score_threshold
        ]
        candidates.sort(
            key=lambda candidate: float(candidate["detection_score"]),
            reverse=True,
        )
        return candidates[: self.max_raw_detections]
