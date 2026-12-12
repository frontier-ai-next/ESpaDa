"""Runs segmentation, metric lifting, and pointing generation."""

from __future__ import annotations

import time
from pathlib import Path
from types import MethodType

import numpy as np
import torch
from PIL import Image

from ..object_filtering import (
    ObjectFilterConfig,
    filter_object_cloud,
    normalize_confidence_map,
    select_objects,
    subtract_contained_masks,
)

from ...dataset.io import save_ply, stage_directory, write_json
from ..model_runtime import GpuTimer, install_torch_compiler_compatibility
from ...scene.inventory import build_inventory, localization_question
from ..pointing import (
    add_mask_padding,
    mask_inner_point,
    remove_padding_from_point,
)
from .config import SegmentationConfig

_mask_inner_point = mask_inner_point

__all__ = [
    "Da3Lifter",
    "PerspectiveFieldsEstimator",
    "Sam2Segmenter",
    "SegmentationConfig",
    "_mask_inner_point",
    "add_mask_padding",
    "lift_grounding_record",
    "lift_grounding_records",
    "remove_padding_from_point",
    "save_segmentation_artifacts",
]


def scalar_float(value: object) -> float:
    """Converts a scalar tensor, NumPy scalar, or Python number to float."""

    if torch.is_tensor(value):
        return float(value.detach().float().cpu().item())
    return float(value)


def perspective_intrinsics_from_prediction(
    prediction: dict[str, object],
    image_height: int,
    image_width: int,
) -> np.ndarray:
    """Builds pinhole intrinsics from Perspective Fields parameters."""

    vertical_fov = scalar_float(prediction["pred_general_vfov"])
    if "pred_rel_focal" in prediction:
        focal = scalar_float(prediction["pred_rel_focal"]) * image_height
    else:
        focal = 0.5 * image_height / np.tan(
            0.5 * np.deg2rad(vertical_fov)
        )
    center_x = (
        0.5 * image_width
        + scalar_float(prediction["pred_rel_cx"]) * image_height
    )
    center_y = (
        0.5 * image_height
        + scalar_float(prediction["pred_rel_cy"]) * image_height
    )
    return np.asarray(
        [
            [focal, 0.0, center_x],
            [0.0, focal, center_y],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def scale_intrinsics(
    intrinsics: np.ndarray,
    source_hw: tuple[int, int],
    target_hw: tuple[int, int],
) -> tuple[np.ndarray, tuple[float, float]]:
    """Scales intrinsics from source image size to depth-map resolution."""

    source_height, source_width = source_hw
    target_height, target_width = target_hw
    scale_x = target_width / source_width
    scale_y = target_height / source_height
    scaled = np.asarray(intrinsics, dtype=np.float32).copy()
    scaled[0, 0] *= scale_x
    scaled[0, 2] *= scale_x
    scaled[1, 1] *= scale_y
    scaled[1, 2] *= scale_y
    return scaled, (float(scale_x), float(scale_y))


def create_rotation_matrix(
    roll: float,
    pitch: float,
    yaw: float = 0.0,
    degrees: bool = True,
) -> np.ndarray:
    """Creates the source pipeline's roll, pitch and yaw rotation matrix."""

    if degrees:
        roll, pitch, yaw = np.deg2rad([roll, pitch, yaw])
    rotation_x = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.0, np.cos(pitch), np.sin(pitch)],
            [0.0, -np.sin(pitch), np.cos(pitch)],
        ]
    )
    rotation_y = np.asarray(
        [
            [np.cos(yaw), 0.0, -np.sin(yaw)],
            [0.0, 1.0, 0.0],
            [np.sin(yaw), 0.0, np.cos(yaw)],
        ]
    )
    rotation_z = np.asarray(
        [
            [np.cos(roll), np.sin(roll), 0.0],
            [-np.sin(roll), np.cos(roll), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    return (rotation_z @ rotation_x @ rotation_y).astype(np.float32)


def deproject_depth(
    depth: np.ndarray,
    intrinsics: np.ndarray,
) -> np.ndarray:
    """Back-projects depth into OpenCV camera coordinates in the input units."""

    height, width = depth.shape
    focal_x, focal_y = float(intrinsics[0, 0]), float(intrinsics[1, 1])
    center_x, center_y = float(intrinsics[0, 2]), float(intrinsics[1, 2])
    columns, rows = np.meshgrid(np.arange(width), np.arange(height))
    x = (columns - center_x) * depth / focal_x
    y = (rows - center_y) * depth / focal_y
    return np.stack([x, y, depth], axis=-1).astype(np.float32)


def resize_mask(mask: np.ndarray, size_hw: tuple[int, int]) -> np.ndarray:
    """Resizes a boolean mask with nearest-neighbor sampling."""

    height, width = size_hw
    resized = Image.fromarray(mask.astype(np.uint8)).resize(
        (width, height),
        Image.Resampling.NEAREST,
    )
    return np.asarray(resized, dtype=bool)


def object_point_cloud(
    mask_ds: np.ndarray,
    camera_points: np.ndarray,
    colors: np.ndarray,
    normalized_confidence: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, int | float]]:
    """Extracts valid-depth points for the production quality filter."""

    depth = camera_points[:, :, 2]
    valid = mask_ds & np.isfinite(depth) & (depth > 0)
    mask_pixels = int(mask_ds.sum())
    mean_confidence = (
        float(np.mean(normalized_confidence[mask_ds], dtype=np.float64))
        if mask_pixels
        else 0.0
    )
    return camera_points[valid], colors[valid], {
        "valid_depth_count": int(valid.sum()),
        "mask_pixels_at_depth_resolution": mask_pixels,
        "mean_normalized_depth_confidence": mean_confidence,
    }


class Sam2Segmenter:
    """Predicts one SAM2 mask per box with the source precision mode."""

    device: torch.device
    model: torch.nn.Module
    processor: object
    use_amp: bool

    def __init__(
        self,
        model_id: str,
        use_amp: bool,
        device: torch.device,
    ) -> None:
        install_torch_compiler_compatibility()
        from transformers import Sam2Model, Sam2Processor

        self.device = device
        self.use_amp = use_amp
        self.model = Sam2Model.from_pretrained(model_id).to(device).eval()
        self.processor = Sam2Processor.from_pretrained(model_id)

    def segment(
        self,
        image: Image.Image,
        boxes_xyxy: list[list[float]],
    ) -> tuple[list[np.ndarray], list[float]]:
        return self.segment_batch([image], [boxes_xyxy])[0]

    def segment_batch(
        self,
        images: list[Image.Image],
        boxes_per_image: list[list[list[float]]],
    ) -> list[tuple[list[np.ndarray], list[float]]]:
        """Runs one SAM2 image-encoder batch with independent box decoders."""

        prompts = []
        for image, boxes in zip(images, boxes_per_image):
            if not boxes:
                prompts.append(None)
                continue
            inputs = self.processor(
                images=image,
                input_boxes=[boxes],
                return_tensors="pt",
            )
            prompts.append((inputs["input_boxes"], inputs["original_sizes"]))
        pixel_values = self.processor(
            images=images,
            return_tensors="pt",
        )["pixel_values"].to(self.device)
        amp_enabled = bool(self.use_amp and self.device.type == "cuda")
        with torch.inference_mode(), torch.autocast(
            device_type=self.device.type,
            dtype=torch.float16,
            enabled=amp_enabled,
        ):
            embeddings = self.model.get_image_embeddings(pixel_values)
        predictions = []
        for index, prompt in enumerate(prompts):
            if prompt is None:
                predictions.append(([], []))
                continue
            input_boxes, original_sizes = prompt
            with torch.inference_mode(), torch.autocast(
                device_type=self.device.type,
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                outputs = self.model(
                    image_embeddings=_select_sam2_embedding(embeddings, index),
                    input_boxes=input_boxes.to(self.device),
                    multimask_output=False,
                )
            masks = self.processor.post_process_masks(
                outputs.pred_masks.detach().cpu(),
                original_sizes,
            )[0]
            masks_array = masks[:, 0].numpy().astype(bool)
            scores = outputs.iou_scores[0, :, 0].detach().cpu().numpy()
            predictions.append(
                (list(masks_array), [float(score) for score in scores])
            )
        return predictions


def _select_sam2_embedding(embeddings: object, index: int) -> object:
    """Selects one image while preserving the SAM2 embedding container type."""

    if isinstance(embeddings, tuple):
        return tuple(value[index : index + 1] for value in embeddings)
    if isinstance(embeddings, list):
        return [value[index : index + 1] for value in embeddings]
    return embeddings[index : index + 1]


def _skip_weight_initialization(_model: object) -> None:
    """Skips automatic weights before restoring the local checkpoint."""


class PerspectiveFieldsEstimator:
    """Infers the source Perspective Fields camera parameters."""

    device: torch.device
    model: torch.nn.Module
    model_id: str
    use_amp: bool

    def __init__(
        self,
        model_id: str,
        checkpoint_path: Path,
        use_amp: bool,
        device: torch.device,
    ) -> None:
        from perspective2d import PerspectiveFields

        self.device = device
        self.model_id = model_id
        self.use_amp = use_amp
        original_weight_loader = PerspectiveFields._init_weights
        PerspectiveFields._init_weights = _skip_weight_initialization
        try:
            model = PerspectiveFields(model_id)
        finally:
            PerspectiveFields._init_weights = original_weight_loader

        state = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
        if isinstance(state, dict):
            state = state.get("state_dict", state.get("model", state))
        if state and all(str(key).startswith("module.") for key in state):
            state = {str(key)[7:]: value for key, value in state.items()}
        model.load_state_dict(state, strict=False)
        self.model = model.to(device).eval()
        self.model.requires_grad_(False)

    def _preprocess(
        self,
        image: Image.Image,
    ) -> tuple[torch.Tensor, int, int]:
        rgb = np.asarray(
            image if image.mode == "RGB" else image.convert("RGB")
        )
        image_height, image_width = rgb.shape[:2]
        model_image = (
            rgb if self.model.input_format == "RGB" else rgb[:, :, ::-1]
        )
        resized = self.model.aug.apply_image(model_image)
        tensor = torch.from_numpy(
            np.ascontiguousarray(resized.transpose(2, 0, 1))
        ).unsqueeze(0)
        return (
            tensor.to(self.device, non_blocking=True).float(),
            image_height,
            image_width,
        )

    def infer(self, image: Image.Image) -> dict[str, object]:
        return self.infer_batch([image])[0]

    def infer_batch(
        self,
        images: list[Image.Image],
    ) -> list[dict[str, object]]:
        """Predicts Perspective Fields parameters for one image batch."""

        prepared = [self._preprocess(image) for image in images]
        image_tensor = torch.cat([item[0] for item in prepared], dim=0)
        metadata = [(item[1], item[2]) for item in prepared]
        amp_enabled = bool(self.use_amp and self.device.type == "cuda")
        with torch.inference_mode(), torch.autocast(
            device_type=self.device.type,
            dtype=torch.float16,
            enabled=amp_enabled,
        ):
            normalized = (
                image_tensor - self.model.pixel_mean.unsqueeze(0)
            ) / self.model.pixel_std.unsqueeze(0)
            inputs = [
                {
                    "image": image_tensor[index],
                    "height": image_height,
                    "width": image_width,
                }
                for index, (image_height, image_width) in enumerate(metadata)
            ]
            features = {
                "hl": self.model.backbone(normalized),
                "ll": self.model.ll_enc(normalized),
            }
            perspective = self.model.persformer_heads.inference(features)
            raw_parameters = self.model.param_net(perspective, inputs)
        if "pred_general_vfov" not in raw_parameters:
            raw_parameters["pred_general_vfov"] = raw_parameters["pred_vfov"]
        for name in ("pred_rel_cx", "pred_rel_cy"):
            if name not in raw_parameters:
                raw_parameters[name] = torch.zeros_like(raw_parameters["pred_vfov"])
        return [
            self._result_from_parameters(
                {
                    key: scalar_float(value[index])
                    for key, value in raw_parameters.items()
                    if key
                    in {
                        "pred_roll",
                        "pred_pitch",
                        "pred_general_vfov",
                        "pred_rel_focal",
                        "pred_rel_cx",
                        "pred_rel_cy",
                    }
                },
                image_height,
                image_width,
                amp_enabled,
            )
            for index, (image_height, image_width) in enumerate(metadata)
        ]

    def _result_from_parameters(
        self,
        parameters: dict[str, float],
        image_height: int,
        image_width: int,
        amp_enabled: bool,
    ) -> dict[str, object]:
        """Builds one canonical camera result from scalar model parameters."""

        roll = parameters["pred_roll"]
        pitch = parameters["pred_pitch"]
        vertical_fov = parameters["pred_general_vfov"]
        relative_focal = parameters.get("pred_rel_focal")
        if relative_focal is None:
            focal = 0.5 * image_height / np.tan(
                0.5 * np.deg2rad(vertical_fov)
            )
            relative_focal = float(focal / image_height)

        intrinsics = perspective_intrinsics_from_prediction(
            parameters,
            image_height,
            image_width,
        )
        rotation = create_rotation_matrix(roll=roll, pitch=pitch)
        up_vector = (
            np.asarray([0.0, -1.0, 0.0], dtype=np.float32) @ rotation.T
        )
        up_vector /= np.linalg.norm(up_vector) + 1e-12
        return {
            "model_id": self.model_id,
            "intrinsics_original": intrinsics,
            "roll_deg": roll,
            "pitch_deg": pitch,
            "vfov_deg": vertical_fov,
            "rel_focal": relative_focal,
            "rel_cx": parameters["pred_rel_cx"],
            "rel_cy": parameters["pred_rel_cy"],
            "up_vector_camera": up_vector.astype(np.float32),
            "gravity_vector_camera": (-up_vector).astype(np.float32),
            "rotation_camera_to_gravity": rotation,
            "fast_parameters_only": True,
            "amp_enabled": amp_enabled,
        }


def _slice_da3_mapping(
    value: dict[str, object],
    sample_index: int,
    batch_size: int,
) -> dict[str, object]:
    """Creates a shallow DA3 mapping containing one batch sample."""

    try:
        result = value.__class__()
    except TypeError:
        result = {}
    for key, item in value.items():
        if torch.is_tensor(item) and item.ndim and item.shape[0] == batch_size:
            result[key] = item[sample_index:sample_index + 1]
        elif isinstance(item, list) and len(item) == batch_size:
            result[key] = item[sample_index]
        else:
            result[key] = item
    return result


def _copy_da3_sample_tensors(
    target: dict[str, object],
    sample: dict[str, object],
    sample_index: int,
    batch_size: int,
) -> None:
    """Copies modified one-sample DA3 tensors into their batch slices."""

    for key, sample_value in sample.items():
        if key not in target:
            continue
        target_value = target[key]
        if (
            torch.is_tensor(target_value)
            and torch.is_tensor(sample_value)
            and target_value.ndim
            and sample_value.ndim
            and target_value.shape[0] == batch_size
            and sample_value.shape[0] == 1
            and target_value.shape[1:] == sample_value.shape[1:]
        ):
            target_value[sample_index:sample_index + 1].copy_(sample_value)


def _run_da3_unary_per_sample(
    module: object,
    original_name: str,
    output: dict[str, object],
) -> dict[str, object]:
    """Runs one DA3 postprocessor independently for every batch sample."""

    batch_size = int(output["depth"].shape[0])
    original = getattr(module, original_name)
    if batch_size == 1:
        return original(output)
    for sample_index in range(batch_size):
        sample = _slice_da3_mapping(output, sample_index, batch_size)
        updated = original(sample)
        _copy_da3_sample_tensors(
            output,
            updated,
            sample_index,
            batch_size,
        )
    return output


def _run_da3_binary_per_sample(
    module: object,
    original_name: str,
    output: dict[str, object],
    auxiliary: dict[str, object],
) -> dict[str, object]:
    """Runs one binary DA3 postprocessor independently across a batch."""

    batch_size = int(output["depth"].shape[0])
    original = getattr(module, original_name)
    if batch_size == 1:
        return original(output, auxiliary)
    scalar_updates: dict[str, list[object]] = {}
    for sample_index in range(batch_size):
        sample_output = _slice_da3_mapping(output, sample_index, batch_size)
        sample_auxiliary = _slice_da3_mapping(
            auxiliary,
            sample_index,
            batch_size,
        )
        updated = original(sample_output, sample_auxiliary)
        _copy_da3_sample_tensors(
            output,
            updated,
            sample_index,
            batch_size,
        )
        _copy_da3_sample_tensors(
            auxiliary,
            sample_auxiliary,
            sample_index,
            batch_size,
        )
        for key, item in updated.items():
            if isinstance(item, (str, int, float, bool, type(None))):
                scalar_updates.setdefault(key, []).append(item)
    for key, values in scalar_updates.items():
        if len(values) != batch_size:
            continue
        output[key] = (
            values[0]
            if all(value == values[0] for value in values)
            else values
        )
    return output


def _da3_mono_sky_per_sample(
    module: object,
    output: dict[str, object],
) -> dict[str, object]:
    """Applies DA3 mono sky processing independently per image."""

    return _run_da3_unary_per_sample(
        module,
        "_espada_original_mono_sky",
        output,
    )


def _da3_metric_scaling_per_sample(
    module: object,
    output: dict[str, object],
    auxiliary: dict[str, object],
) -> dict[str, object]:
    """Applies DA3 metric scaling independently per image."""

    return _run_da3_binary_per_sample(
        module,
        "_espada_original_metric_scaling",
        output,
        auxiliary,
    )


def _da3_depth_alignment_per_sample(
    module: object,
    output: dict[str, object],
    auxiliary: dict[str, object],
) -> dict[str, object]:
    """Applies DA3 depth alignment independently per image."""

    return _run_da3_binary_per_sample(
        module,
        "_espada_original_depth_alignment",
        output,
        auxiliary,
    )


def _da3_sky_regions_per_sample(
    module: object,
    output: dict[str, object],
    auxiliary: dict[str, object],
    sky_depth_def: float = 200.0,
) -> dict[str, object]:
    """Applies DA3 metric sky handling independently per image."""

    if sky_depth_def != 200.0:
        return module._espada_original_sky_regions(
            output,
            auxiliary,
            sky_depth_def,
        )
    return _run_da3_binary_per_sample(
        module,
        "_espada_original_sky_regions",
        output,
        auxiliary,
    )


def _install_da3_independent_batching(model: object) -> None:
    """Installs per-image DA3 postprocessing for a true batch dimension."""

    network = model.model
    has_metric_branch = hasattr(network, "da3_metric")
    branches = (network.da3, network.da3_metric) if has_metric_branch else (network,)
    for branch in branches:
        branch._espada_original_mono_sky = (
            branch._process_mono_sky_estimation
        )
        branch._process_mono_sky_estimation = MethodType(
            _da3_mono_sky_per_sample,
            branch,
        )
    if not has_metric_branch:
        return
    network._espada_original_metric_scaling = network._apply_metric_scaling
    network._espada_original_depth_alignment = network._apply_depth_alignment
    network._espada_original_sky_regions = network._handle_sky_regions
    network._apply_metric_scaling = MethodType(
        _da3_metric_scaling_per_sample,
        network,
    )
    network._apply_depth_alignment = MethodType(
        _da3_depth_alignment_per_sample,
        network,
    )
    network._handle_sky_regions = MethodType(
        _da3_sky_regions_per_sample,
        network,
    )


class Da3Lifter:
    """Runs a configured Depth Anything 3 checkpoint."""

    device: torch.device
    model: object
    process_resolution: int
    process_resolution_method: str
    use_amp: bool

    def __init__(
        self,
        model_id: str,
        use_amp: bool,
        device: torch.device,
        process_resolution: int = 504,
        process_resolution_method: str = "upper_bound_resize",
    ) -> None:
        from depth_anything_3.api import DepthAnything3

        self.device = device
        self.process_resolution = process_resolution
        self.process_resolution_method = process_resolution_method
        self.use_amp = use_amp
        self.model = DepthAnything3.from_pretrained(model_id).to(
            device=device
        ).eval()
        _install_da3_independent_batching(self.model)

    def infer(self, image_path: Path) -> dict[str, np.ndarray]:
        return self.infer_batch([image_path])[0]

    def infer_batch(
        self,
        image_paths: list[Path],
    ) -> list[dict[str, np.ndarray]]:
        """Predicts geometry for independent images in one DA3 batch."""

        views, _, _ = self.model.input_processor(
            [path.as_posix() for path in image_paths],
            process_res=self.process_resolution,
            process_res_method=self.process_resolution_method,
        )
        model_input = views.unsqueeze(1).contiguous().to(
            self.device,
            non_blocking=self.device.type == "cuda",
        )
        amp_enabled = bool(self.use_amp and self.device.type == "cuda")
        with torch.inference_mode(), torch.autocast(
            device_type=self.device.type,
            dtype=torch.float16,
            enabled=amp_enabled,
        ):
            # The pinned DA3 API queries CUDA's BF16 support even on CPU.
            forward = self.model.model if self.device.type == "cpu" else self.model.forward
            raw_output = forward(model_input, export_feat_layers=[])
        predictions = []
        for sample_index in range(len(image_paths)):
            sample_output = _slice_da3_mapping(
                raw_output,
                sample_index,
                len(image_paths),
            )
            prediction = self.model.output_processor(sample_output)
            prediction = self.model._add_processed_images(
                prediction,
                views[sample_index:sample_index + 1],
            )
            predictions.append(
                {
                    "depth": prediction.depth[0].astype(np.float32),
                    "is_metric": np.asarray(bool(sample_output.get("is_metric", False))),
                    "conf": prediction.conf[0].astype(np.float32),
                    "intrinsics": prediction.intrinsics[0].astype(np.float32),
                    "extrinsics": prediction.extrinsics[0].astype(np.float32),
                    "image": prediction.processed_images[0],
                }
            )
        return predictions


def lift_grounding_record(
    grounding_record: dict[str, object],
    image_path: Path,
    segmenter: Sam2Segmenter,
    perspective_estimator: PerspectiveFieldsEstimator,
    lifter: Da3Lifter,
    object_filter_config: ObjectFilterConfig,
) -> dict[str, object]:
    """Segments and lifts one image with the unchanged quality filtering."""

    return lift_grounding_records(
        [grounding_record],
        [image_path],
        segmenter,
        perspective_estimator,
        lifter,
        object_filter_config,
    )[0]


def lift_grounding_records(
    grounding_records: list[dict[str, object]],
    image_paths: list[Path],
    segmenter: Sam2Segmenter,
    perspective_estimator: PerspectiveFieldsEstimator,
    lifter: Da3Lifter,
    object_filter_config: ObjectFilterConfig,
) -> list[dict[str, object]]:
    """Runs batched segmentation and camera inference for independent images."""

    images = []
    detections_batch = []
    timings_batch = []
    gpu_peaks_batch = []
    for grounding_record, image_path in zip(grounding_records, image_paths):
        with Image.open(image_path) as source_image:
            images.append(source_image.convert("RGB"))
        metadata = grounding_record["metadata"]
        detections_batch.append([dict(item) for item in metadata["detections"]])
        timings_batch.append(dict(metadata.get("timings", {})))
        gpu_peaks_batch.append(dict(metadata.get("gpu_peaks", {})))

    boxes_batch = [
        [item["bbox_xyxy"] for item in detections]
        for detections in detections_batch
    ]
    with GpuTimer("sam2_batch") as sam_timer:
        segmentation_batch = segmenter.segment_batch(images, boxes_batch)
    for detections, predictions, timings, gpu_peaks in zip(
        detections_batch,
        segmentation_batch,
        timings_batch,
        gpu_peaks_batch,
    ):
        if not detections:
            timings["sam2_ms"] = 0.0
            gpu_peaks["sam2_mb"] = 0.0
            continue
        masks, segmentation_scores = predictions
        timings["sam2_ms"] = sam_timer.elapsed_ms
        gpu_peaks["sam2_mb"] = sam_timer.peak_mb
        for detection, mask, score in zip(
            detections,
            masks,
            segmentation_scores,
        ):
            detection["mask"] = mask
            detection["segmentation_score"] = round(score, 4)
        subtract_contained_masks(detections, object_filter_config)

    with GpuTimer("perspective_fields_batch") as perspective_timer:
        perspectives = perspective_estimator.infer_batch(images)
    for timings, gpu_peaks in zip(timings_batch, gpu_peaks_batch):
        timings["perspective_fields_ms"] = perspective_timer.elapsed_ms
        gpu_peaks["perspective_fields_mb"] = perspective_timer.peak_mb

    with GpuTimer("depth_batch") as depth_timer:
        geometries = lifter.infer_batch(image_paths)
    for timings, gpu_peaks in zip(timings_batch, gpu_peaks_batch):
        timings["depth_ms"] = depth_timer.elapsed_ms
        gpu_peaks["depth_mb"] = depth_timer.peak_mb

    return [
        _build_lifted_record(
            grounding_record,
            image,
            detections,
            perspective,
            geometry,
            timings,
            gpu_peaks,
            object_filter_config,
        )
        for (
            grounding_record,
            image,
            detections,
            perspective,
            geometry,
            timings,
            gpu_peaks,
        ) in zip(
            grounding_records,
            images,
            detections_batch,
            perspectives,
            geometries,
            timings_batch,
            gpu_peaks_batch,
        )
    ]


def _build_lifted_record(
    grounding_record: dict[str, object],
    image: Image.Image,
    detections: list[dict[str, object]],
    perspective: dict[str, object],
    geometry: dict[str, np.ndarray],
    timings: dict[str, object],
    gpu_peaks: dict[str, object],
    object_filter_config: ObjectFilterConfig,
) -> dict[str, object]:
    """Builds one filtered 3D scene record from completed model predictions."""

    original_width, original_height = image.size
    metadata = grounding_record["metadata"]

    depth = geometry["depth"]
    confidence = geometry["conf"]
    processed_height, processed_width = depth.shape
    intrinsics, intrinsics_scale = scale_intrinsics(
        perspective["intrinsics_original"],
        source_hw=(original_height, original_width),
        target_hw=(processed_height, processed_width),
    )
    camera_points = deproject_depth(depth, intrinsics)
    colors = geometry["image"].astype(np.float32) / 255.0
    if colors.shape[:2] != (processed_height, processed_width):
        colors = np.asarray(
            Image.fromarray((colors * 255).astype(np.uint8)).resize(
                (processed_width, processed_height),
                Image.Resampling.BILINEAR,
            ),
            dtype=np.float32,
        ) / 255.0
    normalized_confidence = normalize_confidence_map(confidence)

    lift_start = time.perf_counter()
    for detection in detections:
        resized_mask = resize_mask(
            detection["mask"],
            (processed_height, processed_width),
        )
        points, _, cloud_input = object_point_cloud(
            resized_mask,
            camera_points,
            colors,
            normalized_confidence,
        )
        detection.update(
            filter_object_cloud(
                detection,
                points_xyz_camera=points,
                valid_depth_count=cloud_input["valid_depth_count"],
                mean_normalized_depth_confidence=cloud_input[
                    "mean_normalized_depth_confidence"
                ],
                config=object_filter_config,
            )
        )
    selected = select_objects(detections, object_filter_config)
    timings["lift_ms"] = round(
        (time.perf_counter() - lift_start) * 1000,
        2,
    )

    return {
        "schema_version": "1.0",
        "images": list(grounding_record["images"]),
        "difficulty": metadata.get("difficulty", ""),
        "image_size": [original_width, original_height],
        "processed_size": [processed_width, processed_height],
        "tags": list(metadata.get("tags", [])),
        "detections": selected,
        "candidates": detections + [
            item for item in metadata.get("inventory", [])
            if item.get("grounding_exclusion_reason")
        ],
        "intrinsics": intrinsics,
        "intrinsics_source": perspective["model_id"],
        "pf_intrinsics_original": perspective["intrinsics_original"],
        "pf_intrinsics_scale_xy": list(intrinsics_scale),
        "da3_intrinsics_diagnostic": geometry["intrinsics"],
        "up_vector_camera": perspective["up_vector_camera"],
        "gravity_vector_camera": perspective["gravity_vector_camera"],
        "rotation_camera_to_gravity": perspective[
            "rotation_camera_to_gravity"
        ],
        "gravity_alignment_applied": False,
        "coordinate_frame": "camera_opencv",
        "depth_units": "meters" if bool(geometry["is_metric"]) else "relative",
        "perspective_fields": {
            "model_id": perspective["model_id"],
            "roll_deg": round(perspective["roll_deg"], 6),
            "pitch_deg": round(perspective["pitch_deg"], 6),
            "vfov_deg": round(perspective["vfov_deg"], 6),
            "rel_focal": round(perspective["rel_focal"], 8),
            "rel_cx": round(perspective["rel_cx"], 8),
            "rel_cy": round(perspective["rel_cy"], 8),
            "fast_parameters_only": perspective["fast_parameters_only"],
            "amp_enabled": perspective["amp_enabled"],
        },
        "extrinsics": geometry["extrinsics"],
        "timings": timings,
        "gpu_peaks": gpu_peaks,
    }


def _candidate_metadata(
    detection: dict[str, object],
) -> dict[str, object]:
    """Returns candidate metadata without transient array payloads."""

    excluded = {"mask", "points_xyz", "points_xyz_camera", "points_rgb"}
    return {
        key: value for key, value in detection.items() if key not in excluded
    }


def save_segmentation_artifacts(
    record: dict[str, object],
    output_root: Path,
    point_mask_padding: int,
    filenames: dict[str, object],
    scene_directory: Path | None = None,
) -> Path:
    """Saves segmentation, pointing and scene-input artifacts for one image."""

    relative_image_path = str(record["images"][0])
    scene_dir = scene_directory or stage_directory(
        output_root,
        relative_image_path,
    )
    point_clouds_directory = str(filenames["point_clouds_directory"])
    clouds_dir = scene_dir / point_clouds_directory
    clouds_dir.mkdir(parents=True, exist_ok=True)

    masks = {}
    points_2d = {}
    masks_root = scene_dir / "masks"
    masks_root.mkdir(exist_ok=True)
    for index, detection in enumerate(record["candidates"]):
        failures = set(detection.get("failure_reasons", []))
        if "mask" not in detection or failures & {
            "mask_area_too_small", "disconnected_mask", "mask_explained_by_children",
        }:
            continue
        mask = np.asarray(detection["mask"], dtype=bool)
        point = mask_inner_point(mask, pad=point_mask_padding)
        if point is None:
            continue
        ident = str(detection["object_id"])
        path = Path("masks") / f"{index:04d}.png"
        Image.fromarray(mask).save(scene_dir / path)
        masks[ident] = path.as_posix()
        points_2d[ident] = list(point)
    inventory = build_inventory(
        record["image_size"], record["candidates"], masks, points_2d,
        source="production_grounding_and_segmentation", version="1",
    )
    write_json(scene_dir / "inventory.json", inventory)

    selected_entries: list[dict[str, object]] = []
    boxes: dict[str, dict[str, list[float]]] = {}
    pointing_answers: list[dict[str, object]] = []
    for index, detection in enumerate(record["detections"]):
        cloud_name = (
            f"{filenames['object_point_cloud_prefix']}{index:03d}"
            f"{filenames['object_point_cloud_suffix']}"
        )
        cloud_relative = Path(point_clouds_directory) / cloud_name
        points = np.asarray(
            detection["points_xyz_camera"],
            dtype=np.float32,
        )
        save_ply(scene_dir / cloud_relative, points)
        object_id = str(detection["object_id"])
        boxes[object_id] = {
            "min_xyz": points.min(axis=0).astype(float).tolist(),
            "max_xyz": points.max(axis=0).astype(float).tolist(),
        }
        point = points_2d.get(object_id)
        if point is not None:
            pointing_answers.append(
                {
                    "point_2d": point,
                    "object_id": object_id,
                    "label": detection["label"],
                }
            )
        selected_entries.append(
            {
                "object_id": object_id,
                "label": detection["label"],
                "point_cloud_path": cloud_relative.as_posix(),
                "bbox_3d": boxes[object_id],
            }
        )

    candidate_entries = [
        _candidate_metadata(detection)
        for detection in record["candidates"]
    ]
    segmentation_record = {
        "schema_version": "1.0",
        "images": list(record["images"]),
        "image_size": list(record["image_size"]),
        "processed_size": list(record["processed_size"]),
        "candidates": candidate_entries,
        "selected_objects": selected_entries,
        "timings": record["timings"],
        "gpu_peaks": record["gpu_peaks"],
    }
    write_json(
        scene_dir / str(filenames["segmentation_filename"]),
        segmentation_record,
    )

    point_targets = [
        {"label": item["label"], "bbox_2d": item["bbox_xyxy"]}
        for item in record["detections"] if item["object_id"] in points_2d
    ]
    pointing_record = {
        "images": list(record["images"]),
        "question": localization_question(point_targets, "Point to"),
        "answer": pointing_answers,
    }
    write_json(scene_dir / str(filenames["pointing_filename"]), pointing_record)

    intrinsics_record = {
        "K": np.asarray(record["pf_intrinsics_original"]).tolist(),
        "K_depth": np.asarray(record["intrinsics"]).tolist(),
        "image_size_wh": list(record["image_size"]),
        "depth_size_wh": list(record["processed_size"]),
    }
    write_json(
        scene_dir / str(filenames["intrinsics_filename"]),
        intrinsics_record,
    )
    write_json(scene_dir / str(filenames["bboxes_3d_filename"]), boxes)
    coordinate_system = {
        "origin": "camera optical center",
        "x": "right",
        "y": "down",
        "z": "forward",
        "units": record.get("depth_units", "meters"),
        "gravity_source": record["intrinsics_source"],
    }
    write_json(
        scene_dir / str(filenames["coordinate_system_filename"]),
        coordinate_system,
    )
    np.save(
        scene_dir / str(filenames["gravity_filename"]),
        np.asarray(record["gravity_vector_camera"], dtype=np.float32),
    )

    scene_input = {
        "schema_version": "1.0",
        "images": list(record["images"]),
        "objects": selected_entries,
        "bboxes_3d_path": str(filenames["bboxes_3d_filename"]),
        "intrinsics_path": str(filenames["intrinsics_filename"]),
        "coordinate_system_path": str(
            filenames["coordinate_system_filename"]
        ),
        "gravity_path": str(filenames["gravity_filename"]),
        "region_captions": [],
    }
    write_json(
        scene_dir / str(filenames["scene_input_filename"]),
        scene_input,
    )
    return scene_dir
