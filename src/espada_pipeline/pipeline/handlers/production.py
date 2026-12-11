"""Adapts domain stages to the production pipeline runner."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import logging
import shutil
import sys
import threading
import time
from pathlib import Path

from ...annotations.vlm_client import VlmRequestGate
from ...configuration.loader import configured_data_path, required_environment_path
from ...configuration.runtime import RuntimeConfig
from ...dataset.io import read_json
from ..contracts import PipelineSample, StageBatchOutcome, StageResult
from ..orchestrator import StageHandler
from ..registry import BATCH_HANDLER_METHODS, SAMPLE_HANDLER_METHODS
from ..storage import AtomicDirectory, atomic_write_json, shard_name

LOGGER = logging.getLogger(__name__)
_CHECKPOINT_PATH_KEYS = frozenset(
    {
        "image_tags_dir",
        "grounding_dir",
        "segmentation_dir",
        "region_captioning_dir",
        "scene_geometry_dir",
        "vlm_inference_dir",
        "vlm_judge_dir",
    }
)


class ProductionStageHandler(StageHandler):
    """Runs existing ESpaDa stage logic with lazily initialized resources."""

    project_root: Path
    config: dict[str, object]
    data_config: dict[str, object]
    runtime: RuntimeConfig
    logger: logging.Logger
    _resources: dict[str, object]
    _resources_lock: threading.Lock
    _resource_locks_lock: threading.Lock
    _resource_locks: dict[str, threading.Lock]
    _scene_cache_lock: threading.Lock
    _vlm_gate: VlmRequestGate
    _scene_cache: dict[str, tuple[object, dict[str, object], list[dict[str, object]]]]
    progress: object | None

    def __init__(
        self,
        project_root: Path,
        config: dict[str, object],
        data_config: dict[str, object],
        runtime: RuntimeConfig,
        logger: logging.Logger | None = None,
        progress: object | None = None,
    ) -> None:
        self.project_root = project_root
        self.config = config
        self.data_config = data_config
        self.runtime = runtime
        self.logger = logger or LOGGER
        self.progress = progress
        self._resources = {}
        self._resources_lock = threading.Lock()
        self._resource_locks_lock = threading.Lock()
        self._resource_locks = {}
        self._scene_cache_lock = threading.Lock()
        self._vlm_gate = VlmRequestGate(runtime.vlm_max_concurrency)
        self._scene_cache = {}

    def run_sample(self, stage: str, sample: PipelineSample) -> StageResult:
        """Dispatches one sample to its behavior-preserving stage adapter."""

        started_at = time.monotonic()
        self.logger.debug(
            "stage started: stage=%s sample=%s",
            stage,
            sample.relative_image_path,
        )
        if stage in SAMPLE_HANDLER_METHODS:
            handler = getattr(self, SAMPLE_HANDLER_METHODS[stage])
            result = handler(sample, stage)
        else:
            from .recipes import STAGES

            result = STAGES[stage](self, sample, stage)
        self.logger.debug(
            "stage completed: stage=%s sample=%s elapsed=%.3fs outputs=%d",
            stage,
            sample.relative_image_path,
            time.monotonic() - started_at,
            len(result.output_paths),
        )
        return result

    async def run_batch(
        self,
        stage: str,
        samples: list[PipelineSample],
    ) -> list[StageBatchOutcome]:
        """Dispatches model-backed stages through their production batch paths."""

        if stage not in BATCH_HANDLER_METHODS:
            return await super().run_batch(stage, samples)
        try:
            handler = getattr(self, BATCH_HANDLER_METHODS[stage])
            return await asyncio.to_thread(handler, samples)
        except Exception as error:
            message = f"{type(error).__name__}: {error}"
            self.logger.exception(
                "batched stage failed: stage=%s samples=%d",
                stage,
                len(samples),
            )
            return [
                StageBatchOutcome(sample, None, message) for sample in samples
            ]

    def rejection_reason(
        self, stage: str, metadata: dict[str, object]
    ) -> str | None:
        """Rejects insufficient filtered detections or selected 3D objects."""

        if self.config.get('_recipe_outputs', ('legacy',)) != ('legacy',):
            return None
        count_keys = {
            "grounding": "box_count",
            "segmentation": "selected_object_count",
        }
        if stage not in count_keys:
            return None
        count_key = count_keys[stage]
        count = int(metadata[count_key])
        minimum = int(self.config["vlm_inference"]["min_object_count"])
        if count < minimum:
            return f"{stage}: {count_key}={count} below minimum={minimum}"
        return None

    def stage_committed(self, stage: str, sample: PipelineSample) -> None:
        """Reclaims checkpoint artifacts superseded by a committed stage."""

        if stage == 'commit' and self.data_config['storage'].get('checkpoint_retention') == 'compact':
            shutil.rmtree(self._checkpoint_scene_dir(sample), ignore_errors=True)
        if stage in {"validation", "commit"}:
            with self._scene_cache_lock:
                self._scene_cache.pop(sample.sample_id, None)

    def reconcile_checkpoints(
        self,
        sample: PipelineSample,
        completed_stages: set[str],
    ) -> None:
        """Retry explicit compaction after a completed export."""

        if 'commit' in completed_stages and self.data_config['storage'].get('checkpoint_retention') == 'compact':
            self.stage_committed('commit', sample)

    def _ram_tagger(self):
        def create():
            root = required_environment_path("ESPADA_RAM_ROOT")
            if not (root / "ram" / "__init__.py").is_file():
                raise ValueError(f"ESPADA_RAM_ROOT must contain the ram package: {root}")
            checkpoint = required_environment_path("ESPADA_RAM_CHECKPOINT")
            if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
                raise ValueError(f"ESPADA_RAM_CHECKPOINT must be a nonempty file: {checkpoint}")

            from ...perception.model_runtime import (
                install_torch_compiler_compatibility,
                install_transformers_modeling_compatibility,
            )
            from ...perception.tagging import RamTagger

            install_torch_compiler_compatibility()
            install_transformers_modeling_compatibility()
            self._add_import_path(root)
            values = self.config["image_tagging"]
            return RamTagger(
                checkpoint_path=checkpoint,
                image_size=int(values["ram_image_size"]),
                vit=str(values["ram_vit"]),
                device=self._device(),
            )

        return self._resource("tagger", create)

    def _run_tagging_batch(
        self,
        samples: list[PipelineSample],
    ) -> list[StageBatchOutcome]:
        """Runs one true RAM++ forward pass for a collected sample batch."""

        from PIL import Image

        from ...perception.tagging import build_tagging_record

        started_at = time.monotonic()
        for sample in samples:
            self.logger.debug(
                "stage started: stage=tagging sample=%s",
                sample.relative_image_path,
            )
        tagger = self._ram_tagger()
        from ...perception.model_runtime import GpuTimer
        images = []
        for sample in samples:
            with Image.open(sample.image_path) as source:
                images.append(source.convert("RGB"))
        with GpuTimer("ram_batch") as timer:
            tags_batch = tagger.tag_batch(images)
        outcomes = []
        elapsed = time.monotonic() - started_at
        for sample, image, tags in zip(samples, images, tags_batch):
            try:
                record = build_tagging_record(
                    sample.relative_image_path,
                    image.size,
                    tags,
                    timer.elapsed_ms,
                    timer.peak_mb,
                )
                path = self._scene_dir(
                    "image_tags_dir",
                    sample,
                ) / self._artifact_filename("image_tagging")
                atomic_write_json(path, record)
                result = StageResult(
                    sample,
                    "tagging",
                    (path,),
                    {"tag_count": len(tags), "model_batch_size": len(samples)},
                )
            except Exception as error:
                outcomes.append(
                    StageBatchOutcome(
                        sample,
                        None,
                        f"{type(error).__name__}: {error}",
                    )
                )
                continue
            self.logger.debug(
                "stage completed: stage=tagging sample=%s elapsed=%.3fs "
                "outputs=1 model_batch_size=%d",
                sample.relative_image_path,
                elapsed,
                len(samples),
            )
            outcomes.append(StageBatchOutcome(sample, result, None))
        return outcomes

    def _run_grounding_batch(
        self,
        samples: list[PipelineSample],
    ) -> list[StageBatchOutcome]:
        """Batches YOLO-World samples that share one ordered RAM++ prompt."""

        from ...perception.model_runtime import GpuTimer
        from ...perception.grounding import (
            GroundingConfig,
            YoloWorldDetector,
            build_bboxing_record,
            filter_and_rank_boxes,
        )
        from ...perception.tag_stoplist import TAG_STOPLISTS

        started_at = time.monotonic()
        for sample in samples:
            self.logger.debug(
                "stage started: stage=grounding sample=%s",
                sample.relative_image_path,
            )
        values = self.config["image_grounding"]
        yolo_world_root = required_environment_path("ESPADA_YOLO_WORLD_ROOT")
        self._add_import_path(yolo_world_root)
        box_config = self._resource(
            "grounding_config",
            lambda: GroundingConfig(
                raw_score_threshold=float(values["raw_score_threshold"]),
                max_raw_detections=int(values["max_raw_detections"]),
                box_score_threshold=float(values["box_score_threshold"]),
                box_nms_iou=float(values["box_nms_iou"]),
                box_min_area_fraction=float(values["box_min_area_fraction"]),
                box_max_area_fraction=float(values["box_max_area_fraction"]),
                box_max_aspect_ratio=float(values["box_max_aspect_ratio"]),
                max_candidates_per_image=int(values["max_candidates_per_image"]),
            ),
        )
        detector = self._resource(
            "grounding_detector",
            lambda: YoloWorldDetector(
                yolo_world_root=yolo_world_root,
                model_config_path=yolo_world_root
                / str(values["yolo_world_config"]),
                checkpoint_path=required_environment_path(
                    "ESPADA_YOLO_WORLD_CHECKPOINT"
                ),
                clip_model_id=str(values["clip_model_id"]),
                config=box_config,
                device=self._device(),
            ),
        )
        taggings = [
            read_json(
                self._scene_dir("image_tags_dir", sample)
                / self._artifact_filename("image_tagging")
            )
            for sample in samples
        ]
        prompt_groups: dict[tuple[str, ...], list[int]] = {}
        for index, tagging in enumerate(taggings):
            prompt_groups.setdefault(tuple(tagging["tags"]), []).append(index)
        raw_boxes: list[list[dict[str, object]]] = [[] for _ in samples]
        group_timings: dict[int, tuple[float, float, int]] = {}
        for prompt, indices in prompt_groups.items():
            if not prompt:
                continue
            with GpuTimer("detect_batch") as timer:
                group_outputs = detector.detect_batch(
                    [samples[index].image_path for index in indices],
                    list(prompt),
                )
            for index, output in zip(indices, group_outputs):
                raw_boxes[index] = output
                group_timings[index] = (
                    timer.elapsed_ms,
                    timer.peak_mb,
                    len(indices),
                )
        outcomes = []
        elapsed = time.monotonic() - started_at
        for index, (sample, tagging) in enumerate(zip(samples, taggings)):
            try:
                width, height = tagging["image_size"]
                inventory = []
                detections = filter_and_rank_boxes(
                    raw_boxes[index],
                    int(width),
                    int(height),
                    TAG_STOPLISTS[str(values["tag_filter_profile"])],
                    box_config,
                    inventory=inventory,
                )
                timing, peak, model_batch_size = group_timings.get(
                    index,
                    (0.0, 0.0, 0),
                )
                record = build_bboxing_record(
                    tagging,
                    detections,
                    timing,
                    peak,
                    inventory,
                )
                path = self._scene_dir(
                    "grounding_dir",
                    sample,
                ) / self._artifact_filename("image_grounding")
                atomic_write_json(path, record)
                result = StageResult(
                    sample,
                    "grounding",
                    (path,),
                    {
                        "box_count": len(detections),
                        "model_batch_size": model_batch_size,
                    },
                )
            except Exception as error:
                outcomes.append(
                    StageBatchOutcome(
                        sample,
                        None,
                        f"{type(error).__name__}: {error}",
                    )
                )
                continue
            self.logger.debug(
                "stage completed: stage=grounding sample=%s elapsed=%.3fs "
                "outputs=1 model_batch_size=%d",
                sample.relative_image_path,
                elapsed,
                model_batch_size,
            )
            outcomes.append(StageBatchOutcome(sample, result, None))
        return outcomes

    def _run_segmentation_batch(
        self,
        samples: list[PipelineSample],
    ) -> list[StageBatchOutcome]:
        """Runs shared SAM2 and Perspective Fields forwards for a sample batch."""

        from ...perception.object_filtering import object_filter_config_from_values
        from ...perception.segmentation import (
            Da3Lifter,
            PerspectiveFieldsEstimator,
            Sam2Segmenter,
            lift_grounding_records,
            save_segmentation_artifacts,
        )

        started_at = time.monotonic()
        for sample in samples:
            self.logger.debug(
                "stage started: stage=segmentation sample=%s",
                sample.relative_image_path,
            )
        values = self.config["segmentation"]
        self._add_import_path(required_environment_path("ESPADA_DEPTH_ANYTHING_ROOT"))
        self._add_import_path(
            required_environment_path("ESPADA_PERSPECTIVE_FIELDS_ROOT")
        )
        resources = self._resource(
            "segmentation_models",
            lambda: (
                Sam2Segmenter(
                    str(values["sam2_model_id"]),
                    bool(values["sam2_use_amp"]),
                    self._device(),
                ),
                PerspectiveFieldsEstimator(
                    str(values["perspective_fields_model_id"]),
                    required_environment_path("ESPADA_PERSPECTIVE_FIELDS_CHECKPOINT"),
                    bool(values["perspective_fields_use_amp"]),
                    self._device(),
                ),
                Da3Lifter(
                    str(values["depth_model_id"]),
                    bool(values["depth_use_amp"]),
                    self._device(),
                    int(values["depth_process_resolution"]),
                    str(values["depth_process_resolution_method"]),
                ),
            ),
        )
        grounding_records = [
            read_json(
                self._scene_dir("grounding_dir", sample)
                / self._artifact_filename("image_grounding")
            )
            for sample in samples
        ]
        records = lift_grounding_records(
            grounding_records,
            [sample.image_path for sample in samples],
            resources[0],
            resources[1],
            resources[2],
            object_filter_config_from_values(values["object_filtering"]),
        )
        output_root = self._data_path("segmentation_dir")
        outcomes = []
        elapsed = time.monotonic() - started_at
        for sample, record in zip(samples, records):
            try:
                scene_dir = save_segmentation_artifacts(
                    record,
                    output_root,
                    int(values["point_mask_padding"]),
                    self._artifact_values("segmentation"),
                    self._checkpoint_scene_dir(sample),
                )
                outputs = self._segmentation_outputs(scene_dir)
                result = StageResult(
                    sample,
                    "segmentation",
                    outputs,
                    {
                        "selected_object_count": len(record["detections"]),
                        "model_batch_size": len(samples),
                    },
                )
            except Exception as error:
                outcomes.append(
                    StageBatchOutcome(
                        sample,
                        None,
                        f"{type(error).__name__}: {error}",
                    )
                )
                continue
            self.logger.debug(
                "stage completed: stage=segmentation sample=%s elapsed=%.3fs "
                "outputs=%d model_batch_size=%d",
                sample.relative_image_path,
                elapsed,
                len(outputs),
                len(samples),
            )
            outcomes.append(StageBatchOutcome(sample, result, None))
        return outcomes

    def _run_tagging(
        self,
        sample: PipelineSample,
        stage: str,
    ) -> StageResult:
        """Runs RAM++ tagging and atomically persists its existing JSON schema."""

        from PIL import Image

        from ...perception.tagging import build_tagging_record

        tagger = self._ram_tagger()
        from ...perception.model_runtime import GpuTimer
        with Image.open(sample.image_path) as source:
            image = source.convert("RGB")
        with GpuTimer("ram") as timer:
            tags = tagger.tag(image)
        record = build_tagging_record(
            sample.relative_image_path,
            image.size,
            tags,
            timer.elapsed_ms,
            timer.peak_mb,
        )
        path = self._scene_dir(
            "image_tags_dir",
            sample,
        ) / self._artifact_filename("image_tagging")
        atomic_write_json(path, record)
        return StageResult(sample, stage, (path,), {"tag_count": len(tags)})

    def _run_grounding(
        self,
        sample: PipelineSample,
        stage: str,
    ) -> StageResult:
        """Runs YOLO-World and preserves existing filtering and box metadata."""

        from ...perception.model_runtime import GpuTimer
        from ...perception.grounding import (
            GroundingConfig,
            YoloWorldDetector,
            build_bboxing_record,
            filter_and_rank_boxes,
        )
        from ...perception.tag_stoplist import TAG_STOPLISTS

        values = self.config["image_grounding"]
        yolo_world_root = required_environment_path("ESPADA_YOLO_WORLD_ROOT")
        self._add_import_path(yolo_world_root)
        box_config = self._resource(
            "grounding_config",
            lambda: GroundingConfig(
                raw_score_threshold=float(values["raw_score_threshold"]),
                max_raw_detections=int(values["max_raw_detections"]),
                box_score_threshold=float(values["box_score_threshold"]),
                box_nms_iou=float(values["box_nms_iou"]),
                box_min_area_fraction=float(values["box_min_area_fraction"]),
                box_max_area_fraction=float(values["box_max_area_fraction"]),
                box_max_aspect_ratio=float(values["box_max_aspect_ratio"]),
                max_candidates_per_image=int(values["max_candidates_per_image"]),
            ),
        )
        detector = self._resource(
            "grounding_detector",
            lambda: YoloWorldDetector(
                yolo_world_root=yolo_world_root,
                model_config_path=(yolo_world_root / str(values["yolo_world_config"])),
                checkpoint_path=required_environment_path(
                    "ESPADA_YOLO_WORLD_CHECKPOINT"
                ),
                clip_model_id=str(values["clip_model_id"]),
                config=box_config,
                device=self._device(),
            ),
        )
        tagging = read_json(
            self._scene_dir("image_tags_dir", sample)
            / self._artifact_filename("image_tagging")
        )
        width, height = tagging["image_size"]
        tags = list(tagging["tags"])
        with GpuTimer("detect") as timer:
            raw_boxes = detector.detect(sample.image_path, tags) if tags else []
        inventory = []
        detections = filter_and_rank_boxes(
            raw_boxes,
            int(width),
            int(height),
            TAG_STOPLISTS[str(values["tag_filter_profile"])],
            box_config,
            inventory=inventory,
        )
        record = build_bboxing_record(
            tagging,
            detections,
            timer.elapsed_ms,
            timer.peak_mb,
            inventory,
        )
        path = self._scene_dir(
            "grounding_dir",
            sample,
        ) / self._artifact_filename("image_grounding")
        atomic_write_json(path, record)
        return StageResult(sample, stage, (path,), {"box_count": len(detections)})

    def _run_segmentation(
        self,
        sample: PipelineSample,
        stage: str,
    ) -> StageResult:
        """Runs SAM2, camera estimation, depth lifting, and 3D selection."""

        from ...perception.object_filtering import object_filter_config_from_values
        from ...perception.segmentation import (
            Da3Lifter,
            PerspectiveFieldsEstimator,
            Sam2Segmenter,
            lift_grounding_record,
            save_segmentation_artifacts,
        )

        values = self.config["segmentation"]
        self._add_import_path(required_environment_path("ESPADA_DEPTH_ANYTHING_ROOT"))
        self._add_import_path(
            required_environment_path("ESPADA_PERSPECTIVE_FIELDS_ROOT")
        )
        resources = self._resource(
            "segmentation_models",
            lambda: (
                Sam2Segmenter(
                    str(values["sam2_model_id"]),
                    bool(values["sam2_use_amp"]),
                    self._device(),
                ),
                PerspectiveFieldsEstimator(
                    str(values["perspective_fields_model_id"]),
                    required_environment_path("ESPADA_PERSPECTIVE_FIELDS_CHECKPOINT"),
                    bool(values["perspective_fields_use_amp"]),
                    self._device(),
                ),
                Da3Lifter(
                    str(values["depth_model_id"]),
                    bool(values["depth_use_amp"]),
                    self._device(),
                    int(values["depth_process_resolution"]),
                    str(values["depth_process_resolution_method"]),
                ),
            ),
        )
        grounding = read_json(
            self._scene_dir("grounding_dir", sample)
            / self._artifact_filename("image_grounding")
        )
        record = lift_grounding_record(
            grounding,
            sample.image_path,
            resources[0],
            resources[1],
            resources[2],
            object_filter_config_from_values(values["object_filtering"]),
        )
        output_root = self._data_path("segmentation_dir")
        scene_dir = save_segmentation_artifacts(
            record,
            output_root,
            int(values["point_mask_padding"]),
            self._artifact_values("segmentation"),
            self._checkpoint_scene_dir(sample),
        )
        outputs = self._segmentation_outputs(scene_dir)
        return StageResult(
            sample,
            stage,
            outputs,
            {"selected_object_count": len(record["detections"])},
        )

    def _segmentation_outputs(self, directory):
        settings = self._artifact_values('segmentation')
        return tuple(directory / name for name in [
            'inventory.json', *(value for key, value in settings.items() if key.endswith('_filename')),
            *(str(path.relative_to(directory)) for path in sorted((directory / 'masks').glob('*.png'))),
            *(str(path.relative_to(directory)) for path in sorted((directory / settings['point_clouds_directory']).glob('*.ply'))),
        ])

    def _run_recipe_masks_batch(self, samples: list[PipelineSample]) -> list[StageBatchOutcome]:
        from .recipes import masks_batch

        return masks_batch(self, samples)

    def _run_attributes(
        self,
        sample: PipelineSample,
        stage: str,
    ) -> StageResult:
        """Captions selected objects and writes validated semantic sidecars."""

        from ...annotations.region_captioning import (
            build_region_captioning_artifacts,
            load_region_captioning_source,
            render_region_captioning_prompt,
        )
        from ...rendering.vlm import render_labeled_boxes

        values = self.config["region_captioning"]
        output_manifest = self._region_manifest_filename()
        segmentation_artifacts = self._artifact_values("segmentation")
        filenames = {
            "bboxing": self._artifact_filename("image_grounding"),
            "segmentation": str(
                segmentation_artifacts["segmentation_filename"]
            ),
            "scene_input": str(
                segmentation_artifacts["scene_input_filename"]
            ),
        }
        segmentation_path = self._scene_dir("segmentation_dir", sample) / str(
            filenames["segmentation"]
        )
        source = load_region_captioning_source(
            segmentation_path,
            self._data_path("segmentation_dir"),
            self._data_path("grounding_dir"),
            filenames,
            include_grounding_alternatives=values.get("preserve_grounding_labels", False),
        )
        prompt_template = self._prompt(
            "region_captioning_prompt",
            str(values["prompt_path"]),
        )
        client = self._vlm_client("region_client", values, "ESPADA_VLM")
        requests = []
        for target in source.objects:
            image_bytes = render_labeled_boxes(
                sample.image_path,
                [{"bbox_2d": target["bbox_xyxy"], "display_label": "Target"}],
                jpeg_quality=int(values["annotated_image_jpeg_quality"]),
            )
            object_id = str(target["object_id"])
            requests.append(
                (
                    client,
                    render_region_captioning_prompt(prompt_template, target),
                    image_bytes,
                    object_id,
                    f"attributes:{sample.relative_image_path}:{object_id}",
                )
            )
        annotations = self._run_region_requests(requests)
        output_scene_dir = self._scene_dir("region_captioning_dir", sample)
        artifacts = build_region_captioning_artifacts(
            source,
            annotations,
            output_scene_dir,
            preserve_grounding_labels=values.get("preserve_grounding_labels", False),
        )
        region_artifacts = self._artifact_values("region_captioning")
        output_filenames = {
            "object_attributes": str(
                region_artifacts["object_attributes_filename"]
            ),
            "region_captions": str(
                region_artifacts["region_captions_filename"]
            ),
            "scene_input": output_manifest,
        }
        paths = []
        for key, value in artifacts.items():
            path = output_scene_dir / str(output_filenames[key])
            atomic_write_json(path, value)
            paths.append(path)
        return StageResult(
            sample,
            stage,
            tuple(paths),
            {"captioned_object_count": len(annotations)},
        )

    def _region_manifest_filename(self) -> str:
        name = str(self._artifact_values('region_captioning').get(
            'scene_input_filename', 'region_scene_input.json',
        ))
        if Path(name) == Path(str(self._artifact_values('segmentation')['scene_input_filename'])):
            raise ValueError('region captioning and segmentation require separate scene manifests')
        return name

    def _run_region_requests(
        self,
        requests: list[tuple[object, str, bytes, str, str]],
    ) -> list[dict[str, object]]:
        """Runs object annotation requests concurrently in source order."""

        if not requests:
            return []
        with ThreadPoolExecutor(
            max_workers=min(
                self.runtime.attribute_object_concurrency,
                len(requests),
            )
        ) as executor:
            return list(executor.map(self._run_region_request, requests))

    def _run_region_request(
        self,
        request: tuple[object, str, bytes, str, str],
    ) -> dict[str, object]:
        """Executes and validates one independently labeled object request."""

        from ...annotations.region_captioning import (
            parse_region_captioning_response, region_caption_response_schema,
        )

        client, prompt, image_bytes, object_id, request_label = request
        response = client.complete(
            None,
            prompt,
            image_bytes,
            request_label,
            response_schema=region_caption_response_schema(),
        )
        return parse_region_captioning_response(response, object_id)

    def _run_geometry(
        self,
        sample: PipelineSample,
        stage: str,
    ) -> StageResult:
        """Builds the canonical scene geometry and spatial relations artifact."""

        from ...annotations.scene_geometry import (
            engine_config_from_values,
            generate_scene_geometry,
            load_scene,
        )

        values = self.config["scene_geometry"]
        manifest_path = (
            self._scene_dir("region_captioning_dir", sample)
            / self._region_manifest_filename()
        )
        scene = load_scene(manifest_path)
        result = generate_scene_geometry(
            scene,
            top_k=int(values["top_k"]),
            min_strength=float(values["min_strength"]),
            max_relations_per_pair=int(values["max_relations_per_pair"]),
            engine_config=engine_config_from_values(
                values["engine"],
                float(values["min_strength"]),
                int(values["max_relations_per_pair"]),
            ),
        )
        path = self._scene_dir(
            "scene_geometry_dir",
            sample,
        ) / self._artifact_filename("scene_geometry")
        atomic_write_json(path, result)
        return StageResult(
            sample,
            stage,
            (path,),
            {"relation_pair_count": len(result["pairs"])},
        )

    def _run_vlm_task(
        self,
        sample: PipelineSample,
        stage: str,
    ) -> StageResult:
        """Generates and atomically saves one independent VLM task family."""

        from ...annotations.vqa import (
            TASK_SPECS,
            generate_task_annotation,
            output_entries_for_task,
        )
        from ...rendering.vlm import render_image_as_jpeg

        task = next(item for item in TASK_SPECS if item.name == stage)
        values = self.config["vlm_inference"]
        prompts = self._vlm_prompts()
        image_bytes = render_image_as_jpeg(
            sample.image_path,
            jpeg_quality=int(values["annotated_image_jpeg_quality"]),
        )
        result = generate_task_annotation(
            self._vlm_client("inference_client", values, "ESPADA_VLM"),
            task,
            prompts,
            {"image_path": sample.relative_image_path},
            image_bytes,
            max_validation_attempts=int(values["response_validation_attempts"]),
            request_label=f"{stage}:{sample.relative_image_path}",
        )
        entries = output_entries_for_task(
            self._data_path("vlm_inference_dir"),
            self._checkpoint_scene_dir(sample).relative_to(
                self._data_path("vlm_inference_dir")
            ),
            task,
            self._vlm_output_layout(),
            result,
        )
        for path, value in entries:
            atomic_write_json(path, value)
        return StageResult(sample, stage, tuple(path for path, _ in entries))

    def _run_vqa_group(
        self,
        sample: PipelineSample,
        stage: str,
    ) -> StageResult:
        """Generates two VQA families through one validated endpoint request."""

        from ...annotations.vqa import (
            VQA_GROUP_SPECS,
            generate_vqa_group_annotation,
            output_entries_for_vqa_group,
        )
        from ...rendering.vlm import render_labeled_boxes

        group = next(item for item in VQA_GROUP_SPECS if item.name == stage)
        source, metadata, visual_objects = self._prepared_scene(sample)
        values = self.config["vlm_inference"]
        image_bytes = render_labeled_boxes(
            sample.image_path,
            visual_objects,
            jpeg_quality=int(values["annotated_image_jpeg_quality"]),
        )
        results = generate_vqa_group_annotation(
            self._vlm_client("inference_client", values, "ESPADA_VLM"),
            group,
            self._vlm_prompts(),
            metadata,
            image_bytes,
            max_validation_attempts=int(values["response_validation_attempts"]),
            request_label=f"{stage}:{sample.relative_image_path}",
        )
        entries = output_entries_for_vqa_group(
            self._data_path("vlm_inference_dir"),
            source.relative_scene_dir,
            group,
            self._vlm_output_layout(),
            results,
        )
        for path, value in entries:
            atomic_write_json(path, value)
        return StageResult(
            sample,
            stage,
            tuple(path for path, _ in entries),
            {"vqa_family_count": len(group.task_names)},
        )

    def _run_judge(
        self,
        sample: PipelineSample,
        stage: str,
    ) -> StageResult:
        """Evaluates a complete annotation package and saves minimal corrections."""

        from ...annotations.vlm_judge import (
            judge_output_path,
            judge_visual_objects,
            load_generated_annotations,
            normalize_judge_corrections,
            parse_judge_response,
            prepare_judge_payload,
            render_judge_prompt,
            request_judge_response,
            validate_judge_corrections,
        )
        from ...rendering.vlm import render_labeled_boxes

        source, metadata, _ = self._prepared_scene(sample)
        values = self.config["vlm_judge"]
        generated = load_generated_annotations(
            self._data_path("vlm_inference_dir") / source.relative_scene_dir,
            self._vlm_output_layout(),
            qa_count=int(values["qa_count"]),
        )
        payload = prepare_judge_payload(source, metadata, generated)
        payload["preserve_grounding_labels"] = self.config["region_captioning"].get(
            "preserve_grounding_labels", False,
        )
        prompt = render_judge_prompt(
            self._prompt("judge_prompt", str(values["prompt_path"])),
            payload,
        )
        if payload["preserve_grounding_labels"]:
            prompt += "\nKeep the supplied object classes unchanged."
        quality = int(values["annotated_image_jpeg_quality"])
        response = request_judge_response(
            self._vlm_client("judge_client", values, "ESPADA_JUDGE_VLM"),
            prompt,
            render_labeled_boxes(
                sample.image_path,
                judge_visual_objects(payload),
                jpeg_quality=quality,
            ),
            request_label=f"judge:{sample.relative_image_path}",
            grounding_payload=payload,
        )
        parsed = parse_judge_response(response)
        corrections = validate_judge_corrections(
            normalize_judge_corrections(parsed, payload),
            payload,
        )
        path = judge_output_path(
            self._data_path("vlm_judge_dir"),
            source.relative_scene_dir,
            self._artifact_filename("vlm_judge"),
        )
        atomic_write_json(path, corrections)
        return StageResult(sample, stage, (path,))

    def _run_validation(
        self,
        sample: PipelineSample,
        stage: str,
    ) -> StageResult:
        """Builds the final public records from validated Judge corrections."""

        from ...dataset.export import (
            build_final_records,
            final_image_relative_path,
            final_scene_name,
        )
        from ...annotations.vlm_judge import (
            load_generated_annotations,
            prepare_judge_payload,
        )

        source, metadata, _ = self._prepared_scene(sample)
        judge_values = self.config["vlm_judge"]
        generated = load_generated_annotations(
            self._data_path("vlm_inference_dir") / source.relative_scene_dir,
            self._vlm_output_layout(),
            qa_count=int(judge_values["qa_count"]),
        )
        payload = prepare_judge_payload(source, metadata, generated)
        corrections = read_json(
            self._scene_dir("vlm_judge_dir", sample)
            / self._artifact_filename("vlm_judge")
        )
        layout = self.data_config["final_dataset"]
        scene_name = final_scene_name(sample.dataset_index + 1, layout)
        shard = shard_name(sample.dataset_index, self.runtime.shard_size)
        image_path = (
            Path(shard)
            / final_image_relative_path(scene_name, sample.image_path.suffix)
        ).as_posix()
        records = build_final_records(payload, corrections, image_path)
        path = self._checkpoint_scene_dir(sample) / self._artifact_filename(
            "validation"
        )
        atomic_write_json(
            path,
            {"shard": shard, "scene_name": scene_name, "records": records},
        )
        return StageResult(sample, stage, (path,))

    def _run_commit(
        self,
        sample: PipelineSample,
        stage: str,
    ) -> StageResult:
        """Atomically commits one complete scene into its deterministic shard."""

        from ...dataset.export import final_output_entries

        validation_path = (
            self._checkpoint_scene_dir(sample)
            / self._artifact_filename("validation")
        )
        validated = read_json(validation_path)
        shard = str(validated["shard"])
        scene_name = str(validated["scene_name"])
        records = validated["records"]
        dataset_root = self._final_dataset_root()
        destination = dataset_root / shard / scene_name
        from ...scene.store import SceneStore, geometry_evidence, load_snapshot, snapshot_assets

        checkpoints = self._checkpoint_scene_dir(sample)
        inventory = read_json(checkpoints / "inventory.json")
        scene_geometry = read_json(checkpoints / self._artifact_filename("scene_geometry"))
        calibration = str(self.config['scene_geometry'].get('metric_calibration', '')).strip()
        if scene_geometry.get("input_coordinate_frame", {}).get("units") == "relative":
            calibration = ""
        attributes = read_json(checkpoints / self._artifact_filename(
            "region_captioning", "object_attributes_filename",
        ))["objects"]
        for obj in inventory["objects"]:
            obj["attributes"] = (attributes.get(obj["id"]) or {}).get("attributes", {})
            if obj["attributes"]:
                obj["capabilities"].append("attributes")
            if calibration and 'relative_depth' in obj['capabilities']:
                obj['capabilities'].append('metric_geometry')
        judge = read_json(checkpoints / self._artifact_filename("vlm_judge"))
        snapshot = SceneStore(self.runtime.state_root / "scenes").publish(
            sample.sample_id, sample.image_path, inventory, checkpoints,
            facts=geometry_evidence(scene_geometry, calibration), judge=judge, records=records,
            provenance={
                "input": sample.relative_image_path,
                "stage_configurations": self.config.get('_stage_signatures', {}),
                "mode": "legacy_vlm_judge", "model_revisions": self.config.get("model_revisions", {}),
                "unversioned_vlm_cache": self.data_config.get("storage", {}).get("unversioned_vlm_cache", "reuse"),
            },
            artifact_paths=sorted(path for path in checkpoints.rglob("*") if path.is_file()),
            retain_artifacts=self.data_config.get("storage", {}).get("retain_scene_artifacts", False),
        )
        saved_scene = load_snapshot(snapshot)
        immutable_image = snapshot.parent / saved_scene['image']['path']
        with AtomicDirectory(
            destination,
            replace_existing=True,
        ) as temporary_scene:
            image_filename = f"{scene_name}{sample.image_path.suffix.lower()}"
            image_output = temporary_scene / image_filename
            shutil.copy2(immutable_image, image_output)
            for relative_path, value in final_output_entries(
                scene_name,
                records,
                self.data_config["final_dataset"],
            ):
                path_below_scene = relative_path.relative_to(scene_name)
                atomic_write_json(temporary_scene / path_below_scene, value)
        assets = tuple(snapshot_assets(snapshot, saved_scene))
        metadata = {'shard': shard, 'revision': snapshot.stem}
        if self.data_config['storage'].get('checkpoint_retention') == 'compact':
            metadata['compacted_checkpoint'] = str(checkpoints.resolve())
        return StageResult(sample, stage, (destination, snapshot, *assets), metadata)

    def _prepared_scene(
        self,
        sample: PipelineSample,
    ) -> tuple[object, dict[str, object], list[dict[str, object]]]:
        """Loads and caches the fused scene inputs shared by VLM branches."""

        from ...annotations.vqa import (
            load_scene_source,
            prepare_scene_metadata,
        )

        with self._scene_cache_lock:
            cached = self._scene_cache.get(sample.sample_id)
        if cached is not None:
            return cached
        values = self.config["vlm_inference"]
        input_filenames = self._vlm_input_filenames()
        scene_path = self._scene_dir("scene_geometry_dir", sample) / str(
            input_filenames["scene_geometry"]
        )
        source = load_scene_source(
            scene_path,
            self._data_path("scene_geometry_dir"),
            self._data_path("grounding_dir"),
            self._data_path("segmentation_dir"),
            self._data_path("region_captioning_dir"),
            input_filenames,
        )
        metadata, visual_objects = prepare_scene_metadata(
            source,
            min_object_count=int(values["min_object_count"]),
            max_object_count=int(
                self.config["segmentation"]["object_filtering"]["max_objects"]
            ),
        )
        if not str(self.config['scene_geometry'].get('metric_calibration', '')).strip():
            metadata['spatial_graph']['metric_information'] = []
        result = (source, metadata, visual_objects)
        with self._scene_cache_lock:
            self._scene_cache[sample.sample_id] = result
        return result

    def _vlm_input_filenames(self) -> dict[str, str]:
        """Builds VLM input names from their producing artifact settings."""

        segmentation = self._artifact_values("segmentation")
        region_captioning = self._artifact_values("region_captioning")
        return {
            "bboxing": self._artifact_filename("image_grounding"),
            "segmentation": str(segmentation["segmentation_filename"]),
            "pointing": str(segmentation["pointing_filename"]),
            "scene_geometry": self._artifact_filename("scene_geometry"),
            "object_attributes": str(
                region_captioning["object_attributes_filename"]
            ),
            "region_captions": str(
                region_captioning["region_captions_filename"]
            ),
        }

    def _vlm_output_layout(self) -> dict[str, object]:
        """Returns the configured intermediate VLM output layout."""

        values = self._artifact_values("vlm_inference")
        return values["output_layout"]

    def _vlm_prompts(self) -> dict[str, str]:
        """Loads and caches all configured VLM prompt templates."""

        from ...annotations.vqa import load_prompt_templates

        return self._resource(
            "vlm_prompts",
            lambda: load_prompt_templates(
                self.project_root,
                self.config["vlm_inference"]["prompt_paths"],
            ),
        )

    def _vlm_client(
        self,
        key: str,
        values: dict[str, object],
        environment_prefix: str,
    ) -> object:
        """Returns one lazily initialized OpenAI-compatible VLM client."""

        from ...annotations.vlm_client import (
            VlmClient,
            vlm_client_config_from_environment,
        )
        from ...annotations.vlm_endpoints import (
            VlmEndpointPool,
            model_names_from_environment,
        )

        pool = self._resource(
            f"{environment_prefix}_endpoint_pool",
            lambda: VlmEndpointPool(
                model_names_from_environment(environment_prefix),
                self.runtime.vlm_load_balancing,
                self.logger,
            ),
        )

        return self._resource(
            key,
            lambda: VlmClient(
                vlm_client_config_from_environment(
                    values,
                    environment_prefix,
                ),
                logger=self.logger,
                gate=self._vlm_gate,
                pool=pool,
            ),
        )

    def _prompt(self, key: str, relative_path: str) -> str:
        """Loads and caches one prompt without embedding it in source code."""

        return self._resource(
            key,
            lambda: (self.project_root / relative_path).read_text(encoding="utf-8"),
        )

    def _resource(self, key: str, factory: object) -> object:
        """Creates one shared model or runtime resource exactly once."""

        with self._resources_lock:
            if key in self._resources:
                return self._resources[key]
        with self._resource_locks_lock:
            resource_lock = self._resource_locks.setdefault(
                key,
                threading.Lock(),
            )
        with resource_lock:
            with self._resources_lock:
                if key in self._resources:
                    return self._resources[key]
            started_at = time.monotonic()
            self.logger.info("resource initialization started: resource=%s", key)
            self._report_resource_progress("resource_started", key)
            try:
                resource = factory()
            except Exception:
                self.logger.exception(
                    "resource initialization failed: resource=%s elapsed=%.3fs",
                    key,
                    time.monotonic() - started_at,
                )
                raise
            with self._resources_lock:
                self._resources[key] = resource
            self.logger.info(
                "resource initialization completed: resource=%s elapsed=%.3fs",
                key,
                time.monotonic() - started_at,
            )
            self._report_resource_progress("resource_completed", key)
            return resource

    def _report_resource_progress(self, action: str, key: str) -> None:
        """Forwards lazy model activation to the optional progress reporter."""

        if self.progress is None:
            return
        callback = getattr(self.progress, action)
        callback(key, self.runtime.device)

    def _device(self) -> object:
        """Returns the configured Torch device and preserves automatic selection."""

        import torch

        device_name = self.runtime.device
        if device_name == "auto":
            device_name = "cuda" if torch.cuda.is_available() else "cpu"
        return self._resource(
            "device",
            lambda: torch.device(device_name),
        )

    def _data_path(self, key: str) -> Path:
        """Resolves one path from the data layout configuration."""

        if key in _CHECKPOINT_PATH_KEYS:
            key = "checkpoints_dir"
        return configured_data_path(self.project_root, self.data_config, key)

    def _artifact_values(self, key: str) -> dict[str, object]:
        """Returns the configured filenames for one artifact group."""

        return self.data_config["artifacts"][key]

    def _artifact_filename(
        self,
        key: str,
        field: str = "output_filename",
    ) -> str:
        """Returns one configured artifact filename."""

        return str(self._artifact_values(key)[field])

    def _scene_dir(self, key: str, sample: PipelineSample) -> Path:
        """Returns the sharded checkpoint directory for one sample."""

        if key not in _CHECKPOINT_PATH_KEYS:
            raise ValueError(f"unknown checkpoint path key: {key}")
        return self._checkpoint_scene_dir(sample)

    def _checkpoint_scene_dir(self, sample: PipelineSample) -> Path:
        """Returns one sample directory below the configured checkpoint root."""

        shard = shard_name(sample.dataset_index, self.runtime.shard_size)
        return self._data_path("checkpoints_dir") / shard / sample.sample_id

    def _final_dataset_root(self) -> Path:
        """Returns the configured final dataset root."""

        return self._data_path("final_dataset_dir")

    def _add_import_path(self, path: Path) -> None:
        """Adds one configured external model checkout to the import path."""

        value = path.as_posix()
        if value not in sys.path:
            sys.path.insert(0, value)
