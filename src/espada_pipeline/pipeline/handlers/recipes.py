"""Stage implementations for output-driven image recipes."""

from __future__ import annotations

from dataclasses import asdict

from ..contracts import StageBatchOutcome, StageResult
from ..storage import atomic_write_json


def opencv_grounding(handler, sample, stage):
    import cv2
    from PIL import Image

    from ...perception.grounding import GroundingConfig, build_bboxing_record, filter_and_rank_boxes
    from ...perception.recipe_2d import opencv_proposals

    values = handler.config["image_grounding"]
    policy = handler.config["task_recipes"]
    with Image.open(sample.image_path) as source:
        image = source.convert("RGB")
    config = GroundingConfig(**{name: values[name] for name in GroundingConfig.__dataclass_fields__})
    candidates = []
    observed = filter_and_rank_boxes(
        opencv_proposals(image, policy["opencv_hog"]),
        *image.size, frozenset(), config, inventory=candidates,
    )
    record = build_bboxing_record({
        "images": [sample.relative_image_path], "image_size": list(image.size),
        "tags": ["person"],
    }, observed, 0.0, 0.0, candidates)
    record["metadata"]["backend"] = {"name": "opencv_hog", "version": cv2.__version__}
    path = handler._checkpoint_scene_dir(sample) / 'opencv_grounding.json'
    atomic_write_json(path, record)
    return StageResult(sample, stage, (path,))


def _grounding(handler, sample):
    from ...dataset.io import read_json

    if handler.config['_recipe_grounding'] == 'opencv_hog':
        name = 'opencv_grounding.json'
    else:
        name = handler._artifact_filename('image_grounding')
    return read_json(handler._checkpoint_scene_dir(sample) / name)


def masks(handler, sample, stage):
    outcome, = masks_batch(handler, [sample])
    if outcome.result is None:
        raise ValueError(f'{stage} for {sample.relative_image_path}: {outcome.error}')
    return outcome.result


def _opencv_masks(handler, sample):
    from PIL import Image

    from ...perception.recipe_2d import grabcut_masks

    grounding = _grounding(handler, sample)
    boxes = [obj['bbox_xyxy'] for obj in grounding['metadata']['detections']]
    with Image.open(sample.image_path) as source:
        image = source.convert('RGB')
    policy = handler.config.get('task_recipes', {})
    version = grounding['metadata']['backend']['version']
    candidates = grabcut_masks(image, boxes, int(policy['opencv_hog']['grabcut_iterations']))
    return _save_masks(handler, sample, 'masks', grounding, candidates, 'OpenCV HOG+GrabCut', version)


def _save_masks(handler, sample, stage, grounding, candidates_masks, model, version):
    from ...perception.recipe_2d import save_image_inventory

    values = handler.config['segmentation']
    directory = handler._checkpoint_scene_dir(sample) / 'recipe-masks'
    inventory = save_image_inventory(
        directory, grounding, candidates_masks, int(values["point_mask_padding"]),
        model, version, int(values["object_filtering"]["min_mask_pixels"]),
    )
    path = directory / "inventory.json"
    atomic_write_json(path, inventory)
    assets = tuple(directory / obj["mask"] for obj in inventory["objects"] if obj["mask"])
    return StageResult(sample, stage, (path, *assets))


def masks_batch(handler, samples):
    if handler.config['_recipe_grounding'] == 'opencv_hog':
        return [_mask_result(sample, lambda: _opencv_masks(handler, sample)) for sample in samples]

    from PIL import Image
    from ...perception.segmentation import Sam2Segmenter

    values = handler.config['segmentation']
    model = str(values['sam2_model_id'])
    images, boxes, grounding, eligible = [], [], [], []
    results = {}
    for sample in samples:
        try:
            detected = _grounding(handler, sample)
            with Image.open(sample.image_path) as source:
                image = source.convert('RGB')
            targets = [obj['bbox_xyxy'] for obj in detected['metadata']['detections']]
        except (OSError, ValueError, KeyError) as error:
            results[sample.sample_id] = StageBatchOutcome(sample, None, str(error))
            continue
        if not targets:
            results[sample.sample_id] = _mask_result(sample, lambda: _save_masks(
                handler, sample, 'masks', detected, [], 'YOLO-World+SAM2', model,
            ))
            continue
        images.append(image)
        boxes.append(targets)
        grounding.append(detected)
        eligible.append(sample)
    if eligible:
        segmenter = handler._resource('masks_sam2', lambda: Sam2Segmenter(
            model, bool(values['sam2_use_amp']), handler._device(),
        ))
        predictions = segmenter.segment_batch(images, boxes)
        if len(predictions) != len(eligible):
            raise ValueError('SAM2 returned a mismatched batch')
        for sample, detected, targets, (masks_for_image, _) in zip(eligible, grounding, boxes, predictions):
            if len(masks_for_image) != len(targets):
                results[sample.sample_id] = StageBatchOutcome(sample, None, 'SAM2 returned a mismatched mask count')
                continue
            results[sample.sample_id] = _mask_result(sample, lambda: _save_masks(
                handler, sample, 'masks', detected, masks_for_image, 'YOLO-World+SAM2', model,
            ))
    return [results[sample.sample_id] for sample in samples]


def _mask_result(sample, operation):
    try:
        return StageBatchOutcome(sample, operation(), None)
    except (OSError, ValueError, KeyError) as error:
        return StageBatchOutcome(sample, None, f'{type(error).__name__}: {error}')


def _box_inventory(handler, sample):
    from ...scene.inventory import build_inventory

    metadata = _grounding(handler, sample)["metadata"]
    backend = metadata.get("backend", {"name": "YOLO-World", "version": "1"})
    return build_inventory(
        metadata["image_size"], metadata.get("inventory", metadata["detections"]),
        {}, {}, source=backend["name"], version=backend["version"],
    )


def qualitative(handler, sample, stage):
    from ...perception.recipe_2d import qualitative_facts

    facts = qualitative_facts(
        _box_inventory(handler, sample),
        float(handler.config.get('task_recipes', {}).get('qualitative_margin_px', 15)),
    )
    path = handler._checkpoint_scene_dir(sample) / "qualitative.json"
    atomic_write_json(path, {"facts": facts}, normalize=False)
    return StageResult(sample, stage, (path,))


def scene_tasks(handler, sample, stage):
    from ...dataset.io import read_json
    from ...scene.inventory import QueryScope
    from ...scene.query import QuerySpec, export_queries
    from ...scene.store import SceneStore, load_snapshot, snapshot_assets

    directory = handler._checkpoint_scene_dir(sample)
    requested = set(handler.config["_recipe_outputs"])
    mask_directory = directory / "recipe-masks"
    inventory = read_json(mask_directory / "inventory.json") if (
        {"point", "mask"} & requested
    ) else _box_inventory(handler, sample)
    facts = read_json(directory / "qualitative.json")["facts"] if "spatial" in requested else []
    queries = []
    for item in inventory["objects"]:
        if "box" not in item["capabilities"]:
            continue
        for form in sorted(requested & {"box", "point", "mask"}):
            queries.append(QuerySpec(
                "localize", QueryScope("objects", (item["id"],)),
                targets=(item["id"],), requires=(form,), formats=(form,),
            ))
    for fact in facts:
        source, target = fact["object_ids"]
        queries.append(QuerySpec(
            "relation", QueryScope("objects", (source, target)),
            targets=(source,), anchor=target, predicate=fact["predicate"], frame=fact["frame"],
        ))
    store = SceneStore(handler.runtime.state_root / "scenes")
    snapshot = store.publish(
        sample.sample_id, sample.image_path, inventory, mask_directory,
        facts=facts, provenance={"input": sample.relative_image_path,
                                 "outputs": sorted(requested), "mode": "executable",
                                 "queries": [asdict(query) for query in queries]},
    )
    path = handler.runtime.state_root / 'scene-exports' / snapshot.stem / 'strict.json'
    result = export_queries(snapshot, queries, path)
    assets = tuple(snapshot_assets(snapshot, load_snapshot(snapshot)))
    return StageResult(sample, stage, (path, snapshot, *assets), {
        "revision": snapshot.stem, "examples": len(result["examples"]),
        "refused": len(result["refused"]),
    })


STAGES = {
    "opencv_grounding": opencv_grounding,
    "masks": masks,
    "qualitative": qualitative,
    "scene_tasks": scene_tasks,
}
