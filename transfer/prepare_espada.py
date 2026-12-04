"""Prepare one ESpaDa annotation family for supervised SmolVLM training."""

import argparse
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

from datasets import Dataset, DatasetDict, Features, Image, Value


DEFAULT_LAYOUT = Path(__file__).resolve().parents[1] / "configs" / "data.json"


def annotation_pattern(layout, task):
    if task in layout["qa"]:
        spec = layout["qa"][task]
        return f"{spec['directory']}/{spec['file_prefix']}*.json"
    if task in ("general_captioning", "bboxing", "pointing"):
        return layout[f"{task}_filename"]
    raise ValueError(f"Unknown task {task!r}. Available QA families: {', '.join(layout['qa'])}")


def training_rows(root, scene_names, pattern):
    for scene_name in scene_names:
        scene = Path(root) / scene_name
        for path in sorted(scene.glob(pattern)):
            record = json.loads(path.read_text(encoding="utf-8"))
            images = record["images"]
            if not isinstance(images, list) or len(images) != 1 or not isinstance(images[0], str):
                raise ValueError(f"{path}: expected one image path")
            image = (Path(root) / images[0]).resolve()
            if Path(images[0]).is_absolute() or image.parent != scene or not image.is_file():
                raise ValueError(f"{path}: expected an image in {scene}")
            prompt, answer = record["question"], record["answer"]
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"{path}: expected a question")
            if isinstance(answer, list):
                answer = json.dumps(answer, ensure_ascii=False)
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError(f"{path}: expected an answer")
            yield {"image": str(image), "prompt": prompt, "caption": answer}


def prepare(source, output, task, validation_fraction, seed, data_config=DEFAULT_LAYOUT):
    source, output = source.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    if not source.is_dir() or output.is_relative_to(source):
        raise ValueError("Use an existing input directory and a separate output directory")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between zero and one")
    layout = json.loads(data_config.read_text())["final_dataset"]
    pattern = annotation_pattern(layout, task)
    scenes = sorted(
        p.relative_to(source).as_posix()
        for p in source.glob(f"shard_*/{layout['scene_prefix']}*")
        if p.is_dir() and any(p.glob(pattern))
    )
    if len(scenes) < 2:
        raise ValueError(f"Need at least two exported scenes with {task} records under {source}")
    random.Random(seed).shuffle(scenes)
    count = min(len(scenes) - 1, max(1, round(len(scenes) * validation_fraction)))
    splits = {"train": sorted(scenes[count:]), "validation": sorted(scenes[:count])}

    features = Features({"image": Image(), "prompt": Value("string"), "caption": Value("string")})
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        prepared = Path(tmp) / "prepared"
        data = DatasetDict({
            split: Dataset.from_generator(
                training_rows, features=features, cache_dir=tmp,
                gen_kwargs={"root": str(source), "scene_names": names, "pattern": pattern},
            )
            for split, names in splits.items()
        })
        data.save_to_disk(str(prepared))
        provenance = {
            "source": "ESpaDa pipeline export", "task": task, "seed": seed,
            "validation_fraction": validation_fraction, "scenes": splits,
            "records": {split: len(rows) for split, rows in data.items()},
        }
        (prepared / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
        prepared.rename(output)
    print(f"{output}: {provenance['records']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Sharded dataset directory written by espada run")
    parser.add_argument("output", type=Path, help="New directory for the portable Hugging Face dataset")
    parser.add_argument("--task", default="general_captioning", help="Caption, localization or QA family from data.json")
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-config", type=Path, default=DEFAULT_LAYOUT)
    args = parser.parse_args()
    prepare(args.source, args.output, args.task, args.validation_fraction, args.seed, args.data_config)
