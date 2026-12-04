import argparse
import ast
import base64
import csv
import json
import re
import sys
from contextlib import closing
from io import BytesIO
from itertools import islice
from pathlib import Path

import torch
from datasets import Dataset, DatasetInfo, get_dataset_config_names, load_dataset_builder
from huggingface_hub import HfFileSystem, hf_hub_download
from PIL import Image
from pyarrow import Table
from pyarrow.parquet import ParquetFile
from transformers import AutoModelForImageTextToText, AutoProcessor


BENCHMARKS = {
    "blink": ("BLINK-Benchmark/BLINK", "Spatial_Relation", "val"),
    "embspatial": ("FlagEval/EmbSpatial-Bench", None, "test"),
    "mmmu_val": ("MMMU/MMMU", None, "validation"),
    "mmmu_pro_standard": ("MMMU/MMMU_Pro", "standard (10 options)", "test"),
    "mmmu_pro_vision": ("MMMU/MMMU_Pro", "vision", "test"),
}
IMAGE_MARKER = re.compile(r"<image\s+(\d+)>")


def rows(task):
    if task == "msmu":
        # Memory-map the released Arrow shard instead of streaming a remote file.
        file = hf_hub_download(
            "cpystan/MSMU", "test/data-00000-of-00001.arrow",
            repo_type="dataset", revision="c3028eb6078d634c03fd4d039b7e5aaef2640a1b",
        )
        yield from Dataset.from_file(file)
        return
    if task == "erqa":
        file = hf_hub_download("RunsenXu/ERQA", "ERQA.tsv", repo_type="dataset")
        csv.field_size_limit(sys.maxsize)
        with open(file, encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                row["image"] = Image.open(BytesIO(base64.b64decode(row["image"]))).convert("RGB")
                yield row
        return
    repo, subset, split = BENCHMARKS[task]
    subjects = sorted(get_dataset_config_names(repo)) if task == "mmmu_val" else [subset]
    fs = HfFileSystem()
    for subject in subjects:
        builder = load_dataset_builder(repo, subject)
        for shard in builder.config.data_files[split]:
            remote = fs.resolve_path(shard)
            local = hf_hub_download(remote.repo_id, remote.path_in_repo,
                                    repo_type=remote.repo_type, revision=remote.revision)
            # Synchronous local reads allow a smoke run to stop without leaving remote scan threads.
            with ParquetFile(local, memory_map=True) as parquet:
                for batch in parquet.iter_batches(batch_size=8, use_threads=False):
                    yield from Dataset(Table.from_batches([batch]), info=DatasetInfo(features=builder.info.features))


def example(task, row):
    options = row.get("options") or row.get("answer_options") or row.get("choices") or []
    if isinstance(options, str):
        options = ast.literal_eval(options)
    images = {index: row[f"image_{index}"] for index in range(1, 8)
              if row.get(f"image_{index}") is not None}
    if row.get("image") is not None:
        images[1] = row["image"]
    if task == "msmu":
        conversation = row["conversations"]
        values = conversation["value"] if isinstance(conversation, dict) else [turn["value"] for turn in conversation]
        question, answer = values[:2]
    else:
        question, answer = row.get("question") or "", row["answer"]
    question = question.replace("<image>", "").strip()
    if row.get("question_type") == "open":
        options = []
    if task == "embspatial":
        answer = chr(ord("A") + int(answer))
    if task == "mmmu_pro_vision":
        question = "Read the question and options in the image."
    elif options:
        question += "\n" + "\n".join(f"{chr(65 + i)}. {text}" for i, text in enumerate(options))
    answer = str(answer).strip()
    multiple_choice = bool(options) or (task == "erqa" and re.fullmatch(r"[A-Z]", answer) is not None)
    question += "\nReply with the option letter only." if multiple_choice else "\nGive a short answer."
    parts = IMAGE_MARKER.split(question)
    used, content, pixels = set(), [], []
    for part in parts[1::2]:
        used.add(int(part))
    for index in sorted(images.keys() - used):
        content.append({"type": "image"})
        pixels.append(images[index].convert("RGB"))
    for index, part in enumerate(parts):
        if index % 2:
            content.append({"type": "image"})
            pixels.append(images[int(part)].convert("RGB"))
        elif part:
            content.append({"type": "text", "text": part})
    reference = answer.strip("()").upper() if multiple_choice else answer
    return content, pixels, reference, multiple_choice


def correct(prediction, reference, multiple_choice):
    if multiple_choice:
        match = re.match(r"^\s*\(?([A-Z])(?:[).:\s]|$)", prediction.upper())
        return match is not None and match[1] == reference
    normalize = lambda text: " ".join(text.lower().strip().rstrip(".").split())
    return normalize(prediction) == normalize(reference)


def evaluate(model_path, tasks, config, output):
    device = "cuda:0"
    processor = AutoProcessor.from_pretrained(model_path)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path, dtype=getattr(torch, config["dtype"]),
        attn_implementation=config["attention"],
    ).to(device).eval()
    output.mkdir(parents=True, exist_ok=True)
    summary = {}
    for task in tasks:
        samples = []
        with closing(rows(task)) as source:
            selected = list(islice(source, config["limit"])) if config["limit"] is not None else None
        for row in selected if selected is not None else rows(task):
            content, images, reference, multiple_choice = example(task, row)
            prompt = processor.apply_chat_template(
                [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True,
            )
            inputs = processor(text=[prompt], images=[images] if images else None,
                               return_tensors="pt", add_special_tokens=False).to(device)
            with torch.inference_mode():
                tokens = model.generate(**inputs, max_new_tokens=config["max_new_tokens"], do_sample=False)
            prediction = processor.decode(tokens[0, inputs["input_ids"].shape[1]:],
                                          skip_special_tokens=True).strip()
            samples.append(dict(prediction=prediction, reference=reference,
                                correct=correct(prediction, reference, multiple_choice)))
        if not samples or (config["limit"] is not None and len(samples) != config["limit"]):
            raise RuntimeError(f"{task}: got {len(samples)} examples")
        summary[task] = {"count": len(samples), "accuracy": sum(row["correct"] for row in samples) / len(samples)}
        (output / f"{task}.json").write_text(json.dumps(samples, indent=2), encoding="utf-8")
        print(task, summary[task], flush=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", required=True)
    args = parser.parse_args()
    evaluate(args.model, args.tasks, json.loads(args.config.read_text())["evaluation"], args.output)
