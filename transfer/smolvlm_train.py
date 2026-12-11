import argparse
import json
import math
import os
import random
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from datasets import Dataset, DatasetDict, Features, Image, Value, load_from_disk
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from PIL import Image as PILImage
from pyarrow.parquet import ParquetFile

BASE_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
BASE_REVISION = "7b375e1b73b11138ff12fe22c8f2822d8fe03467"


def base_model(repo_id=BASE_ID, revision=BASE_REVISION):
    if path := os.environ.get("SMOL_BASE_MODEL"):
        path = Path(path).expanduser().resolve()
        if not (path / "config.json").is_file() or not any(path.glob("*.safetensors")):
            raise FileNotFoundError(f"Incomplete base checkpoint: {path}")
        return str(path)
    kwargs = dict(revision=revision, allow_patterns=["*.json", "*.jinja", "*.safetensors", "*.txt"])
    try:
        cached = Path(snapshot_download(repo_id, local_files_only=True, **kwargs))
    except FileNotFoundError:
        cached = None
    if cached and all((cached / name).is_file() for name in (
        "config.json", "processor_config.json", "model.safetensors",
    )):
        return str(cached)
    return snapshot_download(repo_id, **kwargs)


def caption_split(split, count, revision, config, files):
    rng = random.Random(config["seed"])
    shards = sorted(name for name in files if name.startswith(f"data/{split}-") and name.endswith(".parquet"))
    if not shards:
        raise ValueError(f"No EgoSafety Parquet shards for {split}")
    records = []
    for row in caption_rows(shards, revision, config, rng):
        if row["answer"].strip().lower() != "safe" or not row["images_pnr"]:
            continue
        caption = row["action_sentence"].strip()
        if not caption:
            continue
        image = PILImage.open(BytesIO(row["images_pnr"][0]["bytes"])).convert("RGB")
        max_pixels = config["max_pixels"]
        if image.width * image.height > max_pixels:
            scale = math.sqrt(max_pixels / (image.width * image.height))
            image.thumbnail((max(1, int(image.width * scale)), max(1, int(image.height * scale))))
        encoded = BytesIO()
        image.save(encoded, format="JPEG", quality=config["jpeg_quality"])
        records.append({"image": {"bytes": encoded.getvalue(), "path": None}, "caption": caption})
        if len(records) == count:
            return Dataset.from_list(records, features=Features({"image": Image(), "caption": Value("string")}))
    raise ValueError(f"{split}: found {len(records)} of {count} examples")


def caption_rows(shards, revision, config, rng):
    # Read local shards without Arrow background threads when stopping at a sample limit.
    for shard in shards:
        local = hf_hub_download(config["repo_id"], shard, repo_type="dataset", revision=revision)
        with ParquetFile(local, memory_map=True) as parquet:
            for batch in parquet.iter_batches(
                batch_size=config["shuffle_buffer"], columns=["answer", "action_sentence", "images_pnr"],
                use_threads=False,
            ):
                rows = batch.to_pylist()
                rng.shuffle(rows)
                yield from rows


def prepare(cache, config):
    cache.parent.mkdir(parents=True, exist_ok=True)
    if (cache / "provenance.json").is_file():
        print(f"Reusing prepared data: {cache}", flush=True)
        return
    counts = config["counts"]
    revision = config["revision"] or HfApi().dataset_info(config["repo_id"]).sha
    files = HfApi().list_repo_files(config["repo_id"], repo_type="dataset", revision=revision)
    dataset = DatasetDict({
        split: caption_split(split, count, revision, config, files) for split, count in counts.items()
    })
    with TemporaryDirectory(dir=cache.parent) as temp:
        prepared = Path(temp) / "prepared"
        dataset.save_to_disk(str(prepared))
        (prepared / "provenance.json").write_text(json.dumps({**config, "revision": revision}))
        prepared.rename(cache)


def make_collator(processor, caption_prompt, max_sequence_length):
    """Build the shared SmolVLM collator for checking and training."""
    def collate(rows):
        images, prompts, conversations = [], [], []
        for row in rows:
            user = [{"role": "user", "content": [
                {"type": "image"}, {"type": "text", "text": row.get("prompt") or caption_prompt},
            ]}]
            answer = {"role": "assistant", "content": [{"type": "text", "text": row["caption"]}]}
            images.append([row["image"]])
            prompts.append(processor.apply_chat_template(user, tokenize=False, add_generation_prompt=True))
            conversations.append(processor.apply_chat_template(user + [answer], tokenize=False))
        batch = processor(text=conversations, images=images, padding=True,
                          add_special_tokens=False, return_tensors="pt")
        prompt_ids = processor(text=prompts, images=images, add_special_tokens=False)["input_ids"]
        if batch["input_ids"].shape[1] > max_sequence_length:
            raise ValueError(f"Example exceeds max_sequence_length={max_sequence_length}")
        labels = batch["input_ids"].clone().masked_fill(batch["attention_mask"] == 0, -100)
        for i, prefix in enumerate(prompt_ids):
            full = batch["input_ids"][i, :len(prefix)].tolist()
            common = next((j for j, (a, b) in enumerate(zip(prefix, full)) if a != b), len(prefix))
            if common < len(prefix) - 1 or common >= int(batch["attention_mask"][i].sum()):
                raise ValueError("Could not isolate assistant response from prompt")
            labels[i, :common] = -100
        batch["labels"] = labels
        return batch

    return collate


def train(cache, output, config, progress_path=None):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor, Trainer, TrainerCallback, TrainingArguments, set_seed

    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose an empty training directory: {output}")
    data = load_from_disk(str(cache))
    model_config = config["model"]
    model_path = base_model(model_config["repo_id"], model_config["revision"])
    set_seed(config["training"]["seed"])
    processor = AutoProcessor.from_pretrained(model_path)
    processor.tokenizer.padding_side = "right"
    # SmolVLM's indexed image-token replacement requires matching activation dtypes.
    model = AutoModelForImageTextToText.from_pretrained(
        model_path, dtype=getattr(torch, model_config["dtype"]),
        attn_implementation=model_config["attention"],
    )
    model.config.use_cache = False
    prefixes = tuple(model_config["lora_target_prefixes"])
    targets = [name for name, layer in model.named_modules()
               if name.startswith(prefixes) and isinstance(layer, torch.nn.Linear)]
    if missing := [prefix for prefix in prefixes if not any(name.startswith(prefix) for name in targets)]:
        raise RuntimeError(f"No SmolVLM linear layers found for {missing}")
    model = get_peft_model(model, LoraConfig(target_modules=targets, **config["lora"]))

    collate = make_collator(processor, config["caption_prompt"], model_config["max_sequence_length"])

    class NotebookProgress(TrainerCallback):
        def __init__(self):
            self.metrics = {}

        def write(self, state, logs=None):
            if not state.is_world_process_zero:
                return
            logs = logs or {}
            self.metrics.update({key: logs[key] for key in ("loss", "eval_loss") if key in logs})
            partial = progress_path.with_suffix(".tmp")
            partial.write_text(json.dumps({"step": state.global_step, "total": state.max_steps, **self.metrics}))
            partial.replace(progress_path)

        def on_train_begin(self, args, state, control, **kwargs):
            self.write(state)

        def on_step_end(self, args, state, control, **kwargs):
            self.write(state)

        def on_log(self, args, state, control, logs=None, **kwargs):
            self.write(state, logs)

    args = TrainingArguments(
        output_dir=str(output), remove_unused_columns=False, report_to="none", label_names=["labels"],
        prediction_loss_only=True, disable_tqdm=True if progress_path is not None else None,
        **config["training"],
    )
    trainer = Trainer(model=model, args=args, train_dataset=data["train"], eval_dataset=data["validation"],
                      processing_class=processor, data_collator=collate,
                      callbacks=[NotebookProgress()] if progress_path is not None else None)
    trainer.train()
    trainer.save_state()
    if trainer.is_world_process_zero():
        (output / "run_config.json").write_text(json.dumps({
            "base_model": model_path, "world_size": args.world_size, "lora": config["lora"],
            "data": json.loads((cache / "provenance.json").read_text(encoding="utf-8")), "training": args.to_dict(),
        }, indent=2))


def check_batch(cache, processor_path, config, split, batch_size):
    """Run the actual training collator on exported examples without loading model weights."""
    from transformers import AutoProcessor

    dataset = load_from_disk(str(cache))
    if split not in dataset or not len(dataset[split]) or batch_size < 1:
        raise ValueError(f"{split}: expected a non-empty split and a positive batch size")
    model_config = config["model"]
    if processor_path is None:
        processor_path = snapshot_download(
            model_config["repo_id"], revision=model_config["revision"],
            allow_patterns=["*.json", "*.jinja", "*.txt"],
        )
    processor = AutoProcessor.from_pretrained(processor_path)
    processor.tokenizer.padding_side = "right"
    collate = make_collator(processor, config["caption_prompt"], model_config["max_sequence_length"])
    rows = dataset[split]
    result = collate([rows[i] for i in range(min(batch_size, len(rows)))])
    print(json.dumps({key: list(value.shape) for key, value in result.items()}))


def merge(output, merged, config):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    state = json.loads((output / "trainer_state.json").read_text())
    best = output / Path(state["best_model_checkpoint"]).name
    model_path = json.loads((output / "run_config.json").read_text())["base_model"]
    base = AutoModelForImageTextToText.from_pretrained(model_path, dtype=torch.float32)
    model = PeftModel.from_pretrained(base, best).merge_and_unload(safe_merge=True)
    model.to(getattr(torch, config["model"]["export_dtype"])).save_pretrained(merged)
    AutoProcessor.from_pretrained(model_path).save_pretrained(merged)
    print(f"{best.name}, eval_loss={state['best_metric']:.5f}, optimizer_steps={state['global_step']} → {merged}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "train", "merge", "check-batch"))
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--merged", type=Path)
    parser.add_argument("--progress-file", type=Path)
    parser.add_argument("--processor", type=Path, help="Pinned processor files for check-batch")
    parser.add_argument("--split", default="train")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.action == "prepare":
        prepare(args.cache, config["data"])
    elif args.action == "train":
        train(args.cache, args.output, config, args.progress_file)
    elif args.action == "check-batch":
        check_batch(args.cache, args.processor, config, args.split, args.batch_size)
    else:
        merge(args.output, args.merged, config)
