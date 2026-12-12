"""Optional Florence-2 referring-expression segmentation for visible parts."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

from PIL import Image

from .store import file_digest


class FlorencePartGrounder:
    crop_format = 'PNG'

    def __init__(self, config: dict, model_path: Path | None = None):
        import torch
        from transformers import AutoProcessor, Florence2ForConditionalGeneration

        self.torch = torch
        self.config = config
        self.device = torch.device(config["device"])
        if self.device.type == 'cpu' and 'cpu_threads' in config:
            threads = int(config['cpu_threads'])
            if threads < 1:
                raise ValueError('Florence cpu_threads must be positive')
            torch.set_num_threads(threads)
        model_id = config["model_id"]
        revision = config["revision"]
        if model_path is None and not revision:
            raise ValueError("the Florence checkpoint requires a pinned revision")
        source = model_path or model_id
        options = {"local_files_only": model_path is not None, "revision": revision if model_path is None else None}
        self.processor = AutoProcessor.from_pretrained(source, **options)
        self.model = Florence2ForConditionalGeneration.from_pretrained(source, **options).to(self.device).eval()
        self.provenance = {
            "backend": "florence2", "model": model_id,
            "revision": revision if model_path is None else None,
            "weights_sha256": file_digest(model_path / "model.safetensors") if model_path else None,
            "task": "referring_expression_segmentation",
        }

    def predict(self, crop_bytes: bytes, query: str, request_label: str) -> tuple[dict, dict]:
        with Image.open(BytesIO(crop_bytes)) as source:
            crop = source.convert("RGB")
        task = "<REFERRING_EXPRESSION_SEGMENTATION>"
        inputs = self.processor(text=task + query, images=crop, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            tokens = self.model.generate(
                **inputs, do_sample=False, max_new_tokens=int(self.config["max_new_tokens"]),
                num_beams=int(self.config["num_beams"]),
            )
        text = self.processor.batch_decode(tokens, skip_special_tokens=False)[0]
        parsed = self.processor.post_process_generation(text, task=task, image_size=crop.size)
        groups = parsed.get(task, {}).get("polygons", [])
        if len(groups) != 1 or len(groups[0]) != 1:
            return {"observation": "uncertain", "reason": "No unique foreground polygon returned."}, self.provenance
        polygon = groups[0][0]
        if len(polygon) < 6 or len(polygon) % 2:
            raise ValueError(f"{request_label}: malformed Florence foreground polygon")
        normalized = [value * 1000 / crop.size[index % 2] for index, value in enumerate(polygon)]
        xs, ys = normalized[::2], normalized[1::2]
        return {
            "observation": "visible", "reason": "Referring-expression foreground polygon.",
            "bbox_1000": [min(xs), min(ys), max(xs), max(ys)],
            "polygon_1000": normalized,
        }, self.provenance
