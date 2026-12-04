"""Runs RAM++ image tagging with stable normalization."""

from __future__ import annotations

from pathlib import Path

from PIL import Image


def normalize_tags(tags: list[str]) -> list[str]:
    """Normalizes RAM++ tags while preserving their first-seen order."""

    seen: set[str] = set()
    kept: list[str] = []
    for tag in tags:
        normalized = tag.strip().lower()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        kept.append(normalized)
    return kept


class RamTagger:
    """Loads RAM++ and returns normalized image tags."""

    device: object
    model: object
    transform: object

    def __init__(
        self,
        checkpoint_path: Path,
        image_size: int,
        vit: str,
        device: object,
    ) -> None:
        from ram import get_transform
        from ram.models import ram_plus

        self.device = device
        self.model = ram_plus(
            pretrained=checkpoint_path.as_posix(),
            image_size=image_size,
            vit=vit,
        )
        self.model.eval().to(device)
        self.transform = get_transform(image_size=image_size)

    def tag(self, image: Image.Image) -> list[str]:
        return self.tag_batch([image])[0]

    def tag_batch(self, images: list[Image.Image]) -> list[list[str]]:
        """Returns normalized tags from one true RAM++ image batch."""

        import torch

        image_tensor = torch.stack([self.transform(image) for image in images]).to(
            self.device
        )
        with torch.inference_mode():
            logits = _calculate_ram_logits(self.model, image_tensor)
        return [normalize_tags(tags) for tags in _decode_ram_tags(self.model, logits)]


def _calculate_ram_logits(model: object, images: object) -> object:
    """Calculates RAM++ logits with independent per-image label reweighting."""

    import torch
    import torch.nn.functional as functional

    image_embeddings = model.image_proj(model.visual_encoder(images))
    image_attention = torch.ones(
        image_embeddings.size()[:-1],
        dtype=torch.long,
        device=images.device,
    )
    class_embeddings = image_embeddings[:, 0, :]
    class_embeddings = class_embeddings / class_embeddings.norm(
        dim=-1,
        keepdim=True,
    )
    descriptions_per_class = int(model.label_embed.shape[0] / model.num_class)
    weights = model.reweight_scale.exp() * class_embeddings @ model.label_embed.t()
    weights = functional.softmax(
        weights.view(images.shape[0], -1, descriptions_per_class),
        dim=2,
    )
    label_descriptions = model.label_embed.view(
        -1,
        descriptions_per_class,
        512,
    )
    reweighted_labels = torch.stack(
        [
            (weights[index].unsqueeze(-1) * label_descriptions).sum(dim=1)
            for index in range(images.shape[0])
        ]
    )
    label_embeddings = functional.relu(model.wordvec_proj(reweighted_labels))
    tagging_embeddings = model.tagging_head(
        encoder_embeds=label_embeddings,
        encoder_hidden_states=image_embeddings,
        encoder_attention_mask=image_attention,
        return_dict=False,
        mode="tagging",
    )
    return model.fc(tagging_embeddings[0]).squeeze(-1)


def _decode_ram_tags(model: object, logits: object) -> list[list[str]]:
    """Converts batched RAM++ logits into ordered English tag lists."""

    import torch

    active_tags = torch.sigmoid(logits) > model.class_threshold.to(logits.device)
    active_tags[:, model.delete_tag_index] = False
    return [
        [str(model.tag_list[index]) for index in row.nonzero().flatten().tolist()]
        for row in active_tags.cpu()
    ]


def build_tagging_record(
    relative_image_path: str,
    image_size: tuple[int, int],
    tags: list[str],
    elapsed_ms: float,
    peak_mb: float,
) -> dict[str, object]:
    """Builds the versioned per-image handoff produced by image tagging."""

    width, height = image_size
    relative = Path(relative_image_path)
    return {
        "schema_version": "1.0",
        "images": [relative.as_posix()],
        "difficulty": relative.parts[0] if len(relative.parts) > 1 else "",
        "image_size": [width, height],
        "tags": tags,
        "timings": {"ram_ms": elapsed_ms},
        "gpu_peaks": {"ram_mb": peak_mb},
    }
