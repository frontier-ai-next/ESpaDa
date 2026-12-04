"""Renders VLM images with visible object grounding."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path


def render_image_as_jpeg(image_path: Path, jpeg_quality: int) -> bytes:
    """Loads an RGB image and returns its JPEG representation."""

    from PIL import Image

    with Image.open(image_path) as source:
        image = source.convert("RGB")
    destination = BytesIO()
    image.save(destination, format="JPEG", quality=jpeg_quality)
    return destination.getvalue()


def render_labeled_boxes(
    image_path: Path,
    objects: list[dict[str, object]],
    jpeg_quality: int,
) -> bytes:
    """Renders trusted boxes and canonical-class labels into a JPEG image."""

    from PIL import Image, ImageDraw, ImageFont

    with Image.open(image_path) as source:
        image = source.convert("RGB")
    drawing = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    colors = (
        "#00E5FF",
        "#FFEA00",
        "#FF4081",
        "#76FF03",
    )
    for index, item in enumerate(objects):
        x1, y1, x2, y2 = [float(value) for value in item["bbox_2d"]]
        color = colors[index % len(colors)]
        label = str(item["display_label"])
        drawing.rectangle((x1, y1, x2, y2), outline=color, width=4)
        left, top, right, bottom = drawing.textbbox((x1, y1), label, font=font)
        text_height = bottom - top
        label_y = max(0.0, y1 - text_height - 6.0)
        drawing.rectangle(
            (x1, label_y, x1 + right - left + 8.0, label_y + text_height + 6.0),
            fill=color,
        )
        drawing.text(
            (x1 + 4.0, label_y + 3.0),
            label,
            fill="black",
            font=font,
        )
    destination = BytesIO()
    image.save(destination, format="JPEG", quality=jpeg_quality)
    return destination.getvalue()
