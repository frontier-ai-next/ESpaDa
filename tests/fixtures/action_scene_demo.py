"""Prepare a manually reviewed action-grounding example from the README photograph."""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw

from espada_pipeline.scene.store import SceneStore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    asset = Path(__file__).resolve().parents[2] / "docs" / "assets" / "scene-grounding.webp"
    with Image.open(asset) as image:
        frame = image.crop((14, 84, 1050, 1120)).convert("RGB")
    frame_path = output / "frame.png"
    frame.save(frame_path)

    # Review annotations in the published desk photograph, in its printed coordinates.
    desk_mask = Image.new("1", frame.size)
    desk_polygon = [(14, 350), (660, 200), (1049, 402), (1049, 1119), (14, 1119)]
    ImageDraw.Draw(desk_mask).polygon([(x - 14, y - 84) for x, y in desk_polygon], fill=1)
    desk_mask.save(output / "desk.png")
    reviewed = [
        ("desk", "desk", (14, 200, 1050, 1120)),
        ("mug", "mug", (326, 703, 613, 981)),
        ("phone", "smartphone", (41, 698, 285, 983)),
        ("clock", "clock", (50, 281, 225, 457)),
        ("headphones", "headphones", (627, 259, 899, 451)),
        ("stapler", "stapler", (376, 323, 587, 443)),
        ("case", "case", (114, 497, 508, 653)),
        ("blue-notebook", "notebook", (546, 463, 985, 739)),
        ("red-notebook", "notebook", (657, 708, 966, 1060)),
    ]
    objects = [
        {
            "id": object_id, "label": label,
            "bbox": [box[0] - 14, box[1] - 84, box[2] - 14, box[3] - 84],
            "mask": "desk.png" if object_id == "desk" else None,
        }
        for object_id, label, box in reviewed
    ]
    revision = SceneStore(output).publish(
        "readme-action-example", frame_path,
        {"image_size": list(frame.size), "objects": objects}, output,
        provenance={"source": "docs/assets/scene-grounding.webp", "annotations": "manual review"},
    )
    (output / "snapshot.json").write_bytes(revision.read_bytes())


if __name__ == "__main__":
    main()
