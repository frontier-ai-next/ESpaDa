"""Publish the public Transformers car photograph with a reviewed car box."""

import sys
from pathlib import Path
from urllib.request import urlretrieve

from PIL import Image

from espada_pipeline.scene.inventory import build_inventory
from espada_pipeline.scene.store import SceneStore, file_digest


def main(root):
    root.mkdir(parents=True, exist_ok=True)
    photo = root / "car.jpg"
    if not photo.is_file():
        urlretrieve("https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/transformers/tasks/car.jpg", photo)
    if file_digest(photo) != '8cd28b372908bcaa704a438965f8de47238c9514d5efefa89c510b82032f9d18':
        raise ValueError(f'car photograph differs from the checked fixture: {photo}')
    with Image.open(photo) as image:
        inventory = build_inventory(image.size, [{
            "object_id": "car", "label": "car", "bbox_xyxy": [32, 154, 600, 378],
        }], {}, {}, source="manual_review", version="1")
    store = SceneStore(root)
    print(store.publish("car-photo-demo", photo, inventory, root))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
