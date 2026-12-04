"""Prepares the configured CV model assets for an offline container."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

LOGGER = logging.getLogger(__name__)
ASSET_PATTERNS = ["*.json", "*.safetensors", "*.bin", "*.txt", "*.model"]


def configured_model_ids(config: dict[str, dict[str, object]]) -> list[str]:
    """Returns the three Hub model identifiers used by the CV pipeline."""

    return [
        str(config["image_grounding"]["clip_model_id"]),
        str(config["segmentation"]["sam2_model_id"]),
        str(config["segmentation"]["depth_model_id"]),
    ]


def validate_snapshot(snapshot: Path) -> None:
    """Requires model configuration, weights and every indexed weight shard."""

    if not (snapshot / "config.json").is_file():
        raise FileNotFoundError(f"Model configuration is missing: {snapshot}")
    weights = list(snapshot.glob("*.safetensors"))
    weights.extend(snapshot.glob("*.bin"))
    if not weights:
        raise FileNotFoundError(f"Model weights are missing: {snapshot}")
    for index_path in snapshot.glob("*.index.json"):
        index = json.loads(index_path.read_text(encoding="utf-8"))
        for relative_path in set(index["weight_map"].values()):
            if not (snapshot / relative_path).is_file():
                raise FileNotFoundError(
                    f"Model weight shard is missing: {snapshot / relative_path}"
                )


def prepare_model_cache(root: Path, offline: bool) -> None:
    """Downloads or verifies model snapshots and processors in the HF cache."""

    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, BertTokenizer, Sam2Processor

    config = json.loads(
        (root / "configs/pipeline.json").read_text(encoding="utf-8")
    )
    assets = json.loads(
        (root / "configs/container_assets.json").read_text(encoding="utf-8")
    )
    for model_id in configured_model_ids(config):
        LOGGER.info("%s: %s", "Checking" if offline else "Downloading", model_id)
        snapshot = snapshot_download(
            repo_id=model_id,
            allow_patterns=ASSET_PATTERNS,
            local_files_only=offline,
        )
        validate_snapshot(Path(snapshot))

    BertTokenizer.from_pretrained(
        assets["ram_tokenizer_id"], local_files_only=offline,
    )
    AutoTokenizer.from_pretrained(
        config["image_grounding"]["clip_model_id"], local_files_only=offline,
    )
    Sam2Processor.from_pretrained(
        config["segmentation"]["sam2_model_id"], local_files_only=offline,
    )
    LOGGER.info("Configured model assets are available in the HF cache.")


def main() -> None:
    """Prepares assets or checks them without downloading missing files."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root", type=Path,
        default=Path(__file__).resolve().parents[2],
    )
    parser.add_argument("--offline", action="store_true")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    prepare_model_cache(arguments.project_root, arguments.offline)


if __name__ == "__main__":
    main()
