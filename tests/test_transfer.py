"""Check the real export layout and the two public notebook defaults."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import nbformat
from datasets import load_from_disk
from PIL import Image

from espada_pipeline.dataset.export import final_output_entries
from transfer.prepare_espada import DEFAULT_LAYOUT, prepare


ROOT = Path(__file__).resolve().parents[1]


class TransferTest(unittest.TestCase):
    def test_notebook_defaults(self):
        notebooks = sorted((ROOT / "transfer").glob("*.ipynb"))
        self.assertEqual(len(notebooks), 2)
        for path in notebooks:
            notebook = nbformat.read(path, as_version=4)
            nbformat.validate(notebook)
            self.assertEqual(notebook.metadata.kernelspec.name, "smol-transfer")
            for cell in notebook.cells:
                self.assertFalse(cell.get("attachments"), path.name)
                self.assertFalse(cell.get("outputs"), path.name)
                self.assertIsNone(cell.get("execution_count"), path.name)
            code = [cell.source for cell in notebook.cells if cell.cell_type == "code"]
            for index, cell in enumerate(code):
                compile(cell, f"{path.name} cell {index + 1}", "exec")
            settings = {}
            with patch.dict("os.environ", {}, clear=True):
                exec(code[0], settings)
            self.assertTrue(settings["SMOKE"])
        self.assertEqual(settings["TRAIN_BACKBONES"], ("base", "sft"))
        self.assertEqual(settings["EVAL_BACKBONES"], settings["TRAIN_BACKBONES"])

    def test_export_to_portable_training_splits(self):
        layout = json.loads(DEFAULT_LAYOUT.read_text())["final_dataset"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "export"
            for index in range(3):
                scene = f"image_{index + 1:06d}"
                shard = root / f"shard_{index:06d}"
                (shard / scene).mkdir(parents=True)
                img = shard / scene / f"{scene}.png"
                Image.new("RGB", (4, 4), (index, 0, 0)).save(img)
                record = {"images": [img.relative_to(root).as_posix()], "question": "What color?", "answer": "Red"}
                boxes = [{"bbox_2d": [0, 0, 2, 2], "label": "cube"}]
                records = {"bboxing": {**record, "answer": boxes}, "pointing": record,
                           "general_captioning": record, "qa": {name: [record, record] for name in layout["qa"]}}
                for rel, value in final_output_entries(scene, records, layout):
                    (shard / rel).parent.mkdir(exist_ok=True)
                    (shard / rel).write_text(json.dumps(value))

            outputs = {}
            for task in ("general_captioning", "spatial_reasoning", "bboxing"):
                output = Path(tmp) / task
                prepare(root, output, task, 0.1, 42)
                outputs[task] = output
                splits = json.loads((output / "provenance.json").read_text())["scenes"]
                self.assertEqual((len(splits["train"]), len(splits["validation"])), (2, 1))
                self.assertFalse(set(splits["train"]) & set(splits["validation"]))

            with self.assertRaises(FileExistsError):
                prepare(root, outputs["bboxing"], "bboxing", 0.1, 42)
            # DatasetDict must still decode images after the source export moves.
            root.rename(Path(tmp) / "moved")
            config = Path(tmp) / "settings.json"
            config.write_text(json.dumps({"data": {"source": "prepared DatasetDict"}}))
            subprocess.run(
                [sys.executable, str(ROOT / "transfer" / "smolvlm_train.py"), "prepare",
                 "--cache", str(outputs["spatial_reasoning"]), "--config", str(config)],
                check=True,
            )
            for task, output in outputs.items():
                datasets = load_from_disk(str(output))
                count = 2 if task == "spatial_reasoning" else 1
                self.assertEqual(len(datasets["train"]), 2 * count)
                self.assertEqual(len(datasets["validation"]), count)
                row = datasets["train"][0]
                self.assertEqual(row["image"].size, (4, 4))
                self.assertEqual(row["prompt"], "What color?")
                if task == "bboxing":
                    self.assertEqual(json.loads(row["caption"]), boxes)
                else:
                    self.assertEqual(row["caption"], "Red")
