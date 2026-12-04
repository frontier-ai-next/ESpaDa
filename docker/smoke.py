"""Execute both smoke notebooks with the same run ID and verify paired rollouts."""

import argparse
import json
import os
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path


def execute(path, output_dir):
    import nbformat
    from nbclient import NotebookClient

    notebook = nbformat.read(path, as_version=4)
    client = NotebookClient(
        notebook, kernel_name="smol-transfer", timeout=None,
        skip_cells_with_tag="optional-benchmarks",
        resources={"metadata": {"path": str(path.parent)}},
    )
    print(f"Running {path.name}", flush=True)
    try:
        client.execute()
    finally:
        nbformat.write(notebook, output_dir / path.name)


def verify_rollouts(evaluation):
    summary = json.loads((evaluation / "summary.json").read_text())
    suites = ("libero", "libero_plus")
    if set(summary) != {f"{policy}/{suite}" for policy in ("base", "sft") for suite in suites}:
        raise ValueError(f"Incomplete policy comparison in {evaluation}")
    for suite in suites:
        paired = []
        for policy in ("base", "sft"):
            rows = json.loads((evaluation / policy / suite / "episodes.json").read_text())
            tasks = [(r["task"], r["variant"]) for r in rows]
            if len({task for task, _ in tasks}) != 10 or len(rows) != 10 or any(type(r["success"]) is not bool for r in rows):
                raise ValueError(f"Incomplete episode records for {policy}/{suite}")
            successes = sum(r["success"] for r in rows)
            expected = {"successes": successes, "episodes": len(rows), "success_rate": successes / len(rows)}
            if summary[f"{policy}/{suite}"] != expected:
                raise ValueError(f"Summary does not match the episode records for {policy}/{suite}")
            paired.append(sorted(tasks))
        if paired[0] != paired[1]:
            raise ValueError(f"The two policies evaluated different tasks or variants in {suite}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke", "smoke-espada"])
    parser.add_argument("task", nargs="?", default="spatial_reasoning")
    args = parser.parse_args()
    root = Path.cwd()
    work = root / "smol_transfer"
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    run = work / "checks" / run_id
    run.mkdir(parents=True)
    print(f"Smoke artifacts: {run}", flush=True)
    os.environ.update(SMOL_SMOKE="1", SMOL_VLA_SMOKE="1", SMOL_RUN_ID=run_id, SMOL_VLA_RUN_ID=run_id)
    if args.mode == "smoke-espada":
        cache = run / "dataset"
        subprocess.run(
            [sys.executable, "prepare_espada.py", "../ESpaDa-Ego-Dataset", str(cache), "--task", args.task],
            check=True,
        )
        os.environ["SMOL_DATA_CACHE"] = str(cache)
    execute(root / "01_smolvlm_sft_eval.ipynb", run)
    merged = work / "vlm" / "smoke" / run_id / "merged"
    if not (merged / "model.safetensors").is_file():
        raise FileNotFoundError(f"Missing merged VLM checkpoint: {merged}")
    os.environ["SMOL_SFT_MODEL"] = str(merged)
    execute(root / "02_smolvla_libero_libero_plus.ipynb", run)
    evaluation = work / "vla" / "smoke" / run_id / "eval"
    summary = verify_rollouts(evaluation)
    print(json.dumps(summary, indent=2))
    print(f"Verified 40 rollouts: {evaluation / 'summary.json'}")


if __name__ == "__main__":
    main()
