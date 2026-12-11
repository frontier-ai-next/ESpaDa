"""Exercise OpenCV perception, resume, local review, and strict re-export."""

import json
from pathlib import Path
import re
import subprocess
import sys
from urllib.request import Request, urlopen, urlretrieve

from espada_pipeline.scene.store import load_snapshot


def main(work):
    images = work / "images"
    images.mkdir(parents=True, exist_ok=True)
    fixture = images / "basketball1.png"
    if not fixture.is_file():
        urlretrieve(
            "https://raw.githubusercontent.com/opencv/opencv/4.11.0/samples/data/basketball1.png",
            fixture,
        )
    config = json.loads(Path("configs/pipeline.json").read_text())
    config["task_recipes"]["grounding_backend"] = "opencv_hog"
    config["execution"].update({"device": "cpu", "devices": []})
    pipeline = work / "pipeline.json"
    pipeline.write_text(json.dumps(config))
    layout = json.loads(Path("configs/data.json").read_text())
    layout["paths"].update({key: str(work / key) for key in layout["paths"]})
    layout["paths"]["images_dir"] = str(images)
    data = work / "data.json"
    data.write_text(json.dumps(layout))
    command = [sys.executable, "-m", "espada_pipeline"]
    args = ["run", "--config", str(pipeline), "--data-config", str(data),
            "--outputs", "box,point,mask,spatial"]
    subprocess.run(command + args, check=True)
    strict_path, = (work / 'state_dir' / 'scene-exports').rglob('strict.json')
    before = strict_path.stat().st_mtime_ns
    subprocess.run(command + args, check=True)
    assert strict_path.stat().st_mtime_ns == before
    document = json.loads(strict_path.read_text(encoding="utf-8"))
    box = next(item for item in document["examples"] if item["id"].endswith(":box"))
    query = box["query"]
    ident, = query["targets"]
    store = work / "state_dir" / "scenes"
    process = subprocess.Popen(
        command + ["scene", "--store", str(store), "review", document["scene_id"], "--port", "0"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        address = process.stdout.readline().strip().split()[-1]
        html = urlopen(address, timeout=10).read().decode()
        token = re.search(r"'X-Review-Token':'([^']+)'", html)[1]
        current_revision = re.search(r'<code>([0-9a-f]{64})</code>', html)[1]
        body = json.dumps({
            "revision": current_revision, "edit": {
                "kind": "label", "object_id": ident, "value": "basketball player",
                "basis": "manual review of visible court activity",
            },
        }).encode()
        response = urlopen(Request(address + "correct", data=body, headers={
            "Content-Type": "application/json", "X-Review-Token": token,
        }), timeout=10)
        revision = response.read().decode()
        current = json.loads(urlopen(address + 'reviewed-examples.json', timeout=10).read())
        assert current['revision'] == revision
        assert any('basketball player' in row['question'] for row in current['examples'])
        (work / "review-overlay.png").write_bytes(urlopen(address + "overlay.png", timeout=10).read())
    finally:
        process.terminate()
        process.wait(timeout=10)
    path = store / f"{revision}.json"
    assert load_snapshot(path)["edits"][-1]["object_id"] == ident
    queries = work / "queries.json"
    queries.write_text(json.dumps([query]))
    reviewed = work / "reviewed.json"
    subprocess.run(command + ["query", str(path), str(queries), str(reviewed)], check=True)
    answer = json.loads(reviewed.read_text(encoding="utf-8"))["examples"][0]["answer"]
    assert answer[0]["label"] == "basketball player"
    print(f"{len(document['examples'])} examples and {len(document['refused'])} refusals")
    print(f"review revision {revision}")
    previous_bytes = strict_path.read_bytes()
    subprocess.run(command + args[:-2] + ['--profile', 'spatial'], check=True)
    versions = sorted((work / 'state_dir' / 'scene-exports').rglob('strict.json'))
    assert len(versions) == 2
    assert strict_path.read_bytes() == previous_bytes


if __name__ == "__main__":
    main(Path(sys.argv[1]))
