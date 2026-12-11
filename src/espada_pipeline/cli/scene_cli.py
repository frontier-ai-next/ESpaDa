"""Scene inspection and revision-checked local review commands."""

from __future__ import annotations

import argparse
from html import escape
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
import json
from pathlib import Path
import secrets

from ..scene.store import SceneStore, load_snapshot


def register_scene(subparsers):
    parser = subparsers.add_parser("scene", help="inspect and review a saved scene")
    parser.add_argument("--store", type=Path, default=Path("data/state/scenes"))
    commands = parser.add_subparsers(dest="scene_command", required=True)
    for name in ("head", "review", "correct"):
        command = commands.add_parser(name)
        command.add_argument("scene_id")
        if name == "correct":
            command.add_argument("revision")
            command.add_argument("edit", type=Path)
        elif name == "review":
            command.add_argument("--port", type=int, default=7878)


def run_scene(args: argparse.Namespace) -> int:
    store = SceneStore(args.store)
    if args.scene_command == "correct":
        edit = json.loads(args.edit.read_text(encoding="utf-8"))
        changed = store.correct(args.scene_id, args.revision, edit)
        print(changed)
        export = review_export(changed)
        if export:
            print(f'Updated examples: {export}')
    elif args.scene_command == "review":
        serve_review(store, args.scene_id, args.port)
    else:
        print(store.head(args.scene_id))
    return 0


def review_export(path: Path) -> Path | None:
    from ..scene.query import export_queries, QuerySpec

    scene = load_snapshot(path)
    specs = scene["provenance"].get("queries")
    if specs is None:
        return None
    target = path.parent / "reviewed" / path.name
    if not target.is_file():
        export_queries(path, [QuerySpec.from_dict(spec) for spec in specs], target)
    return target


def scene_overlay(store: SceneStore, scene: dict) -> bytes:
    from PIL import Image, ImageDraw

    with Image.open(store.root / scene["image"]["path"]) as source:
        image = source.convert("RGB")
    for obj in scene['inventory']['objects']:
        if obj['mask']:
            with Image.open(store.root / obj['mask']) as mask:
                image.paste((50, 180, 90), mask=mask.convert('L').point(lambda value: value // 3))
    draw = ImageDraw.Draw(image)
    for obj in scene["inventory"]["objects"]:
        if obj["bbox"] is None:
            continue
        x1, y1, x2, y2 = obj["bbox"]
        color = "yellow" if "box" in obj["capabilities"] else "gray"
        draw.rectangle((x1, y1, x2, y2), outline=color, width=2)
        draw.text((x1, y1), obj["id"] + " · " + obj["label"], fill=color,
                  stroke_width=2, stroke_fill="black")
    result = BytesIO()
    image.save(result, "PNG")
    return result.getvalue()


def serve_review(store: SceneStore, scene_id: str, port: int) -> None:
    token = secrets.token_urlsafe(24)
    store.head(scene_id)

    class ReviewHandler(BaseHTTPRequestHandler):
        def reply(self, body: bytes, kind: str, status: int = 200):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = store.head(scene_id)
            scene = load_snapshot(path)
            if self.path == "/overlay.png":
                self.reply(scene_overlay(store, scene), "image/png")
                return
            if self.path == '/reviewed-examples.json':
                export = review_export(path)
                if export:
                    self.reply(export.read_bytes(), 'application/json; charset=utf-8')
                else:
                    self.send_error(404)
                return
            if self.path != "/":
                self.send_error(404)
                return
            details = escape(json.dumps({
                key: scene.get(key) for key in ("inventory", "facts", "judge", "legacy_records", "edits")
            }, indent=2, ensure_ascii=False))
            link = '<p><a href="/reviewed-examples.json">Current executable examples</a></p>' if 'queries' in scene['provenance'] else ''
            page = f"""<!doctype html><meta charset="utf-8"><title>ESpaDa review</title>
<style>body{{font:16px system-ui;max-width:70rem;margin:2rem auto}}
img{{max-width:100%;max-height:70vh}}textarea{{width:100%;min-height:8rem}}
pre{{white-space:pre-wrap}}</style>
<h1>Scene review</h1><p>Revision <code>{path.stem}</code></p>
<img alt="Candidates and labels in the original image" src="/overlay.png">{link}
<form id="review"><label>Correction JSON
<textarea id="edit" required placeholder='{{"kind":"label","object_id":"…","value":"…","basis":"…"}}'></textarea>
</label><button>Save revision</button></form><p id="status" role="status"></p>
<details><summary>Inventory, relations, judge decisions, and tasks</summary><pre>{details}</pre></details>
<script>
document.getElementById('review').onsubmit = async function (event) {{
    event.preventDefault();
    let result;
    try {{
        const edit = JSON.parse(document.getElementById('edit').value);
        result = await fetch('/correct', {{method:'POST',
            headers:{{'Content-Type':'application/json','X-Review-Token':'{token}'}},
            body:JSON.stringify({{revision:'{path.stem}', edit}})}});
        if (result.ok) location.reload();
        else document.getElementById('status').textContent = await result.text();
    }} catch (error) {{ document.getElementById('status').textContent = error.message; }}
}};
</script>"""
            self.reply(page.encode(), "text/html; charset=utf-8")

        def do_POST(self):
            if self.path != "/correct" or not secrets.compare_digest(
                self.headers.get("X-Review-Token", ""), token,
            ):
                self.send_error(403)
                return
            try:
                size = int(self.headers.get("Content-Length", -1))
                if not 0 < size <= 100_000:
                    raise ValueError("invalid review request size")
                request = json.loads(self.rfile.read(size))
                path = store.correct(scene_id, request["revision"], request["edit"])
                review_export(path)
                body = path.stem
                status = 200
            except (ValueError, KeyError, TypeError, AttributeError) as error:
                body = str(error)
                status = 409 if body.startswith("review conflict") else 400
            self.reply(body.encode(), "text/plain; charset=utf-8", status)

    with HTTPServer(("127.0.0.1", port), ReviewHandler) as server:
        print(f"Review {scene_id}: http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
