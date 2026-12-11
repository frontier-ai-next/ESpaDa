"""Exercise checkpoint resume and integrity over a local HTTP server."""

from __future__ import annotations

from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import unittest


def bash_executable() -> str | None:
    if os.name == "nt" and (git := shutil.which("git")):
        result = subprocess.run([git, "--exec-path"], capture_output=True, text=True, check=True)
        candidates = Path(result.stdout.strip()).parents
        for candidate in candidates:
            bash = candidate / "bin" / "bash.exe"
            if bash.is_file():
                return str(bash)
    if os.name != "nt":
        return shutil.which("bash")
    return None


BASH = bash_executable()
PAYLOAD = bytes(range(256)) * 40
DIGEST = sha256(PAYLOAD).hexdigest()
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "setup" / "external.sh"


@unittest.skipUnless(BASH and shutil.which("curl"), "requires Bash and curl")
class CheckpointDownloads(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.target = self.root / "models" / "checkpoint.bin"
        self.target.parent.mkdir()
        self.part = self.target.with_suffix(".bin.part")
        self.requests = []
        self.behavior = "accept"
        test = self

        class CheckpointHandler(BaseHTTPRequestHandler):
            def do_GET(handler):
                range_value = handler.headers.get("Range")
                test.requests.append(range_value)
                start = int(range_value.removeprefix("bytes=").split("-")[0]) if range_value else 0
                payload = PAYLOAD
                status = 200
                if start and test.behavior == "reject":
                    handler.send_response(416)
                    handler.send_header("Content-Range", f"bytes */{len(payload)}")
                    handler.end_headers()
                    return
                if start and test.behavior != "ignore":
                    status = 206
                    payload = PAYLOAD[start:]
                handler.send_response(status)
                if status == 206:
                    handler.send_header("Content-Range", f"bytes {start}-{len(PAYLOAD)-1}/{len(PAYLOAD)}")
                handler.send_header("Content-Length", str(len(payload)))
                handler.end_headers()
                if test.behavior == "interrupt":
                    payload = payload[:1024]
                if test.behavior == "corrupt":
                    payload = b"!" + payload[1:]
                try:
                    handler.wfile.write(payload)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def log_message(handler, format, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), CheckpointHandler)
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(thread.join, timeout=5)
        self.addCleanup(self.server.shutdown)

    def run_download(self):
        url = f"http://127.0.0.1:{self.server.server_port}/weights"
        return subprocess.run(
            [BASH, "-c", 'source "$1"; PROJECT_ROOT="$2"; DOWNLOADER=curl; '
             'download_file models/checkpoint.bin "$3" "$4"', "bash",
             SCRIPT.as_posix(), self.root.as_posix(), url, DIGEST],
            timeout=30, capture_output=True, text=True,
        )

    def assert_published(self, result):
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.target.read_bytes(), PAYLOAD)
        self.assertFalse(self.part.exists())

    def test_interrupted_download_resumes_and_preserves_partial(self):
        self.behavior = "interrupt"
        result = self.run_download()
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.target.exists())
        self.assertEqual(self.part.read_bytes(), PAYLOAD[:1024])
        result = self.run_download()
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.target.exists())
        self.assertEqual(self.part.read_bytes(), PAYLOAD[:2048])
        self.behavior = "accept"
        self.assert_published(self.run_download())
        self.assertEqual(self.requests, [None, "bytes=1024-", "bytes=2048-"])

    def test_ignored_range_restarts_without_appending(self):
        self.behavior = "ignore"
        self.part.write_bytes(PAYLOAD[:512])
        self.assert_published(self.run_download())
        self.assertEqual(self.requests, ["bytes=512-", None])

    def test_rejected_range_restarts_and_verifies(self):
        self.behavior = "reject"
        self.part.write_bytes(PAYLOAD + b"extra")
        self.assert_published(self.run_download())
        self.assertEqual(self.requests, [f"bytes={len(PAYLOAD)+5}-", None])

    def test_completed_partial_publishes_offline(self):
        self.part.write_bytes(PAYLOAD)
        self.assert_published(self.run_download())
        self.assertEqual(self.requests, [])

    def test_existing_directory_is_not_used_as_a_checkpoint_partial(self):
        self.part.mkdir()
        result = self.run_download()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("not a regular file", result.stdout)
        self.assertTrue(self.part.is_dir())
        self.assertFalse(self.target.exists())
        self.assertEqual(self.requests, [])

    def test_bad_checksum_does_not_publish_or_retain_a_corrupt_prefix(self):
        self.behavior = "corrupt"
        self.part.write_bytes(PAYLOAD[:512])
        result = self.run_download()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Checksum mismatch", result.stdout)
        self.assertFalse(self.target.exists())
        self.assertFalse(self.part.exists())


if __name__ == "__main__":
    unittest.main()
