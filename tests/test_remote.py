"""Remote reader contracts using only local byte buffers."""

from __future__ import annotations

import io
import json
from unittest.mock import patch

from python import gguf_check as gc
from tests.fixtures import OfflineCase, gguf


class Response(io.BytesIO):
    def __init__(self, data: bytes, status: int, headers: dict[str, str]) -> None:
        super().__init__(data)
        self.status = status
        self.headers = headers


class RemoteTests(OfflineCase):
    def test_revision_and_path(self) -> None:
        self.assertEqual(
            gc.parse_hf_spec(
                "https://huggingface.co/demo/repo/blob/v2/test%20file.gguf"
            ),
            ("demo/repo", "v2", "test file.gguf"),
        )
        with self.assertRaises(ValueError):
            gc.parse_hf_spec("demo")

    def test_range_response(self) -> None:
        self.http.side_effect = [Response(b"ok", 206, {"Content-Range": "bytes 2-3/8"})]
        self.assertEqual(
            gc.http_fetch_range_strict("https://test.invalid", 2, 3), (b"ok", 8)
        )
        req = self.http.call_args.args[0]
        self.assertEqual(req.get_header("Range"), "bytes=2-3")

    def test_reject_ignored_or_misaligned_range(self) -> None:
        self.http.side_effect = [
            Response(b"abcd", 200, {"Content-Length": "4"}),
            Response(b"ab", 206, {"Content-Range": "bytes 0-1/4"}),
        ]
        for status in (200, 206):
            with self.subTest(status=status), self.assertRaises(RuntimeError):
                gc.http_fetch_range_strict("https://test.invalid", 2, 3)

    def test_gguf_with_mocked_tree_and_bytes(self) -> None:
        raw = gguf()
        tree = [{"type": "file", "path": "demo.gguf", "size": len(raw)}]
        self.http.side_effect = [
            io.BytesIO(json.dumps(tree).encode()),
            Response(raw, 206, {"Content-Range": f"bytes 0-{len(raw) - 1}/{len(raw)}"}),
        ]
        with patch.object(gc, "compute_sha256_file", side_effect=AssertionError):
            (result,) = gc.scan_hf_remote("demo/repo")
        self.assertEqual(result["status"], "OK")
        self.assertEqual(result["expected_eof"], len(raw))
        self.assertEqual(result["revision"], "main")
        self.assertEqual(self.http.call_count, 2)
