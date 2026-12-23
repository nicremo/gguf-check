"""Remote reader contracts using only local byte buffers."""

from __future__ import annotations

import io
import json
import struct
import urllib.error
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

    def test_revision_forms(self) -> None:
        for spec, expected in (
            ("a/b@v2", ("a/b", "v2", None)),
            ("a/b/m.gguf", ("a/b", "main", "m.gguf")),
            ("https://huggingface.co/a/b/tree/refs/pr/1", ("a/b", "refs/pr/1", None)),
            ("https://hf.co/a/b/resolve/refs/pr/1/m.gguf", ("a/b", "refs/pr/1", "m.gguf")),
        ):
            with self.subTest(spec=spec):
                self.assertEqual(gc.parse_hf_spec(spec), expected)
        with self.assertRaises(ValueError):
            gc.parse_hf_spec("https://example.invalid/a/b")

    def remote(self, files: dict[str, bytes], error: int = 0) -> list[dict]:
        tree = [{"type": "file", "path": name, "size": len(data)} for name, data in files.items()]

        def fetch(url: str, start: int, end: int, token: object = None) -> tuple[bytes, int]:
            self.requests.append((start, end))
            if error:
                raise denied
            data = files[url.split("/main/")[1]]
            return data[start:end + 1], len(data)

        denied = urllib.error.HTTPError("https://test.invalid", error, "denied", None, io.BytesIO())
        self.addCleanup(denied.close)
        self.requests: list[tuple[int, int]] = []
        self.http.side_effect = [io.BytesIO(json.dumps(tree).encode())]
        with patch.object(gc, "http_fetch_range_strict", side_effect=fetch):
            return gc.scan_hf_remote("demo/repo")

    def test_unchecked_weights_are_reported(self) -> None:
        rows = self.remote({"config.json": b"{}", "pytorch_model.bin": b"x", "README.md": b"x"})
        self.assertEqual([r["status"] for r in rows], ["OK", "UNKLAR"])
        self.assertIn("pytorch_model.bin", rows[1]["hinweise"][0])
        row, = self.remote({"pytorch_model.bin": b"x"})
        self.assertEqual(row["status"], "FEHLER")
        self.assertIn("pytorch_model.bin", row["hinweise"][0])
        self.assertTrue(gc._scan_failed([row], [], True, False, gc.DiscoveryStats()))

    def test_gated_repository_stops_after_one_request(self) -> None:
        rows = self.remote({"config.json": b"{}", "tokenizer_config.json": b"{}", "a.bin": b"x"}, error=401)
        self.assertEqual((len(rows), len(self.requests)), (1, 1))
        self.assertIn("HF_TOKEN", rows[0]["hinweise"][0])

    def test_remote_config_references(self) -> None:
        def config(ref: str) -> bytes:
            return ('{"limit": [0.0, Infinity], "auto_map": {"AutoModel": "%s"}}' % ref).encode()

        for ref, severity in (("demo/base--m.Model", "UNKLAR"), ("other/base--m.Model", "AUFFÄLLIG"), ("m.Model", "HINWEIS")):
            with self.subTest(ref=ref):
                row, = self.remote({"config.json": config(ref)})
                self.assertEqual(row["schweregrad"], severity)
                self.assertEqual({r["kategorie"] for r in row["regeln"]}, {"code"})

    def test_header_reads_stay_small(self) -> None:
        head = json.dumps({"w": {"dtype": "U8", "shape": [4 << 20], "data_offsets": [0, 4 << 20]}}).encode()
        row, = self.remote({"model.safetensors": struct.pack("<Q", len(head)) + head + bytes(4 << 20)})
        self.assertEqual(row["status"], "OK")
        self.assertLessEqual(row["gelesene_bytes"], 256 << 10)

    def test_range_response(self) -> None:
        self.http.side_effect = [Response(b"ok", 206, {"Content-Range": "bytes 2-3/8"})]
        self.assertEqual(
            gc.http_fetch_range_strict("https://test.invalid", 2, 3), (b"ok", 8)
        )
        req = self.http.call_args.args[0]
        self.assertEqual(req.get_header("Range"), "bytes=2-3")

    def test_retry_after_stalled_connection(self) -> None:
        self.http.side_effect = [TimeoutError("stalled"), Response(b"ok", 206, {"Content-Range": "bytes 0-1/2"})]
        self.assertEqual(gc.http_fetch_range_strict("https://test.invalid", 0, 1), (b"ok", 2))
        denied = urllib.error.HTTPError("https://test.invalid", 403, "denied", None, io.BytesIO())
        self.addCleanup(denied.close)
        self.http.reset_mock()
        self.http.side_effect = [denied]
        with self.assertRaises(urllib.error.HTTPError):
            gc.http_fetch_range_strict("https://test.invalid", 0, 1)
        self.assertEqual(self.http.call_count, 1)

    def test_retry_after_early_close(self) -> None:
        for status, headers in ((206, {"Content-Range": "bytes 0-3/4"}), (200, {"Content-Length": "4"})):
            with self.subTest(status=status):
                self.http.reset_mock()
                self.http.side_effect = [Response(b"ab", status, headers), Response(b"abcd", status, headers)]
                self.assertEqual(gc.http_fetch_range_strict("https://test.invalid", 0, 3), (b"abcd", 4))
                self.http.side_effect = [Response(b"ab", status, headers) for _ in range(2)]
                with self.assertRaises(RuntimeError):
                    gc.http_fetch_range_strict("https://test.invalid", 0, 3)
                self.assertEqual(self.http.call_count, 4)
        self.http.reset_mock()
        self.http.side_effect = [Response(b"ab", 206, {"Content-Range": "bytes 1-2/4"})]
        with self.assertRaises(RuntimeError):
            gc.http_fetch_range_strict("https://test.invalid", 0, 1)
        self.assertEqual(self.http.call_count, 1)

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
