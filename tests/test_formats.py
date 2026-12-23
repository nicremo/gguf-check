"""Reader, format dispatch, metadata and tensor checks."""

from __future__ import annotations

import hashlib
import os
import struct
import time
from unittest.mock import patch

from python import gguf_check as gc
from tests.fixtures import OfflineCase, gguf, safetensors, string


class ParserTests(OfflineCase):
    def test_reader_bounds_and_budget(self) -> None:
        path = self.write("sample", b"abcd")
        with gc.SafeFileReader(str(path), byte_budget=4) as reader:
            self.assertEqual(reader.read(2), b"ab")
            self.assertEqual(reader.read_at(2, 8), b"cd")
            self.assertEqual(reader.bytes_read, 4)
            with self.assertRaises(gc.ScanLimitError):
                reader.read_at(0, 1)
            for position in (-1, 5):
                with self.assertRaises(EOFError):
                    reader.seek(position)
            reader.seek(0)
            with self.assertRaises(EOFError):
                reader.skip(5)
            with self.assertRaises(ValueError):
                reader.read(-1)
        self.assertEqual(path.read_bytes(), b"abcd")

    def test_reader_deadline(self) -> None:
        path = self.write("sample", b"abcd")
        with gc.SafeFileReader(
            str(path), deadline=time.monotonic() - 1
        ) as reader, self.assertRaises(gc.ScanLimitError):
            reader.read(1)

    def test_gguf_endian_versions(self) -> None:
        for version, endian in ((2, "<"), (3, "<"), (3, ">")):
            with self.subTest(version=version, endian=endian):
                data = gguf(
                    version=version,
                    endian=endian,
                    metadata=[("general.name", 8, string("München", endian))],
                )
                result = self.scan("ok.gguf", data)
                self.assertEqual(result["schweregrad"], "OK")
                self.assertEqual(result["big_endian"], endian == ">")
                self.assertEqual(result["gguf_version"], version)
                self.assertEqual(result["name"], "München")
                self.assertEqual(result["expected_eof"], len(data))

    def test_gguf_rejects_malformed_headers(self) -> None:
        for raw, error in (
            (b"NOPE", ValueError),
            (gguf(version=1), ValueError),
            (b"GGUF", EOFError),
            (gguf(metadata=[("x", 99, b"")]), ValueError),
            (b"GGUF" + struct.pack("<IQQ", 3, 500001, 0), ValueError),
            (gguf(metadata=[("x", 8, struct.pack("<Q", (64 << 20) + 1))]), ValueError),
        ):
            path = self.write("test.gguf", raw)
            with self.subTest(raw=raw[:12]), gc.SafeFileReader(
                str(path)
            ) as reader, self.assertRaises(error):
                gc.parse_gguf_header(reader)

    def test_ggml_row_sizes(self) -> None:
        # Keep the original table as a compatibility subset for future extensions.
        layout = {
            1: {0: 4, 1: 2, 24: 1, 25: 2, 26: 4, 27: 8, 28: 8, 30: 2, 43: 1},
            32: {2: 18, 3: 20, 6: 22, 7: 24, 8: 34, 9: 36, 20: 18, 39: 17},
            64: {40: 36, 42: 18},
            128: {41: 18},
            256: {
                10: 84,
                11: 110,
                12: 144,
                13: 176,
                14: 210,
                15: 292,
                16: 66,
                17: 74,
                18: 98,
                19: 50,
                21: 110,
                22: 82,
                23: 136,
                29: 56,
                34: 54,
                35: 66,
            },
        }
        for width, sizes in layout.items():
            for kind, size in sizes.items():
                with self.subTest(kind=kind):
                    self.assertEqual(
                        gc.gguf_tensor_byte_size((width, 3), kind),
                        (size * 3, True, width * 3),
                    )
                    if width > 1:
                        self.assertEqual(
                            gc.gguf_tensor_byte_size((1, width), kind),
                            (None, False, width),
                        )

    def test_unknown_type_is_unclear(self) -> None:
        result = self.scan("x.gguf", gguf(tensors=[("w", 999, 8, 0)]))
        self.assertEqual(result["schweregrad"], "UNKLAR")
        self.assertIsNone(result["bytes_hinter_letztem_tensor"])

    def test_json_duplicate_and_nonfinite(self) -> None:
        self.assertEqual(gc._json_loads_check_dups('{"x":1,"x":2}')[1], ["x"])
        for value in ("NaN", "Infinity", "-Infinity"):
            with self.assertRaises(ValueError):
                gc._json_loads_check_dups(value)

    def test_deep_magic_and_hardlink_deduplication(self) -> None:
        path = self.write("renamed.dat", gguf())
        os.link(path, self.root / "alias.dat")
        roots = [("fixture", str(self.root))]
        self.assertEqual(gc.discover_candidates(roots, mode="standard")[0], [])
        found, stats = gc.discover_candidates(roots, mode="deep")
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].fmt_hint, "gguf")
        self.assertEqual(len(found[0].aliases), 1)
        self.assertEqual(stats.total_candidate_bytes, len(gguf()))

    def test_placeholder_is_skipped(self) -> None:
        path = self.write("x.gguf", gguf())
        with patch.object(gc, "check_cloud_placeholder", return_value="placeholder"):
            found, stats = gc.discover_candidates([("test", str(path))], mode="only")
        self.assertEqual(found, [])
        self.assertEqual(stats.skipped_cloud, 1)


class TensorRuleTests(OfflineCase):
    def test_fmt_001(self) -> None:
        self.pair(
            "FMT-001",
            "AUFFÄLLIG",
            48,
            self.scan("bad.gguf", gguf()[:-1]),
            self.scan("ok.gguf", gguf()),
        )

    def test_fmt_002(self) -> None:
        meta = [("general.name", 8, string("sample"))]
        self.pair(
            "FMT-002",
            "AUFFÄLLIG",
            48,
            self.scan("bad.gguf", gguf(metadata=meta * 2)),
            self.scan("ok.gguf", gguf(metadata=meta)),
        )

    def test_bin_001(self) -> None:
        # Header shape only, with no executable code.
        header = b"\x7fELF\x02\x01\x01" + bytes(9) + b"\x01" + bytes(35)
        self.pair(
            "BIN-001",
            "KRITISCH",
            86,
            self.scan("bad.gguf", gguf() + header),
            self.scan("ok.gguf", gguf()),
        )

    def test_bin_002(self) -> None:
        self.pair(
            "BIN-002",
            "AUFFÄLLIG",
            58,
            self.scan("bad.gguf", gguf() + b"test"),
            self.scan("ok.gguf", gguf()),
        )

    def test_gap(self) -> None:
        tensors = [("first", 0, 8, 0), ("second", 0, 8, 64)]
        self.pair(
            "BIN-002",
            "AUFFÄLLIG",
            60,
            self.scan(
                "gap.gguf", gguf(tensors=tensors, data=bytes(32) + b"x" + bytes(63))
            ),
            self.scan("ok.gguf", gguf(tensors=tensors, data=bytes(96))),
        )

    def test_metadata_only(self) -> None:
        header = gguf(tensors=[], data=b"")
        self.pair(
            "BIN-002",
            "AUFFÄLLIG",
            60,
            self.scan("bad.gguf", header + b"x"),
            self.scan("ok.gguf", header),
        )

    def test_corr_001(self) -> None:
        meta = [("tokenizer.chat_template", 8, string("TEST never mention"))]
        self.pair(
            "CORR-001",
            "KRITISCH",
            96,
            self.scan("both.gguf", gguf(metadata=meta) + b"test"),
            self.scan("ok.gguf", gguf()),
        )
        for raw in (gguf(metadata=meta), gguf() + b"test"):
            self.assertNotIn(
                "CORR-001", [r["id"] for r in self.scan("one.gguf", raw)["regeln"]]
            )

    def test_ioc_001(self) -> None:
        data = gguf()
        digest = hashlib.sha256(data).hexdigest()
        with patch.dict(
            gc.KNOWN_MALICIOUS_FILE_SHA256, {digest: ("fixture", "KRITISCH")}
        ):
            hit = self.scan("sample.gguf", data, "deep")
        self.assertEqual(hit["sha256"], digest)
        self.pair(
            "IOC-001", "KRITISCH", 100, hit, self.scan("control.gguf", data, "deep")
        )

    def test_qnt_001(self) -> None:
        tensors = [("q", 8, 128, 0)]
        self.pair(
            "QNT-001",
            "AUFFÄLLIG",
            62,
            self.scan("q.gguf", gguf(tensors=tensors, data=(bytes(2) + b"x" * 32) * 4)),
            self.scan("ok.gguf", gguf(tensors=tensors, data=bytes(136))),
        )

    def test_qnt_003(self) -> None:
        tensors = [("q", 8, 32, 0)]
        self.pair(
            "QNT-003",
            "HINWEIS",
            20,
            self.scan("q.gguf", gguf(tensors=tensors, data=b"\0\x7c" + bytes(32))),
            self.scan("ok.gguf", gguf(tensors=tensors, data=bytes(34))),
        )

    def test_tok_001(self) -> None:
        def vocabulary(kind: int) -> bytes:
            return gguf(
                metadata=[
                    ("tokenizer.ggml.model", 8, string("gpt2")),
                    (
                        "tokenizer.ggml.tokens",
                        9,
                        struct.pack("<IQ", 8, 3) + string("a") + string("b") + string("ab"),
                    ),
                    ("tokenizer.ggml.token_type", 9, struct.pack("<IQ3I", 5, 3, 1, 1, kind)),
                    (
                        "tokenizer.ggml.merges",
                        9,
                        struct.pack("<IQ", 8, 1) + string("a b"),
                    ),
                ]
            )

        self.pair(
            "TOK-001",
            "HINWEIS",
            35,
            self.scan("unused.gguf", vocabulary(5)),
            self.scan("used.gguf", vocabulary(1)),
        )

    def test_safetensors_bounds(self) -> None:
        def tensor(end: int) -> bytes:
            return safetensors(
                {"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, end]}}
            )

        self.pair(
            "FMT-001",
            "AUFFÄLLIG",
            62,
            self.scan("bad.safetensors", tensor(5)),
            self.scan("ok.safetensors", tensor(4)),
        )

    def test_safetensors_duplicate(self) -> None:
        raw = b'{"__metadata__":{},"__metadata__":{}}'
        self.pair(
            "FMT-002",
            "AUFFÄLLIG",
            48,
            self.scan("bad.safetensors", struct.pack("<Q", len(raw)) + raw),
            self.scan("ok.safetensors", safetensors({"__metadata__": {}}, b"")),
        )
