"""Small deterministic read-budget checks, with no machine-specific time limits."""

from __future__ import annotations

import struct
from unittest.mock import patch

from python import gguf_check as gc
from tests.fixtures import OfflineCase, gguf, string, zipped


def npy(dtype: str, data: bytes) -> bytes:
    header = (
        "{'descr': '%s', 'fortran_order': False, 'shape': (1,), }" % dtype
    ).encode()
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + data


class ReadTests(OfflineCase):
    def test_numeric_npz(self) -> None:
        row = self.scan(
            "numeric.npz", zipped("weights.npy", npy("<f4", bytes(2 << 20))), "only"
        )
        self.assertEqual(row["status"], "OK")
        self.assertLess(row["gelesene_bytes"], 32000)

    def test_object_npz(self) -> None:
        row = self.scan("object.npz", zipped("x.npy", npy("|O", b"cos\nfixture\n.")))
        self.assertIn("PKL-001", [r["id"] for r in row["regeln"]])

    def test_invalid_npz_header(self) -> None:
        self.assertEqual(
            self.scan("x.npz", zipped("x.npy", npy("<f4", b"")[:20]))["status"],
            "UNKLAR",
        )

    def test_array_boundaries(self) -> None:
        for endian in ("<", ">"):
            values = [string("v" * 65525, endian)] + [string("v", endian)] * 4096
            tokens = struct.pack(endian + "IQ", 8, len(values)) + b"".join(values)
            data = gguf(
                metadata=[
                    ("tokenizer.ggml.tokens", 9, tokens),
                    ("general.name", 8, string("test", endian)),
                ],
                endian=endian,
            )
            path = self.write("array.gguf", data)
            with self.subTest(endian=endian), gc.SafeFileReader(
                str(path)
            ) as reader, patch.object(reader, "read", wraps=reader.read) as read:
                header = gc.parse_gguf_header(reader)
                self.assertEqual(header.meta["general.name"], "test")
                self.assertEqual(header.data_start, len(data) - 32)
                self.assertLess(read.call_count, 100)

    def test_exhausted_npy_budget(self) -> None:
        import io

        for budget in (-1, 0):
            source = io.BytesIO(npy("<f4", b"abcd"))
            _, status, used = gc._read_npy(source, 128, "fixture", budget)
            self.assertEqual((used, source.tell()), (0, 0))
            self.assertTrue(status.startswith("unvollständig"))

    def test_actual_zip_lengths(self) -> None:
        import io
        import zipfile
        import zlib

        def short_entry(name: str, prefix: bytes) -> bytes:
            stream = io.BytesIO()
            with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
                archive.writestr(name, prefix + b" " * 2048)
                if name == "extra.pkl":
                    archive.writestr("config.json", "{}")
            raw = bytearray(stream.getvalue())
            # Tiny inert mismatch, including a checksum for the declared prefix.
            directory = raw.index(b"PK\x01\x02")
            for offset in (14, directory + 16):
                struct.pack_into("<I", raw, offset, zlib.crc32(prefix))
                struct.pack_into("<I", raw, offset + 8, len(prefix))
            return bytes(raw)

        for filename, data in [
            ("code.pt", short_entry("archive/code/example.py", b"# comment")),
            ("model.pt", short_entry("data.pkl", b"N.")),
            ("model.keras", short_entry("extra.pkl", b"N.")),
            ("test.keras", short_entry("config.json", b"{}")),
            ("test.zip", short_entry("data.jinja", b"hi")),
            ("nested.zip", zipped("data.pt", short_entry("x.pkl", b"N."))),
            ("test.npz", short_entry("x.npy", npy("|O", b"N."))),
            ("data.npz", short_entry("x.npy", npy("<f4", b"abcd"))),
        ]:
            with self.subTest(filename=filename):
                self.assertEqual(self.scan(filename, data)["status"], "UNKLAR")

    def test_partial_archive_summary(self) -> None:
        with patch.object(gc, "MAX_ARCHIVE_TOTAL_BYTES", 1):
            for filename in ("test.zip", "test.pt"):
                result = self.scan(filename, zipped("x.pkl", b"N."))
                self.assertEqual(result["status"], "UNKLAR")
                self.assertFalse(
                    result["abdeckung"]["zip_mitglieder"].startswith("vollständig")
                )
