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
