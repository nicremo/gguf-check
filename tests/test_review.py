"""Independent, inert regression cases for reporting and static analysis."""

from __future__ import annotations

import io
import json
import lzma
import struct
import tarfile
import zipfile
import zlib
from unittest.mock import patch

from python import gguf_check as gc
from tests.fixtures import OfflineCase, gguf, safetensors, string, zipped

H5 = b"\x89HDF\r\n\x1a\n" + bytes(512)
ELF = b"\x7fELF\x01\x01\x01" + bytes(9) + b"\x03" + bytes(47)


def bundle(**entries: bytes) -> bytes:
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    return stream.getvalue()


class Review(OfflineCase):
    def rules(self, name: str, data: bytes) -> set[str]:
        return {r["id"] for r in self.scan(name, data)["regeln"]}

    def test_preamble(self) -> None:
        data = zipped("weights.pkl", b"N.")
        self.assertIn("PKL-001", self.rules("w.pth", b"cos\nfixture\n." + data))
        self.assertFalse(self.rules("w.pth", data))

    def test_line_boundaries(self) -> None:
        for newline in (b"\n", b"\r\n"):
            self.assertIn("TPL-001", self.rules("a.jinja", b"test\\" + newline + b"sh -c sample"))
            self.assertFalse(self.rules("a.jinja", b"test\\" + newline + b"shell"))

    def test_hdf_weights(self) -> None:
        for tail, status in ((b"", "OK"), (ELF, "AUFFÄLLIG")):
            data = bundle(**{"config.json": b"{}", "a.weights.h5": H5 + tail})
            result = self.scan("test.keras", data)
            self.assertEqual(result["status"], status)
            self.assertEqual(result["abdeckung"]["a.weights.h5"], "Stichprobe")
        self.assertEqual(self.scan("x.keras", bundle(**{"config.json": b"{}", "a.h5": b"?"}))["status"], "UNKLAR")

    def test_hdf_tail(self) -> None:
        for marker, rule in [(ELF, "BIN-001"), (b'{"class_name":"__lambda__"}', "KER-001")]:
            self.assertIn(rule, self.rules("x.h5", H5 + bytes(4 << 20) + marker + bytes(800000)))
        self.assertFalse(self.rules("x.h5", H5 + b"\x7fELF" + bytes(200)))
