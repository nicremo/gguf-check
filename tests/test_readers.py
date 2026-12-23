"""Small inert fixtures for format boundaries and reader selection."""

from __future__ import annotations

import hashlib
import struct

from python import gguf_check as gc
from tests.fixtures import OfflineCase, gguf, safetensors
from tests.samples import _build_gguf_raw, _onnx_ext_tensor, _pb_ld, _varint


class Layouts(OfflineCase):
    def test_empty_and_scalar(self) -> None:
        path = self.root / "empty.gguf"
        _build_gguf_raw(str(path), alignment=64, tensors=[
            ("empty", (0, 1, 1, 1), 0, 0), ("scalar", (), 0, 0), ("last", (1,), 0, 64)
        ], data_blob=bytes(128))
        self.assertEqual(self.scan("w.gguf", path.read_bytes())["schweregrad"], "OK")
        self.assertFalse(gc.gguf_tensor_byte_size((31, 0), 2)[1])

    def test_tensor_order(self) -> None:
        shard = [("split.no", 2, b"\x01\0"), ("split.count", 2, b"\x02\0")]
        for first, last, kind, expected in (
            (0, 32, 0, "OK"), (0, 5, 0, "AUFFÄLLIG"), (32, 0, 0, "HINWEIS"),
            (0, 64, 999, "UNKLAR"), (0, 33, 999, "AUFFÄLLIG"),
        ):
            data = gguf(metadata=shard, tensors=[("a", kind, 1, first), ("b", 0, 1, last)],
                        data=bytes(max(first, last) + 32))
            self.assertEqual(self.scan("w.gguf", data)["schweregrad"], expected)

    def test_gguf_text_and_bool(self) -> None:
        data = gguf(metadata=[("general.name", 8, struct.pack("<Q", 1) + b"\xff")])
        row = self.scan("w.gguf", data)
        self.assertEqual(row["status"], "OK")
        self.assertIn("UTF-8", str(row["hinweise"]))
        for value, expected in [(1, "OK"), (2, "AUFFÄLLIG")]:
            data = gguf(metadata=[("flag", 9, struct.pack("<IQBB", 7, 2, 0, value))])
            self.assertEqual(self.scan("w.gguf", data)["status"], expected)

    def test_v2_endian(self) -> None:
        row = self.scan("v2.gguf", gguf(version=2, endian=">") + b"note")
        self.assertEqual({r["id"] for r in row["regeln"]}, {"FMT-001", "BIN-002"})

    def test_pickle_suffix(self) -> None:
        for ext in (".pickle", ".dill"):
            row = self.scan("a" + ext, gguf() + b"note")
            self.assertEqual(row["regeln"][0]["id"], "BIN-002")
            self.assertEqual(self.scan("a" + ext, b"N.")["format"], "Pickle")

    def test_metadata_hash(self) -> None:
        data = gguf(tensors=[], data=b"")
        self.assertEqual(self.scan("v.gguf", data, "deep")["sha256"], hashlib.sha256(data).hexdigest())

    def test_safe_shape_overflow(self) -> None:
        for shape in ([0, 2**64], [0, 2**32, 2**32], [10**12] * 365):
            data = safetensors({"x": {"dtype": "F32", "shape": shape, "data_offsets": [0, 0]}}, b"")
            self.assertEqual(self.scan("x.safetensors", data)["regeln"][0]["id"], "FMT-001")

    def test_onnx_nested_fields(self) -> None:
        tensor = _onnx_ext_tensor("w", "../fixture")
        attr = _pb_ld(5, tensor)
        graph = _pb_ld(5, tensor)
        for key, block in ((20, _pb_ld(1, graph)), (20, _pb_ld(2, graph)),
                           (25, _pb_ld(7, _pb_ld(5, attr))), (25, _pb_ld(11, attr))):
            data = b"\x08\x09" + _pb_ld(7, b"") + _pb_ld(key, block)
            path = self.write("x.onnx", data)
            self.assertIn("REF-001", [r["id"] for r in self.scan("x.onnx", data)["regeln"]])
            with path.open("ab") as stream:
                stream.write(b"\x32" + _varint(1 << 24))
                stream.truncate(stream.tell() + (1 << 24))
            with gc.SafeFileReader(str(path)) as reader:
                row = gc.scan_onnx(reader, str(path))
                self.assertIn("REF-001", [r["id"] for r in row["regeln"]])
                self.assertEqual(row["abdeckung"]["onnx_protobuf"], "vollständig (Streaming)")
