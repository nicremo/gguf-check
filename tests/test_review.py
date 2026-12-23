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

    def test_worst_coverage(self) -> None:
        for first in ("unvollständig", "fehlerhaft", "verschlüsselt", "Stichprobe"):
            cov = gc.Coverage()
            cov["member"] = first
            cov["member"] = "vollständig"
            self.assertEqual(cov["member"], first)

    def test_following_stream(self) -> None:
        for encode in (lzma.compress, zlib.compress):
            data = encode(b"N.")
            self.assertEqual(self.scan("x.joblib", data)["status"], "OK")
            for suffix in (b"?", data):
                self.assertEqual(self.scan("x.joblib", data + suffix)["status"], "UNKLAR")

    def test_nested_scope(self) -> None:
        for name in ("model.onnx", "demo.gguf", "model.pth", "w.npz", "demo.keras"):
            with self.subTest(name=name):
                self.assertEqual(self.scan("x.zip", zipped(name, b"?"))["status"], "UNKLAR")
        self.assertEqual(self.scan("x.pt", zipped("data/0", bytes(8)))["status"], "UNKLAR")
        self.assertIn("PKL-001", self.rules("x.pt", zipped("weights.bin", b"cos\nfixture\n.")))
        self.assertFalse(self.rules("x.zip", zipped("notes.txt", b"test")))

    def test_tar_scope(self) -> None:
        for name, result in (("x.jinja2", "OK"), ("x.onnx", "UNKLAR")):
            data = io.BytesIO()
            with tarfile.open(fileobj=data, mode="w") as archive:
                item = tarfile.TarInfo(name)
                item.size = 3
                archive.addfile(item, io.BytesIO(b"abc"))
            self.assertEqual(self.scan("x.tar", data.getvalue())["status"], result)

    def test_keras_limits(self) -> None:
        for obj in ([0] * 5001, "[" * 55 + "0" + "]" * 55):
            txt = obj if isinstance(obj, str) else json.dumps(obj)
            row = self.scan("w.keras", zipped("config.json", txt.encode()))
            self.assertEqual(row["status"], "UNKLAR")
            self.assertNotEqual(row["abdeckung"].get("config.json"), "vollständig")
        with patch.object(gc, "MAX_JSON_CONFIG_BYTES", 16):
            row = self.scan("w.keras", bundle(**{"config.json": b"{}", "metadata.json": b" " * 20 + b"{}"}))
            self.assertTrue(row["abdeckung"]["metadata.json"].startswith("unvollständig"))

    def test_keras_reference(self) -> None:
        for cls, bad, good in (("IndexLookup", {"vocabulary": "asset"}, {"vocabulary": ["asset"]}),
                               ("function", "keras.layers.TFSMLayer", "relu")):
            for cfg, alert in ((bad, True), (good, False)):
                data = json.dumps({"class_name": cls, "config": cfg}).encode()
                self.assertEqual("KER-001" in self.rules("w.keras", zipped("config.json", data)), alert)

    def test_torch_code(self) -> None:
        for script, alert in ((b"# from subprocess import run", True), (b"# from math import pi", False)):
            data = bundle(**{"data.pkl": b"N.", "code/module.py": script})
            self.assertEqual("REPO-002" in self.rules("test.pt", data), alert)

    def test_pickle_symbols(self) -> None:
        for mod, symbol in (("torch", "storage._load_from_bytes"), ("io", "FileIO"), ("profile", "runctx")):
            self.assertIn(gc._classify_pickle_symbol(mod, symbol)[0], {"high", "critical"})
        self.assertEqual(gc._classify_pickle_symbol("collections", "defaultdict")[0], "safe")
        self.assertIn("BIN-001", self.rules("x.pkl", b"N." + bytes(8) + ELF))
        self.assertFalse(self.rules("x.pkl", b"N.N."))

    def test_defective_sibling(self) -> None:
        for ext, bad in (("pt", "code/test.py"), ("npz", "a.npy"), ("keras", "config.json"), ("zip", "a.pkl")):
            for reverse in (True, False):
                entries = [(bad, b"{}", zipfile.ZIP_BZIP2), ("x.pkl", b"cos\nfixture\n.", zipfile.ZIP_STORED)]
                buf = io.BytesIO()
                with zipfile.ZipFile(buf, "w") as archive:
                    for name, data, method in entries[::(-1 if reverse else 1)]:
                        archive.writestr(name, data, method)
                for name, raw in (("x." + ext, buf.getvalue()), ("outer.zip", zipped("inner." + ext, buf.getvalue()))):
                    with self.subTest(name=name, ext=ext, reverse=reverse):
                        row = self.scan(name, raw)
                        self.assertEqual(row["schweregrad"], "KRITISCH")
                        self.assertTrue(any("unvollständig" in v for v in row["abdeckung"].values()))

    def test_bad_crc_charges_budget(self) -> None:
        data = bytearray(bundle(**{"first.pkl": bytes(24), "last.pkl": b"cos\nfixture\n."}))
        data[data.index(b"PK\x01\x02") + 16] ^= 1
        self.assertIn("PKL-001", self.rules("x.zip", bytes(data)))
        with patch.object(gc, "MAX_ARCHIVE_TOTAL_BYTES", 30):
            self.assertEqual(self.scan("x.zip", bytes(data))["status"], "UNKLAR")

    def test_nested_zip_in_checkpoint(self) -> None:
        for payload, hit in ((b"N.", False), (b"cos\nfixture\n.", True)):
            data = bundle(**{"data.pkl": b"N.", "inner.zip": zipped("data.pkl", payload)})
            self.assertEqual("PKL-001" in self.rules("test.pt", data), hit)

    def test_tar_sibling(self) -> None:
        stream = io.BytesIO()
        with tarfile.open(fileobj=stream, mode="w") as archive:
            for name, body in (("a.pth", b"PK\x03\x04bad"), ("b.dill", b"cos\nfixture\n.")):
                info = tarfile.TarInfo(name)
                info.size = len(body)
                archive.addfile(info, io.BytesIO(body))
        row = self.scan("x.tar", stream.getvalue())
        self.assertEqual(row["schweregrad"], "KRITISCH")
        self.assertEqual(row["abdeckung"]["tar_mitglieder"], "unvollständig")

    def test_dtype_names(self) -> None:
        for dtype, expected in [([("O3", ">f8"), ("O", "<i4")], "OK"),
                                ([("group", [("value", "|O")])], "AUFFÄLLIG"),
                                ("=O8", "AUFFÄLLIG")]:
            raw = repr({"descr": dtype, "shape": (1,), "fortran_order": False}).encode()
            data = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(raw)) + raw + b"cos\nfixture\n."
            self.assertEqual(self.scan("x.npy", data)["status"], expected)

    def test_incomplete_views(self) -> None:
        from tests.test_cli import CommandTests
        empty = self.root / "empty"
        empty.mkdir()
        for path in (empty, self.write("bad.gguf", b"GGUF"), self.write("x.npy", b"\x93NUMPY")):
            code, out, err = CommandTests.invoke(self, str(path), "--strict")
            self.assertEqual(code, 2)
            self.assertNotIn("Complete within selected scope", out + err)
        row = self.scan("w.gguf", gguf())
        row["abdeckung"] = {"x": "unvollständig"}
        for rows in ([row], []):
            self.assertIn("Scan incomplete", gc.render_html_report({"dateien": rows}))
            app = gc.GGUFCheckTUI(use_color=False)
            app.scan_done = True
            app.screen = "results"
            app.results = rows
            self.assertIn("incomplete", "\n".join(app.render_frame(80, 24)).lower())
