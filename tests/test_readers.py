"""Small inert fixtures for format boundaries and reader selection."""

from __future__ import annotations

import bz2
import hashlib
import io
import json
import struct
import tarfile
import zipfile
import zlib
from unittest.mock import patch

from python import gguf_check as gc
from tests import test_cli
from tests.fixtures import OfflineCase, gguf, safetensors, zipped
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


REFERENCE = b"cos\nfixture\n."


def npy(descr: str, data: bytes = b"") -> bytes:
    header = repr(dict(descr=descr, shape=(1,), fortran_order=False)).encode() + b"\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + data


class Streams(OfflineCase):
    def test_literal_zip_marker(self) -> None:
        prefix = b"\x80\x04C\x04PK\x05\x060"
        self.assertEqual(self.scan("x.pt", prefix + b"N.")["schweregrad"], "OK")
        self.assertEqual(self.scan("x.pt", prefix + REFERENCE)["regeln"][0]["id"], "PKL-001")

    def test_joined_bzip2(self) -> None:
        data = bz2.compress(REFERENCE[:3]) + bz2.compress(REFERENCE[3:])
        self.assertEqual(self.scan("x.joblib", data)["regeln"][0]["id"], "PKL-001")
        with patch.object(gc, "MAX_PICKLE_BYTES", 8):
            self.assertEqual(self.scan("x.joblib", data)["status"], "UNKLAR")

    def test_zlib_levels(self) -> None:
        for level in (1, 3, 6, 9):
            row = self.scan("x.joblib", zlib.compress(REFERENCE, level))
            self.assertEqual(row["regeln"][0]["id"], "PKL-001")

    def test_pickle_state(self) -> None:
        for data in (b".", b"\x80\x04h\x03.", b"\x80\x04\x95" + struct.pack("<Q", 3) + b"N."):
            self.assertEqual(self.scan("x.pkl", data)["status"], "UNKLAR")
        self.assertEqual(self.scan("x.pkl", b"\x80\x05\x97.")["status"], "OK")

    def test_additems(self) -> None:
        data = b"\x80\x04\x8c\x08builtins\x8f(K\x01K\x02\x900\x8c\x03set\x93."
        self.assertEqual(self.scan("x.pkl", data)["schweregrad"], "OK")

    def test_object_dtypes(self) -> None:
        for dtype in ("object_", "2O", "(2,)O", "|O"):
            data = npy(dtype, REFERENCE)
            for name, raw in (("x.npy", data), ("x.npz", zipped("a.npy", data))):
                self.assertEqual(self.scan(name, raw)["regeln"][0]["id"], "PKL-001")

    def test_numeric_layout(self) -> None:
        for data in (npy("<f8"), npy("unknown"), npy("f0"), b"\x93NUMPY\x01\0\x0f\0{'descr':'<i4'}"):
            self.assertEqual(self.scan("x.npy", data)["status"], "UNKLAR")
            self.assertEqual(self.scan("x.npz", zipped("a.npy", data))["status"], "UNKLAR")
        self.assertEqual(self.scan("x.npy", npy("<f8", bytes(8)))["schweregrad"], "OK")


def tar_bytes(*files: tuple[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as archive:
        for name, data in files:
            entry = tarfile.TarInfo(name)
            entry.size = len(data)
            archive.addfile(entry, io.BytesIO(data))
    return buf.getvalue()


class Archives(OfflineCase):
    def test_partial_directory(self) -> None:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as archive:
            archive.writestr("a.pkl", REFERENCE)
            archive.writestr("b.pkl", REFERENCE)
        with patch.object(gc, "MAX_ARCHIVE_MEMBERS", 1):
            for name, prefix in (("x.zip", b""), ("x.pt", b"prefix")):
                row = self.scan(name, prefix + buf.getvalue())
                self.assertEqual([x["id"] for x in row["regeln"]].count("PKL-001"), 1)
                self.assertTrue(gc._partial(row["abdeckung"]))

    def test_zip_bzip2(self) -> None:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_BZIP2) as archive:
            archive.writestr("x.pkl", REFERENCE)
        raw = buf.getvalue()
        self.assertEqual(self.scan("x.zip", raw)["regeln"][0]["id"], "PKL-001")
        for field in (16, 24):
            damaged = bytearray(raw)
            damaged[raw.index(b"PK\x01\x02") + field] ^= 1
            self.assertEqual(self.scan("x.zip", damaged)["status"], "UNKLAR")

    def test_named_templates(self) -> None:
        mark = "{{ example.__class__ }}"
        for obj in ({"default": mark}, [{"name": "default", "template": mark}]):
            data = json.dumps(obj).encode()
            name = "chat_template.json"
            for filename, raw in ((name, data), ("x.tar", tar_bytes((name, data))), ("x.zip", zipped(name, data))):
                row = self.scan(filename, raw)
                self.assertIn("TPL-002", [r["id"] for r in row["regeln"]])
        data = json.dumps({"chat_template": "{{ bos_token }}", "bos_token": mark}).encode()
        row = self.scan("x.zip", zipped("tokenizer_config.json", data))
        self.assertIn("TPL-002", [r["id"] for r in row["regeln"]])

    def test_keras_loss(self) -> None:
        for func, status in (("mean_squared_error", "OK"), ("get_file", "KRITISCH"), ("other", "KRITISCH")):
            loss = dict(module="builtins", class_name="function", config=func, registered_name="function")
            row = self.scan("x.keras", zipped("config.json", json.dumps({"loss": loss}).encode()))
            self.assertEqual(row["schweregrad"], status)

    def test_keras_object(self) -> None:
        for payload in (b"null", b"[]"):
            self.assertEqual(self.scan("x.keras", zipped("config.json", payload))["status"], "UNKLAR")

    def test_legacy_tar(self) -> None:
        data = tar_bytes(("storages", b"N."), ("tensors", b"N."), ("pickle", REFERENCE))
        for name in ("x.pt", "x.bin", "x.tar", "x.tar.bz2"):
            row = self.scan(name, bz2.compress(data) if name.endswith(".bz2") else data)
            self.assertIn("PKL-001", [r["id"] for r in row["regeln"]], row)
            self.assertFalse(gc._partial(row["abdeckung"]))
        self.assertEqual(self.scan("x.pt", tar_bytes(("readme", b"txt")))["status"], "UNKLAR")

    def test_tar_end(self) -> None:
        data = bytearray(tar_bytes(("a.pkl", b"N."), ("b.pkl", REFERENCE)))
        data[1024] ^= 1
        for raw in (data, data[:1100]):
            self.assertEqual(self.scan("x.tar", bytes(raw))["status"], "UNKLAR")
            self.assertEqual(self.scan("x.tar.bz2", bz2.compress(raw))["status"], "UNKLAR")

    def test_tar_skip_budget(self) -> None:
        data = tar_bytes(("a", bytes(2048)), ("b.pkl", REFERENCE))
        with patch.object(gc, "MAX_ARCHIVE_TOTAL_BYTES", 2048):
            row = self.scan("x.tar.bz2", bz2.compress(data))
            self.assertEqual(row["status"], "UNKLAR")
            self.assertIn("Budget", str(row["abdeckung"]))
            self.assertEqual(self.scan("x.tar", data)["regeln"][0]["id"], "PKL-001")
        nested = tar_bytes(("x.zip", zipped("a.pkl", b"N.")))
        with patch.object(gc, "MAX_ARCHIVE_TOTAL_BYTES", 1536):
            self.assertEqual(self.scan("x.tar.bz2", bz2.compress(nested))["status"], "UNKLAR")
        with patch.object(gc, "MAX_ARCHIVE_TOTAL_BYTES", 1538):
            self.assertEqual(self.scan("x.tar.bz2", bz2.compress(nested))["status"], "OK")


class ReferencesAndReports(OfflineCase):
    invoke = test_cli.CommandTests.invoke

    def test_onnx_nul(self) -> None:
        graph = b"".join(_pb_ld(5, _onnx_ext_tensor(name, path)) for name, path in (("a", "\0"), ("b", "../x")))
        row = self.scan("a.onnx", b"\x08\x09" + _pb_ld(7, graph))
        self.assertEqual(row["schweregrad"], "KRITISCH")
        self.assertEqual({r["region"] for r in row["regeln"]}, {"onnx.tensor:a", "onnx.tensor:b"})

    def test_shard_nul(self) -> None:
        data = json.dumps({"weight_map": {"a": "\0", "b": "../x"}}).encode()
        row = self.scan("model.safetensors.index.json", data)
        self.assertEqual(row["regeln"][0]["id"], "REF-001")
        self.assertEqual(row["abdeckung"]["shard_index"], "vollständig")
        self.assertIsNone(gc._expand_validated_dir("~/a\0b"))

    def test_surrogate_report(self) -> None:
        path = self.write("chat_template.jinja", b"__class__\\ud800")
        report = self.root / "report.html"
        rc, output, _ = self.invoke(str(path), "--json", "-", "--html", str(report))
        self.assertEqual(rc, 1)
        self.assertEqual(json.loads(output)["summary"]["exit_code"], rc)
        self.assertIn(r"\ud800", report.read_text(encoding="utf-8"))

    def test_c1_json(self) -> None:
        value = "".join(map(chr, range(127, 160)))
        text = gc._report_json({"a": value})
        self.assertFalse(any(c in text for c in value))
        self.assertEqual(json.loads(text)["a"], value)

    def test_bidi_reports(self) -> None:
        path = self.write("x.jinja", "__class__\u061c\u206a".encode())
        report = self.root / "report.html"
        rc, out, err = self.invoke(str(path), "--html", str(report))
        self.assertEqual(rc, 1)
        for text in (out + err, report.read_text(encoding="utf-8"), gc._report_json({"a": "\u061c\u206a"})):
            self.assertNotRegex(text, "[\u061c\u206a]")

    def test_cli_path_controls(self) -> None:
        path = self.write("x.gguf", gguf())
        for flag in ("--json", "--html"):
            dest = str(self.root / ("report\u061c." + flag[2:]))
            rc, out, err = self.invoke(str(path), flag, dest)
            self.assertEqual(rc, 0)
            self.assertNotIn("\u061c", out + err)
        rc, out, err = self.invoke(str(self.root / "missing\x1b.gguf"))
        self.assertEqual(rc, 2)
        self.assertNotIn("\x1b", out + err)

    def test_safetensors_large_shape(self) -> None:
        data = safetensors({"__metadata__": {"t": "__class__"},
                            "w": {"dtype": "F32", "shape": [10**2150] * 2, "data_offsets": [0, 0]}}, b"")
        row = self.scan("x.safetensors", data)
        self.assertEqual({r["id"] for r in row["regeln"]}, {"TPL-002", "FMT-001"})


class ManifestLists(OfflineCase):
    invoke = test_cli.CommandTests.invoke

    def blob(self, data: bytes) -> str:
        digest = hashlib.sha256(data).hexdigest()
        self.write("blobs/sha256-" + digest, data)
        return "sha256:" + digest

    def test_nested_lists_and_cycles(self) -> None:
        template = self.blob(b"{{ example.__class__ }}")
        leaf = self.blob(json.dumps({"layers": [{"mediaType": "image.template", "digest": template}]}).encode())
        middle = self.blob(json.dumps({"manifests": [{"digest": leaf}]}).encode())
        path = "manifests-v2/library/demo/latest"
        self.write(path, json.dumps({"manifests": [{"digest": middle}]}).encode())
        _, rows, found = gc.scan_ollama_stores([("test", str(self.root))])
        self.assertIn("TPL-002", [r.id for r in found])
        self.assertFalse(any(r["unvollstaendig"] for r in rows))
        cycle = {"digest": "sha256:" + "a" * 64}
        self.write("blobs/sha256-" + "a" * 64, json.dumps({"manifests": [cycle]}).encode())
        self.write(path, json.dumps({"manifests": [cycle, {"digest": middle}]}).encode())
        _, rows, found = gc.scan_ollama_stores([("test", str(self.root))])
        self.assertIn("TPL-002", [r.id for r in found])
        self.assertTrue(any(r["unvollstaendig"] for r in rows))

    def test_manifest_validation(self) -> None:
        path = "manifests/library/demo/latest"
        self.write(path, b'{"layers":[],"layers":[]}')
        _, rows, _ = gc.scan_ollama_stores([("test", str(self.root))])
        self.assertTrue(rows[0]["unvollstaendig"])
        for key in ("manifests", "layers"):
            self.write(path, json.dumps({key: [{"digest": "sha256:" + "0" * 64 + "\n"}]}).encode())
            _, _, found = gc.scan_ollama_stores([("test", str(self.root))])
            self.assertIn("REF-001", [r.id for r in found])

    def test_ollama_model_coverage(self) -> None:
        template = self.blob(b"{{ .Prompt }}")
        for model, result in ((b"GGUF", 2), (gguf(), 0)):
            layers = [{"mediaType": "image.model", "digest": self.blob(model)},
                      {"mediaType": "image.template", "digest": template}]
            self.write("manifests/library/demo/latest", json.dumps({"layers": layers}).encode())
            for mode in ("only", "standard", "deep"):
                code, output, _ = self.invoke("--" + mode, "--strict", "--json", "-", str(self.root))
                self.assertEqual(code, result, output)
