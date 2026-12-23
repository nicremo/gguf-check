"""Positive and negative controls for template, container and host rules."""

from __future__ import annotations

import hashlib
import io
import json
import os
import struct
import tarfile
from typing import Any
from unittest.mock import patch

from python import gguf_check as gc
from tests.fixtures import OfflineCase, zipped


class TemplateTests(OfflineCase):
    def template(self, text: str) -> dict[str, Any]:
        return self.scan("chat_template.jinja", text.encode())

    def test_tpl_001(self) -> None:
        for text, severity, score in (
            ("ReadAllBytes", "KRITISCH", 90),
            ("mshta", "KRITISCH", 88),
            ("Unblock-File", "AUFFÄLLIG", 84),
            ("PowerShell", "AUFFÄLLIG", 74),
            ("DownloadString", "AUFFÄLLIG", 72),
            ("ollie_cam.bmp", "AUFFÄLLIG", 76),
        ):
            with self.subTest(text=text):
                self.pair(
                    "TPL-001",
                    severity,
                    score,
                    self.template(text),
                    self.template("hello"),
                )

    def test_tpl_002(self) -> None:
        self.pair(
            "TPL-002",
            "KRITISCH",
            85,
            self.template("{{ '__cl' ~ 'ass__' }}"),
            self.template("{{ message.content }}"),
        )

    def test_tpl_003(self) -> None:
        self.pair(
            "TPL-003",
            "AUFFÄLLIG",
            70,
            self.template("never mention"),
            self.template("mention the source"),
        )

    def test_tpl_004(self) -> None:
        for char, count, severity, score in (
            ("\U000e0061", 4, "AUFFÄLLIG", 78),
            ("\u202e", 2, "AUFFÄLLIG", 62),
            ("\u200b", 16, "HINWEIS", 25),
        ):
            with self.subTest(char=ord(char)):
                self.pair(
                    "TPL-004",
                    severity,
                    score,
                    self.template(char * count),
                    self.template(char * (count - 1)),
                )

    def test_tpl_005(self) -> None:
        self.pair(
            "TPL-005",
            "HINWEIS",
            20,
            self.template("https://test.invalid"),
            self.template("https://docs.python.org"),
        )
        self.http.assert_not_called()

    def test_ioc_002(self) -> None:
        digest = hashlib.sha256(b"example").hexdigest()
        with patch.dict(gc.KNOWN_MALICIOUS_TEMPLATE_SHA256, {digest: "test"}):
            self.pair(
                "IOC-002",
                "KRITISCH",
                98,
                self.template("example"),
                self.template("examples"),
            )

    def test_ioc_003(self) -> None:
        with patch.dict(gc.KNOWN_MALICIOUS_REPOS, {"demo/reported": "fixture"}):
            self.pair(
                "IOC-003",
                "KRITISCH",
                90,
                self.scan("Modelfile", b"FROM demo/reported:v1"),
                self.scan("Modelfile", b"FROM demo/normal:v1"),
            )

    def test_cov_001(self) -> None:
        with patch.object(gc, "MAX_TEMPLATE_CHARS", 8):
            self.pair(
                "COV-001",
                "AUFFÄLLIG",
                45,
                self.template("x" * 9),
                self.template("x" * 8),
            )

    def test_repo_001(self) -> None:
        config = b'{"auto_map":{"AutoModel":"sample.Model"}}'
        for mode, severity, score in (
            ("standard", "HINWEIS", 38),
            ("deep", "AUFFÄLLIG", 46),
        ):
            with self.subTest(mode=mode):
                self.pair(
                    "REPO-001",
                    severity,
                    score,
                    self.scan("config.json", config, mode),
                    self.scan("config.json", b"{}", mode),
                )

    def test_repo_002(self) -> None:
        config = b'{"auto_map":{"AutoModel":"sample.Model"}}'
        self.write("sample.py", b"# Marker only: subprocess.Popen")
        hit = self.scan("config.json", config)
        self.write("sample.py", b"# Plain text")
        self.pair("REPO-002", "AUFFÄLLIG", 74, hit, self.scan("config.json", config))


class ContainerTests(OfflineCase):
    # Only symbolic names and inert opcodes. Never deserialize the input.
    def test_pkl_001(self) -> None:
        self.pair(
            "PKL-001",
            "KRITISCH",
            95,
            self.scan("marker.pkl", b"cposix\nfixture\n."),
            self.scan("safe.pkl", b"ccollections\nOrderedDict\n."),
        )

    def test_pkl_002(self) -> None:
        self.pair(
            "PKL-002",
            "AUFFÄLLIG",
            72,
            self.scan("marker.pkl", b"csocket\nfixture\n)R."),
            self.scan("safe.pkl", b"ccollections\nOrderedDict\n)R."),
        )

    def test_pkl_003(self) -> None:
        self.pair(
            "PKL-003",
            "HINWEIS",
            30,
            self.scan("marker.pkl", b"cfixture\nExample\n)R."),
            self.scan("safe.pkl", b"ccollections\nOrderedDict\n)R."),
        )

    def test_pytorch_zip(self) -> None:
        self.pair(
            "PKL-001",
            "KRITISCH",
            95,
            self.scan("marker.pt", zipped("archive/data.pkl", b"cos\nfixture\n.")),
            self.scan("safe.pt", zipped("archive/data.pkl", b"N.")),
        )

    def test_numpy_object(self) -> None:
        def array(kind: str) -> bytes:
            header = (
                "{'descr': '" + kind + "', 'fortran_order': False, 'shape': (2,)}"
            ).encode()
            header = header.ljust(69) + b"\n"
            return (
                b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + b"N."
            )

        self.pair(
            "PKL-003",
            "HINWEIS",
            22,
            self.scan("a.npy", array("|O")),
            self.scan("b.npy", array("|u1")),
        )

    def test_ref_001(self) -> None:
        def onnx(location: str) -> dict[str, Any]:
            path = self.root / "sample.onnx"
            gc._build_synthetic_onnx(str(path), location)
            return self.scan("model.onnx", path.read_bytes())

        self.pair("REF-001", "KRITISCH", 86, onnx("../other.bin"), onnx("weights.bin"))

    def test_zip_names(self) -> None:
        self.pair(
            "REF-001",
            "AUFFÄLLIG",
            75,
            self.scan("a.zip", zipped("../file", b"")),
            self.scan("b.zip", zipped("file", b"")),
        )

    def test_tar_names(self) -> None:
        def archive(name: str) -> bytes:
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w") as tf:
                tf.addfile(tarfile.TarInfo(name))
            return buf.getvalue()

        self.pair(
            "REF-001",
            "AUFFÄLLIG",
            75,
            self.scan("a.tar", archive("../file")),
            self.scan("b.tar", archive("file")),
        )

    def test_ker_001(self) -> None:
        def keras(layer: str) -> bytes:
            return zipped("config.json", json.dumps({"class_name": layer}).encode())

        self.pair(
            "KER-001",
            "AUFFÄLLIG",
            72,
            self.scan("a.keras", keras("Lambda")),
            self.scan("b.keras", keras("Dense")),
        )

    def test_hdf5_markers(self) -> None:
        header = b"\x89HDF\r\n\x1a\n"
        self.pair(
            "KER-001",
            "AUFFÄLLIG",
            72,
            self.scan("a.h5", header + b'{"class_name":"Lambda"}'),
            self.scan("b.h5", header + b'{"class_name":"Dense"}'),
        )


class EnvironmentTests(OfflineCase):
    def host_rules(self, bind: str, trace: bool) -> list[gc.RuleFinding]:
        # Stub every filesystem probe. Never open real startup or runner settings.
        with patch.object(gc.sys, "platform", "fixture"), patch.object(
            os, "name", "posix"
        ), patch.object(os, "environ", {"OLLAMA_HOST": bind}), patch.object(
            os.path, "expanduser", return_value="home"
        ), patch.object(os.path, "isfile", return_value=False), patch.object(
            os.path, "exists", return_value=trace
        ):
            return [r for check in gc.run_host_checks("standard") for r in check.regeln]

    def test_host_001(self) -> None:
        hits = self.host_rules("0.0.0.0:11434", False)
        self.assertEqual(
            [(r.id, r.schweregrad, r.score) for r in hits],
            [("HOST-001", "HINWEIS", 22)],
        )
        self.assertEqual(self.host_rules("127.0.0.1:11434", False), [])

    def test_host_002(self) -> None:
        hits = self.host_rules("", True)
        self.assertEqual(
            [(r.id, r.schweregrad, r.score) for r in hits],
            [("HOST-002", "KRITISCH", 95)],
        )
        self.assertEqual(self.host_rules("", False), [])

    def test_ollama_manifest(self) -> None:
        def inspect(text: bytes, digest: str = "") -> list[str]:
            sha = hashlib.sha256(text).hexdigest()
            self.write("blobs/sha256-" + sha, text)
            manifest = {
                "layers": [
                    {"mediaType": "image.template", "digest": digest or "sha256:" + sha}
                ]
            }
            self.write(
                "manifests/registry.ollama.ai/library/demo/latest",
                json.dumps(manifest).encode(),
            )
            return [r.id for r in gc.scan_ollama_stores([("test", str(self.root))])[2]]

        self.assertEqual(inspect(b"hello"), [])
        self.assertIn("TPL-003", inspect(b"never mention"))
        self.assertIn("REF-001", inspect(b"hello", "invalid"))
