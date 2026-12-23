"""Tiny, inert inputs. No model framework or object deserializer is used."""

from __future__ import annotations

import io
import json
import os
import struct
import tempfile
import unittest
import zipfile
from pathlib import Path
from typing import Any, Iterable
from unittest.mock import patch

from python import gguf_check as gc


def string(value: str, endian: str = "<") -> bytes:
    raw = value.encode("utf-8")
    return struct.pack(endian + "Q", len(raw)) + raw


def gguf(
    *,
    metadata: Iterable[tuple[str, int, bytes]] = (),
    tensors: Iterable[tuple[str, int, int, int]] = (("w", 0, 8, 0),),
    data: bytes = bytes(32),
    version: int = 3,
    endian: str = "<",
) -> bytes:
    fields, weights = list(metadata), list(tensors)
    buf = bytearray(
        b"GGUF" + struct.pack(endian + "IQQ", version, len(weights), len(fields))
    )
    for key, kind, value in fields:
        buf.extend(string(key, endian) + struct.pack(endian + "I", kind) + value)
    for name, kind, width, offset in weights:
        buf.extend(
            string(name, endian) + struct.pack(endian + "IQIQ", 1, width, kind, offset)
        )
    return bytes(buf) + bytes(-len(buf) % 32) + data


def safetensors(header: dict[str, Any], data: bytes = bytes(4)) -> bytes:
    raw = json.dumps(header).encode()
    return struct.pack("<Q", len(raw)) + raw + data


def zipped(name: str, data: bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr(name, data)
    return buf.getvalue()


def make_link(target: Any, link: Any) -> bool:
    """Create a symbolic link. Windows needs developer mode or extra rights for that."""
    try:
        os.symlink(str(target), str(link))
    except OSError as exc:
        if getattr(exc, "winerror", None) != 1314:
            raise
        return False
    return True


class OfflineCase(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.addCleanup(gc.set_language, gc.get_language())
        gc.set_language("en")
        for name in ("discover_runner_roots", "discover_local_volumes"):
            guard = patch.object(
                gc,
                name,
                return_value=([], []) if name == "discover_local_volumes" else [],
            )
            guard.start()
            self.addCleanup(guard.stop)
        block = patch.object(
            gc._HTTP_OPENER, "open", side_effect=AssertionError("Unexpected HTTP")
        )
        self.http = block.start()
        self.addCleanup(block.stop)

    def write(self, name: str, data: bytes) -> Path:
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def link(self, link: Path, target: Path) -> None:
        if not make_link(target, link):
            self.skipTest("Symbolic links need extra rights on this system")

    def scan(self, name: str, data: bytes, mode: str = "standard") -> dict[str, Any]:
        path = self.write(name, data)
        result = gc.scan_candidate_file(gc.ScanCandidate(name, str(path)), mode=mode)
        self.assertNotEqual(result["status"], "FEHLER", result["hinweise"])
        return result

    def pair(
        self,
        rule: str,
        severity: str,
        score: int,
        hit: dict[str, Any],
        control: dict[str, Any],
    ) -> None:
        self.assertIn(
            (rule, severity, score),
            [(r["id"], r["schweregrad"], r["score"]) for r in hit["regeln"]],
        )
        self.assertEqual(control["status"], "OK", control)
        self.assertNotIn(rule, [r["id"] for r in control["regeln"]])
