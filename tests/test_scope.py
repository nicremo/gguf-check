"""Regression tests for coverage and scope."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from python import gguf_check as gc
from tests import test_cli
from tests.fixtures import OfflineCase, gguf
from tests.samples import _build_gguf_raw


class ScopeTests(OfflineCase):
    invoke = test_cli.CommandTests.invoke

    def test_empty(self) -> None:
        self.assertEqual(self.invoke(str(self.root))[0], 2)

    def test_symlink(self) -> None:
        link = self.root / "link.gguf"
        link.symlink_to(self.write("real.gguf", gguf()))
        self.assertEqual(self.invoke(str(link))[0], 2)

    def test_http_failure(self) -> None:
        for response in ([], OSError("offline")):
            with patch.object(gc, "scan_hf_remote", side_effect=[response]):
                self.assertEqual(self.invoke("--hf", "fixture/model")[0], 2)

    def test_cloud_case(self) -> None:
        with patch.object(gc.sys, "platform", "darwin"):
            self.assertTrue(
                gc.is_cloud_sync_root(str(Path.home() / "Library/CloudStorage/test"))
            )

    def test_mount_boundary(self) -> None:
        self.write("mount/file.gguf", gguf())
        with patch.object(
            gc.os.path, "ismount", side_effect=lambda p: Path(p).name == "mount"
        ):
            self.assertFalse(
                gc.discover_candidates([("test", str(self.root))], mode="deep")[0]
            )

    def test_report_protects_config(self) -> None:
        source = self.write("manifests/team/demo/latest", b'{"layers":[]}')
        self.write("file.gguf", gguf())
        self.assertEqual(self.invoke(str(self.root), "--json", str(source))[0], 2)
        self.assertEqual(source.read_bytes(), b'{"layers":[]}')

    def test_partial_last_block(self) -> None:
        path = self.root / "last.gguf"
        blocks = 30842
        _build_gguf_raw(
            str(path),
            tensors=[("w", (blocks * 32,), 8, 0)],
            data_blob=bytes(34 * blocks),
        )
        result = gc.scan_candidate_file(
            gc.ScanCandidate(str(path), str(path)), mode="deep", max_zero_scale_mb=1
        )
        self.assertEqual(result["status"], "UNKLAR")

    def test_no_local_token_lookup(self) -> None:
        with patch.object(gc, "resolve_hf_token") as token, patch.object(
            gc, "run_tui_app", return_value=0
        ):
            gc.main(["--tui"])
            token.assert_not_called()
