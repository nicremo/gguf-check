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

    def test_explicit_mixed_empty(self) -> None:
        empty = self.root / "empty"
        empty.mkdir()
        good = self.write("good.gguf", gguf())
        self.assertEqual(self.invoke(str(empty), str(good))[0], 2)

    def test_ollama_missing_layer(self) -> None:
        self.write(
            "manifests/team/demo/latest",
            json.dumps(
                {
                    "layers": [
                        {
                            "digest": "sha256:" + "a" * 64,
                            "mediaType": "application/vnd.ollama.image.template",
                        }
                    ]
                }
            ).encode(),
        )
        self.write("good.gguf", gguf())
        code, out, _ = self.invoke(str(self.root), "--strict", "--json", "-")
        self.assertEqual(code, 2)
        self.assertTrue(json.loads(out)["ollama_templates"][0]["incomplete"])

    def test_snapshot_alias_context(self) -> None:
        cache = self.root / "models--fixture--sample"
        blob = self.write(
            "models--fixture--sample/blobs/abcd",
            b'{"auto_map":{"AutoModel":"team/sample--code.Example"}}',
        )
        snap = cache / "snapshots" / "main"
        snap.mkdir(parents=True)
        for name in ("tokenizer_config.json", "config.json"):
            (snap / name).symlink_to(blob)
        code, out, _ = self.invoke(
            str(snap / "tokenizer_config.json"),
            str(snap / "config.json"),
            "--json",
            "-",
        )
        self.assertEqual(code, 1)
        self.assertIn("REPO-002", out)

    def test_report_alias(self) -> None:
        self.assertEqual(
            self.invoke(
                str(self.write("model.gguf", gguf())),
                "--json",
                str(self.root / "report"),
                "--html",
                str(self.root / "report"),
            )[0],
            2,
        )

    def test_ollama_manifest_html(self) -> None:
        self.write("manifests/team/demo/latest", b'{"layers":[{"digest":"invalid"}]}')
        page = self.root / "report.html"
        code, out, _ = self.invoke(str(self.root), "--html", str(page), "--json", "-")
        self.assertEqual(code, 1)
        self.assertIn("REF-001", out)
        self.assertIn("REF-001", page.read_text())

    def test_snippet_position(self) -> None:
        text = "a" * 100 + "{{ x.__class__ }}"
        rule = gc.analyze_template_text(text, "test")[0][0]
        self.assertEqual(rule.offset, text.index("__class__"))

    def test_resolved_blob_must_remain_regular(self) -> None:
        blob = self.root / "blob"
        blob.symlink_to(self.write("other.gguf", gguf()))
        candidate = gc.ScanCandidate("model.gguf", str(blob), is_hf_link=True)
        result = gc.scan_candidate_file(candidate, mode="only")
        self.assertEqual(result["status"], "FEHLER")
        with patch.object(gc.os, "O_NOFOLLOW", 0, create=True):
            result = gc.scan_candidate_file(candidate, mode="only")
            self.assertEqual(result["status"], "FEHLER")

    def test_multibyte_template_limit(self) -> None:
        self.write("blobs/sha256-" + "a" * 64, ("ü" * 33).encode())
        self.write(
            "manifests/team/demo/latest",
            json.dumps(
                {
                    "layers": [
                        {
                            "digest": "sha256:" + "a" * 64,
                            "mediaType": "application/vnd.ollama.image.template",
                        }
                    ]
                }
            ).encode(),
        )
        with patch.object(gc, "MAX_TEMPLATE_CHARS", 32):
            _, layers, rules = gc.scan_ollama_stores([("test", str(self.root))])
        self.assertIn("COV-001", [r.id for r in rules])
        self.assertTrue(layers[0]["unvollstaendig"])

    def test_invalid_manifest_layers(self) -> None:
        self.write("manifests/team/demo/latest", b'{"layers":[null]}')
        self.write("good.gguf", gguf())
        self.assertEqual(self.invoke(str(self.root), "--strict")[0], 2)

    def test_digest_evidence_language(self) -> None:
        self.write("manifests/team/demo/latest", b'{"layers":[{"digest":"bad"}]}')
        _, _, rules = gc.scan_ollama_stores([("test", str(self.root))])
        self.assertIn("Invalid", rules[0].beleg)
