"""User-visible outcomes, exports and target accounting."""

from __future__ import annotations

import json
import os
import unittest
from unittest.mock import patch

from python import gguf_check as gc
from python.gguf_check import discover_local_volumes
from tests import test_cli
from tests.fixtures import OfflineCase, gguf


class ResultTests(OfflineCase):
    invoke = test_cli.CommandTests.invoke

    def test_each_store_is_counted_separately(self) -> None:
        self.write("one/blobs/sha256-" + "a" * 64, b"hello")
        self.write(
            "one/manifests/team/demo/main",
            json.dumps(
                {
                    "layers": [
                        {"digest": "sha256:" + "a" * 64, "mediaType": "demo.template"}
                    ]
                }
            ).encode(),
        )
        (self.root / "two" / "manifests").mkdir(parents=True)
        a, b = str(self.root / "one"), str(self.root / "two")
        self.assertEqual(self.invoke(a)[0], 0)
        self.assertEqual(self.invoke(a, b)[0], 2)

    def test_empty_results(self) -> None:
        app = gc.GGUFCheckTUI(use_color=False)
        app.screen = "results"
        app.scan_done = True
        app.exit_code = 2
        app.disc_stats.skipped_permission = 3
        app.disc_stats.skipped_cloud = 2
        for lang, msg in [("en", "No files checked"), ("de", "Keine Dateien geprüft")]:
            gc.set_language(lang)
            text = "\n".join(app.render_frame(80, 24))
            self.assertIn(msg, text)
            self.assertIn("Exit 2", text)
            self.assertIn("Cloud 2", text)
            self.assertIn("3", text.split("Cloud 2")[0].splitlines()[-1])

    def test_mixed_results(self) -> None:
        app = gc.GGUFCheckTUI(use_color=False)
        app.scan_done = True
        app.screen = "results"
        app.results = [
            {
                "datei": "x",
                "schweregrad": "OK",
                "abdeckung": {"dateiende": "Stichprobe"},
            }
        ]
        app.ollama_tpls = [{"verdaechtig": ["fixture"]}, {"unvollstaendig": True}]
        app.host_checks = [
            gc.HostCheckResult("TEST", "Test", "fixture", "FEHLER", "no access")
        ]
        for lang, sample in [("en", "Sample"), ("de", "Stichprobe")]:
            gc.set_language(lang)
            text = "\n".join(app.render_frame(80, 24))
            for expected in ("4 System !", "Ollama 1", "OK*", sample):
                self.assertIn(expected, text)
            self.assertIn(
                "2", next(line for line in text.splitlines() if "Ollama 1" in line)
            )

    def test_compact_targets(self) -> None:
        app = gc.GGUFCheckTUI(use_color=False)
        app.results = [{"datei": str(i), "schweregrad": "OK"} for i in range(250)]
        app.host_checks = [
            gc.HostCheckResult(
                "TEST", "x" * 42, "fixture", "FEHLER", "x " * 25 + "unreadable"
            )
        ]
        for lang in ("en", "de"):
            gc.set_language(lang)
            for screen in ("wizard", "results", "system"):
                app.screen = screen
                frame = app.render_frame(80, 24)
                with self.subTest(lang=lang, screen=screen):
                    for left, top, right, bottom, *_ in app._click_targets:
                        self.assertTrue(
                            1 <= left <= right <= 80 and 1 <= top <= bottom <= 24
                        )
                    if screen == "results":
                        self.assertIn(
                            "q Quit" if lang == "en" else "q Beenden", frame[-1]
                        )
                        self.assertIn("System", frame[2])
                    if screen == "system":
                        self.assertIn("unreadable", "\n".join(frame))
                    if screen == "wizard":
                        self.assertNotIn("· Cl ", "\n".join(frame))

    def test_return_hint(self) -> None:
        app = gc.GGUFCheckTUI(use_color=False)
        app.scan_done = True
        self.assertIn("] Results", app.render_frame(80, 24)[-1])
        app.handle_event("KEY", "]")
        self.assertEqual(app.screen, "results")

    def test_html_outcomes(self) -> None:
        row = self.scan("control.gguf", gguf())
        row.update(schweregrad="UNKLAR", hinweise=["short file"])
        report = {
            "dateien": [row],
            "ollama_vorlagen": [
                {
                    "modell": "test",
                    "unvollstaendig": True,
                    "hinweise": ["missing <part>"],
                }
            ],
            "system_pruefungen": [
                gc.HostCheckResult(
                    "TEST", "Test", "fixture", "FEHLER", "no access"
                ).to_dict()
            ],
        }
        page = gc.render_html_report(report)
        for text in (
            "short file",
            "missing &lt;part&gt;",
            'pill unk">ERROR',
            "Unclear / Error",
        ):
            self.assertIn(text, page)
        self.assertNotIn("No suspicious or critical file findings", page)
        rule = self.scan("x.jinja", b"{{ x.__class__ }}")["regeln"][0]
        report["ollama_vorlagen"].append({"modell": "template", "regeln": [rule]})
        self.assertIn(
            "<b>1</b><span>Suspicious / Critical", gc.render_html_report(report)
        )

    def test_json_direction_characters(self) -> None:
        name = "ä\u202e\u2066\U000e0061.gguf"
        path = self.write(name, gguf())
        _, output, _ = self.invoke(str(path), "--json", "-")
        self.assertIn(name, json.loads(output)["files"][0]["file"])
        self.assertIn("ä", output)
        self.assertFalse(any(c in output for c in name[1:4]))

    def test_repeat_self_test_report(self) -> None:
        path = self.root / "self.json"
        for _ in range(2):
            self.assertEqual(self.invoke("--self-test", "--json", str(path))[0], 0)
            self.assertTrue(json.loads(path.read_text())["self_test"]["passed"])

    def test_export_format_collision(self) -> None:
        src = str(self.write("model.gguf", gguf()))
        for first, second in [("--html", "--json"), ("--json", "--html")]:
            out = self.root / first[2:]
            self.assertEqual(self.invoke(src, first, str(out))[0], 0)
            data = out.read_bytes()
            self.assertEqual(self.invoke(src, second, str(out))[0], 2)
            self.assertEqual(out.read_bytes(), data)

    def test_english_diagnostics(self) -> None:
        self.assertEqual(
            gc.tr_cov_val("vollständig (3 relevante Mitglieder)"),
            "complete (3 relevant entries)",
        )
        self.assertEqual(
            gc.tr_cov_val("unbekannte npy-Version 4"), "unknown NPY version 4"
        )
        with self.assertRaisesRegex(ValueError, "10 bytes"):
            gc._pb_read_varint(b"\x80" * 10, 0, 10)
        with patch.object(gc.sys, "platform", "darwin"), patch.object(
            gc.os, "name", "posix"
        ), patch.object(os.path, "isdir", return_value=False):
            self.assertEqual(discover_local_volumes()[0][0][0], "Startup volume")

    @unittest.skipUnless(os.name == "posix", "PTY")
    def test_inspector_control_characters(self) -> None:
        import pty
        import select

        master, slave = pty.openpty()
        self.addCleanup(os.close, master)
        self.addCleanup(os.close, slave)
        app = gc.GGUFCheckTUI(use_color=False)
        app.screen = "results"
        source = "evil\x1b]0;title\x07\u202e\x1b[41mBG"
        app.results = [
            {
                "datei": "file.gguf",
                "herkunft": {"anbieter": source},
                "schweregrad": "OK",
            }
        ]
        with os.fdopen(os.dup(slave), "w") as out, patch.object(gc.sys, "stdout", out):
            gc.RawTerminal(no_color=True).present(
                [line for line in app.render_frame(80, 24) if "evil" in line]
            )
        self.assertTrue(select.select([master], [], [], 1)[0])
        data = os.read(master, 65536)
        self.assertIn(b"evil", data)
        for value in (b"\x1b]", b"\x07", b"\x1b[41m", "\u202e".encode()):
            self.assertNotIn(value, data)
