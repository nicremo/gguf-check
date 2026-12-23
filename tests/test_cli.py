"""Public CLI and report contracts with no automatic host discovery."""

from __future__ import annotations

import io
import json
import os
import signal
import subprocess
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any
from unittest.mock import patch

from python import gguf_check as gc
from tests.fixtures import OfflineCase, gguf

SCRIPT = Path(gc.__file__).resolve()


class CommandTests(OfflineCase):
    def invoke(self, *args: str) -> tuple[int, str, str]:
        output, error = io.StringIO(), io.StringIO()
        with redirect_stdout(output), redirect_stderr(error), patch.object(
            gc, "resolve_hf_token", return_value=None
        ), patch.object(
            gc, "init_platform_cloud_guard", return_value="fixture"
        ), patch.object(
            gc, "run_host_checks", side_effect=AssertionError("Unexpected host scan")
        ):
            code = gc.main(["--workers", "1", "--no-color", *args])
        self.http.assert_not_called()
        return code, output.getvalue(), error.getvalue()

    def test_exit_clean(self) -> None:
        path = self.write("clean.gguf", gguf())
        before = path.stat().st_mtime_ns
        self.assertEqual(self.invoke(str(path))[0], 0)
        self.assertEqual(path.read_bytes(), gguf())
        self.assertEqual(path.stat().st_mtime_ns, before)

    def test_exit_hint(self) -> None:
        path = self.write("chat_template.jinja", b"https://fixture.invalid")
        code, stdout, _ = self.invoke(str(path), "--json", "-")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(stdout)["files"][0]["severity"], "INFO")

    def test_exit_finding(self) -> None:
        path = self.write("sample.gguf", gguf() + b"x")
        self.assertEqual(self.invoke(str(path))[0], 1)

    def test_exit_missing(self) -> None:
        self.assertEqual(self.invoke(str(self.root / "missing.gguf"))[0], 2)

    def test_exit_usage(self) -> None:
        self.assertEqual(self.invoke("--workers", "0")[0], 2)

    def test_exit_all_failed(self) -> None:
        self.assertEqual(self.invoke(str(self.write("broken.gguf", b"GGUF")))[0], 2)

    def test_exit_interrupted(self) -> None:
        previous = signal.getsignal(signal.SIGINT)

        def stop(*args: Any, **kwargs: Any) -> tuple[list, gc.DiscoveryStats]:
            # Exercise the installed handler without sending signals to the test runner.
            handler = signal.getsignal(signal.SIGINT)
            self.assertTrue(callable(handler))
            handler(signal.SIGINT, None)
            self.assertTrue(kwargs["stop_event"].is_set())
            return [], gc.DiscoveryStats()

        with patch.object(gc, "discover_candidates", side_effect=stop):
            code, out, _ = self.invoke(str(self.root), "--json", "-")
        self.assertEqual(code, 130)
        self.assertTrue(json.loads(out)["statistics"]["interrupted"])
        self.assertEqual(signal.getsignal(signal.SIGINT), previous)

    def test_export_cannot_replace_input(self) -> None:
        path = self.write("sample.gguf", gguf())
        self.assertEqual(self.invoke(str(path), "--json", str(path))[0], 2)
        self.assertEqual(path.read_bytes(), gguf())

    def test_conflicting_outputs(self) -> None:
        target = str(self.root / "out")
        self.assertEqual(self.invoke("--json", target, "--html", target)[0], 2)
        self.assertFalse(Path(target).exists())

    def test_json_stdout_in_both_languages(self) -> None:
        path = self.write("sample.gguf", gguf() + b"x")
        for flag, files, rules, severity, label, summary, exit_key in (
            ("-en", "files", "rules", "severity", "SUSPICIOUS", "summary", "exit_code"),
            (
                "-de",
                "dateien",
                "regeln",
                "schweregrad",
                "AUFFÄLLIG",
                "zusammenfassung",
                "exitcode",
            ),
        ):
            with self.subTest(flag=flag):
                code, out, err = self.invoke(str(path), flag, "--json", "-")
                self.assertEqual(code, 1)
                self.assertIn(label, err)
                self.assertNotIn("\x1b", out)
                report = json.loads(out)
                self.assertEqual(report["schema_version"], 2)
                self.assertEqual(report[summary][exit_key], code)
                self.assertEqual(len(report[files]), 1)
                entry = report[files][0]
                self.assertEqual(entry[severity], label)
                self.assertEqual(entry[rules][0]["id"], "BIN-002")
                self.assertEqual(entry[rules][0]["offset"], len(gguf()))

    def test_html_and_json_files(self) -> None:
        path = self.write("chat_template.jinja", b"<example> never mention")
        for lang in ("en", "de"):
            with self.subTest(lang=lang):
                page = self.root / (lang + ".html")
                data = self.root / (lang + ".json")
                code, _, _ = self.invoke(
                    str(path), "--lang", lang, "--html", str(page), "--json", str(data)
                )
                self.assertEqual(code, 1)
                html = page.read_text(encoding="utf-8")
                self.assertIn('<html lang="' + lang + '">', html)
                self.assertIn("&lt;example&gt;", html)
                self.assertNotIn("<example>", html)
                self.assertIn("TPL-003", html)
                self.assertIn("SUSPICIOUS" if lang == "en" else "AUFFÄLLIG", html)
                self.assertIn(
                    "files" if lang == "en" else "dateien",
                    json.loads(data.read_text(encoding="utf-8")),
                )

    def test_local_scan_offline_in_isolated_process(self) -> None:
        path = self.write("tiny.gguf", gguf())
        # Audit from before scanner imports. Check the event list even if a module catches errors.
        script = """
import runpy, sys
blocked = []
def audit(event, args):
    if event.startswith(('socket.', 'urllib.', 'subprocess.', 'pickle.find_class')):
        blocked.append(event)
        raise RuntimeError(event)
sys.addaudithook(audit)
sys.argv = sys.argv[1:]
try:
    runpy.run_path(sys.argv[0], run_name='__main__')
finally:
    if blocked:
        raise AssertionError(blocked)
"""
        env = {k: os.environ[k] for k in ("SYSTEMROOT", "WINDIR") if k in os.environ}
        env.update(HOME=str(self.root), USERPROFILE=str(self.root))
        proc = subprocess.run(
            [
                sys.executable,
                "-IB",
                "-c",
                script,
                str(SCRIPT),
                str(path),
                "--json",
                "-",
            ],
            check=False,
            cwd=self.root,
            env=env,
            capture_output=True,
            timeout=20,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(json.loads(proc.stdout)["files"][0]["severity"], "OK")

    def test_cli_self_test(self) -> None:
        code, output, _ = self.invoke("--self-test")
        self.assertEqual(code, 0)
        self.assertGreaterEqual(output.count("[PASS]"), 20)
        self.assertNotIn("[FAIL]", output)

    def test_tui_self_test_without_terminal(self) -> None:
        with patch.object(gc, "init_platform_cloud_guard", return_value="fixture"):
            app = gc.GGUFCheckTUI(use_color=False)
        app.scan_mode_key = "selftest"
        app._run_selftest_in_tui(app._ev_q)
        app.drain_events()
        self.assertTrue(app.scan_done)
        self.assertGreaterEqual(len(app.results), 15)
        self.assertEqual(app.exit_code, 0)
