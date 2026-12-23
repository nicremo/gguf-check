"""CLI, terminal lifecycle and safe-reader contracts."""

from __future__ import annotations

import bz2
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import unittest
from unittest.mock import patch

from python import gguf_check as gc
from tests import test_cli
from tests.fixtures import OfflineCase, gguf, zipped
from tests.test_remote import Response


class RobustnessTests(OfflineCase):
    invoke = test_cli.CommandTests.invoke

    def test_disconnect(self) -> None:
        if os.name == "nt":
            self.skipTest("POSIX")
        terminal = gc.RawTerminal()
        terminal._fd = 9
        with patch("select.select", return_value=([9], [], [])), patch(
            "os.read", return_value=b""
        ):
            self.assertEqual(terminal.read_event(), ("EOF", None))

    @unittest.skipIf(os.name == "nt", "Windows forbids control characters in names")
    def test_untrusted_path(self) -> None:
        path = self.write("file\t\x1b]0;fixture\x07\u202e.gguf", gguf())
        page = self.root / "report.html"
        _, out, _ = self.invoke(str(path), "--html", str(page))
        for output in (
            out,
            page.read_text(),
            gc.GGUFCheckTUI()._disp_path(str(path)),
            gc.escape_terminal(str(path)),
        ):
            with self.subTest(sample=output[:10]):
                self.assertFalse(
                    any(c in output for c in ("\x07", "\x1b]0;", "\u202e", "\t"))
                )

    def test_plain_ui(self) -> None:
        app = gc.GGUFCheckTUI(use_color=False)
        lines = app.render_frame(120, 32)
        row = next(i for i, s in enumerate(lines, 1) if "Group Ollama" in s)
        self.assertEqual(
            [
                y
                for _, y, _, _, kind, _ in app._click_targets
                if kind.startswith("opt_")
            ],
            [row] * 3,
        )
        self.assertIn("[1 Start]", lines[0])
        app.show_help = True
        app.handle_event("KEY", "x")
        self.assertFalse(app.show_help)

    def test_language_alias(self) -> None:
        path = self.write("x.gguf", gguf())
        self.assertIn(
            "dateien",
            json.loads(self.invoke(str(path), "--language", "de", "--json", "-")[1]),
        )

    def test_self_test_json(self) -> None:
        code, out, _ = self.invoke("--self-test", "--json", "-")
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(out)["self_test"]["passed"])

    def test_invalid_budget(self) -> None:
        path = self.write("x.gguf", gguf())
        for arg, n in [
            ("--max-zero-scale-mb", "-1"),
            ("--max-file-seconds", "0"),
            ("--max-file-seconds", "nan"),
        ]:
            with self.subTest(arg=arg, n=n):
                code, _, err = self.invoke(str(path), arg, n)
                self.assertEqual(code, 2)
                self.assertIn(arg, err)

    def test_range_lengths(self) -> None:
        for cr, data in [
            ("bytes 0-5/8", b"ab"),
            ("bytes 0-1/8", b"a"),
            ("bytes 0-1/1", b"ab"),
        ]:
            self.http.side_effect = [Response(data, 206, {"Content-Range": cr}) for _ in range(2)]
            with self.subTest(cr=cr), self.assertRaises(RuntimeError):
                gc.http_fetch_range_strict("https://test.invalid", 0, 1)

    def test_paginated_tree(self) -> None:
        self.http.side_effect = [
            Response(
                b"[]",
                200,
                {
                    "Link": '<https://huggingface.co/api/models/a/b/tree/main?cursor=2>; rel="next"'
                },
            ),
            Response(b"[]", 200, {}),
        ]
        gc.scan_hf_remote("a/b")
        self.assertEqual(self.http.call_count, 2)

    def test_remote_templates(self) -> None:
        data = json.dumps({"chat_template": [{"template": "cmd /c d.exe"}]}).encode()
        tree = [{"type": "file", "path": "tokenizer_config.json", "size": len(data)}]
        self.http.side_effect = [
            io.BytesIO(json.dumps(tree).encode()),
            Response(data, 200, {"Content-Length": str(len(data))}),
        ]
        self.assertEqual(gc.scan_hf_remote("a/b")[0]["status"], "AUFFÄLLIG")

    def test_archive_limits(self) -> None:
        with patch.object(gc, "MAX_ARCHIVE_MEMBERS", 0):
            self.assertEqual(
                self.scan("x.zip", zipped("notes", b""))["status"], "UNKLAR"
            )

    def test_bz2_cap(self) -> None:
        with patch.object(gc, "MAX_PICKLE_BYTES", 2):
            self.assertEqual(
                self.scan("x.pkl", bz2.compress(b"N.N."))["status"], "UNKLAR"
            )

    def test_metadata_only(self) -> None:
        raw = gguf(tensors=[], data=b"")
        self.assertEqual(self.scan("meta.gguf", raw[:24])["status"], "OK")

    def test_template_snippet(self) -> None:
        rule = gc.analyze_template_text("x" * 300 + "{{ x.__class__ }}", "fixture")[0][
            0
        ]
        self.assertIn("__class__", rule.beleg)

    def test_invalid_mcp(self) -> None:
        with patch.object(gc.sys, "platform", "fixture"), patch.dict(
            os.environ, {}, clear=True
        ), patch.object(
            gc.os.path, "isfile", side_effect=lambda p: p.endswith("mcp.json")
        ), patch.object(gc, "_safe_read_small_json", return_value=None):
            mcp = next(h for h in gc.run_host_checks("standard") if h.id == "AI-MCP")
            self.assertFalse(mcp.regeln)
            self.assertNotEqual(mcp.status, "FERTIG")

    @unittest.skipUnless(shutil.which("node"), "Node required for launcher")
    def test_bad_override(self) -> None:
        result = subprocess.run(
            [
                "node",
                str(test_cli.SCRIPT.parents[1] / "bin/gguf-check.js"),
                "--version",
            ],
            capture_output=True,
            # Node needs SystemRoot on Windows, so keep the inherited environment.
            env=dict(os.environ, GGUF_CHECK_PYTHON=str(self.root / "missing")),
            timeout=10,
        )
        self.assertEqual(result.returncode, 127)

    @unittest.skipIf(os.name == "nt", "POSIX")
    def test_closed_pipe(self) -> None:
        read, write = os.pipe()
        os.close(read)
        with os.fdopen(write, "wb") as stream:
            result = subprocess.run(
                [sys.executable, "-B", str(test_cli.SCRIPT), "--help"],
                stdout=stream,
                stderr=subprocess.PIPE,
                timeout=10,
            )
        self.assertNotIn(b"BrokenPipeError", result.stderr)
        self.assertNotEqual(result.returncode, 1)

    @unittest.skipUnless(os.name == "posix" and shutil.which("node"), "POSIX launcher")
    def test_launcher_signal_and_terminal(self) -> None:
        import pty
        import select
        import termios

        master, slave = pty.openpty()
        self.addCleanup(os.close, master)
        self.addCleanup(os.close, slave)
        before = termios.tcgetattr(slave)
        launch = test_cli.SCRIPT.parents[1] / "bin/gguf-check.js"
        env = {
            "PATH": os.environ["PATH"],
            "HOME": str(self.root),
            "GGUF_CHECK_PYTHON": sys.executable,
        }
        with subprocess.Popen(
            ["node", str(launch), "--tui"],
            env=env,
            stdin=slave,
            stdout=slave,
            stderr=slave,
        ) as proc:
            pid = None
            try:
                # Wait until the first frame has fully drained into the PTY.
                frame = bytearray()
                deadline = time.monotonic() + 5
                while b"2026l" not in frame and time.monotonic() < deadline:
                    if select.select([master], [], [], 0.1)[0]:
                        frame.extend(os.read(master, 65536))
                self.assertIn(b"1049h", frame)
                self.assertIn(b"2026l", frame)
                pid = int(
                    subprocess.check_output(
                        ["pgrep", "-P", str(proc.pid)]
                    ).splitlines()[0]
                )
                proc.terminate()
                deadline = time.monotonic() + 4
                while proc.poll() is None and time.monotonic() < deadline:
                    if select.select([master], [], [], 0.05)[0]:
                        os.read(master, 65536)
                self.assertEqual(proc.poll(), 143)
                after = termios.tcgetattr(slave)
                # macOS can set PENDIN while an input queue is waiting.
                mask = termios.ECHO | termios.ISIG | termios.ICANON | termios.IEXTEN
                self.assertEqual(after[3] & mask, before[3] & mask)
                self.assertEqual(after[:3], before[:3])
            finally:
                if proc.poll() is None:
                    proc.kill()
                if pid is not None and proc.returncode != 143:
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass

    @unittest.skipUnless(os.name == "posix" and shutil.which("node"), "POSIX launcher")
    def test_signalled_child(self) -> None:
        # Simulate the event from Node without running a replacement interpreter.
        script = """
        const cp = require('child_process');
        cp.spawnSync = () => ({status: 0});
        cp.spawn = () => {
          const child = new (require('events').EventEmitter)();
          process.nextTick(() => child.emit('exit', null, 'SIGTERM'));
          return child;
        };
        require(process.argv[1]);
        """
        proc = subprocess.run(
            [
                "node",
                "-e",
                script,
                str(test_cli.SCRIPT.parents[1] / "bin/gguf-check.js"),
            ],
            env={"PATH": os.environ["PATH"]},
            timeout=5,
            capture_output=True,
        )
        self.assertEqual(proc.returncode, 143)

    def test_worker_failure(self) -> None:
        path = self.write("x.gguf", gguf())
        with patch.object(
            gc, "scan_candidate_file", side_effect=RuntimeError("fixture")
        ):
            self.assertEqual(self.invoke(str(path))[0], 2)

    def test_archive_budget(self) -> None:
        path = self.write("x.zip", zipped("fixture", b"1234"))
        with gc.SafeFileReader(str(path), byte_budget=3) as reader:
            with self.assertRaises(gc.ScanLimitError):
                gc._ArchiveView(reader).read(4)

    def test_cancelled(self) -> None:
        stop = gc.threading.Event()
        stop.set()
        path = self.write("x.gguf", gguf())
        row = gc.scan_candidate_file(
            gc.ScanCandidate(str(path), str(path)), stop_event=stop
        )
        self.assertEqual(row["status"], "UNKLAR")

    def test_windows_failure_sentinel(self) -> None:
        from unittest.mock import Mock

        dll = Mock()
        dll.kernel32.GetFileAttributesW.return_value = 0xFFFFFFFF
        with patch.object(gc.ctypes, "windll", dll, create=True), patch.object(
            gc.os, "name", "nt"
        ), patch.object(gc, "win_long_path", return_value="fixture"):
            self.assertFalse(gc.is_windows_reparse_point("fixture"))
            self.assertIs(dll.kernel32.GetFileAttributesW.restype, gc.ctypes.c_uint32)

    def test_no_color_filters(self) -> None:
        app = gc.GGUFCheckTUI(use_color=False)
        app.screen = "results"
        app.results = [self.scan("x.gguf", gguf())]
        app.scan_done = True
        row = app.render_frame(120, 32)[2]
        self.assertRegex(row, r"\[[^]]+\]")

    def test_header_budget(self) -> None:
        with patch.object(gc, "MAX_GGUF_HEADER_BUDGET", 25):
            self.assertEqual(self.scan("x.gguf", gguf())["status"], "UNKLAR")

    def test_zip_directory_limit_precedes_object_creation(self) -> None:
        payload = zipped("notes", b"")
        with patch.object(gc, "MAX_ARCHIVE_MEMBERS", 0), patch.object(
            gc.zipfile, "ZipInfo", wraps=gc.zipfile.ZipInfo
        ) as info:
            result = self.scan("x.zip", payload)
            info.assert_not_called()
            self.assertEqual(result["status"], "UNKLAR")

    def test_tar_partial_member(self) -> None:
        stream = io.BytesIO()
        with gc.tarfile.open(fileobj=stream, mode="w") as archive:
            member = gc.tarfile.TarInfo("x.pkl")
            member.size = 2
            archive.addfile(member, io.BytesIO(b"N."))
        with patch.object(gc, "MAX_ARCHIVE_TOTAL_BYTES", 1):
            result = self.scan("x.tar", stream.getvalue())
            self.assertEqual(result["status"], "UNKLAR")

    @unittest.skipUnless(os.name == "posix", "POSIX discovery")
    def test_host_access_errors(self) -> None:
        for platform, label in [("darwin", "MAC-LAUNCH"), ("linux", "LIN-AUTO")]:
            with self.subTest(platform=platform), patch.object(
                gc.sys, "platform", platform
            ), patch.dict(
                os.environ, {"HOME": str(self.root)}, clear=True
            ), patch.object(gc.os.path, "isfile", return_value=False), patch.object(
                gc.os.path, "isdir", return_value=True
            ), patch.object(gc.os, "listdir", side_effect=PermissionError("fixture")):
                rows = gc.run_host_checks("standard")
                check = next(h for h in rows if h.id == label)
                self.assertEqual(check.status, "FEHLER")
                self.assertTrue(
                    gc._scan_failed([], [], False, True, gc.DiscoveryStats(), rows)
                )
