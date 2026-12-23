"""Regression checks for terminal lifecycle and platform APIs."""

from __future__ import annotations

import ctypes
import errno
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
import unittest
from unittest.mock import Mock, patch

from python import gguf_check as gc
from tests.fixtures import OfflineCase
from tests.test_cli import SCRIPT


class PlatformTests(OfflineCase):
    def test_windows_prototypes_and_quickedit(self) -> None:
        kernel = Mock()
        kernel.GetStdHandle.side_effect = lambda handle: (1 << 36) + handle

        def get_mode(handle: int, mode: object) -> int:
            mode._obj.value = 0x47
            return 1

        kernel.GetConsoleMode.side_effect = get_mode
        kernel.GetConsoleOutputCP.return_value = 65001
        kernel.GetFileAttributesW.return_value = 0x400
        kernel.GetLogicalDrives.return_value = 0
        stream = Mock(encoding="utf-8")
        with patch.object(
            gc.ctypes, "windll", Mock(kernel32=kernel), create=True
        ), patch.object(gc.os, "name", "nt"), patch.object(
            gc.sys, "stdin", stream
        ), patch.object(gc.sys, "stdout", stream):
            gc.discover_local_volumes()
            gc.is_windows_reparse_point("fixture")
            with gc.RawTerminal():
                kernel.SetConsoleMode.assert_any_call((1 << 36) - 10, 0x287)
            kernel.SetConsoleMode.assert_any_call((1 << 36) - 10, 0x47)
            self.assertIs(kernel.GetStdHandle.restype, ctypes.c_void_p)
            self.assertIs(kernel.GetLogicalDrives.restype, ctypes.c_uint32)
            for func in (kernel.GetDriveTypeW, kernel.GetFileAttributesW):
                self.assertEqual(func.argtypes, [ctypes.c_wchar_p])
            self.assertIs(kernel.GetConsoleMode.argtypes[0], ctypes.c_void_p)

    def test_reparse_point_fallback(self) -> None:
        path = str(self.write("file", b"fixture"))
        with patch.object(gc.os, "O_NOFOLLOW", 0, create=True), patch.object(
            gc, "is_windows_reparse_point", return_value=True
        ), self.assertRaises((ValueError, PermissionError)):
            with gc.SafeFileReader(path):
                pass


@unittest.skipUnless(os.name == "posix", "POSIX terminal semantics")
class TerminalTests(OfflineCase):
    def test_closed_descriptor(self) -> None:
        import pty

        master, slave = pty.openpty()
        self.addCleanup(os.close, master)
        os.close(slave)
        terminal = gc.RawTerminal()
        terminal._fd = slave
        self.assertEqual(terminal.read_event(), ("EOF", None))
        with patch("select.select", side_effect=OSError(errno.EINTR, "interrupted")):
            self.assertIsNone(terminal.read_event())

    def test_signal_during_paint(self) -> None:
        import pty

        master, slave = pty.openpty()
        self.addCleanup(os.close, master)
        self.addCleanup(os.close, slave)
        terminal = gc.RawTerminal()
        original = terminal.present
        app = gc.GGUFCheckTUI()
        app.scan_active = True

        def paint(lines: list[str]) -> None:
            with patch.object(
                gc.sys.stdout,
                "write",
                side_effect=lambda text: terminal._signal(signal.SIGTERM, None),
            ):
                original(lines)

        with os.fdopen(os.dup(slave), "r") as inp, patch.object(
            gc.sys, "stdin", inp
        ), patch.object(gc.sys, "stdout", Mock(encoding="utf-8")), patch.object(
            gc, "RawTerminal", return_value=terminal
        ), patch.object(gc, "GGUFCheckTUI", return_value=app), patch.object(
            terminal, "present", side_effect=paint
        ), patch.object(
            terminal, "read_event", return_value=("EOF", None)
        ), patch.object(app, "cancel_scan") as cancel:
            self.assertEqual(gc.run_tui_app(), 143)
            cancel.assert_called_once()

    @unittest.skipUnless(
        shutil.which("node") and shutil.which("bash"), "Node and Bash required"
    )
    def test_shell_job_control(self) -> None:
        import pty
        import select
        import termios

        node = (
            "node "
            + shlex.quote(str(SCRIPT.parents[1] / "bin/gguf-check.js"))
            + " --tui"
        )
        python = shlex.join([sys.executable, "-B", str(SCRIPT), "--tui"])
        env = dict(
            PATH=os.environ["PATH"],
            HOME=str(self.root),
            PS1="READY> ",
            TERM="xterm",
            GGUF_CHECK_PYTHON=sys.executable,
        )
        shell = shutil.which("bash")
        master, slave = pty.openpty()
        # Claim only this new session's PTY, avoiding fork inside the test runner.
        setup = """
import fcntl, os, sys, termios
fcntl.ioctl(0, termios.TIOCSCTTY, 0)
os.tcsetpgrp(0, os.getpgrp())
os.execv(sys.argv[1], sys.argv[1:])
"""
        proc = subprocess.Popen(
            [sys.executable, "-IB", "-c", setup, shell, "--noprofile", "--norc", "-i"],
            stdin=slave,
            stdout=slave,
            stderr=slave,
            env=env,
            start_new_session=True,
        )
        os.close(slave)

        def until(marker: bytes) -> bytes:
            data = bytearray()
            deadline = time.monotonic() + 4
            while marker not in data and time.monotonic() < deadline:
                if select.select([master], [], [], 0.1)[0]:
                    data.extend(os.read(master, 16384))
            self.assertTrue(marker in data, repr(data[-100:]))
            return bytes(data)

        try:
            until(b"READY> ")
            before = termios.tcgetattr(master)[3]
            # Keep the pipe open on fd 3 so cat stays in the foreground job.
            for command in (python, node, node + " 3>&1 >/dev/tty | cat"):
                os.write(master, (command + "\n").encode())
                until(b"2026l")
                os.write(master, b"\x1a")
                self.assertIn(b"1049l", until(b"READY> "))
                mask = termios.ICANON | termios.ECHO | termios.ISIG
                self.assertEqual(termios.tcgetattr(master)[3] & mask, before & mask)
                os.write(master, b"fg\n")
                until(b"2026l")
                os.write(master, b"q")
                until(b"READY> ")
            # Ctrl+Z before the interface is ready, and in a scan without it.
            slow = self.root / "slow-python"
            slow.write_text(
                '#!/bin/sh\n[ "$1" = -c ] || { echo STARTING; sleep 1; }\n'
                'exec "$REAL_PYTHON" "$@"\n'
            )
            slow.chmod(0o755)
            os.write(
                master,
                f"export REAL_PYTHON={shlex.quote(sys.executable)} "
                f"GGUF_CHECK_PYTHON={shlex.quote(str(slow))}\n".encode(),
            )
            until(b"READY> ")
            literal = node.replace(" --tui", " -- --tui")
            for command, marker in ((node, b"2026l"), (literal, b"--tui")):
                os.write(master, (command + "\n").encode())
                until(b"STARTING\r\n")
                os.write(master, b"\x1a")
                until(b"READY> ")
                os.write(master, b"fg\n")
                if command == node:
                    until(marker)
                    os.write(master, b"\x1a")
                    until(b"READY> ")
                    os.write(master, b"fg\n")
                    until(marker)
                    os.write(master, b"q")
                until(b"READY> ")
            os.write(master, b"exit 0\n")
            deadline = time.monotonic() + 3
            while proc.poll() is None and time.monotonic() < deadline:
                if select.select([master], [], [], 0.1)[0]:
                    try:
                        os.read(master, 16384)
                    except OSError:
                        break
            self.assertEqual(proc.wait(timeout=1), 0)
        finally:

            def stop_children(parent: int) -> None:
                children = subprocess.run(
                    ["pgrep", "-P", str(parent)], capture_output=True
                )
                for child in children.stdout.split():
                    stop_children(int(child))
                try:
                    os.kill(parent, signal.SIGKILL)
                except ProcessLookupError:
                    pass

            if proc.poll() is None:
                stop_children(proc.pid)
            os.close(master)
            proc.wait(timeout=3)

    @unittest.skipUnless(shutil.which("node"), "Node required")
    def test_disconnect_after_first_frame(self) -> None:
        import pty
        import select

        direct = [sys.executable, "-B", str(SCRIPT)]
        node = ["node", str(SCRIPT.parents[1] / "bin/gguf-check.js")]
        for command, redraw in ((direct, False), (direct, True), (node, False)):
            with self.subTest(launcher=command[0], redraw=redraw):
                master, slave = pty.openpty()
                proc = subprocess.Popen(
                    command + ["--tui"],
                    stdin=slave,
                    stdout=slave,
                    stderr=slave,
                    env=dict(
                        PATH=os.environ["PATH"],
                        HOME=str(self.root),
                        TERM="xterm",
                        GGUF_CHECK_PYTHON=sys.executable,
                    ),
                )
                os.close(slave)
                try:
                    data = bytearray()
                    deadline = time.monotonic() + 4
                    while b"2026l" not in data and time.monotonic() < deadline:
                        if select.select([master], [], [], 0.1)[0]:
                            data.extend(os.read(master, 16384))
                    self.assertIn(b"2026l", data)
                    if redraw:
                        os.write(master, b"\x04")
                        self.assertTrue(select.select([master], [], [], 1)[0])
                        time.sleep(0.1)
                    os.close(master)
                    master = -1
                    self.assertIn(proc.wait(timeout=3), (129, 130))
                finally:
                    if master >= 0:
                        os.close(master)
                    if proc.poll() is None:
                        for pid in subprocess.run(
                            ["pgrep", "-P", str(proc.pid)], capture_output=True
                        ).stdout.split():
                            try:
                                os.kill(int(pid), signal.SIGKILL)
                            except ProcessLookupError:
                                pass
                        proc.kill()
                        proc.wait(timeout=2)
