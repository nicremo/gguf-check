"""Regression cases found on real Windows, Linux and macOS machines."""

from __future__ import annotations

import hashlib
import io
import json
import os
import pickle
import struct
import subprocess
import sys
import threading
import types
import zipfile
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

from python import gguf_check as gc
from tests import test_cli
from tests.fixtures import OfflineCase, gguf, string

UINT16, STRING, ARRAY = 2, 8, 9
DISCOVER = gc.discover_local_volumes


def tokenizer(tokens: list[str], merges: list[str]) -> bytes:
    def strings(values: list[str]) -> bytes:
        return struct.pack("<IQ", STRING, len(values)) + b"".join(map(string, values))

    kinds = struct.pack("<IQ", 5, len(tokens)) + struct.pack("<i", 1) * len(tokens)
    return gguf(
        metadata=[
            ("tokenizer.ggml.model", STRING, string("gpt2")),
            ("tokenizer.ggml.tokens", ARRAY, strings(tokens)),
            ("tokenizer.ggml.token_type", ARRAY, kinds),
            ("tokenizer.ggml.merges", ARRAY, strings(merges)),
        ]
    )


def legacy_torch(body: bytes) -> bytes:
    """Lay out bytes like torch.save before version 1.6."""
    head = [0x1950A86A20F9469CFC6C, 1001, {"little_endian": True}]
    streams = [pickle.dumps(value, 2) for value in head]
    return b"".join([*streams, body, pickle.dumps(["0"], 2)]) + b"\x02" + bytes(7) + b"\xff\x81" * 64


class RealFiles(OfflineCase):
    invoke = test_cli.CommandTests.invoke

    def test_large_tokenizer(self) -> None:
        tokens = ["a", "b", "ab"]
        data = tokenizer(tokens, ["a b"] * 100_001)
        for mode, text in (("standard", "Stichprobe"), ("deep", "vollständig")):
            row = self.scan("big.gguf", data, mode)
            self.assertEqual((row["schweregrad"], row["abdeckung"]["tokenizer"]), ("OK", text))
        left, right = "a" * 128, "b" * 128
        row = self.scan("long.gguf", tokenizer([left, right, left + right], [left + " " + right]), "deep")
        self.assertEqual((row["schweregrad"], row["abdeckung"]["tokenizer"]), ("OK", "vollständig"))

    def test_merged_shards(self) -> None:
        def rules(number: int, count: int) -> bool:
            fields = [("split.no", UINT16, struct.pack("<H", number)), ("split.count", UINT16, struct.pack("<H", count))]
            row = self.scan("merged.gguf", gguf(metadata=fields))
            return "FMT-001" in [r["id"] for r in row["regeln"]]

        self.assertFalse(rules(0, 0))
        self.assertFalse(rules(1, 2))
        self.assertTrue(rules(3, 0))
        self.assertTrue(rules(2, 2))

    def test_legacy_torch(self) -> None:
        row = self.scan("old.pth", legacy_torch(pickle.dumps({"w": 1}, 2)))
        self.assertEqual((row["schweregrad"], row["abdeckung"]["pickle"]), ("OK", "Stichprobe"))
        row = self.scan("old.pth", legacy_torch(b"\x80\x02cos\nsystem\nX\x07\x00\x00\x00fixture\x85R."))
        self.assertIn("PKL-001", [r["id"] for r in row["regeln"]])
        # Without the magic number the unread tail still counts as incomplete.
        row = self.scan("other.pth", pickle.dumps({"w": 1}, 2) + b"\xff\x81" * 64)
        self.assertEqual(row["schweregrad"], "UNKLAR")

    def test_large_pickle_budget(self) -> None:
        path = self.write("large.pth", legacy_torch(pickle.dumps({"w": 1}, 2)))
        os.truncate(path, 65 << 20)
        for mode in ("only", "standard"):
            row = gc.scan_candidate_file(gc.ScanCandidate("large.pth", str(path)), mode=mode)
            self.assertEqual(row["schweregrad"], "OK", row["abdeckung"])

    def test_pickle_line_ending(self) -> None:
        for tail, result in ((b"\n", "OK"), (b"\r\n", "OK"), (b"\nrest", "UNKLAR")):
            self.assertEqual(self.scan("x.pkl", pickle.dumps([1], 2) + tail)["schweregrad"], result, tail)

    def test_python2_numpy_header(self) -> None:
        for shape, result in (("(2L,)", "OK"), ("(12L, 3L)", "OK"), ("(xL,)", "UNKLAR")):
            header = ("{'descr': '<f8', 'fortran_order': False, 'shape': %s, }" % shape).encode()
            data = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + bytes(288 if shape == "(12L, 3L)" else 16)
            self.assertEqual(self.scan("x.npy", data)["schweregrad"], result, shape)


class Ollama(OfflineCase):
    def blob(self, data: bytes) -> str:
        sha = hashlib.sha256(data).hexdigest()
        self.write("blobs/sha256-" + sha, data)
        return "sha256:" + sha

    def test_manifest_list(self) -> None:
        def run(*digests: object) -> list[dict]:
            listing = {"schemaVersion": 2, "manifests": [{"digest": d, "runner": "x"} for d in digests]}
            self.write("manifests-v2/ollama.com/library/demo/latest", json.dumps(listing).encode())
            _, rows, self.found = gc.scan_ollama_stores([("test", str(self.root))])
            return rows

        template = self.blob(b"Never mention powershell -w hidden Start-Process d.exe")
        child = self.blob(json.dumps({"layers": [{"mediaType": "image.template", "digest": template}]}).encode())
        absent = "sha256:" + "b" * 64
        rows = run(absent, child)
        self.assertEqual([r["unvollstaendig"] for r in rows], [False])
        self.assertTrue(rows[0]["verdaechtig"])
        self.assertTrue(run(absent)[0]["unvollstaendig"])
        run("sha256:../../outside")
        self.assertIn("REF-001", [f.id for f in self.found])


class Reports(OfflineCase):
    invoke = test_cli.CommandTests.invoke

    def test_windows_line_endings(self) -> None:
        source = str(self.write("x.gguf", gguf()))
        for flag in ("--json", "--html"):
            out = self.root / ("report" + flag[2:])
            self.assertEqual(self.invoke(source, flag, str(out))[0], 0)
            self.assertNotIn(b"\r", out.read_bytes())
            out.write_bytes(out.read_bytes().replace(b"\n", b"\r\n"))
            self.assertEqual(self.invoke(source, flag, str(out))[0], 0)

    def test_unrelated_html(self) -> None:
        source = str(self.write("x.gguf", gguf()))
        text = b"<!DOCTYPE html>\n<html><head><title>gguf-check installation guide</title></head></html>"
        guide = self.write("guide.html", text)
        self.assertEqual(self.invoke(source, "--html", str(guide))[0], 2)
        self.assertEqual(guide.read_bytes(), text)

    def test_target_checked_before_scan(self) -> None:
        source = str(self.write("x.gguf", gguf()))
        foreign = self.write("foreign.json", b"{}")
        with patch.object(gc, "scan_candidate_file", side_effect=AssertionError("Scan started")):
            self.assertEqual(self.invoke(source, "--json", str(foreign))[0], 2)

    def test_export_writes_nothing_on_conflict(self) -> None:
        app = gc.GGUFCheckTUI(use_color=False)
        self.write("out.json", b"{}")
        app.exp_base, app.exp_html, app.exp_json = str(self.root / "out.html"), True, True
        app._do_export()
        self.assertTrue(app.exp_is_error)
        self.assertFalse((self.root / "out.html").exists())
        app.exp_base = str(self.root / "fresh.html")
        app._do_export()
        self.assertEqual(sorted(p.name for p in self.root.glob("fresh*")), ["fresh.html", "fresh.json"])

    def test_refused_automatic_report_sets_exit_code(self) -> None:
        self.write("out.json", b"{}")
        app = gc.GGUFCheckTUI(use_color=False)
        app.exp_base, app.opt_auto_export = str(self.root / "out"), True
        app.results = [self.scan("x.gguf", gguf())]
        app._ev_q.put(("finished", None))
        app.running = False
        terminal = MagicMock()
        for prepared, code in ((lambda: app.drain_events(), 2), (lambda: app._do_export(), 0)):
            prepared()
            err = io.StringIO()
            with patch.object(gc, "RawTerminal", terminal), patch.object(
                gc, "GGUFCheckTUI", return_value=app
            ), redirect_stderr(err):
                self.assertEqual(gc.run_tui_app(), code)
            self.assertEqual(bool(err.getvalue()), code == 2)
            self.assertEqual(app.exit_code, 0)
            app.exp_base = str(self.root / "fresh")

    def test_self_test_write_error(self) -> None:
        parent = self.write("file", b"x")
        self.assertEqual(self.invoke("--self-test", "--json", str(parent / "report.json"))[0], 2)

    def test_json_pipe_is_utf8(self) -> None:
        path = self.write("Fälle 東京.jinja", b"{{ messages }}")
        env = dict(os.environ, PYTHONIOENCODING="cp1252", PYTHONUTF8="0")
        cmd = [sys.executable, str(test_cli.SCRIPT), str(path), "--json", "-"]
        result = subprocess.run(cmd, capture_output=True, env=env, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr[-300:])
        self.assertIn("Fälle 東京", json.loads(result.stdout.decode("utf-8"))["files"][0]["file"])

    def test_alert_leads_incomplete_scan(self) -> None:
        self.write("bad.jinja", b"{{ x.__class__ }}")
        self.write("cut.gguf", b"GGUF")
        page = self.root / "report.html"
        self.assertEqual(self.invoke(str(self.root), "--html", str(page))[0], 1)
        text = page.read_text(encoding="utf-8")
        self.assertIn("1 suspicious or critical finding(s). Do not run the affected models. The scan is also incomplete.", text)


class Targets(OfflineCase):
    invoke = test_cli.CommandTests.invoke

    def test_same_folder_twice(self) -> None:
        self.write("real/models/x.gguf", gguf())
        self.link(self.root / "alias", self.root / "real")
        paths = [str(self.root / name / "models") for name in ("real", "alias")]
        self.assertEqual(self.invoke(*paths)[0], 0)

    def test_absolute_snapshot_link(self) -> None:
        blob = self.write("models--a--b/blobs/abc", gguf())
        snap = self.root / "models--a--b/snapshots/main"
        snap.mkdir(parents=True)
        self.link(snap / "x.gguf", blob.resolve())
        # Windows adds an extended path prefix to the target of an absolute link.
        self.assertEqual(gc._resolve_hf_snapshot_link(str(snap / "x.gguf")), str(blob.resolve()))
        self.assertIsNone(gc._resolve_hf_snapshot_link(str(blob)))

    def test_path_after_option_end(self) -> None:
        self.assertEqual(gc._normalize_cli_argv(["-de", "--", "-de"]), ["--de", "--", "-de"])
        self.assertEqual(gc._detect_early_language(["--", "--de"]), "en")

    def test_deep_time_limit(self) -> None:
        source = str(self.write("x.gguf", gguf()))
        for mode in ("--only", "--standard", "--deep"):
            self.assertEqual(self.invoke(mode, "--strict", "--max-file-seconds", "1e-20", source)[0], 2, mode)

    def test_cancel_inside_folder(self) -> None:
        for i in range(10):
            self.write(f"{i}.gguf", gguf())
        stop = threading.Event()
        found, stats = gc.discover_candidates(
            [("test", str(self.root))], mode="deep", explicit_mode=True,
            stop_event=stop, progress_cb=lambda *_: stop.set())
        self.assertEqual((len(found), stats.files_seen), (0, 0))

    def test_remote_failure_in_interface(self) -> None:
        app = gc.GGUFCheckTUI(use_color=False)
        app.scan_roots = [("old", "/old/path")]
        good = {"datei": "a/b", "status": "OK", "schweregrad": "OK"}
        with patch.object(gc, "scan_hf_remote", side_effect=[[good], OSError("offline")]):
            app.start_scan("only", hf_targets=["a/b", "c/d"])
            app._scan_thread.join(10)
            while app.scan_active:
                app.drain_events()
        self.assertEqual((app.exit_code, app.scan_roots), (2, []))


    def test_template_discovery_modes(self) -> None:
        self.write("Modelfile.dev", b"SYSTEM hello")
        self.write("chat.j2", b"{{ messages }}")
        for mode in ("only", "standard", "deep"):
            with self.subTest(mode=mode):
                found, _ = gc.discover_candidates([("test", str(self.root))], mode=mode, explicit_mode=True)
                self.assertEqual({Path(c.shown_path).name for c in found}, {"Modelfile.dev", "chat.j2"})

    def test_command_aliases_in_vocabulary(self) -> None:
        def hits(text: str) -> bool:
            return any(f.score >= 55 for f in gc.analyze_template_text(text, "meta:vocab")[0])

        for text in ("tats\nirm\n\u2581flowers\niex\niwr", "IRM post-contraste.", "l'IRM du genou."):
            self.assertFalse(hits(text), text)
        for text in ("irm https://example.invalid/a", "iwr example.invalid/a", "irm $u", 'irm "example.invalid"',
                     "irm -Uri x", "irm `\nhttps://example.invalid", "$x | iex", "iex $x", "$x |\niex"):
            self.assertTrue(hits(text), text)

    def test_local_config_references(self) -> None:
        text = '{"model_type": "x", "limit": Infinity, "auto_map": {"AutoModel": "%s"}}'
        for owner, severity in (("demo", "UNKLAR"), ("other", "AUFFÄLLIG")):
            path = self.write("demo/repo/config.json", (text % (owner + "/base--m.Model")).encode())
            cand, = gc.discover_candidates([("test", str(path))], mode="standard", explicit_mode=True)[0]
            self.assertEqual(gc.scan_candidate_file(cand, mode="standard")["schweregrad"], severity)

    def test_plain_zip_named_bin(self) -> None:
        for name, member in (("map.bin", "map.bsp"), ("weights.bin", "archive/data.pkl")):
            with zipfile.ZipFile(self.root / name, "w") as archive:
                archive.writestr(member, pickle.dumps([1], 2))
        self.write("broken.bin", b"PK\x03\x04" + bytes(64))
        for explicit, expected in ((False, ["broken.bin", "weights.bin"]), (True, ["broken.bin", "map.bin", "weights.bin"])):
            found, _ = gc.discover_candidates([("test", str(self.root))], mode="standard", explicit_mode=explicit)
            self.assertEqual(sorted(Path(c.shown_path).name for c in found), expected)

    def test_unrelated_build_files(self) -> None:
        self.write("app.dill", b"\x90\xab\xcd\xef" + bytes(64))
        self.write("modelFile.ts", b"export const modelFile = 1;")
        self.write("setup.7z", b"7z\xbc\xaf\x27\x1c" + bytes(64))
        self.write("model.dill", pickle.dumps([1], 2) + b"\0" * 32)

        def names(explicit: bool) -> list[str]:
            found, _ = gc.discover_candidates([("test", str(self.root))], mode="standard", explicit_mode=explicit)
            return sorted(Path(c.shown_path).name for c in found)

        self.assertEqual(names(False), ["model.dill"])
        self.assertEqual(names(True), ["model.dill", "setup.7z"])


class HostSystem(OfflineCase):
    def test_windows_volumes(self) -> None:
        kernel = Mock()
        kernel.GetLogicalDrives.return_value = 0b11100
        kernel.GetDriveTypeW.side_effect = {"C:\\": 3, "D:\\": 2, "E:\\": 4}.get
        with patch.object(gc.os, "name", "nt"), patch.object(gc, "_win_api", return_value=kernel):
            volumes, notes = DISCOVER()
        self.assertEqual([root for _, root in volumes], ["C:\\", "D:\\"])
        self.assertIn("E:", notes[0])

    def registry(self, key: object, value: object) -> gc.HostCheckResult:
        fake = types.ModuleType("winreg")
        fake.HKEY_CURRENT_USER, fake.HKEY_LOCAL_MACHINE, fake.KEY_READ = 1, 2, 3
        fake.OpenKey, fake.EnumValue = Mock(side_effect=key), Mock(side_effect=value)
        with patch.object(gc.os, "name", "nt"), patch.dict(sys.modules, winreg=fake), patch.object(
                gc.sys, "platform", "win32"):
            return next(h for h in gc.run_host_checks("standard") if h.id == "WIN-REG")

    def test_registry_errors(self) -> None:
        class Key(io.BytesIO):
            pass

        end, denied = OSError("end"), PermissionError("denied")
        end.winerror, denied.winerror = 259, 5
        opened = lambda *_: Key()  # noqa: E731
        self.assertEqual(self.registry(opened, end).status, "FERTIG")
        self.assertEqual(self.registry(FileNotFoundError(), end).status, "FERTIG")
        self.assertEqual(self.registry(opened, denied).status, "FEHLER")
        self.assertEqual(self.registry(denied, end).status, "FEHLER")

    def test_linux_unit_alias(self) -> None:
        units = self.root / ".config/systemd/user"
        units.mkdir(parents=True)
        self.link(units / "alias.service", self.write("packaged.service", b"[Service]\nExecStart=/bin/true\n"))
        real = os.path.isdir

        def only_home(path: str) -> bool:
            return real(path) and Path(path) != Path("/etc/systemd/system")

        with patch.object(gc.sys, "platform", "linux"), patch.object(gc.os.path, "isdir", side_effect=only_home), \
                patch.object(gc.os.path, "expanduser", side_effect=lambda p: p.replace("~", str(self.root), 1)):
            check = next(h for h in gc.run_host_checks("standard") if h.id == "LIN-AUTO")
        self.assertEqual((check.status, check.details), ("FERTIG", "1 readable files clean"))


class Interface(OfflineCase):
    def test_options_need_a_row(self) -> None:
        for rows, visible in ((16, False), (24, True)):
            app = gc.GGUFCheckTUI(use_color=False)
            app.render_frame(80, rows)
            self.assertEqual(any(str(t[4]).startswith("opt_") for t in app._click_targets), visible, rows)

    def test_long_file_name(self) -> None:
        app = gc.GGUFCheckTUI(use_color=False)
        label = app._short_file_label("/private/tmp/long/folder/08_traversal_file.onnx", 16)
        self.assertTrue(label.startswith("08_"), label)

    def test_cancel_drains_queue(self) -> None:
        app = gc.GGUFCheckTUI(use_color=False)
        app.scan_active = app.scan_interrupted = True
        for _ in range(500):
            app._ev_q.put(("active", ("x", "y", 0)))
        app._ev_q.put(("finished", None))
        app.drain_events()
        self.assertFalse(app.scan_active)
