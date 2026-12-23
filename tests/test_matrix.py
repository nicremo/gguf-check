"""End-to-end tests for inert local files. No third-party loaders."""

from __future__ import annotations

import json


from tests import test_cli
from tests.fixtures import OfflineCase
from tests.samples import build_all_fixtures


class ScanMatrix(OfflineCase):
    invoke = test_cli.CommandTests.invoke

    def test_synthetic_files(self) -> None:
        cases = build_all_fixtures(str(self.root))
        for case in cases:
            if (
                case.case_id
                not in "G01 G02 G03 G04 G05 G06 G07 G08 G09 G14 G15 G17 G26 T10 T11 P03 P05 P06 P08 P09 P13 P14 S03 M01 M02 M04 M05 M06 C01 C02 C03".split()
            ):
                continue
            with self.subTest(case=case.case_id):
                if case.expected == "NONZERO_EXIT":
                    self.assertEqual(
                        self.invoke(str(self.root / case.target_rel))[0], 0
                    )
                    case.extra_args = ("--strict",)
                code, out, err = self.invoke(
                    str(self.root / case.target_rel),
                    "--mode",
                    case.mode,
                    "--de",
                    "--json",
                    "-",
                    *case.extra_args,
                )
                self.assertTrue(out, err[-300:])
                report = json.loads(out)
                rows = report["dateien"] + report["ollama_vorlagen"]
                rules = {rule["id"] for row in rows for rule in row["regeln"]}
                severity = [r["schweregrad"] for r in report["dateien"]]
                checks = {
                    "ALERT": code == 1 and bool(rules),
                    "ALERT_TPL": code == 1 and "TPL-001" in rules,
                    "UNCLEAR_OR_ALERT": code == 1
                    or any(s in ("UNKLAR", "FEHLER") for s in severity),
                    "NONZERO_EXIT": code != 0,
                    "OK_NO_HINT": code == 0 and not rules and severity == ["OK"],
                }
                if case.case_id == "C02":
                    self.assertEqual(
                        (code, severity, rules), (0, ["UNKLAR"], {"COV-001"})
                    )
                    continue
                self.assertTrue(
                    checks[case.expected], (case.case_id, code, severity, sorted(rules))
                )
