"""Language-specific end-user messages and backward compatible nested fields."""

from __future__ import annotations

import json

from python import gguf_check as gc
from tests import test_cli
from tests.fixtures import OfflineCase, gguf, string
from tests.samples import FAKE_PE


class LanguageTests(OfflineCase):
    invoke = test_cli.CommandTests.invoke

    def test_binary_message(self) -> None:
        for lang, text in (("en", "Windows program"), ("de", "Windows-Programm")):
            with self.subTest(lang=lang):
                gc.set_language(lang)
                hit = self.scan("binary.gguf", gguf() + FAKE_PE)["regeln"][0]
                self.assertIn(text, hit["beleg"])
                self.assertNotIn("non-zero bytes checked", hit["beleg"])
                self.assertNotIn("Overlay", hit["titel"])

    def test_last_language_option_wins(self) -> None:
        path = str(self.write("x.gguf", gguf()))
        for args, lang in (
            (("--lang", "de", "--en"), "en"),
            (("--en", "--lang", "de"), "de"),
            (("-de", "-en"), "en"),
            (("--en", "--langu=de"), "de"),
        ):
            with self.subTest(args=args):
                self.invoke(path, *args)
                self.assertEqual(gc.L("en", "de"), lang)

    def test_template_and_pickle(self) -> None:
        for lang, cmd, loader in (
            ("en", "chat template", "when loaded"),
            ("de", "Chat-Vorlage", "beim Laden"),
        ):
            with self.subTest(lang=lang):
                gc.set_language(lang)
                template = self.scan("x.jinja", b"{{ x.__class__ }}")["regeln"][0]
                self.assertIn(cmd, template["titel"])
                self.assertNotIn("SSTI", template["titel"])
                pickle = self.scan("x.pkl", b"cos\nfixture\n.")["regeln"][0]
                self.assertIn(loader, pickle["bedeutung"])
                self.assertNotIn("Opcode", pickle["beleg"])

    def test_summary_and_unknown(self) -> None:
        for lang, clean, unclear in (
            ("en", "No known threats found", "end of the file"),
            ("de", "Keine bekannten Bedrohungen gefunden", "Dateiende"),
        ):
            with self.subTest(lang=lang):
                path = self.write("x.gguf", gguf())
                self.assertIn(clean, self.invoke(str(path), "--lang", lang)[1])
                row = self.scan("x.gguf", gguf(tensors=[("w", 999, 8, 0)]))
                self.assertIn(unclear, " ".join(row["hinweise"]))
                self.assertNotIn("EOF", " ".join(row["hinweise"]))

    def test_config_translation(self) -> None:
        for fmt in (
            "HF Tokenizer-Konfiguration",
            "HF/MLX Modell-Konfiguration",
            "HF-Remote-Konfiguration",
            "HF Shard-Index",
        ):
            with self.subTest(fmt=fmt):
                self.assertNotEqual(gc.tr_fmt(fmt), fmt)

    def test_nested_aliases(self) -> None:
        path = self.write(
            "x.gguf", gguf(metadata=[("tokenizer.chat_template", 8, string("hello"))])
        )
        record = json.loads(self.invoke(str(path), "--json", "-")[1])["files"][0]
        template = record["templates"]["tokenizer.chat_template"]
        self.assertEqual(template["length"], template["zeichen"])
        self.assertIn("mode", record["zero_scale"])
