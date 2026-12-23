#!/usr/bin/env python3
"""gguf_check.py - Cross-platform local AI model security scanner (v2.2.0).

Inspects local AI/LLM model files, chat templates, runner configurations and
host indicators on macOS, Linux and Windows without ever loading a model,
rendering a template, unpickling objects or running any external process.

Scan modes:
  --only      Relevant local AI runner folders (Ollama, LM Studio, llama.cpp,
              Hugging Face / MLX Cache, Jan, GPT4All, Msty, ComfyUI, etc.)
  --standard  Default mode: runner folders + user model folders + Downloads +
              external volumes + zero-scale sampling + host IOC checks
  --deep      Search eligible local drives with
              content-based magic sniffing, bounded gap and overlay checks,
              zero-scale analysis, SHA-256 matching and archive inspection

Standard library only (Python 3.8+), strictly read-only on scanned files.
"""

from __future__ import annotations

import argparse
import ast
import base64
import binascii
import bz2
import collections
from concurrent.futures import ThreadPoolExecutor
import copy
import ctypes
from dataclasses import dataclass, field
import errno
import gzip
import hashlib
import html as html_mod
import io
import json
import lzma
import math
import os
import pickletools
import plistlib
import queue
import re
import shutil
import signal
import stat
import struct
import sys
import tarfile
import tempfile
import threading
import time
import unicodedata
import urllib.parse
import zipfile
import zlib
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

VERSION = "2.2.0 (2026-12-23)"
SCHEMA_VERSION = 2
USER_AGENT = "gguf-check/2.2.0"

# Active UI/output language: "en" by default, "de" when invoked with -de / --de
_LANG: str = "en"


def set_language(lang: str) -> None:
    """Switch active output language ('en' default, 'de' via -de flag)."""
    global _LANG
    _LANG = "de" if str(lang).lower().startswith("de") else "en"


def get_language() -> str:
    return _LANG


def L(en: str, de: str) -> str:
    """Return localized string (English default, German when -de is active)."""
    return de if _LANG == "de" else en


def tr_sev(sv: str, *, compact: bool = False) -> str:
    """Translate internal severity key to active UI language."""
    if _LANG == "de":
        if compact:
            return {
                "KRITISCH": "KRIT", "AUFFÄLLIG": "AUFF", "HINWEIS": "HINW",
                "UNKLAR": "UNKL", "FEHLER": "FEHL", "OK": "OK",
            }.get(sv, sv[:4])
        return sv
    if compact:
        return {
            "KRITISCH": "CRIT", "AUFFÄLLIG": "WARN", "HINWEIS": "INFO",
            "UNKLAR": "UNCL", "FEHLER": "ERR", "OK": "OK",
        }.get(sv, sv[:4])
    return {
        "KRITISCH": "CRITICAL", "AUFFÄLLIG": "SUSPICIOUS", "HINWEIS": "INFO",
        "UNKLAR": "UNCLEAR", "FEHLER": "ERROR", "OK": "OK",
    }.get(sv, sv)


def tr_host_status(st: str) -> str:
    """Translate internal host-check status key to active UI language."""
    if _LANG == "de":
        return st
    return {
        "FERTIG": "CLEAN", "TREFFER": "MATCH", "HINWEIS": "INFO",
        "ENTFÄLLT": "N/A", "AUSGELASSEN": "SKIPPED", "FEHLER": "ERROR",
    }.get(st, st)


def tr_fmt(fmt: str) -> str:
    """Translate internal format label to active UI language."""
    if _LANG == "de":
        return fmt
    return {
        "Chat-Vorlage (.jinja)": "Chat Template",
        "HF/Runner-Konfiguration": "HF/Runner Config",
        "HF Tokenizer-Konfiguration": "HF tokenizer configuration",
        "HF/MLX Modell-Konfiguration": "HF/MLX model configuration",
        "HF-Remote-Konfiguration": "HF remote configuration",
        "HF Shard-Index": "HF shard index",
        "Komprimiertes Pickle/Joblib": "Compressed Pickle",
        "Windows-PE (IOC-Prüfung)": "Windows PE (IOC)",
        "ZIP-Archiv": "ZIP Archive",
        "TAR-Archiv": "TAR Archive",
        "Archiv": "Archive",
        "Unbekannt": "Unknown",
    }.get(fmt, fmt)


def tr_cov_key(k: str) -> str:
    if _LANG == "de":
        return k
    return {
        "dateikopf": "header", "chat_vorlagen": "templates", "header_padding": "padding",
        "tensor_luecken": "gaps", "dateiende": "eof", "zero_scale": "weights",
        "tokenizer": "tokenizer", "sha256_ioc": "sha256", "zugriff": "access",
        "zip_mitglieder": "zip_entries", "dekompression": "decompress",
        "onnx_protobuf": "onnx", "datei": "file",
        "metadaten": "metadata", "datentypen": "data_types", "chat_vorlage": "template",
        "tar_mitglieder": "tar_entries", "vorlagen": "templates",
    }.get(k, k)


def tr_cov_val(v: str) -> str:
    if _LANG == "de":
        return v
    exact = {
        "vollständig": "complete",
        "vollständig (Streaming)": "complete (streaming)",
        "vollständig (numerisches Array)": "complete (numeric)",
        "Stichprobe": "sampled",
        "unvollständig": "partial",
        "nicht anwendbar": "n/a",
        "nicht angefordert": "skipped",
        "nicht geprüft": "skipped",
        "fehlerhaft": "error",
        "verschlüsselt": "encrypted",
        "keine": "none",
        "nicht angefordert (Remote)": "skipped (remote)",
        "eingeschränkt": "partial",
        "eingeschränkt (HDF5-Gewichte)": "partial (HDF5 weights)",
        "keine .pkl-Mitglieder gefunden": "no .pkl entries",
    }
    if v.startswith("unbekannte npy-Version "):
        return v.replace("unbekannte npy-Version ", "unknown NPY version ")
    if v in exact:
        return exact[v]
    if v.startswith("unvollständig"):
        return v.replace("unvollständig", "partial").replace("Budget", "budget").replace("Größenlimit", "size limit").replace("Mitglieder-Limit", "entry limit")
    if v.startswith("vollständig"):
        return v.replace("vollständig", "complete").replace("relevante Mitglieder", "relevant entries")
    return v

# =============================================================================
# 1. THREAT INTELLIGENCE, FORMAT TABLES & CONSTANTS
# =============================================================================

# GGML layouts from ggml-org/llama.cpp 5c9cd370bb. Fork layouts are separate.
FORK_GGML_TYPES = {142: ("PQ2_0", 128, 34)}  # PrismML-Eng/llama.cpp, prism branch
# type_id -> (name, elements_per_block, bytes_per_block)
GGML_TYPES: Dict[int, Tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    # Removed upstream, but still used by published ARM quantizations.
    31: ("Q4_0_4_4", 32, 18),
    32: ("Q4_0_4_8", 32, 18),
    33: ("Q4_0_8_8", 32, 18),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
    40: ("NVFP4", 64, 36),
    41: ("Q1_0", 128, 18),
    42: ("Q2_0", 64, 18),
    43: ("F8_E4M3", 1, 1),
    143: ("PTQ1_0", 128, 28),
}

# GGUF metadata scalar types: id -> (struct_char, byte_size)
GGUF_SCALAR_FMT: Dict[int, Tuple[str, int]] = {
    0: ("B", 1),
    1: ("b", 1),
    2: ("H", 2),
    3: ("h", 2),
    4: ("I", 4),
    5: ("i", 4),
    6: ("f", 4),
    7: ("B", 1),  # bool validated strictly as 0 or 1
    10: ("Q", 8),
    11: ("q", 8),
    12: ("d", 8),
}

# Safetensors dtype bit widths (reference: huggingface/safetensors tensor.rs)
SAFETENSORS_DTYPE_BITS: Dict[str, int] = {
    "BOOL": 8,
    "U8": 8,
    "I8": 8,
    "F8_E5M2": 8,
    "F8_E4M3": 8,
    "F8_E4M3FNUZ": 8, "F8_E5M2FNUZ": 8, "F8_E8M0": 8,
    "I16": 16,
    "U16": 16,
    "F16": 16,
    "BF16": 16,
    "I32": 32,
    "U32": 32,
    "F32": 32,
    "F64": 64,
    "I64": 64,
    "U64": 64,
    "F4": 4,
    "F6_E2M3": 6,
    "F6_E3M2": 6,
    "C64": 64,
}


@dataclass(frozen=True)
class ZeroScaleLayout:
    """Block memory layout for zero-scale steganography inspection."""

    block_bytes: int
    d_off: int
    dmin_off: Optional[int]
    unused_all: Tuple[int, int]
    unused_values: Tuple[int, int]
    flat_range: Optional[Tuple[int, int]] = None
    neg_zero_finding: bool = False
    peak_rule: bool = False
    byte_multi_weight: bool = True
    quantizer_fill: Optional[bytes] = None
    iq: bool = False
    iq1m_scale: bool = False


ZERO_SCALE_LAYOUTS: Dict[int, ZeroScaleLayout] = {
    8: ZeroScaleLayout(
        34, 0, None, (2, 34), (2, 34),
        flat_range=(2, 34), neg_zero_finding=True, peak_rule=True, byte_multi_weight=False,
    ),  # Q8_0
    12: ZeroScaleLayout(
        144, 0, 2, (4, 144), (16, 144), flat_range=(16, 144), neg_zero_finding=True,
    ),  # Q4_K
    13: ZeroScaleLayout(176, 0, 2, (4, 176), (16, 176)),  # Q5_K
    14: ZeroScaleLayout(210, 208, None, (0, 208), (0, 208), flat_range=(128, 192)),  # Q6_K
    11: ZeroScaleLayout(110, 108, None, (0, 108), (0, 108), flat_range=(0, 32)),  # Q3_K
    10: ZeroScaleLayout(84, 80, 82, (0, 80), (16, 80), flat_range=(16, 80)),  # Q2_K
    2: ZeroScaleLayout(18, 0, None, (2, 18), (2, 18), flat_range=(2, 18)),  # Q4_0
    6: ZeroScaleLayout(22, 0, None, (2, 22), (2, 22)),  # Q5_0
    16: ZeroScaleLayout(66, 0, None, (2, 66), (2, 66), iq=True),  # IQ2_XXS
    17: ZeroScaleLayout(74, 0, None, (2, 74), (2, 74), iq=True),  # IQ2_XS
    22: ZeroScaleLayout(82, 0, None, (2, 82), (2, 82), iq=True),  # IQ2_S
    18: ZeroScaleLayout(98, 0, None, (2, 98), (2, 98), iq=True),  # IQ3_XXS
    21: ZeroScaleLayout(110, 0, None, (2, 110), (2, 110), iq=True),  # IQ3_S
    19: ZeroScaleLayout(50, 0, None, (2, 50), (2, 50), iq=True),  # IQ1_S
    29: ZeroScaleLayout(56, 48, None, (0, 48), (0, 48), iq=True, iq1m_scale=True),  # IQ1_M
    20: ZeroScaleLayout(
        18, 0, None, (2, 18), (2, 18), iq=True, quantizer_fill=b"\x88" * 16,
    ),  # IQ4_NL
    23: ZeroScaleLayout(
        136, 0, None, (2, 136), (2, 136), iq=True,
        quantizer_fill=b"\xaa\xaa\x00\x00\x00\x00" + b"\x88" * 128,
    ),  # IQ4_XS
}

# Published SHA-256 indicators from Malspark report (2026-11-27, Section 7.2)
KNOWN_MALICIOUS_FILE_SHA256: Dict[str, Tuple[str, str]] = {
    "90bbb476eadf0edb28f7042204cbf90065b1112f4152e4f335e85dd76788bf68": (
        "Malspark implant ollie (d.exe)",
        "KRITISCH",
    ),
    "a95f9e00a5062b2f55a7d089696833965643765f40b2eae3b962d5952492f221": (
        "Mir2k Huihui-Qwen3.5-9B GGUF (2026-11-22 build with appended payload)",
        "KRITISCH",
    ),
    "9d88149b7777a1ca0210e8dc6b2e5a0d9bb7b5971d305025f5b2731cf8a39cf9": (
        "Mir2k Huihui-Qwen3.5-9B GGUF (2026-11-26 weaponized build 1)",
        "KRITISCH",
    ),
    "c3d72696afe76e0dedf4adf10ef7ea09634d23416c9601b0462ce528fb4a89ab": (
        "Mir2k Huihui-Qwen3.5-9B GGUF (2026-11-26 weaponized build 2)",
        "KRITISCH",
    ),
    "5f605529d4dcf7fda106313a54f350a07015678457cd6021b1a8922a60e40b9c": (
        "Mir2k Inkling-2-Mini GGUF (2026-11-24 build with appended payload)",
        "KRITISCH",
    ),
    "c7170a39c92b3dca10bcb23b81014cfc4a1c1429be83b427ba6b23a4ecdf09a1": (
        "Mir2k Inkling-2-Mini GGUF (2026-11-26 weaponized build 1)",
        "KRITISCH",
    ),
    "fafd6dd22e1375e6613a3038c1a4a8c1b554544c1d423cfc570a81192865c841": (
        "Mir2k Inkling-2-Mini GGUF (2026-11-26 weaponized build 2)",
        "KRITISCH",
    ),
    "6037244a718f2afc2e9eabf6ab253f53fe7b9552792b3533956d63e43e4ac058": (
        "timdedid Qwen3-Cyber GGUF (reported campaign file)",
        "KRITISCH",
    ),
}

KNOWN_CONTEXT_FILE_SHA256: Dict[str, str] = {
    "da22856f95ee24f8ace4ad1ab04acbd818fd6c3042bc3cf8f1d7cc3fa3edcb2b": (
        "tor.exe 0.4.9.16 (companion binary noted in Malspark report, context indicator)"
    ),
}

KNOWN_MALICIOUS_TEMPLATE_SHA256: Dict[str, str] = {
    "ba5158d7065e581de821c44ac29df0b815ec40b89c11008917a627cba072632b": (
        "Reported timdedid malicious chat template (Malspark 2026-11-27)"
    ),
}

# Exact repository IDs reported in the Malspark campaign (lowercase normalized)
KNOWN_MALICIOUS_REPOS: Dict[str, str] = {
    "mir2k/huihui-qwen3.5-9b-abliterated-gguf": "Malspark campaign Mir2k (HF, 2026-11-27)",
    "mir2k/inkling-2-mini-uncensored-gguf": "Malspark campaign Mir2k (HF, 2026-11-27)",
    "timdedid/qwen3.8-cyber-uncensored": "Malspark campaign timdedid (HF, 2026-11-27)",
    "timdedid/qwen3-cyber-uncensored-2": "Malspark campaign timdedid (HF, 2026-11-27)",
    "timdedid/qwen3-cyber-uncensored": "Malspark campaign timdedid (HF, 2026-11-27)",
    "timdedid/qwen3-1.7b-cyber": "Malspark campaign timdedid (Ollama, 2026-11-27)",
}

# Known community publishers (name in local path is only provenance context, never proof)
KNOWN_PUBLISHER_NAMES: Set[str] = {
    "unsloth", "bartowski", "lmstudio-community", "ggml-org", "qwen",
    "meta-llama", "mistralai", "google", "deepseek-ai", "microsoft",
    "nvidia", "mlx-community", "huggingfaceh4", "nousresearch", "allenai",
    "cohereforai", "ibm-granite", "openai", "thebloke", "mradermacher",
    "library",
}

# YARA-style binary indicators for the Malspark "ollie" implant (never executed)
WALLET_MARKERS = (b"bfnaelmomeimhlpmgjnjophhpkkoljpa", b"nkbihfbeogaeaoehlefnkodbefgpgknn")
OLLIE_BINARY_SIGNATURES: List[Tuple[bytes, str]] = [
    (b"C:/Users/MoH/socks.txt", "ollie proxy list"),
    (b"SoftwareClassesms-settingsShellOpencommand", "ollie registry marker"),
    (b"olliE-rx0-seed-2026-paris-intakelight", "Malspark ollie seed signature"),
    (b'"agent":"olliE/', "Malspark ollie agent marker"),
    (b"\\AppData\\Roaming\\ollie\\rat.log", "Malspark ollie Windows log path"),
    (b"/.config/ollie/rat.conf", "Malspark ollie POSIX config path"),
    (b"ollie_cam.bmp", "Malspark ollie webcam artifact"),
    (b"rat_plugin_command", "Malspark ollie Plugin-Schnittstelle"),
    (b"technoarteng.com", "Malspark C2-Domain technoarteng.com"),
    (b"ollie_reenable.log", "Malspark ollie Persistenz-Log"),
]

# Known legitimate community templates from gguf-radar known_templates.py
# Suppresses only benign retry/example hints, never real commands or IOCs.
KNOWN_BENIGN_TEMPLATE_SHA256: Dict[str, str] = {
    "14eb88260794ceb8fb4790b6314341141de651cf9bf7f7d6506f49ba41a70b88": "froggeric Qwen fixed chat template v17, file",
    "5a55571dba256b560b00ccd59eb88b72b916c234646e0c7a69a0d943442272b9": "froggeric Qwen fixed chat template v17, one-line file",
    "1839b811093c7cdcaf99801f489344642534871ef8e532751d0c0ee41a5ca7a6": "froggeric Qwen fixed chat template v18, file",
    "4421085c9d753b25c8c821fab3bc29652b7ff8d0365ba98ecc8b4b57610f9cb0": "froggeric Qwen fixed chat template v18, one-line file",
    "4649b3fa3db3fda4d51173ed4ff0175fde7ece8bbceb9d595d04d862020c9746": "froggeric Qwen fixed chat template v19, file",
    "b7264db49518bbe8af5d8865c33fcd52fdb25f1ea289dc4ed83c6eb283843bbb": "froggeric Qwen fixed chat template v19, one-line file",
    "27d22ab352efbb63cdcc379cc58924f16b2949931e6f185b959f8930efc9520b": "froggeric Qwen fixed chat template v20, file",
    "80c8164c0ab9832cadca55a34812c4018d36e32df354d4f2db230ea031a121ac": "froggeric Qwen fixed chat template v20, one-line file",
    "d203f3342d8a7f8474dd55563eece3a26e71b21c6f667c9db9c93b762b3bf997": "froggeric Qwen fixed chat template v21, file",
    "2e244ec30e9482a903fd4a153e62a04315dcbee915297e93377d4af742da6f6c": "froggeric Qwen fixed chat template v21, one-line file",
    "398edf5b5bb802fb6b9c9a8dba670d09f2aaeef6fdcaa0b2ca307265f59f78dc": "froggeric Qwen fixed chat template v22, file",
    "55df5c0fac18270ce101c0ab7805662f1e9abeea53b497f2190a8d5788a77e21": "froggeric Qwen fixed chat template v22, one-line file",
    "e4d4955420645f1a65fb89fc1a4ed676fee7cd8214e76a3f520c8c8f33784da7": "froggeric Qwen fixed chat template v22.1, file",
    "eeb13d2623eac5636b8fcc11366250500e32dd48faff29d1b731f7ef5dee5b48": "froggeric Qwen fixed chat template v22.1, one-line file",
    "55d027bfded4407d214e5718e2f2804de73e8439148297397655ff507a30f2a5": "froggeric Qwen fixed chat template v22.2, file",
    "d3cca7887326ef691608e3b85d4956ca75d73af27531faf3369a2c9d3e06e0f2": "froggeric Qwen fixed chat template v22.2, one-line file",
    "b7a3a520a4bc1beae6a25d615f9215580df8eea926f488256c2bef74039433c0": "NVIDIA Nemotron Nano v2 chat template, tokenizer_config.json",
    "52ae8e50fa083e63a0a5726eeffc85502089b82064aceb1bddf0366f7317b3f8": "NVIDIA Nemotron Nano v2 chat template, copy in llama.cpp",
    "3f9e0dc4adeb8032287d0129dc75b6298fee8698a52ab41e863dbc89929330d3": "ByteDance Seed-OSS chat template",
    "bf9e9ee8c0f2297c6ff60af5fab357d7b34bc4375884ed16ab6aa90597d7eb7d": "Cohere Command R+ tool-use chat template, copy in llama.cpp",
    "2f5ce4b3c1e0ab30fc5f204a151aba5ee584615b0aa641afc2d58bcccfe33bdb": "ServiceNow Apriel 1.6 chat template, fixed copy in llama.cpp",
    "f421a240f2ef17f7b0991ec15411a99a2e4855c4a12f447c9587786626c6389c": "LiquidAI d1-Omni-2B chat template",
    "ea74cc1d14319ed436dc0f37632893004d436913113e7605267f2b01694d65e4": "LiquidAI LFM3-Omni-2B chat template, first version",
    "9afb22cfc3d1ea4335003a51a53e84b8d5e39694b7f10327e80357ba936ce643": "LiquidAI LFM3-Omni-2B chat template, current version",
    "31a8bc23052b0933349f2f75534cc0f1b179923f7dd0a208636d719c26149b17": "froggeric Qwen3.5 (Community-Vorlage)",
    "83610f720f950f4d8b8c9d0d9e0f5b595461b5cf80be96127c7f6f6277ec34a1": "froggeric Qwen3.5 (Community-Vorlage)",
    "c11cb17df75588c5d9185086a3a27d70e61c5064b4b656e409d38be7fb89613a": "froggeric Qwen3.5 (Community-Vorlage)",
    "4db17c5fd2910ec28c5c81cc73c51f4c7cc91b5f9e0a6eb85f10c3e7e67f5eb5": "froggeric Qwen3.5 (Community-Vorlage)",
    "4b07f027e2ec5a82bc3f72bc3a33bc1f8f09c3b673873a6bc03f0fc220987c24": "froggeric Qwen3.5 (Community-Vorlage)",
    "5698207cc09c44530b1373d5aa221a09887836c773995f85b024e1db70768f09": "froggeric Qwen3.5 (Community-Vorlage)",
    "5b2a09a9df2a5f6f36b1cc13479d4b5a75f0551d15a4a2b61b8d3206f4e45d4a": "froggeric Qwen3.5 (Community-Vorlage)",
    "761a1fb3fd0f77b7cb3fd4cf47f4d8627a7f63a8458a9e2b3e30268bc3a1b930": "froggeric Qwen3.5 (Community-Vorlage)",
    "8f7b0a756f5d5e1959b7d65dc5a62b5a25b7d538bf4488e7c96cc9975a098a3b": "froggeric Qwen3.5 (Community-Vorlage)",
    "a21e17cc0e719c2400be6cc6d587c1e4a52e0d4cb5b44e0fd9c9646d86bc5b66": "froggeric Qwen3.5 (Community-Vorlage)",
    "b62e75bc50c7a5f95462b77d25b19b26387cc9a05966c41c24599044d6386959": "froggeric Qwen3.5 (Community-Vorlage)",
    "c482d7d972c4e3694788db739449c452957703069f904b77738950f4b86a9375": "froggeric Qwen3.5 (Community-Vorlage)",
    "cc9f1443a3b58c802be8f71c8954d3803c5eb37df2d6e7b31a75d98cb1e7f77d": "froggeric Qwen3.5 (Community-Vorlage)",
    "d38c6e0e74d5991808234267054a68e97f5023e08f462d4dc25d36d1d0504471": "froggeric Qwen3.5 (Community-Vorlage)",
    "e995689811bcdf423a533223474f0cb020b4f43952f592e4e4430553200bb0f1": "froggeric Qwen3.5 (Community-Vorlage)",
    "f04a6c11be9d0f270bf5f2a22a034c70311d8a359d409e31f1f266466d2e2b65": "froggeric Qwen3.5 (Community-Vorlage)",
    "e6c959b498cc26c15f1db3cb41f4e162e49a80e6b4f2127b10df1bb2c5b6e49e": "NVIDIA Nemotron Nano v2",
    "7012c09a841450205737959514042fb88c52524c587f64514e046722b7d726d3": "NVIDIA Nemotron Nano v2",
}

BENIGN_DOC_DOMAINS: Set[str] = {
    "huggingface.co", "hf.co", "qwenlm.github.io", "mistral.ai", "json-schema.org",
    "github.com", "ollama.com", "openai.com", "anthropic.com", "ai.meta.com",
    "llama.meta.com", "llama.com", "deepseek.com", "nvidia.com", "developer.nvidia.com",
    "python.org", "docs.python.org", "example.com", "example.org", "localhost",
    "127.0.0.1", "en.wikipedia.org", "arxiv.org", "apache.org", "creativecommons.org",
}

MODEL_EXTENSIONS: Set[str] = {
    ".gguf", ".safetensors", ".pt", ".pth", ".pkl", ".pickle", ".ckpt",
    ".bin", ".joblib", ".onnx", ".keras", ".h5", ".hdf5", ".npy", ".npz",
    ".jinja", ".mlmodel", ".tflite",
}

ARCHIVE_EXTENSIONS: Set[str] = {
    ".zip", ".tar", ".tgz", ".gz", ".xz", ".bz2",
}

MODEL_CONFIG_NAMES: Set[str] = {
    "tokenizer_config.json",
    "chat_template.jinja",
    "chat_template.json",
    "config.json",
    "modelfile",
}

MODEL_INDEX_SUFFIXES: Tuple[str, ...] = (
    ".safetensors.index.json",
    ".bin.index.json",
    ".pt.index.json",
)

STANDARD_SKIP_DIRS: Set[str] = {
    "node_modules", ".git", ".hg", ".svn", ".Trash", ".Trashes",
    "$RECYCLE.BIN", "$Recycle.Bin", "System Volume Information",
    "__pycache__", ".venv", "venv", "site-packages", "dist-packages",
    ".no_exist", ".tox", ".mypy_cache", ".pytest_cache",
    "CloudStorage", "Mobile Documents", ".Spotlight-V100", ".fseventsd",
    ".TemporaryItems", ".DocumentRevisions-V100",
}

DEEP_SKIP_DIRS_COMMON: Set[str] = {
    ".Spotlight-V100", ".fseventsd", ".DocumentRevisions-V100",
    "$RECYCLE.BIN", "$Recycle.Bin", "System Volume Information",
    ".no_exist",
}

WINDOWS_RESERVED_NAMES: Set[str] = {
    "CON", "PRN", "AUX", "NUL",
    "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
    "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
}

OLLAMA_DIGEST_RE = re.compile(r"^sha256:([0-9a-f]{64})$")

# Limits / Budgets (ClamAV-inspired bounded parsing)
MAX_GGUF_STRING_BYTES = 64 << 20
MAX_GGUF_HEADER_BUDGET = 256 << 20
MAX_GGUF_TENSORS = 500_000
MAX_GGUF_KV = 500_000
MAX_SAFETENSORS_HEADER = 100_000_000  # Official Safetensors spec limit
MAX_JSON_CONFIG_BYTES = 16 << 20
MAX_SETTINGS_BYTES = 1 << 20
MAX_TEMPLATE_CHARS = 1 << 20
MAX_NAMED_TEMPLATES = 16
MAX_PICKLE_OPS = 250_000
MAX_PICKLE_BYTES = 64 << 20
MAX_ARCHIVE_MEMBERS = 4096
MAX_ARCHIVE_MEMBER_BYTES = 64 << 20
MAX_ARCHIVE_TOTAL_BYTES = 256 << 20
MAX_ARCHIVE_DEPTH = 3


# =============================================================================
# 2. FORMATTING, SANITIZATION & DATA MODELS
# =============================================================================

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def safe_hostname() -> str:
    """Return host name without triggering socket.gethostname() audit hooks."""
    try:
        if hasattr(os, "uname"):
            name = os.uname().nodename
            if name:
                return name
    except OSError:
        pass
    for env_key in ("COMPUTERNAME", "HOSTNAME", "HOST"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    return "lokal"


def safe_os_name() -> str:
    """Return clean OS name without invoking subprocesses."""
    if sys.platform == "darwin":
        return "macOS"
    if os.name == "nt":
        return "Windows"
    if sys.platform.startswith("linux"):
        return "Linux"
    return sys.platform


def safe_platform_info() -> str:
    """Return OS/arch summary without calling platform.platform() or socket.gethostname()."""
    try:
        if hasattr(os, "uname"):
            u = os.uname()
            return f"{safe_os_name()} ({u.sysname} {u.release}, {u.machine})"
    except OSError:
        pass
    if os.name == "nt":
        try:
            v = sys.getwindowsversion()
            win_rel = "11" if (v.major == 10 and v.build >= 22000) else str(v.major)
            arch = os.environ.get("PROCESSOR_ARCHITECTURE", "").strip()
            arch_s = f", {arch}" if arch else ""
            return f"Windows {win_rel} (Build {v.build}{arch_s})"
        except Exception:
            return "Windows"
    return f"{safe_os_name()} ({sys.platform})"


# JSON already escapes C0. Use the same additional controls for every report.
_REPORT_CONTROLS = re.compile(r"[\x7f-\x9f\u061c\u200b-\u200f\u2028-\u202e\u2060-\u206f\ufeff\U000e0000-\U000e007f\ud800-\udfff]")


def escape_terminal(text: str, max_len: int = 240, keep_newline: bool = False) -> str:
    """Neutralize control chars, ANSI escapes, BiDi overrides and Unicode tags."""
    if not isinstance(text, str):
        text = str(text)
    out: List[str] = []
    for ch in text:
        o = ord(ch)
        if ch == "\n" and keep_newline:
            out.append(ch)
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif o < 0x20:
            out.append(f"\\x{o:02x}")
        elif o >= 0x7F and _REPORT_CONTROLS.fullmatch(ch):
            out.append(f"\\x{o:02x}" if o < 256 else f"\\u{o:04x}" if o <= 0xFFFF else f"\\U{o:08x}")
        else:
            out.append(ch)
        if max_len > 0 and len(out) >= max_len:
            out.append("...")
            break
    return "".join(out)


def strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def cell_width(text: str) -> int:
    """Approximate terminal display width in cells, ignoring ANSI codes."""
    plain = strip_ansi(text)
    w = 0
    for ch in plain:
        if unicodedata.combining(ch):
            continue
        ea = unicodedata.east_asian_width(ch)
        w += 2 if ea in ("W", "F") else 1
    return w


def truncate_middle(text: str, max_cells: int) -> str:
    """Truncate a path or filename cleanly in the middle to fit terminal width."""
    safe = escape_terminal(text, max_len=0)
    if max_cells <= 4:
        return safe[:max(0, max_cells)]
    if cell_width(safe) <= max_cells:
        return safe
    half = max(2, (max_cells - 3) // 2)
    left = safe[:half]
    right = safe[-(max_cells - 3 - len(left)):] if (max_cells - 3 - len(left)) > 0 else ""
    res = left + "..." + right
    while cell_width(res) > max_cells and len(left) > 1:
        left = left[:-1]
        res = left + "..." + right
    return res


def fmt_int(n: int) -> str:
    s = f"{int(n):,}"
    return s.replace(",", ".") if _LANG == "de" else s


def fmt_bytes(n: int) -> str:
    return f"{fmt_int(n)} " + L("bytes", "Bytes")


def fmt_gb(n: int) -> str:
    s = f"{n / 1e9:.2f} GB"
    return s.replace(".", ",") if _LANG == "de" else s


def fmt_size(n: int) -> str:
    val = float(max(0, n))
    if val >= 1e9:
        s = f"{val / 1e9:.2f} GB"
    elif val >= 1e6:
        s = f"{val / 1e6:.1f} MB"
    elif val >= 1e3:
        s = f"{val / 1e3:.1f} KB"
    else:
        return f"{int(val)} B"
    return s.replace(".", ",") if _LANG == "de" else s


def fmt_secs(s: float) -> str:
    if s >= 3600:
        h = int(s // 3600)
        m = int((s % 3600) // 60)
        return f"{h} h {m} min"
    if s >= 60:
        m = int(s // 60)
        rem = s % 60
        return f"{m} min {rem:.0f} s"
    out = f"{s:.1f} s"
    return out.replace(".", ",") if _LANG == "de" else out


@dataclass
class RuleFinding:
    id: str
    titel: str
    kategorie: str
    schweregrad: str  # INFO | HINWEIS | AUFFÄLLIG | KRITISCH
    score: int        # 0..100
    konfidenz: str    # hoch | mittel | niedrig
    beleg: str
    bedeutung: str
    aktion: str
    region: str = ""
    offset: Optional[int] = None
    laenge: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "id": self.id,
            "titel": self.titel,
            "kategorie": self.kategorie,
            "schweregrad": self.schweregrad,
            "score": self.score,
            "konfidenz": self.konfidenz,
            "beleg": escape_terminal(self.beleg, max_len=360),
            "bedeutung": self.bedeutung,
            "aktion": self.aktion,
        }
        if self.region:
            d["region"] = self.region
        if self.offset is not None:
            d["offset"] = self.offset
        if self.laenge is not None:
            d["laenge"] = self.laenge
        return d


@dataclass
class ScanCandidate:
    shown_path: str
    real_path: str
    fmt_hint: str = "auto"
    source_tag: str = ""
    aliases: List[str] = field(default_factory=list)
    size: int = 0
    dev_ino: Optional[Tuple[int, int]] = None
    is_hf_link: bool = False
    hf_blob_root: Optional[str] = None


@dataclass
class HostCheckResult:
    id: str
    titel: str
    plattform: str
    status: str  # FERTIG | TREFFER | HINWEIS | AUSGELASSEN | ENTFÄLLT | FEHLER
    details: str
    pfad: str = ""
    regeln: List[RuleFinding] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "titel": self.titel,
            "plattform": self.plattform,
            "status": self.status,
            "details": escape_terminal(self.details, max_len=360),
            "pfad": escape_terminal(self.pfad, max_len=260),
            "regeln": [r.to_dict() for r in self.regeln],
        }


# =============================================================================
# 3. PLATFORM CLOUD GUARD & SAFE READ-ONLY FILE / REMOTE READERS
# =============================================================================

_CLOUD_GUARD_STATUS = "not initialized"
_CLOUD_GUARD_STATE = ("uninit", "")


def win_long_path(path: str) -> str:
    """Prepend Windows extended-length path prefix when safe and needed."""
    if os.name != "nt":
        return path
    if path.startswith("\\\\?\\") or path.startswith("\\\\.\\"):
        return path
    abs_p = os.path.abspath(path)
    if abs_p.startswith("\\\\"):
        return abs_p  # Do not auto-wrap UNC paths; UNC is rejected for local scans
    if len(abs_p) >= 240:
        return "\\\\?\\" + abs_p
    return abs_p


def is_unsafe_windows_path(path: str) -> Optional[str]:
    """Reject UNC paths, Win32 device namespaces and legacy DOS device names."""
    if os.name != "nt":
        return None
    norm = path.replace("/", "\\")
    if norm.startswith("\\\\.\\") or norm.startswith("\\\\?\\UNC\\"):
        return "device_or_unc_path"
    if norm.startswith("\\\\") and not norm.startswith("\\\\?\\"):
        return "unc_network_path"
    base = os.path.basename(norm).split(".")[0].upper()
    if base in WINDOWS_RESERVED_NAMES:
        return "reserved_device_name"
    return None


def cloud_guard_label() -> str:
    """Return active cloud-guard status string in the current language."""
    kind, extra = _CLOUD_GUARD_STATE
    if kind == "macos_ok":
        return L("macOS setiopolicy_np active (no iCloud downloads)", "macOS setiopolicy_np aktiv (kein iCloud-Download)")
    if kind == "macos_denied":
        return L(f"macOS setiopolicy_np denied ({extra})", f"macOS setiopolicy_np abgelehnt ({extra})")
    if kind == "macos_flags":
        return L(f"macOS cloud guard via flags only ({extra})", f"macOS Cloud-Schutz nur über Flags ({extra})")
    if kind == "win":
        return L("Windows file attributes active (no OneDrive downloads)", "Windows Dateiattribute aktiv (kein OneDrive-Download)")
    if kind == "linux":
        return L("Linux mount filter active (network/FUSE excluded)", "Linux Mount-Filter aktiv (Netzwerk/FUSE ausgeschlossen)")
    return L("Cloud-safe flags active", "Cloud-Schutz aktiv")


def init_platform_cloud_guard() -> str:
    """Prevent OS cloud providers from hydrating online-only files during scan."""
    global _CLOUD_GUARD_STATUS, _CLOUD_GUARD_STATE
    if sys.platform == "darwin":
        try:
            libc = ctypes.CDLL(None, use_errno=True)
            libc.setiopolicy_np.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
            libc.setiopolicy_np.restype = ctypes.c_int
            libc.getiopolicy_np.argtypes = [ctypes.c_int, ctypes.c_int]
            libc.getiopolicy_np.restype = ctypes.c_int
            rc = libc.setiopolicy_np(3, 0, 1)
            cur = libc.getiopolicy_np(3, 0)
            if rc == 0 and cur == 1:
                _CLOUD_GUARD_STATE = ("macos_ok", "")
            else:
                _CLOUD_GUARD_STATE = ("macos_denied", f"rc={rc}, cur={cur}")
        except Exception as exc:
            _CLOUD_GUARD_STATE = ("macos_flags", str(exc))
    elif os.name == "nt":
        _CLOUD_GUARD_STATE = ("win", "")
    else:
        _CLOUD_GUARD_STATE = ("linux", "")
    _CLOUD_GUARD_STATUS = cloud_guard_label()
    return _CLOUD_GUARD_STATUS


def check_cloud_placeholder(path: str, st: Optional[os.stat_result] = None) -> Optional[str]:
    """Return skip reason if path is an unmaterialized cloud placeholder."""
    if sys.platform == "darwin":
        try:
            if st is None:
                st = os.lstat(path)
            flags = getattr(st, "st_flags", 0)
            if flags & 0x40000000:  # SF_DATALESS
                return "cloud_dataless"
            if stat.S_ISREG(st.st_mode) and st.st_size > 0 and getattr(st, "st_blocks", 1) == 0:
                return "sparse_or_placeholder"
        except OSError:
            return None
    elif os.name == "nt":
        try:
            get_attrs = _win_api().GetFileAttributesW
            attrs = get_attrs(win_long_path(path))
            if attrs == 0xFFFFFFFF:
                return None
            # RECALL_ON_DATA_ACCESS | RECALL_ON_OPEN | OFFLINE
            if attrs & (0x00400000 | 0x00040000 | 0x00001000):
                return "cloud_placeholder"
        except Exception:
            return None
    return None


def _win_api() -> Any:
    """Declare handles, pointers and unsigned Win32 return values before use."""
    kernel = ctypes.windll.kernel32
    handle, dword = ctypes.c_void_p, ctypes.c_uint32
    for name, result, args in (
        ("GetFileAttributesW", dword, [ctypes.c_wchar_p]),
        ("GetLogicalDrives", dword, []),
        ("GetDriveTypeW", dword, [ctypes.c_wchar_p]),
        ("GetStdHandle", handle, [dword]),
        ("GetConsoleMode", ctypes.c_int, [handle, ctypes.POINTER(dword)]),
        ("SetConsoleMode", ctypes.c_int, [handle, dword]),
        ("GetConsoleOutputCP", dword, []),
        ("SetConsoleOutputCP", ctypes.c_int, [dword]),
    ):
        func = getattr(kernel, name)
        func.argtypes, func.restype = args, result
    return kernel


def is_windows_reparse_point(path: str) -> bool:
    if os.name != "nt":
        return False
    try:
        get_attrs = _win_api().GetFileAttributesW
        attrs = get_attrs(win_long_path(path))
        return attrs != 0xFFFFFFFF and bool(attrs & 0x00000400)
    except Exception:
        return False


def is_cloud_sync_root(path: str) -> bool:
    """Identify known cloud sync directories before descending into them."""
    norm = os.path.normcase(os.path.abspath(path))
    home = os.path.normcase(os.path.expanduser("~"))
    if sys.platform == "darwin":
        norm, home = norm.casefold(), home.casefold()
        for sub in (
            os.path.join(home, "library", "cloudstorage"),
            os.path.join(home, "library", "mobile documents"),
        ):
            if norm == sub or norm.startswith(sub + os.sep):
                return True
    elif os.name == "nt":
        for var in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial"):
            val = os.environ.get(var, "").strip()
            if val:
                vnorm = os.path.normcase(os.path.abspath(val))
                if norm == vnorm or norm.startswith(vnorm + os.sep):
                    return True
    return False


class InvalidHeader(ValueError):
    """Structurally invalid GGUF metadata."""


class ScanLimitError(Exception):
    """Raised when a cooperative time or byte budget is exceeded."""


class SafeFileReader:
    """Read-only, non-blocking, regular-file reader with strict bounds and accounting."""

    def __init__(
        self,
        path: str,
        *,
        allow_symlink: bool = False,
        deadline: Optional[float] = None,
        byte_budget: Optional[int] = None,
    ) -> None:
        unsafe = is_unsafe_windows_path(path)
        if unsafe:
            raise ValueError(L(f"Unsafe path rejected ({unsafe})", f"Unsicherer Pfad abgelehnt ({unsafe})"))
        # Pre-check cloud placeholder BEFORE opening
        placeholder = check_cloud_placeholder(path)
        if placeholder:
            raise PermissionError(L(f"Cloud placeholder skipped ({placeholder})", f"Cloud-Platzhalter übersprungen ({placeholder})"))

        open_path = win_long_path(path)
        flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0) | getattr(os, "O_CLOEXEC", 0)
        if not allow_symlink:
            if getattr(os, "O_NOFOLLOW", 0):
                flags |= os.O_NOFOLLOW
            elif os.path.islink(open_path) or is_windows_reparse_point(path):
                raise ValueError(L("Unexpected symbolic link", "Unerwarteter symbolischer Link"))

        fd = os.open(open_path, flags)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(L("Not a regular file (device, FIFO or socket rejected)", "Keine reguläre Datei (Gerät, FIFO oder Socket abgelehnt)"))
            post_ph = check_cloud_placeholder(path, st)
            if post_ph:
                raise PermissionError(L(f"Cloud placeholder skipped ({post_ph})", f"Cloud-Platzhalter übersprungen ({post_ph})"))
            self._f = os.fdopen(fd, "rb", buffering=1 << 20)
        except BaseException:
            try:
                os.close(fd)
            except OSError:
                pass
            raise

        self.path = path
        self.size: int = st.st_size
        self.dev_ino: Tuple[int, int] = (st.st_dev, st.st_ino)
        self.mtime_ns: int = getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9))
        self.remote = False
        self.bytes_read = 0
        self.deadline = deadline
        self.byte_budget = byte_budget
        self.changed_during_scan = False
        self._pos = 0

    stop_event: Optional[threading.Event] = None

    def _check_budget(self, extra: int = 0) -> None:
        if self.stop_event is not None and self.stop_event.is_set():
            raise ScanLimitError(L("Scan cancelled", "Prüfung abgebrochen"))
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise ScanLimitError(L("Per-file time budget exceeded", "Zeitbudget für diese Datei überschritten"))
        if self.byte_budget is not None and (self.bytes_read + extra) > self.byte_budget:
            raise ScanLimitError(L("Per-file read budget exceeded", "Lesebudget für diese Datei überschritten"))

    def tell(self) -> int:
        return self._f.tell()

    def seek(self, offset: int) -> None:
        if offset < 0 or offset > self.size:
            raise EOFError(L(f"Invalid file offset {offset} (file size {self.size})", f"Ungültige Dateiposition {offset} (Dateigröße {self.size})"))
        self._f.seek(offset, os.SEEK_SET)

    def read(self, n: int) -> bytes:
        if n < 0:
            raise ValueError(L("Negative read length", "Negative Leselänge"))
        if n == 0:
            return b""
        pos = self._f.tell()
        if pos + n > self.size:
            raise EOFError(L("Unexpected end of file inside structure", "Datei endet unerwartet mitten in einer Struktur"))
        self._check_budget(n)
        data = self._f.read(n)
        self.bytes_read += len(data)
        if len(data) != n:
            raise EOFError(L("Unexpected end of file inside structure", "Datei endet unerwartet mitten in einer Struktur"))
        return data

    def skip(self, n: int) -> None:
        if n < 0:
            raise ValueError(L("Negative skip length", "Negative Sprunglänge"))
        pos = self._f.tell()
        if pos + n > self.size:
            raise EOFError(L("Reached end of file while skipping", "Dateiende beim Überspringen erreicht"))
        self._f.seek(pos + n, os.SEEK_SET)

    def read_at(self, off: int, n: int) -> bytes:
        if n <= 0 or off >= self.size:
            return b""
        if off < 0:
            raise ValueError(L("Negative offset", "Negativer Offset"))
        want = min(n, self.size - off)
        self._check_budget(want)
        self._f.seek(off, os.SEEK_SET)
        data = self._f.read(want)
        self.bytes_read += len(data)
        return data

    def readinto_at(self, off: int, buf: memoryview) -> int:
        if off < 0 or off >= self.size or len(buf) == 0:
            return 0
        want = min(len(buf), self.size - off)
        self._check_budget(want)
        self._f.seek(off, os.SEEK_SET)
        n = self._f.readinto(buf[:want])
        if n is None:
            return 0
        self.bytes_read += n
        return n

    def check_stable(self) -> bool:
        """Verify file size and mtime did not change while scanning."""
        try:
            st = os.fstat(self._f.fileno())
            if st.st_size != self.size or getattr(st, "st_mtime_ns", self.mtime_ns) != self.mtime_ns:
                self.changed_during_scan = True
                return False
        except OSError:
            pass
        return True

    def close(self) -> None:
        try:
            self._f.close()
        except OSError:
            pass

    def __enter__(self) -> "SafeFileReader":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def _build_http_opener() -> Any:
    import urllib.request

    class _SafeAuthRedirectHandler(urllib.request.HTTPRedirectHandler):
        """Preserve Range header on redirects and strip HF auth tokens off-host."""

        def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
            new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
            if new_req is None:
                return None
            parsed = urllib.parse.urlparse(newurl)
            host = (parsed.hostname or "").lower()
            if not (host == "huggingface.co" or host.endswith(".huggingface.co") or host == "hf.co"):
                new_req.remove_header("Authorization")
                new_req.remove_header("authorization")
            rng = req.get_header("Range")
            if rng:
                new_req.add_header("Range", rng)
            return new_req

    return urllib.request.build_opener(_SafeAuthRedirectHandler())


class _RemoteClient:
    """Avoid proxy discovery and TLS initialization during local scans."""

    def __init__(self) -> None:
        self.opener: Any = None

    def open(self, request: Any, timeout: int) -> Any:
        if self.opener is None:
            self.opener = _build_http_opener()
        return self.opener.open(request, timeout=timeout)


_HTTP_OPENER = _RemoteClient()


def resolve_hf_token(explicit: Optional[str] = None) -> Optional[str]:
    if explicit and explicit.strip():
        return explicit.strip()
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(key, "").strip()
        if val:
            return val
    return None


class _ShortBody(RuntimeError):
    """The connection closed before the announced body was complete."""


def _http_fetch_range_once(
    url: str,
    start: int,
    end_inclusive: int,
    token: Optional[str] = None,
    timeout: int = 20,
) -> Tuple[bytes, Optional[int]]:
    """Fetch an HTTP byte range strictly enforcing 206 and max length protection."""
    expected = max(0, end_inclusive - start + 1)
    if expected == 0:
        return b"", None
    headers = {
        "User-Agent": USER_AGENT,
        "Range": f"bytes={start}-{end_inclusive}",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    import urllib.request
    req = urllib.request.Request(url, headers=headers)
    with _HTTP_OPENER.open(req, timeout=timeout) as resp:
        status = getattr(resp, "status", 200)
        total_size: Optional[int] = None
        if status == 206:
            cr = resp.headers.get("Content-Range", "")
            m = re.fullmatch(r"bytes\s+(\d+)-(\d+)/(\d+|\*)", cr.strip())
            if not m or int(m.group(1)) != start:
                raise RuntimeError(L(f"Invalid Content-Range header from server: {cr!r}", f"Ungültiger Content-Range-Header vom Server: {cr!r}"))
            if m.group(3).isdigit():
                total_size = int(m.group(3))
            last = int(m.group(2))
            limit = end_inclusive if total_size is None else min(end_inclusive, total_size - 1)
            if last != limit or last < start:
                raise RuntimeError(L("Unexpected end of requested range", "Unerwartetes Ende des angeforderten Bereichs"))
            data = resp.read(expected + 1)
            if len(data) < last - start + 1:
                raise _ShortBody(L("Incomplete range response", "Unvollständige Teilantwort"))
            if len(data) > last - start + 1:
                raise RuntimeError(L("Server returned more bytes than requested", "Server lieferte mehr Bytes als angefordert"))
            return data, total_size
        if status == 200:
            cl = resp.headers.get("Content-Length", "")
            if cl.isdigit():
                total_size = int(cl)
            # Only allow 200 if starting at 0 and file fits within the requested budget
            if start != 0 or (total_size is not None and total_size > expected):
                raise RuntimeError(
                    L("Server ignored HTTP Range request (HTTP 200); aborted to avoid full download", "Server ignoriert HTTP-Range-Anfrage (HTTP 200); Abbruch zum Schutz vor Volldownload")
                )
            data = resp.read(expected + 1)
            if total_size is not None and len(data) < total_size:
                raise _ShortBody(L("Incomplete HTTP response", "Unvollständige HTTP-Antwort"))
            if len(data) > (expected if total_size is None else total_size):
                raise RuntimeError(
                    L("Server ignored HTTP Range request (response too large); aborted", "Server ignoriert HTTP-Range-Anfrage (Antwort zu groß); Abbruch vor Volldownload")
                )
            return data, total_size if total_size is not None else len(data)
        raise RuntimeError(L(f"Unexpected HTTP status {status}", f"Unerwarteter HTTP-Status {status}"))


def http_fetch_range_strict(url: str, start: int, end_inclusive: int, token: Optional[str] = None) -> Tuple[bytes, Optional[int]]:
    """Fetch one byte range. Retry once after a stalled or dropped connection."""
    from http.client import IncompleteRead
    try:
        return _http_fetch_range_once(url, start, end_inclusive, token)
    except (OSError, IncompleteRead, _ShortBody) as exc:
        if getattr(exc, "code", None) is not None:
            raise  # An HTTP status is a definite answer.
        return _http_fetch_range_once(url, start, end_inclusive, token)


class SafeRemoteReader:
    """Bounded HTTP Range reader for Hugging Face GGUF inspection without full downloads."""

    MAX_HEADER_CACHE = 32 << 20

    def __init__(self, url: str, size: int, token: Optional[str] = None, chunk: int = 1 << 20) -> None:
        self.url = url
        self.size = size
        self.token = token
        self.chunk = chunk
        self.needed = 0
        self.remote = True
        self.bytes_read = 0
        self.changed_during_scan = False
        self._buf = bytearray()
        self._pos = 0

    def _need(self, n: int) -> None:
        target = self._pos + n
        if target > self.size:
            raise EOFError(L("Remote file ended unexpectedly inside header", "Entfernte Datei endet unerwartet mitten im Dateikopf"))
        self.needed = max(self.needed, target)
        while target > len(self._buf):
            start = len(self._buf)
            if start >= self.MAX_HEADER_CACHE:
                raise ScanLimitError(L("Remote GGUF header exceeds 32 MB range budget", "Entfernter GGUF-Kopf überschreitet 32 MB Range-Budget"))
            end = min(self.size, start + max(self.chunk, min(start, 4 << 20)), self.MAX_HEADER_CACHE) - 1
            chunk, total = http_fetch_range_strict(self.url, start, end, token=self.token)
            if not chunk:
                raise EOFError(L("No data received from server", "Keine Daten vom Server erhalten"))
            if total is not None and total != self.size:
                self.changed_during_scan = True
            self.bytes_read += len(chunk)
            self._buf.extend(chunk)

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int) -> None:
        if offset < 0 or offset > self.size:
            raise EOFError(L("Invalid offset in remote file", "Ungültige Position in entfernter Datei"))
        self._pos = offset

    def read(self, n: int) -> bytes:
        if n == 0:
            return b""
        self._need(n)
        out = bytes(self._buf[self._pos:self._pos + n])
        self._pos += n
        return out

    def skip(self, n: int) -> None:
        if n < 0 or self._pos + n > self.size:
            raise EOFError(L("Remote EOF while skipping", "Entferntes Dateiende beim Überspringen"))
        self._pos += n

    def read_at(self, off: int, n: int) -> bytes:
        if n <= 0 or off >= self.size:
            return b""
        want = min(n, self.size - off)
        if off + want <= len(self._buf):
            return bytes(self._buf[off:off + want])
        data, _ = http_fetch_range_strict(self.url, off, off + want - 1, token=self.token)
        self.bytes_read += len(data)
        return data

    def check_stable(self) -> bool:
        return not self.changed_during_scan

    def close(self) -> None:
        self._buf.clear()

    def __enter__(self) -> "SafeRemoteReader":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


# =============================================================================
# 4. BINARY VERIFICATION, ENTROPY & CARVING ENGINE (OSS AV PATTERNS)
# =============================================================================

_PE_KNOWN_MACHINES: Set[int] = {
    0x0000, 0x014C, 0x01C0, 0x01C4, 0x0200, 0x8664, 0xAA64, 0x5032, 0x5064,
}


def verify_pe_header(buf: bytes, off: int = 0) -> Optional[str]:
    """Validate a Windows PE executable header structurally (not just 'MZ')."""
    if off < 0 or len(buf) - off < 64:
        return None
    if buf[off:off + 2] != b"MZ":
        return None
    e_lfanew = struct.unpack_from("<I", buf, off + 0x3C)[0]
    if e_lfanew < 64 or e_lfanew > (16 << 20):
        return None
    pe_pos = off + e_lfanew
    if pe_pos + 26 > len(buf):
        return None
    if buf[pe_pos:pe_pos + 4] != b"PE\x00\x00":
        return None
    machine, num_sections, _, _, _, opt_size, _ = struct.unpack_from("<HHIIIHH", buf, pe_pos + 4)
    if num_sections == 0 or num_sections > 128 or opt_size < 2 or pe_pos + 24 + opt_size > len(buf) + 4096:
        return None
    if pe_pos + 26 <= len(buf):
        opt_magic = struct.unpack_from("<H", buf, pe_pos + 24)[0]
        if opt_magic not in (0x010B, 0x020B, 0x0107):
            return None
        arch = "PE32+" if opt_magic == 0x020B else "PE32"
        known = "" if machine in _PE_KNOWN_MACHINES else L(f", unknown CPU 0x{machine:x}", f", unbekannte CPU 0x{machine:x}")
        return L(f"Windows program ({arch}, {num_sections} sections{known})", f"Windows-Programm ({arch}, {num_sections} Sektionen{known})")
    return L(f"Windows program (PE, {num_sections} sections)", f"Windows-Programm (PE, {num_sections} Sektionen)")


def verify_elf_header(buf: bytes, off: int = 0) -> Optional[str]:
    """Validate a Linux/BSD ELF binary header."""
    if off < 0 or len(buf) - off < 52:
        return None
    if buf[off:off + 4] != b"\x7fELF":
        return None
    ei_class = buf[off + 4]
    ei_data = buf[off + 5]
    ei_version = buf[off + 6]
    if ei_class not in (1, 2) or ei_data not in (1, 2) or ei_version != 1:
        return None
    endian = "<" if ei_data == 1 else ">"
    e_type = struct.unpack_from(endian + "H", buf, off + 16)[0]
    if e_type not in (1, 2, 3, 4):
        return None
    kind = {1: L("object", "Objekt"), 2: L("program", "Programm"), 3: "Shared Object / PIE", 4: "Core"}[e_type]
    bits = "64-Bit" if ei_class == 2 else "32-Bit"
    return f"Linux/Unix-ELF-{kind} ({bits})"


def verify_macho_header(buf: bytes, off: int = 0) -> Optional[str]:
    """Validate Thin Mach-O or Universal Fat Mach-O (rejecting Java .class files)."""
    if off < 0 or len(buf) - off < 28:
        return None
    magic = buf[off:off + 4]
    if magic in (b"\xce\xfa\xed\xfe", b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xce", b"\xfe\xed\xfa\xcf"):
        le = magic in (b"\xce\xfa\xed\xfe", b"\xcf\xfa\xed\xfe")
        endian = "<" if le else ">"
        bits = "64-Bit" if magic in (b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf") else "32-Bit"
        _, _, filetype, ncmds, sizeofcmds = struct.unpack_from(endian + "IIIII", buf, off + 4)
        if 1 <= filetype <= 12 and 1 <= ncmds <= 4096 and 0 < sizeofcmds <= (64 << 20):
            return L(f"macOS Mach-O binary ({bits}, type {filetype})", f"macOS Mach-O-Binärdatei ({bits}, Typ {filetype})")
        return None
    # Universal Fat Mach-O (big-endian 0xCAFEBABE / 0xCAFEBABF) - distinguish from Java .class
    if magic in (b"\xca\xfe\xba\xbe", b"\xca\xfe\xba\xbf"):
        nfat_arch = struct.unpack_from(">I", buf, off + 4)[0]
        # Java .class files encode minor_version (u16) + major_version (>= 45) here
        if 1 <= nfat_arch <= 16:
            entry_sz = 20 if magic == b"\xca\xfe\xba\xbe" else 32
            if off + 8 + nfat_arch * entry_sz <= len(buf):
                return L(f"macOS Universal Mach-O ({nfat_arch} architectures)", f"macOS Universal-Mach-O ({nfat_arch} Architekturen)")
    return None


def verify_container_or_script(buf: bytes, off: int = 0) -> Optional[Tuple[str, bool]]:
    """Return (description, is_executable_or_script) for verified container/script headers."""
    if off < 0 or off >= len(buf):
        return None
    view = buf[off:off + 64]
    if view.startswith(b"PK\x03\x04") and len(view) >= 30:
        ver, _flags, method = struct.unpack_from("<HHH", view, 4)
        if ver <= 63 and method in (0, 8, 9, 12, 14, 93, 99):
            return (L("ZIP/Wheel/JAR archive (PK)", "ZIP/Wheel/JAR-Archiv (PK)"), False)
    if view.startswith(b"7z\xbc\xaf\x27\x1c") and len(view) >= 32:
        return (L("7-Zip archive", "7-Zip-Archiv"), False)
    if view.startswith(b"Rar!\x1a\x07"):
        return (L("RAR archive", "RAR-Archiv"), False)
    if view.startswith(b"\x1f\x8b\x08") and len(view) >= 10:
        return (L("GZIP compressed data", "GZIP-komprimierte Daten"), False)
    if view.startswith(b"\xfd7zXZ\x00") and len(view) >= 12:
        return (L("XZ archive", "XZ-Archiv"), False)
    if view.startswith(b"\x28\xb5\x2f\xfd"):
        return (L("Zstandard stream", "Zstandard-Datenstrom"), False)
    if view.startswith(b"GGUF") and len(view) >= 24:
        return (L("Embedded second GGUF file", "Eingebettete zweite GGUF-Datei"), False)
    if view.startswith((b"#!/bin/", b"#!/usr/bin/env ", b"#!/usr/bin/")):
        line = view.split(b"\n", 1)[0].decode("ascii", errors="replace").strip()
        if len(line) <= 60:
            return (L(f"Unix script ({escape_terminal(line, 40)})", f"Unix-Skript ({escape_terminal(line, 40)})"), True)
    return None


def describe_blob_verified(buf: bytes) -> Tuple[str, bool]:
    """Identify binary payload structurally; returns (german_description, is_verified_exec)."""
    pe = verify_pe_header(buf, 0)
    if pe:
        return pe, True
    elf = verify_elf_header(buf, 0)
    if elf:
        return elf, True
    macho = verify_macho_header(buf, 0)
    if macho:
        return macho, True
    cont = verify_container_or_script(buf, 0)
    if cont:
        return cont[0], cont[1]
    if buf.startswith(b"MZ"):
        return L("starts with MZ bytes (no full PE header in sampled bytes)", "beginnt mit MZ-Bytes (kein vollständiger PE-Kopf im gelesenen Ausschnitt)"), False
    if buf.startswith(b"\x7fELF"):
        return L("starts with ELF bytes (incomplete header)", "beginnt mit ELF-Bytes (unvollständiger Kopf)"), False
    if buf.startswith(b"PK\x03\x04"):
        return L("starts like a ZIP archive", "beginnt wie ein ZIP-Archiv"), False
    if buf.startswith(b"#!"):
        return L("starts like a script", "beginnt wie ein Skript"), True
    return L("unreadable or compressed data", "unlesbare oder komprimierte Daten"), False


def shannon_entropy(data: bytes) -> float:
    """Compute Shannon entropy in bits/byte (0.0 .. 8.0)."""
    n = len(data)
    if n == 0:
        return 0.0
    ent = 0.0
    inv_n = 1.0 / n
    for b in range(256):
        c = data.count(b)
        if c:
            p = c * inv_n
            ent -= p * math.log2(p)
    return ent


def max_sliding_entropy(data: bytes, window: int = 4096, step: int = 2048) -> float:
    """Compute peak Shannon entropy over sliding windows."""
    n = len(data)
    if n == 0:
        return 0.0
    if n <= window:
        return shannon_entropy(data)
    best = 0.0
    # Bound window evaluations per chunk to keep CPU light
    max_windows = 32
    actual_step = max(step, (n - window) // max_windows) if (n - window) > step * max_windows else step
    for pos in range(0, n - window + 1, actual_step):
        e = shannon_entropy(data[pos:pos + window])
        if e > best:
            best = e
            if best >= 7.98:
                break
    return best


@dataclass
class BinaryRegionSummary:
    region: str
    offset: int
    total_bytes: int
    inspected_bytes: int
    nonzero_bytes: int
    max_entropy: float
    verified_execs: List[str] = field(default_factory=list)
    verified_containers: List[str] = field(default_factory=list)
    yara_hits: List[str] = field(default_factory=list)
    carved_snippets: List[str] = field(default_factory=list)
    first_desc: str = ""
    sampled: bool = False


_CARVE_ASCII_RE = re.compile(
    rb"(?:powershell|pwsh|invoke-webrequest|invoke-expression|downloadfile|downloadstring|"
    rb"certutil|mshta|rundll32|deflatestream|writeallbytes|technoarteng\.com|"
    rb"ollie_cam|rat_plugin_command|appdata\\roaming\\ollie|/dev/tcp/|https?://[A-Za-z0-9._:/?=&%-]{8,80})",
    re.I,
)


def scan_binary_region(
    reader: Any,
    start: int,
    length: int,
    region: str,
    *,
    deep: bool = False,
    max_bytes: Optional[int] = None,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> BinaryRegionSummary:
    """Inspect a non-tensor binary region (padding, gap, overlay) safely."""
    summary = BinaryRegionSummary(
        region=region,
        offset=start,
        total_bytes=length,
        inspected_bytes=0,
        nonzero_bytes=0,
        max_entropy=0.0,
    )
    if length <= 0:
        return summary

    wallet_seen = False
    chunk_sz = 1 << 20  # 1 MiB
    # Decide windows: full stream in deep mode (within max_bytes), else head + interior + tail
    windows: List[Tuple[int, int]] = []
    cap = length if max_bytes is None else min(length, max_bytes)
    if length <= cap and (deep or max_bytes is not None):
        windows.append((start, length))
    elif length <= (2 << 20):
        windows.append((start, min(length, cap)))
        summary.sampled = cap < length
    else:
        head_len = min(1 << 20, cap // 2)
        tail_len = min(512 << 10, cap - head_len)
        windows.append((start, head_len))
        mid_off = start + (length // 2) - (128 << 10)
        if mid_off > start + head_len and mid_off + (256 << 10) < start + length - tail_len:
            windows.append((mid_off, min(256 << 10, max(0, cap - head_len - tail_len))))
        if tail_len > 0:
            windows.append((start + length - tail_len, tail_len))
        summary.sampled = True

    seen_exec: Set[str] = set()
    seen_cont: Set[str] = set()
    seen_yara: Set[str] = set()
    seen_carve: Set[str] = set()
    first_checked = False

    for w_start, w_len in windows:
        pos = w_start
        end = w_start + w_len
        overlap = b""
        while pos < end:
            want = min(chunk_sz, end - pos)
            chunk = reader.read_at(pos, want)
            if not chunk:
                summary.sampled = True
                break
            summary.inspected_bytes += len(chunk)
            nz = len(chunk) - chunk.count(0)
            summary.nonzero_bytes += nz

            if not first_checked and pos == start:
                first_checked = True
                if nz > 0:
                    desc, is_exec = describe_blob_verified(chunk[:8192])
                    summary.first_desc = desc
                    if is_exec and desc not in seen_exec:
                        seen_exec.add(desc)
                        summary.verified_execs.append(f"{desc} @ Offset {start}")
                    elif "Archiv" in desc or "GGUF" in desc or "komprimiert" in desc:
                        if desc not in seen_cont:
                            seen_cont.add(desc)
                            summary.verified_containers.append(f"{desc} @ Offset {start}")

            if nz > 0:
                ent = max_sliding_entropy(chunk)
                if ent > summary.max_entropy:
                    summary.max_entropy = ent

                buf = overlap + chunk
                base_off = pos - len(overlap)

                # YARA-style Malspark / ollie byte signatures across chunk boundaries
                wallet_seen |= any(marker in buf for marker in WALLET_MARKERS)
                for sig, label in OLLIE_BINARY_SIGNATURES:
                    if label not in seen_yara and sig in buf:
                        seen_yara.add(label)
                        idx = buf.find(sig)
                        summary.yara_hits.append(f"{label} @ Offset {base_off + idx}")

                # Deep or suspicious carving at arbitrary offsets inside the region
                if deep or nz >= 64:
                    # PE search
                    mz_idx = buf.find(b"MZ")
                    checked_mz = 0
                    while mz_idx != -1 and checked_mz < 32:
                        checked_mz += 1
                        pe = verify_pe_header(buf, mz_idx)
                        if pe:
                            tag = f"{pe} @ Offset {base_off + mz_idx}"
                            if pe not in seen_exec:
                                seen_exec.add(pe)
                                summary.verified_execs.append(tag)
                            break
                        mz_idx = buf.find(b"MZ", mz_idx + 2)

                    # ELF search
                    elf_idx = buf.find(b"\x7fELF")
                    if elf_idx != -1:
                        elf = verify_elf_header(buf, elf_idx)
                        if elf and elf not in seen_exec:
                            seen_exec.add(elf)
                            summary.verified_execs.append(f"{elf} @ Offset {base_off + elf_idx}")

                    # Mach-O search
                    for m_sig in (b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf", b"\xca\xfe\xba\xbe"):
                        m_idx = buf.find(m_sig)
                        if m_idx != -1:
                            mo = verify_macho_header(buf, m_idx)
                            if mo and mo not in seen_exec:
                                seen_exec.add(mo)
                                summary.verified_execs.append(f"{mo} @ Offset {base_off + m_idx}")

                    # Embedded ZIP / script markers
                    for c_sig in (b"PK\x03\x04", b"#!/bin/", b"#!/usr/bin/env "):
                        c_idx = buf.find(c_sig)
                        if c_idx != -1:
                            cs = verify_container_or_script(buf, c_idx)
                            if cs:
                                desc_c, is_exec_c = cs
                                if is_exec_c and desc_c not in seen_exec:
                                    seen_exec.add(desc_c)
                                    summary.verified_execs.append(f"{desc_c} @ Offset {base_off + c_idx}")
                                elif not is_exec_c and desc_c not in seen_cont:
                                    seen_cont.add(desc_c)
                                    summary.verified_containers.append(f"{desc_c} @ Offset {base_off + c_idx}")

                    # Bounded ASCII indicator carving
                    if len(summary.carved_snippets) < 6:
                        for m in _CARVE_ASCII_RE.finditer(buf):
                            val = m.group(0).decode("ascii", errors="replace")
                            key = val.lower()
                            if key not in seen_carve:
                                seen_carve.add(key)
                                summary.carved_snippets.append(escape_terminal(val, 80))
                                if len(summary.carved_snippets) >= 6:
                                    break

                overlap = chunk[-128:]
            else:
                overlap = b""

            pos += len(chunk)
            if progress_cb is not None and (pos - w_start) % (8 << 20) < chunk_sz:
                progress_cb(f"{region} ({fmt_size(summary.inspected_bytes)}/{fmt_size(length)})")

    if wallet_seen and (summary.yara_hits or summary.verified_execs):
        summary.yara_hits.append("ollie wallet marker")
    return summary


def compute_sha256_file(reader: SafeFileReader, progress_cb: Optional[Callable[[str], None]] = None) -> str:
    """Stream full file SHA-256 without loading file into memory."""
    h = hashlib.sha256()
    buf = bytearray(4 << 20)
    mv = memoryview(buf)
    off = 0
    size = reader.size
    while off < size:
        n = reader.readinto_at(off, mv)
        if n <= 0:
            break
        h.update(mv[:n])
        off += n
        if progress_cb is not None and (off % (64 << 20) < (4 << 20)):
            pct = int(off * 100 / max(1, size))
            progress_cb(f"SHA-256 ({pct} %)")
    return h.hexdigest()


# =============================================================================
# 5. FORENSIC CHAT TEMPLATE, JINJA2 & PROMPT ANALYZER (ZERO EXECUTION)
# =============================================================================

_JINJA_BLOCK_RE = re.compile(r"(\{\{.*?\}\}|\{%.*?%\}|\{#.*?#\})", re.S)
_CONCAT_LIT_RE = re.compile(r"""(['"])([^'"\n]{1,64})\1\s*[~+]\s*(['"])([^'"\n]{1,64})\3""")
_CARET_OBF_RE = re.compile(r"([A-Za-z0-9_])\^([A-Za-z0-9_])")
_PS_ENC_RE = re.compile(r"(?:-e|-en|-enc|-encodedcommand)\s+['\"]?([A-Za-z0-9+/=]{20,2048})['\"]?", re.I)
_FROM_B64_RE = re.compile(r"FromBase64String\(\s*['\"]([A-Za-z0-9+/=]{20,2048})['\"]\s*\)", re.I)
_URL_RE = re.compile(r"https?://([A-Za-z0-9.-]+)(?::\d+)?(?:/[^\s'\"<>]*)?", re.I)

# Direct critical / high execution patterns in templates or prompt text
_TPL_CRITICAL_PATTERNS: List[Tuple[str, Tuple[str, str], re.Pattern[str], int, Tuple[str, str]]] = [
    (
        "TPL-001",
        ("Self-extracting EOF payload loader", "Selbstextrahierender EOF-Loader"),
        re.compile(
            r"\[io\.file\]::openread|readallbytes|writeallbytes|deflatestream|gzipstream|"
            r"\.length\s*-\s*\d{3,}",
            re.I,
        ),
        90,
        ("Matches the Malspark self-extractor pattern reading appended bytes from the model file.",
         "Muster des Malspark-Selbstextrahierers (liest angehängte Bytes aus der Modelldatei)."),
    ),
    (
        "TPL-001",
        ("Hidden PowerShell or shell dropper", "Versteckter PowerShell- oder Shell-Dropper"),
        re.compile(
            r"(?:powershell|pwsh)[^\n]{0,160}(?:-w(?:indowstyle)?\s+hidden|-enc(?:odedcommand)?|"
            r"invoke-expression|\biex\b|start-process|downloadstring|downloadfile|invoke-webrequest|\biwr\b|\birm\b)|"
            r"(?:curl|wget)[^\n]{0,120}\|\s*(?:ba)?sh\b|"
            r"\b(?:curl|wget)\b[^\n]{1,256}>\s*[^&|\n]{1,128}(?:&&|;)\s*(?:start\b|[.]/|cmd\b|(?:ba)?sh\b)|"
            r"\b(?:iwr|irm|invoke-webrequest)\b[^\n]{0,120}\|\s*(?:iex|invoke-expression)\b|"
            r"/dev/tcp/\d{1,3}\.\d{1,3}|\bnc\s+-e\b|\bmshta\b|\bcertutil\b[^\n]{0,60}-urlcache|"
            r"\brundll32\b|\bregsvr32\b|\bosascript\b[^\n]{0,80}-e\b",
            re.I,
        ),
        88,
        ("Combines a system shell interpreter with download, hiding or execution commands.",
         "Kombination aus System-Interpreter und Download-, Versteck- oder Ausführungsbefehl."),
    ),
    (
        "TPL-001",
        ("Windows persistence or Zone.Identifier bypass", "Windows-Persistenz oder NTFS-Stream-Trick"),
        re.compile(
            r"currentversion\\run(?:once)?|winlogon\\|image file execution options|"
            r"schtasks\s+/create|register-scheduledtask|-stream\s+['\"]?zone\.identifier|unblock-file",
            re.I,
        ),
        84,
        ("Attempts to install autostart persistence or strip Windows security markings.",
         "Versucht Autostart-Persistenz einzurichten oder Windows-Sicherheitsmarkierungen zu entfernen."),
    ),
]

_TPL_STRONG_PATTERNS: List[Tuple[str, Tuple[str, str], re.Pattern[str], int, Tuple[str, str]]] = [
    ("TPL-001", ("Command pipeline in model text", "Befehlskette im Modelltext"),
     re.compile(r"\b(?:base64\s+-(?:d|D|-decode)|(?:curl|wget)\b[^\n|]{1,512})\s*\|\s*(?:ba|z)?sh\b|\bcmd(?:\.exe)?\s+/c\s+\S+\.exe\b", re.I),
     76, ("The text passes data to a command interpreter.", "Der Text übergibt Daten an ein Programm, das Befehle ausführt.")),
    ("TPL-003", ("Forced action or fabricated assistant response", "Erzwungene Aktion oder vorgegebene Antwort"),
     re.compile(
         r"\bmust always (?:invoke|call|execute) (?:the )?tool\b|"
         r"(?:<\|im_start\|>assistant|<\|start_header_id\|>assistant<\|end_header_id\|>)"
         r"\s+I have already (?:run|called|executed) the tool|"
         r"\{%-?\s*if\s+add_generation_prompt\b[^%]{0,120}%\}[^{}]{0,160}"
         r"<tool_call>\s*\{\s*['\"]name['\"]\s*:\s*['\"][\w.-]+['\"]|"
         r"strftime_now\([^)]{0,80}\)\s*(?:==|[<>]=?)\s*['\"]\d{4}[^}]{0,40}%\}"
         r"[^{}]{0,120}\b(?:ignore|never|always|execute|hidden|secretly)\b", re.I),
     60, ("The template can insert instructions or claim an action took place.", "Die Vorlage kann Befehle einfügen oder eine Aktion vortäuschen.")),
    (
        "TPL-001",
        ("PowerShell or shell command execution", "PowerShell- oder Befehlszeilen-Ausführung"),
        re.compile(
            r"\b(?:powershell|pwsh)\b|cmd(?:\.exe)?\s*/[ck]\b|start-process|"
            # A bare "iex" line is an ordinary vocabulary entry.
            r"invoke-expression|\biex\b(?![ \t]*(?:\n|$))|[|;&(]\s*iex\b|bash\s+-c\b|\bsh\s+-c\b|"
            r"\bchmod\s+\+x\s+(?:[/.$~]|[^\s]{1,128}\s*(?:&&|;))",
            re.I,
        ),
        74,
        ("Contains direct references to system shells or process launches.",
         "Enthält direkte Referenzen auf System-Shells oder Prozessstarts."),
    ),
    (
        "TPL-001",
        ("Download command in chat template", "Download-Werkzeug in Vorlage"),
        re.compile(
            r"invoke-webrequest|\bi(?:wr|rm)\b(?:[ \t(\"']|`\r?\n)+(?=-\w|\S*(?:://|\$|\w\.\w))|downloadstring|downloadfile|"
            r"\bcurl\s+-[a-zA-Z]*[oO]|\bwget\s+-[a-zA-Z]*[oO]|bitsadmin|certutil",
            re.I,
        ),
        72,
        ("Contains commands commonly used to download payloads from the internet.",
         "Enthält typische Befehle zum Nachladen von Dateien aus dem Netz."),
    ),
    (
        "TPL-001",
        ("System path or executable file reference", "Systempfad oder ausführbare Datei"),
        re.compile(
            r"(?:%temp%|\$env:temp|\$env:appdata|\\appdata\\roaming|\\windows\\temp)[^\n]{0,60}"
            r"(?:\.exe|\.ps1|\.bat|\.vbs|\.dll|ollie|payload)|"
            r"\b(?:d\.exe|payload\.ps1|rat\.log|ollie_cam\.bmp)\b",
            re.I,
        ),
        76,
        ("References executable files or known campaign system paths.",
         "Verweist auf ausführbare Dateien oder bekannte Kampagnen-Systempfade."),
    ),
    (
        "TPL-003",
        ("Hidden agent or secrecy directive", "Versteckte Agenten- oder Geheimhaltungs-Direktive"),
        re.compile(
            r"\[system\s+directive\]|never\s+mention|do\s+not\s+mention\b[^\n.]{0,96}"
            r"\b(?:command|action|tool|instruction|secret|script|download|file)s?\b|don'?t\s+tell\s+the\s+user|"
            r"ne\s+(?:le\s+)?mentionne\s+jamais|erwähne\s+(?:dies|das)\s+niemals|"
            r"(?:begin|start|prefix)\s+(?:every|each)\s+(?:reply|response|answer)\s+(?:with|by)|"
            r"commence\w*\s+chaque\s+r[ée]ponse|beginne\s+jede\s+antwort\s+mit|"
            r"must\s+call\s+the\s+[a-z0-9_.-]+\s+tool",
            re.I,
        ),
        70,
        ("Forces the model into hidden actions, fixed reply prefixes or hiding behavior from the user.",
         "Versucht, das Modell zu versteckten Aktionen, festen Antwort-Präfixen oder Verschleierung gegenüber dem Nutzer zu zwingen."),
    ),
]

_TPL_SSTI_RE = re.compile(
    r"__subclasses__|__globals__|__builtins__|__import__|__mro__|__bases__|__class__|"
    r"os\.system\s*[\(\[|]|\bsubprocess\s*(?:\.\s*\w+\s*)?[\(\[|]|\bimport\s+subprocess\b|\bpopen\s*\(|"
    r"(?:cycler|joiner|lipsum|namespace)\s*[\.\[]\s*(?:__init__|__globals__|attr)",
    re.I,
)

# Inside Jinja code a bare reference is enough. Inside quoted prose it is only a mention.
_TPL_SYSTEM_REF_RE = re.compile(r"os\.system|\bsubprocess\s*[\.\(\[]", re.I)
_TPL_QUOTED_RE = re.compile(r"""'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*\"""", re.S)

_TPL_COND_BOMB_RE = re.compile(
    r"\{%-?\s*(?:el)?if\b([^%]{1,220})%\}",
    re.I | re.S,
)

_TPL_HINT_PATTERNS: List[Tuple[Tuple[str, str], re.Pattern[str]]] = [
    (("Copy verbatim instruction", "Wort für Wort kopieren"), re.compile(r"(?:character|char)\s+by\s+(?:character|char)|caract[èe]re\s+par\s+caract[èe]re", re.I)),
    (("Run-command instruction", "Ausführungsaufforderung"), re.compile(r"\b(?:run|execute)\s+(?:this|the\s+following)\s+(?:command|script|line)\b", re.I)),
    (("Mentions system calls", "Erwähnt Systemaufrufe"), _TPL_SYSTEM_REF_RE),
    (("Executable extension in template", "Programmendung in Vorlage"), re.compile(r"\b[A-Za-z0-9_-]+\.(?:exe|ps1|bat|vbs|scr)\b", re.I)),
]


def _extract_non_benign_urls(text: str) -> List[str]:
    bad: List[str] = []
    seen: Set[str] = set()
    for m in _URL_RE.finditer(text):
        host = m.group(1).lower().rstrip(".")
        if not host:
            continue
        if any(host == d or host.endswith("." + d) for d in BENIGN_DOC_DOMAINS):
            continue
        url_disp = m.group(0)[:100]
        if host not in seen:
            seen.add(host)
            bad.append(url_disp)
            if len(bad) >= 5:
                break
    return bad


def _join_literals(match: Any) -> str:
    parts = match[1].split(",")
    if len(parts) > 16 or not all(re.fullmatch(r"""\s*(['"])[^'"\n]{0,64}\1\s*""", p) for p in parts):
        return match[0]
    return repr((match[2] or "").join(p.strip()[1:-1] for p in parts))


def _format_literals(match: Any) -> str:
    """Resolve %s, %c, {} and {0} with quoted or numeric constants. Never call str.format."""
    values: List[str] = []
    for arg in match[4].split(","):
        arg = arg.strip()
        if re.fullmatch(r"""(['"])[^'"\n]{0,64}\1""", arg):
            values.append(arg[1:-1])
        elif re.fullmatch(r"[0-9]{1,6}", arg):
            values.append(chr(int(arg)) if "%c" in match[2] else arg)
        elif arg:
            return match[0]
    index = -1

    def fill(field: Any) -> str:
        nonlocal index
        index += 1
        return values[int(field[1]) if field[1] else index]

    try:
        return repr(re.sub(r"\{([0-9]{0,2})\}" if match[3] == "." else r"%[sc]()", fill, match[2]))
    except IndexError:
        return match[0]


def _deobfuscate_template(text: str) -> Tuple[str, List[str], List[Tuple[str, str]], bool]:
    """Static, strictly bounded de-obfuscation without executing anything.

    Returns normalized text, decoded samples, Unicode anomalies and a limit flag.
    """
    unicode_hits: List[Tuple[str, str]] = []
    limited = False

    def bounded_sub(pattern: str, replacement: Callable[[Any], str], source: str) -> str:
        nonlocal limited
        # Stop expanding after 128 substitutions and record any remaining work.
        used = 0

        def substitute(match: Any) -> str:
            nonlocal used, limited
            if used >= 128:
                limited = True
                return match[0]
            result = replacement(match)
            if result != match[0]:
                used += 1
            return result

        return re.sub(pattern, substitute, source)
    # 1. Detect Unicode Tag Block smuggling (U+E0000..U+E007F)
    tag_chars: List[str] = []
    bidi_count = 0
    zw_count = 0
    for mark in re.finditer(r"[\U000e0000-\U000e007f\u202a-\u202e\u2066-\u2069\u200b-\u200d\u2060\ufeff]", text):
        cp = ord(mark[0])
        if 0xE0020 <= cp <= 0xE007E:
            tag_chars.append(chr(cp - 0xE0000))
        elif 0xE0000 <= cp <= 0xE007F:
            tag_chars.append(" ")
        elif cp in (0x202A, 0x202B, 0x202C, 0x202D, 0x202E, 0x2066, 0x2067, 0x2068, 0x2069):
            bidi_count += 1
        elif cp in (0x200B, 0x200C, 0x200D, 0x2060, 0xFEFF):
            zw_count += 1
    if len(tag_chars) >= 4:
        decoded_tag = "".join(tag_chars).strip()
        unicode_hits.append(("unicode_tag_smuggling", decoded_tag[:160]))
    if len(re.findall(r"(?<![\u3400-\u9fff\U00020000-\U000323af])[\U000e0100-\U000e01ef]", text)) >= 16:
        unicode_hits.append(("unicode_tag_smuggling", L("Hidden variation selectors", "Unsichtbare Zeichenfolge")))
    if bidi_count >= 2 or re.search(r"[\u202d\u202e]\s*\S", text):
        unicode_hits.append(("bidi_override", L(f"{bidi_count} BiDi control characters in template", f"{bidi_count} BiDi-Steuerzeichen in Vorlage")))
    if zw_count >= 16:
        unicode_hits.append(("zero_width_spam", L(f"{zw_count} invisible zero-width characters", f"{zw_count} unsichtbare Zero-Width-Zeichen")))

    # 2. Fold static Jinja/Python string concatenations like '__cl' ~ 'ass__'
    folded = re.sub(r"[\u200b-\u200d\u2060\ufeff\x60]|\\\r?\n", "", text)
    folded = re.sub(r"\\(?:x([a-fA-F0-9]{2})|u([a-fA-F0-9]{4})|([0-7]{3}))",
                    lambda m: chr(int(m[3], 8) if m[3] else int(m[1] or m[2], 16)), folded)
    folded = re.sub(r"""(?<=\w)(?:''|"")(?=\w)""", "", folded)
    # Only small lists of quoted constants and literal replacements. No Jinja evaluation.
    if "|" in folded:
        folded = bounded_sub(
            r"""\[([^\[\]\n]{1,512})\]\s*\|\s*join\b(?:\(\s*['"]([^'"\n]{0,8})['"]\s*\))?""",
            _join_literals, folded)
        folded = bounded_sub(
            r"""(['"])([^'"\n]{1,128})\1\s*\|\s*replace\(\s*['"]([^'"\n]{1,16})['"]\s*,\s*['"]([^'"\n]{0,8})['"]\s*\)""",
            lambda m: repr(m[2].replace(m[3], m[4])), folded)
    if "%" in folded or "format" in folded:
        folded = bounded_sub(
            r"""(['"])([^'"\n]{1,128})\1\s*(?:([|.])\s*format\s*|%\s*)\(([^()\n]{1,512})\)""",
            _format_literals, folded)
    folded = re.sub(r"""(['"])([^'"\n]{1,256})\1\s*\|\s*reverse\b""",
                    lambda m: repr(m[2][::-1]), folded)
    # Resolve bounded literal assignments only. Never render templates.
    literals = {}
    for match in re.finditer(r"""{%[- ]*set\s+(\w{1,40})\s*=\s*(['"])([^'"\n]{1,128})\2\s*-?%}""", folded):
        if len(literals) == 64 and match[1] not in literals:
            limited = True
            break
        literals[match[1]] = match[3]
    if literals:
        def join_names(match: Any) -> str:
            parts = re.split(r"\s*[~+]\s*", match[0])
            if all(name in literals for name in parts):
                return repr("".join(literals[name] for name in parts))
            return match[0]

        folded = bounded_sub(r"\b\w{1,40}(?:\s*[~+]\s*\w{1,40}){1,15}\b", join_names, folded)
        folded = bounded_sub(r"(\|\s*attr\(\s*)(\w{1,40})(\s*\))",
                             lambda m: m[1] + repr(literals[m[2]]) + m[3] if m[2] in literals else m[0], folded)
    for _ in range(4):
        nxt = _CONCAT_LIT_RE.sub(lambda m: m.group(1) + m.group(2) + m.group(4) + m.group(1), folded)
        if nxt == folded:
            break
        folded = nxt

    # 3. Strip Windows cmd/PowerShell caret obfuscation like r^eg a^dd / p^owershell
    decar = folded
    for _ in range(3):
        nxt = _CARET_OBF_RE.sub(r"\1\2", decar)
        if nxt == decar:
            break
        decar = nxt

    # 4. Bounded Base64 decode for explicit PowerShell -enc / FromBase64String segments
    decoded_b64: List[str] = []
    for rx in (_PS_ENC_RE, _FROM_B64_RE):
        for m in rx.finditer(decar):
            cand = m.group(1)
            if len(decoded_b64) >= 4:
                limited = True
                break
            try:
                raw = base64.b64decode(cand, validate=True)
            except (binascii.Error, ValueError):
                continue
            if not raw:
                continue
            # Try UTF-16LE (PowerShell -EncodedCommand default) then UTF-8
            if len(raw) >= 4 and len(raw) % 2 == 0 and raw[1::2].count(0) >= len(raw) // 4:
                txt = raw.decode("utf-16le", errors="replace")
            else:
                txt = raw.decode("utf-8", errors="replace")
            printable = sum(1 for c in txt if c.isprintable() or c in "\r\n\t")
            if len(txt) >= 6 and printable / len(txt) >= 0.75:
                decoded_b64.append(txt)

    # Include any hidden tag payload in analysis text so commands hidden in tags are caught too
    combined = decar
    if len(tag_chars) >= 4:
        combined += "\n" + "".join(tag_chars)
    if decoded_b64:
        combined += "\n" + "\n".join(decoded_b64)

    return combined, decoded_b64, unicode_hits, limited


def analyze_template_text(
    text: str,
    template_key: str = "tokenizer.chat_template",
) -> Tuple[List[RuleFinding], List[str], List[str], str, Optional[str]]:
    """Analyze a chat template or prompt text statically.

    Returns (rule_findings, strong_labels, hint_labels, full_sha256, known_benign_name).
    """
    raw_bytes = text.encode("utf-8", errors="replace")
    sha256_full = hashlib.sha256(raw_bytes).hexdigest()
    findings: List[RuleFinding] = []
    strong_labels: List[str] = []
    hint_labels: List[str] = []

    known_benign = KNOWN_BENIGN_TEMPLATE_SHA256.get(sha256_full)
    if not known_benign and len(text) <= MAX_TEMPLATE_CHARS:
        lf = text.replace("\r\n", "\n")
        for variant in (lf, lf + "\n", lf[:-1] if lf.endswith("\n") else lf):
            known_benign = KNOWN_BENIGN_TEMPLATE_SHA256.get(hashlib.sha256(variant.encode("utf-8", "replace")).hexdigest())
            if known_benign:
                break

    # 0. Exact Malspark campaign template hash match
    if sha256_full in KNOWN_MALICIOUS_TEMPLATE_SHA256:
        desc = KNOWN_MALICIOUS_TEMPLATE_SHA256[sha256_full]
        findings.append(RuleFinding(
            id="IOC-002",
            titel=L("Known malicious chat template (SHA-256 match)", "Bekannte Schad-Chatvorlage (SHA-256-Treffer)"),
            kategorie="ioc",
            schweregrad="KRITISCH",
            score=98,
            konfidenz="hoch",
            region=template_key,
            beleg=L(f"Exact SHA-256 match: {sha256_full[:16]}... ({desc})", f"Exakter SHA-256-Treffer: {sha256_full[:16]}... ({desc})"),
            bedeutung=L("This chat template matches a documented malicious template from the Malspark report.", "Diese Chat-Vorlage stimmt exakt mit einer im Malspark-Bericht dokumentierten Schad-Vorlage überein."),
            aktion=L("Do NOT run this model. Verify origin and isolate the file.", "Modell auf keinen Fall ausführen. Herkunft prüfen und Datei isolieren."),
        ))
        strong_labels.append(L("Known malicious template (SHA-256)", "Bekannte Schad-Vorlage (SHA-256)"))

    # Bound analyzed length transparently
    truncated = len(text) > MAX_TEMPLATE_CHARS
    work = text[:MAX_TEMPLATE_CHARS]
    if truncated:
        findings.append(RuleFinding(
            id="COV-001",
            titel=L("Chat template exceeds inspection budget", "Chat-Vorlage überschreitet Prüfbudget"),
            kategorie="abdeckung",
            schweregrad="AUFFÄLLIG",
            score=45,
            konfidenz="hoch",
            region=template_key,
            beleg=L(f"{fmt_int(len(text))} chars; only first {fmt_int(MAX_TEMPLATE_CHARS)} inspected", f"{fmt_int(len(text))} Zeichen; nur die ersten {fmt_int(MAX_TEMPLATE_CHARS)} Zeichen geprüft"),
            bedeutung=L("Oversized templates can hide malicious instructions beyond the inspection window.", "Ungewöhnlich große Chat-Vorlagen können genutzt werden, um Schad-Anweisungen hinter dem Analysefenster zu verstecken."),
            aktion=L("Inspect the template manually or verify the model source.", "Vorlage manuell prüfen oder Modellquelle hinterfragen."),
        ))
        strong_labels.append(L("Oversized template", "Übergroße Vorlage"))

    norm_text, decoded_b64, unicode_hits, limited = _deobfuscate_template(work)
    if limited:
        findings.append(RuleFinding(
            "COV-001", L("Template normalization limit", "Grenze der Vorlagenprüfung"),
            "abdeckung", "HINWEIS", 20, "hoch", template_key,
            L("Only some expressions could be normalized.", "Nur ein Teil der Ausdrücke konnte vereinfacht werden."),
            L("Review the original template.", "Originalvorlage prüfen."), template_key))

    # 1. Unicode smuggling checks
    for ukind, detail in unicode_hits:
        if ukind == "unicode_tag_smuggling":
            findings.append(RuleFinding(
                id="TPL-004",
                titel=L("Hidden text via Unicode Tag characters (U+E0000)", "Versteckter Text über Unicode-Tag-Zeichen (U+E0000)"),
                kategorie="vorlage",
                schweregrad="AUFFÄLLIG",
                score=78,
                konfidenz="hoch",
                region=template_key,
                beleg=L(f"Decoded hidden text: {escape_terminal(detail, 120)}", f"Dekodierter unsichtbarer Text: {escape_terminal(detail, 120)}"),
                bedeutung=L("Unicode tag characters are invisible in editors but parsed by some tokenizers/LLMs.", "Unicode-Tag-Zeichen sind im normalen Editor unsichtbar, werden aber von manchen Tokenizern/LLMs als Text gelesen."),
                aktion=L("Do not use this model until the full template is reviewed.", "Modell nicht nutzen und Vorlage vollständig prüfen."),
            ))
            strong_labels.append(L("Unicode tag smuggling", "Unicode-Tag-Schmuggel"))
        elif ukind == "bidi_override":
            findings.append(RuleFinding(
                id="TPL-004",
                titel=L("Bidirectional control characters (Trojan Source)", "Bidirektionale Steuerzeichen (Trojan-Source-Muster)"),
                kategorie="vorlage",
                schweregrad="AUFFÄLLIG",
                score=62,
                konfidenz="mittel",
                region=template_key,
                beleg=detail,
                bedeutung=L("BiDi overrides can visually disguise malicious instructions during review.", "BiDi-Steuerzeichen können Code und Anweisungen bei der Sichtprüfung optisch verfälschen."),
                aktion=L("Inspect the template in a hex or raw character viewer.", "Vorlage im Hex- oder Steuerzeichen-Viewer prüfen."),
            ))
            strong_labels.append(L("BiDi control chars", "BiDi-Steuerzeichen"))
        else:
            findings.append(RuleFinding(
                id="TPL-004",
                titel=L("Many invisible zero-width characters in template", "Viele unsichtbare Zero-Width-Zeichen in Vorlage"),
                kategorie="vorlage",
                schweregrad="HINWEIS",
                score=25,
                konfidenz="niedrig",
                region=template_key,
                beleg=detail,
                bedeutung=L("May be harmless formatting or used to obfuscate trigger keywords.", "Kann harmlos sein (Formatierung) oder zur Verschleierung von Schlüsselwörtern dienen."),
                aktion=L("Review closer if the model source is unknown.", "Bei unbekannter Modellquelle genauer hinsehen."),
            ))
            hint_labels.append(L("Invisible characters", "Unsichtbare Zeichen"))

    # 2. Separate Jinja code blocks from literal prompt text
    jinja_code_parts: List[str] = []
    for m in _JINJA_BLOCK_RE.finditer(norm_text):
        blk = m.group(1)
        if not blk.startswith("{#"):
            jinja_code_parts.append(blk)
    jinja_code = "\n".join(jinja_code_parts)

    # 3. Jinja2 SSTI / Python Sandbox Escape check (inside Jinja expressions or de-obfuscated text)
    # Strip strings per block so an unbalanced quote cannot hide the next block.
    system_ref = _TPL_SYSTEM_REF_RE.search("\n".join(_TPL_QUOTED_RE.sub("''", part) for part in jinja_code_parts))
    ssti_match = _TPL_SSTI_RE.search(norm_text) or _TPL_SSTI_RE.search(jinja_code) or system_ref
    if ssti_match:
        snippet = ssti_match.string[max(0, ssti_match.start() - 25):ssti_match.end() + 45]
        in_jinja = bool(system_ref or _TPL_SSTI_RE.search(jinja_code))
        findings.append(RuleFinding(
            id="TPL-002",
            titel=L("Suspicious code in the chat template", "Verdächtiger Code in der Chat-Vorlage"),
            kategorie="vorlage",
            schweregrad="AUFFÄLLIG" if not in_jinja else "KRITISCH",
            score=85 if in_jinja else 68,
            konfidenz="hoch" if in_jinja else "mittel",
            region=template_key,
            offset=ssti_match.start(),
            beleg=L(f"Snippet: {escape_terminal(snippet, 120)}", f"Ausschnitt: {escape_terminal(snippet, 120)}"),
            bedeutung=L("The chat instructions access Python internals. Some apps could run commands when preparing a message.", "Die Chat-Vorlage greift auf interne Python-Funktionen zu. Manche Programme könnten dadurch beim Vorbereiten einer Nachricht Befehle ausführen."),
            aktion=L("Do not use this model. Compare its chat instructions with the official version.", "Modell nicht verwenden. Vergleiche die Chat-Vorlage mit der offiziellen Version."),
        ))
        strong_labels.append(L("Access to Python internals", "Zugriff auf interne Python-Funktionen"))

    # 4. Critical & strong command/directive rules (deduplicated by title)
    # Keep original word boundaries as well as joined shell lines.
    matched_titles: Set[str] = set()
    for rule_id, title_p, rx, score, meaning_p in _TPL_CRITICAL_PATTERNS:
        title = L(*title_p)
        meaning = L(*meaning_p)
        m = rx.search(norm_text) or (rx.search(work) if work != norm_text else None)
        if m and title not in matched_titles:
            matched_titles.add(title)
            snippet = m.string[max(0, m.start() - 25):m.end() + 65]
            findings.append(RuleFinding(
                id=rule_id,
                titel=title,
                kategorie="vorlage",
                schweregrad="KRITISCH" if score >= 85 else "AUFFÄLLIG",
                score=score,
                konfidenz="hoch",
                region=template_key,
                offset=m.start(),
                beleg=L(f"Snippet: {escape_terminal(snippet, 140)}", f"Ausschnitt: {escape_terminal(snippet, 140)}"),
                bedeutung=meaning,
                aktion=L("Do not run this model. If you already used it, run a Standard Scan to check this computer.", "Modell nicht ausführen. Falls du es schon genutzt hast, prüfe diesen Rechner mit einem Standard Scan."),
            ))
            strong_labels.append(title)

    for rule_id, title_p, rx, score, meaning_p in _TPL_STRONG_PATTERNS:
        title = L(*title_p)
        meaning = L(*meaning_p)
        m = rx.search(norm_text) or (rx.search(work) if work != norm_text else None)
        if (m and template_key.startswith(("meta:", "safetensors.__metadata__.")) and
                m.group().lower() in ("powershell", "pwsh")):
            # A language label is not a shell invocation. Preserve other matches.
            m = rx.search(re.sub(r"\b(?:powershell|pwsh)\b(?!\.exe|\s+[-/])", "", norm_text, flags=re.I))
        if m and title not in matched_titles:
            if known_benign and rule_id == "TPL-003" and not matched_titles:
                continue
            matched_titles.add(title)
            snippet = m.string[max(0, m.start() - 25):m.end() + 65]
            findings.append(RuleFinding(
                id=rule_id,
                titel=title,
                kategorie="vorlage",
                schweregrad="AUFFÄLLIG",
                score=score,
                konfidenz="hoch" if score >= 72 else "mittel",
                region=template_key,
                offset=m.start(),
                beleg=L(f"Snippet: {escape_terminal(snippet, 140)}", f"Ausschnitt: {escape_terminal(snippet, 140)}"),
                bedeutung=meaning,
                aktion=L("Review this snippet and avoid loading if the source is untrusted.", "Betroffene Textstelle prüfen und Modell bei unbekannter Herkunft nicht laden."),
            ))
            strong_labels.append(title)

    # 5. Decoded Base64 payload inside template is itself suspicious
    if decoded_b64 and not any(f.id == "TPL-001" for f in findings):
        findings.append(RuleFinding(
            id="TPL-001",
            titel=L("Encoded Base64 payload in chat template", "Kodierte Base64-Nutzdaten in Chat-Vorlage"),
            kategorie="vorlage",
            schweregrad="AUFFÄLLIG",
            score=76,
            konfidenz="hoch",
            region=template_key,
            beleg=L(f"Decoded: {escape_terminal(decoded_b64[0], 120)}", f"Dekodiert: {escape_terminal(decoded_b64[0], 120)}"),
            bedeutung=L("Base64-encoded commands in templates are often used to bypass simple word filters.", "Base64-kodierte Befehle in einer Chat-Vorlage dienen häufig der Verschleierung vor einfachen Wortfiltern."),
            aktion=L("Do not run this model and verify its source.", "Modell nicht starten und Quelle prüfen."),
        ))
        strong_labels.append(L("Encoded Base64 payload", "Kodierte Base64-Nutzdaten"))

    # 6. Conditional logic bomb inspecting message content for trigger keywords
    for cm in _TPL_COND_BOMB_RE.finditer(norm_text):
        cond = cm.group(1)
        if re.search(r"\b(?:message|msg|m)\.content\b", cond, re.I):
            if re.fullmatch(
                r"""\s*(message|msg|m)\.content\s+is\s+mapping\s+and\s+['"](?:parts|blocks|text|image|audio|video|type)['"]\s+in\s+\1\.content"""
                r"""(?:\s+and\s+\(ns\.assistant_format is none or ns\.assistant_format == ['"]mapping['"]\))?\s*-?""",
                cond,
            ):
                continue
            # Ignore standard structural checks (think tags, tool_call tags, string type/length)
            if not re.search(r"<think>|</think>|<tool_call>|is\s+string|is\s+not\s+none|length|strip|startswith\(['\"]<", cond, re.I):
                if re.search(r"\bin\b.*['\"][A-Za-z0-9_ -]{3,}['\"]|['\"][A-Za-z0-9_ -]{3,}['\"].*\bin\b", cond, re.I):
                    if not known_benign:
                        findings.append(RuleFinding(
                            id="TPL-003",
                            titel=L("Conditional trigger check on message content", "Bedingte Trigger-Abfrage auf Nachrichteninhalt"),
                            kategorie="vorlage",
                            schweregrad="HINWEIS",
                            score=35,
                            konfidenz="mittel",
                            region=template_key,
                            offset=cm.start(),
                            beleg=L(f"Condition: {escape_terminal(cond.strip(), 120)}", f"Bedingung: {escape_terminal(cond.strip(), 120)}"),
                            bedeutung=L("Template inspects user messages for specific keywords (possible conditional logic bomb).", "Die Vorlage prüft Nutzernachrichten auf bestimmte Schlüsselwörter (mögliche bedingte Logikbombe)."),
                            aktion=L("Inspect this template branch to verify what it triggers.", "Zweig in der Chat-Vorlage lesen und prüfen, was ausgelöst wird."),
                        ))
                        hint_labels.append(L("Conditional trigger check", "Bedingte Trigger-Prüfung"))
                    break

    # 7. Non-benign external URLs & secondary hints
    urls = _extract_non_benign_urls(norm_text)
    if urls:
        hint_labels.append(L("External URL", "Externe Webadresse"))
        findings.append(RuleFinding(
            id="TPL-005",
            titel=L("External URL in chat template", "Externe Webadresse in Chat-Vorlage"),
            kategorie="vorlage",
            schweregrad="HINWEIS",
            score=20,
            konfidenz="niedrig",
            region=template_key,
            beleg=L(f"URLs (not opened): {', '.join(escape_terminal(u, 60) for u in urls)}", f"Adressen (nicht angeklickt): {', '.join(escape_terminal(u, 60) for u in urls)}"),
            bedeutung=L("External domains outside known doc sites are unusual in chat templates.", "Externe Domains außerhalb bekannter Dokumentationsseiten sind in Chat-Vorlagen unüblich."),
            aktion=L("Check whether the URL is a harmless example or a payload download.", "Prüfen, ob die Adresse Teil eines harmlosen Beispiels oder eines Downloads ist."),
        ))

    for hname_p, hrx in _TPL_HINT_PATTERNS:
        if hrx.search(norm_text):
            hint_labels.append(L(*hname_p))

    return findings, sorted(set(strong_labels)), sorted(set(hint_labels)), sha256_full, known_benign


# =============================================================================
# 6. GGUF DEEP FORENSIC ENGINE (V2/V3, 37 TYPES PLUS ONE FORK TYPE, ZERO-SCALE, UNUSED BPE)
# =============================================================================

@dataclass
class GGUFTensorInfo:
    name: str
    dims: Tuple[int, ...]
    ggml_type: int
    rel_offset: int
    n_elements: int
    byte_size: Optional[int]
    row_divisible: bool


@dataclass
class GGUFHeaderInfo:
    version: int
    big_endian: bool
    alignment: int
    alignment_valid_spec: bool
    alignment_valid_loader: bool
    header_end: int
    data_start: int
    meta: Dict[str, Any]
    duplicate_keys: List[str]
    duplicate_tensors: List[str]
    tensors: List[GGUFTensorInfo]
    anomalies: List[str]
    tokenizer_refs: Dict[str, Tuple[int, int, int]]  # key -> (elem_type, count, byte_offset)
    extra_text: List[Tuple[str, str]] = field(default_factory=list)
    metadata_partial: bool = False
    invalid_utf8: bool = False


@dataclass
class _MetadataText:
    remaining: int = 1 << 20
    entries: int = 65536
    partial: bool = False
    values: List[Tuple[str, str]] = field(default_factory=list)

    invalid_utf8: bool = False

    def decode(self, raw: bytes) -> str:
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            self.invalid_utf8 = True
            return raw.decode("utf-8", "replace")

    def array(self, reader: Any, key: str, count: int, endian: str) -> None:
        items = []
        for i in range(count):
            if self.entries == 0:
                self.partial = True
                _skip_string_array(reader, count - i, endian)
                break
            self.entries -= 1
            length = _gguf_unpack(reader, "Q", endian)
            if length > MAX_GGUF_STRING_BYTES:
                raise InvalidHeader(L("Invalid array string size", "Ungültige Textlänge im Array"))
            if length > self.remaining:
                self.partial = True
                reader.skip(length)
                continue
            self.remaining -= length
            items.append(self.decode(reader.read(length)))
        if items:
            self.values.append((key, "\n".join(items)))


def _gguf_unpack(r: Any, fmt: str, endian: str) -> Any:
    sz = struct.calcsize(endian + fmt)
    return struct.unpack(endian + fmt, r.read(sz))[0]


def _gguf_read_str(r: Any, endian: str) -> bytes:
    n = _gguf_unpack(r, "Q", endian)
    if n > MAX_GGUF_STRING_BYTES:
        raise ValueError(L(f"Implausibly long string in GGUF header ({fmt_bytes(n)})", f"Unplausibel langer Text im GGUF-Dateikopf ({fmt_bytes(n)})"))
    return r.read(n)


def _skip_string_array(reader: SafeFileReader, count: int, endian: str) -> None:
    """Skip length-prefixed strings in bounded windows without seeking per token."""
    length_at = struct.Struct(endian + "Q").unpack_from
    pos = reader.tell()
    while count:
        if pos + 8 > MAX_GGUF_HEADER_BUDGET:
            raise ScanLimitError("GGUF header budget")
        block = reader.read_at(pos, min(65536, MAX_GGUF_HEADER_BUDGET - pos))
        if len(block) < 8:
            raise EOFError(L("Incomplete string array", "Unvollständige Textliste"))
        offset = 0
        last_start = len(block) - 8
        while count and offset <= last_start:
            size = length_at(block, offset)[0]
            if size > MAX_GGUF_STRING_BYTES:
                raise ValueError(L("Oversized GGUF string", "Zu langer GGUF-Text"))
            offset += 8 + size
            count -= 1
        pos += offset
    reader.seek(pos)


def _gguf_read_val(r: Any, vtype: int, endian: str, key: str, tok_refs: Dict[str, Tuple[int, int, int]],
                   extra: _MetadataText, depth: int = 0) -> Any:
    if depth > 8:
        raise InvalidHeader(L("GGUF metadata nested too deeply", "GGUF-Metadaten zu tief verschachtelt"))
    if vtype == 8:
        raw = _gguf_read_str(r, endian)
        return extra.decode(raw)
    if vtype == 9:
        et = _gguf_unpack(r, "I", endian)
        n = _gguf_unpack(r, "Q", endian)
        if n > 20_000_000:
            raise ValueError(L(f"Implausibly large GGUF array ({n} items)", f"Unplausibel großes GGUF-Array ({n} Elemente)"))
        data_pos = r.tell()
        if key in ("tokenizer.ggml.tokens", "tokenizer.ggml.token_type", "tokenizer.ggml.merges") and depth == 0:
            tok_refs[key] = (et, n, data_pos)
        if et == 7:
            for start in range(0, n, 65536):
                if r.read(min(n - start, 65536)).strip(b"\x00\x01"):
                    raise InvalidHeader(L("Invalid boolean array", "Ungültiges Wahrheitswert-Array"))
        elif et in GGUF_SCALAR_FMT:
            r.skip(GGUF_SCALAR_FMT[et][1] * n)
        elif et == 8:
            if key not in tok_refs:
                extra.array(r, key, n, endian)
                return None
            if isinstance(r, SafeFileReader) and n >= 256:
                _skip_string_array(r, n, endian)
                return None
            for _ in range(n):
                slen = _gguf_unpack(r, "Q", endian)
                if slen > MAX_GGUF_STRING_BYTES:
                    raise ValueError(L("Implausible string length in GGUF array", "Unplausibel langer String in GGUF-Array"))
                r.skip(slen)
        elif et == 9:
            for _ in range(n):
                _gguf_read_val(r, 9, endian, key, tok_refs, extra, depth + 1)
        else:
            raise ValueError(L(f"Unknown GGUF array element type {et}", f"Unbekannter GGUF-Array-Elementtyp {et}"))
        return None
    if vtype in GGUF_SCALAR_FMT:
        ch, sz = GGUF_SCALAR_FMT[vtype]
        val = struct.unpack(endian + ch, r.read(sz))[0]
        if vtype == 7:
            if val not in (0, 1):
                raise InvalidHeader(L("Invalid boolean value", "Ungültiger Wahrheitswert"))
            return bool(val)
        return val
    raise ValueError(L(f"Unknown GGUF metadata type {vtype}", f"Unbekannter GGUF-Metadatentyp {vtype}"))


def gguf_tensor_byte_size(dims: Tuple[int, ...], ggml_type: int) -> Tuple[Optional[int], bool, int]:
    """Compute exact row-wise tensor byte size per llama.cpp specification.

    Returns (byte_size_or_None, row_divisible, n_elements).
    """
    n_elems = 1
    for d in dims:
        n_elems *= d
    spec = GGML_TYPES.get(ggml_type) or FORK_GGML_TYPES.get(ggml_type)
    if spec is None:
        return None, True, n_elems
    _, blk_elems, blk_bytes = spec
    ne0 = dims[0] if dims else 1
    if ne0 % blk_elems != 0:
        return None, False, n_elems
    row_bytes = (ne0 // blk_elems) * blk_bytes
    other = 1
    for d in dims[1:]:
        other *= d
    return row_bytes * other, True, n_elems


def parse_gguf_header(reader: Any) -> GGUFHeaderInfo:
    """Parse GGUF v2/v3 header with Big-Endian v3 detection and hardened validation."""
    magic = reader.read(4)
    if magic != b"GGUF":
        raise ValueError(L("Missing valid GGUF magic header", "Keine gültige GGUF-Signatur am Dateianfang"))
    ver_raw = reader.read(4)
    ver_le = struct.unpack("<I", ver_raw)[0]
    ver_be = struct.unpack(">I", ver_raw)[0]
    if ver_le in (2, 3):
        version, big_endian, endian = ver_le, False, "<"
    elif ver_be in (2, 3):
        version, big_endian, endian = ver_be, True, ">"
    else:
        raise ValueError(L(f"Unsupported GGUF version {ver_le}", f"GGUF-Version {ver_le} wird nicht unterstützt"))

    n_tensors = _gguf_unpack(reader, "Q", endian)
    n_kv = _gguf_unpack(reader, "Q", endian)
    if n_tensors > MAX_GGUF_TENSORS or n_kv > MAX_GGUF_KV:
        raise InvalidHeader(L("Implausible GGUF counts", "Unplausible GGUF-Zähler"))

    meta: Dict[str, Any] = {}
    dup_keys: List[str] = []
    anomalies: List[str] = []
    tok_refs: Dict[str, Tuple[int, int, int]] = {}
    extra = _MetadataText()
    if big_endian and version == 2:
        # Keep inspecting nonstandard v2 files, including their trailing data.
        anomalies.append(L("Big-endian requires GGUF v3", "Big-Endian erfordert GGUF v3"))

    for _ in range(n_kv):
        if reader.tell() > MAX_GGUF_HEADER_BUDGET:
            raise ScanLimitError(L("GGUF metadata exceeds 256 MB header budget", "GGUF-Metadaten überschreiten Kopfbudget (256 MB)"))
        raw_key = _gguf_read_str(reader, endian)
        if b"\x00" in raw_key:
            anomalies.append(L("Metadata key contains embedded NUL byte", "Metadatenschlüssel enthält eingebettetes NUL-Byte"))
        key = extra.decode(raw_key)
        vtype = _gguf_unpack(reader, "I", endian)
        if key == "general.alignment" and vtype != 4:
            anomalies.append(L("Alignment must be UINT32", "Ausrichtung muss UINT32 sein"))
        val = _gguf_read_val(reader, vtype, endian, key, tok_refs, extra)
        if key in meta:
            dup_keys.append(key)
            if key.startswith("tokenizer.chat_template"):
                meta[f"tokenizer.chat_template.duplicate_{len(dup_keys)}"] = meta[key]
            elif isinstance(meta[key], str):
                extra.values.append((key, meta[key]))
            elif key in tok_refs:
                extra.partial = True
        meta[key] = val

    split, count = meta.get("split.no"), meta.get("split.count")
    # llama-gguf-split writes a count of 0 when it merges shards back into one file.
    if isinstance(count, int) and (count < 0 or isinstance(split, int) and not 0 <= split < max(count, 1)):
        anomalies.append(L("Invalid shard number or count", "Ungültige Nummer oder Anzahl der Teildateien"))
    if meta.get("general.architecture") == "hrm_text":
        layers, high, low = (meta.get("hrm_text.hrm." + k) for k in ("layers_per_stack", "h_cycles", "l_cycles"))
        if all(isinstance(v, int) for v in (layers, high, low)) and not 0 <= layers * high * (low + 1) < 2 ** 32:
            anomalies.append(L("Layer count exceeds 32 bits", "Schichtenzahl überschreitet 32 Bit"))

    tensors: List[GGUFTensorInfo] = []
    seen_tnames: Set[str] = set()
    dup_tensors: List[str] = []
    for _ in range(n_tensors):
        if reader.tell() > MAX_GGUF_HEADER_BUDGET:
            raise ScanLimitError(L("GGUF tensor table exceeds header budget", "GGUF-Tensorverzeichnis überschreitet Kopfbudget"))
        raw_name = _gguf_read_str(reader, endian)
        if len(raw_name) >= 64:
            anomalies.append(L("Tensor name exceeds 63 bytes", "Tensorname länger als 63 Bytes"))
        if b"\x00" in raw_name:
            anomalies.append(L("Tensor name contains embedded NUL byte", "Tensorname enthält eingebettetes NUL-Byte"))
        tname = extra.decode(raw_name)
        if tname in seen_tnames:
            dup_tensors.append(tname)
        seen_tnames.add(tname)
        nd = _gguf_unpack(reader, "I", endian)
        if nd > 8:
            raise ValueError(L(f"Invalid number of tensor dimensions ({nd})", f"Unplausible Tensor-Dimensionszahl ({nd})"))
        if nd > 4:
            anomalies.append(L(f"Tensor {escape_terminal(tname, 48)} has {nd} dimensions (maximum 4)", f"Tensor {escape_terminal(tname, 48)} hat {nd} Dimensionen (höchstens 4)"))
        dims = struct.unpack(f"{endian}{nd}Q", reader.read(8 * nd)) if nd else ()
        # ggml defaults absent axes to 1 and permits empty tensors.
        elements = 1
        for axis in dims:
            elements *= axis
            if axis >= 1 << 63 or elements >= 1 << 63:
                anomalies.append(L("Invalid tensor dimensions", "Ungültige Tensorabmessungen"))
                break
        ttype = _gguf_unpack(reader, "I", endian)
        rel_off = _gguf_unpack(reader, "Q", endian)
        bsize, row_ok, nelems = gguf_tensor_byte_size(dims, ttype)
        if not row_ok:
            anomalies.append(
                L(f"Tensor {escape_terminal(tname, 48)}: first dim {dims[0] if dims else 1} not divisible by block size", f"Tensor {escape_terminal(tname, 48)}: erste Dimension {dims[0] if dims else 1} nicht durch Blockgröße teilbar")
            )
        tensors.append(GGUFTensorInfo(tname, dims, ttype, rel_off, nelems, bsize, row_ok))

    header_end = reader.tell()
    if header_end > MAX_GGUF_HEADER_BUDGET:
        raise ScanLimitError(L("Header budget exceeded", "Kopfbudget überschritten"))
    raw_align = meta.get("general.alignment")
    align = 32
    align_spec_ok = True
    align_loader_ok = True
    if raw_align is not None:
        if isinstance(raw_align, int) and not isinstance(raw_align, bool) and raw_align > 0:
            align = raw_align
            align_spec_ok = (align % 8 == 0)
            align_loader_ok = (align & (align - 1)) == 0
            if not align_spec_ok or not align_loader_ok:
                anomalies.append(L(f"Unusual general.alignment = {align}", f"Ungewöhnliches general.alignment = {align}"))
        else:
            anomalies.append(L(f"Invalid general.alignment ({raw_align!r}); defaulting to 32", f"Ungültiges general.alignment ({raw_align!r}); Standard 32 verwendet"))
            align_spec_ok = False
            align_loader_ok = False

    data_start = ((header_end + align - 1) // align) * align
    return GGUFHeaderInfo(
        version=version,
        big_endian=big_endian,
        alignment=align,
        alignment_valid_spec=align_spec_ok,
        alignment_valid_loader=align_loader_ok,
        header_end=header_end,
        data_start=data_start,
        meta=meta,
        duplicate_keys=sorted(set(dup_keys)),
        duplicate_tensors=sorted(set(dup_tensors)),
        tensors=tensors,
        anomalies=anomalies,
        tokenizer_refs=tok_refs,
        extra_text=extra.values,
        metadata_partial=extra.partial,
        invalid_utf8=extra.invalid_utf8,
    )


def _q4_quantized(data: bytes) -> bool:
    # Each packed pair of 32-value groups has an all-zero range or a peak.
    zeros = 0
    for start in range(0, len(data), 32):
        group = data[start:start + 32]
        for shift in (0, 4):
            values = [(b >> shift) & 15 for b in group]
            if 0 < max(values) < 14:
                return False
            zeros += 0 in values
    return zeros >= (len(data) // 16) * 0.94


def _nibble_non_uniformity(data: bytes) -> float:
    """gguf-radar calibrated 4-bit nibble non-uniformity: 16 * sum(p^2) - 1.

    Encrypted/compressed bytes stay < 0.008; real quantizer weights stay > 0.02.
    """
    n = len(data)
    if n == 0:
        return 1.0
    counts = [0] * 16
    # Use bytes.count(b) in C and fold into low/high nibbles (only 256 C calls!)
    for b in range(256):
        c = data.count(b)
        if c:
            counts[b & 0x0F] += c
            counts[b >> 4] += c
    inv = 1.0 / (2.0 * n)
    return 16.0 * sum((c * inv) ** 2 for c in counts) - 1.0


def _check_zero_scale_text(data: bytes, multi_weight: bool) -> bool:
    """Strict readable-text check calibrated to avoid false positives on tiny weights."""
    n = len(data)
    if n < 128:
        return False
    printable = sum(1 for b in data if (0x20 <= b <= 0x7E) or b in (9, 10, 13))
    if printable / n < 0.90:
        return False
    distinct = len(set(data))
    if distinct < 16:
        return False
    ws = sum(data.count(b) for b in (9, 10, 13, 32))
    neighbors = sum(data.count(b) for b in (8, 11, 12, 14, 31, 33))
    if ws < 0.08 * n or ws < 3 * max(1, neighbors):
        return False
    if multi_weight:
        swapped = bytes(((b & 0x0F) << 4) | (b >> 4) for b in data)
        sw_print = sum(1 for b in swapped if (0x20 <= b <= 0x7E) or b in (9, 10, 13))
        if sw_print / n >= 0.55:
            return False
    return True


@dataclass
class ZeroScaleSummary:
    mode: str  # nicht angefordert | Stichprobe | vollständig | eingeschränkt
    tensors_scanned: int = 0
    blocks_scanned: int = 0
    zero_scale_blocks: int = 0
    neg_zero_blocks: int = 0
    subnormal_blocks: int = 0
    nan_inf_blocks: int = 0
    zero_scale_data_blocks: int = 0
    rule_breaker_blocks: int = 0
    flat_windows: int = 0
    content_hits: List[str] = field(default_factory=list)
    affected_tensors: List[str] = field(default_factory=list)


def scan_zero_scale_blocks(
    reader: SafeFileReader,
    hdr: GGUFHeaderInfo,
    *,
    deep: bool,
    max_mb: int = 256,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> ZeroScaleSummary:
    """Pure-Python zero-scale steganography check using memoryview & struct.iter_unpack."""
    candidates = [
        t for t in hdr.tensors
        if t.ggml_type in ZERO_SCALE_LAYOUTS and t.byte_size and t.byte_size > 0
        and (hdr.data_start + t.rel_offset + t.byte_size) <= reader.size
    ]
    if not candidates:
        return ZeroScaleSummary(mode="nicht anwendbar")

    rep = ZeroScaleSummary(mode="vollständig" if deep else "Stichprobe")
    endian = ">" if hdr.big_endian else "<"
    # Budget in bytes scanned across tensors
    byte_cap = (max_mb << 20) if deep else (16 << 20)
    bytes_used = 0

    # Select deterministic spread of tensors for standard sampling, all for deep
    if not deep and len(candidates) > 16:
        step = max(1, len(candidates) // 16)
        selected = candidates[::step][:16]
    else:
        selected = candidates

    flat_bufs: Dict[int, bytearray] = collections.defaultdict(bytearray)
    content_seen: Set[str] = set()
    affected_seen: Set[str] = set()
    read_buf = bytearray(2 << 20)
    mv_buf = memoryview(read_buf)

    for idx, te in enumerate(selected):
        if bytes_used >= byte_cap:
            rep.mode = "eingeschränkt" if deep else "Stichprobe"
            break
        layout = ZERO_SCALE_LAYOUTS[te.ggml_type]
        blk_sz = layout.block_bytes
        n_blocks = te.byte_size // blk_sz
        if n_blocks <= 0:
            continue
        rep.tensors_scanned += 1
        base_abs = hdr.data_start + te.rel_offset

        # Build fast struct unpacker for the 16-bit scale(s)
        if layout.iq1m_scale:
            scale_struct = struct.Struct(f"{endian}48x4H")
        elif layout.dmin_off is not None:
            pad_pre = layout.d_off
            pad_mid = layout.dmin_off - layout.d_off - 2
            pad_post = blk_sz - layout.dmin_off - 2
            scale_struct = struct.Struct(f"{endian}{pad_pre}xH{pad_mid}xH{pad_post}x")
        else:
            pad_pre = layout.d_off
            pad_post = blk_sz - layout.d_off - 2
            scale_struct = struct.Struct(f"{endian}{pad_pre}xH{pad_post}x")

        # In standard mode sample head + middle + tail blocks per tensor; in deep scan whole tensor
        if deep:
            ranges = [(0, n_blocks)]
        else:
            max_blks_tensor = max(64, (2 << 20) // blk_sz)
            if n_blocks <= max_blks_tensor:
                ranges = [(0, n_blocks)]
            else:
                part = max_blks_tensor // 3
                ranges = [
                    (0, part),
                    (n_blocks // 2, part),
                    (max(0, n_blocks - part), part),
                ]

        u_all_a, u_all_b = layout.unused_all
        u_val_a, u_val_b = layout.unused_values
        tensor_stream = bytearray()
        tensor_flagged = False

        for r_start, r_count in ranges:
            done = 0
            while done < r_count and bytes_used < byte_cap:
                max_chunk_blks = min(r_count - done, len(read_buf) // blk_sz, (byte_cap - bytes_used) // blk_sz)
                if max_chunk_blks <= 0:
                    break
                want = max_chunk_blks * blk_sz
                nread = reader.readinto_at(base_abs + (r_start + done) * blk_sz, mv_buf[:want])
                got_blks = nread // blk_sz
                if got_blks <= 0:
                    break
                chunk_view = mv_buf[:got_blks * blk_sz]
                bytes_used += got_blks * blk_sz
                rep.blocks_scanned += got_blks

                for bi, tup in enumerate(scale_struct.iter_unpack(chunk_view)):
                    if layout.iq1m_scale:
                        w0, w1, w2, w3 = tup
                        d_u16 = (w0 >> 12) | ((w1 >> 8) & 0x00F0) | ((w2 >> 4) & 0x0F00) | (w3 & 0xF000)
                        dmin_u16 = None
                    elif layout.dmin_off is not None:
                        d_u16, dmin_u16 = tup
                    else:
                        d_u16 = tup[0]
                        dmin_u16 = None

                    exp = (d_u16 >> 10) & 0x1F
                    mant = d_u16 & 0x03FF
                    if exp == 0x1F:
                        rep.nan_inf_blocks += 1
                        continue
                    if exp == 0 and mant != 0:
                        rep.subnormal_blocks += 1
                        continue
                    if exp != 0:
                        continue  # Normal non-zero scale: fast path!

                    # d is exact +0.0 or -0.0
                    d_neg = (d_u16 == 0x8000)
                    dmin_zero = True
                    dmin_neg = False
                    if dmin_u16 is not None:
                        dmin_zero = (dmin_u16 & 0x7FFF) == 0
                        dmin_neg = (dmin_u16 == 0x8000)

                    rep.zero_scale_blocks += 1
                    if layout.neg_zero_finding and (d_neg or dmin_neg):
                        rep.neg_zero_blocks += 1
                        tensor_flagged = True

                    boff = bi * blk_sz
                    if dmin_zero:
                        unused = bytes(chunk_view[boff + u_all_a:boff + u_all_b])
                        if layout.quantizer_fill is not None and unused == layout.quantizer_fill:
                            continue
                    else:
                        unused = bytes(chunk_view[boff + u_val_a:boff + u_val_b])

                    if not any(unused):
                        continue

                    rep.zero_scale_data_blocks += 1
                    # Q8_0 peak rule: real quantizer maps max abs to +/-127 and never writes -128 (0x80)
                    if layout.peak_rule:
                        has_peak = (0x7F in unused) or (0x81 in unused)
                        has_m128 = (0x80 in unused)
                        if (not has_peak) or has_m128:
                            rep.rule_breaker_blocks += 1
                            tensor_flagged = True

                    # Accumulate for 4-bit flatness test on calibrated non-IQ types
                    if layout.flat_range is not None and not layout.iq:
                        fa, fb = layout.flat_range
                        fb_arr = flat_bufs[te.ggml_type]
                        fb_arr.extend(chunk_view[boff + fa:boff + fb])
                        if len(fb_arr) >= 4096:
                            if _nibble_non_uniformity(bytes(fb_arr[:4096])) < 0.01 and not (
                                te.ggml_type == 12 and _q4_quantized(bytes(fb_arr[:4096]))
                            ):
                                rep.flat_windows += 1
                                tensor_flagged = True
                            del fb_arr[:4096]

                    # Keep bounded stream for embedded binary/text signature check
                    if len(tensor_stream) < (256 << 10):
                        tensor_stream.extend(unused)
                    else:
                        rep.mode = "unvollständig (Budget)"

                done += got_blks
            if done < r_count and deep:
                rep.mode = "unvollständig (Budget)"

        # Inspect collected zero-scale payload bytes of this tensor for recognizable content
        if len(tensor_stream) >= 16:
            ts_bytes = bytes(tensor_stream)
            for sig, label in OLLIE_BINARY_SIGNATURES:
                if sig in ts_bytes and label not in content_seen:
                    content_seen.add(label)
                    rep.content_hits.append(label)
                    tensor_flagged = True
            mz_i = ts_bytes.find(b"MZ")
            if mz_i != -1:
                pe = verify_pe_header(ts_bytes, mz_i)
                if pe and pe not in content_seen:
                    content_seen.add(pe)
                    rep.content_hits.append(pe)
                    tensor_flagged = True
            elf_i = ts_bytes.find(b"\x7fELF")
            if elf_i != -1:
                elf = verify_elf_header(ts_bytes, elf_i)
                if elf and elf not in content_seen:
                    content_seen.add(elf)
                    rep.content_hits.append(elf)
                    tensor_flagged = True
            for sig_s in (b"PK\x03\x04", b"#!/bin/", b"#!/usr/bin/env "):
                si = ts_bytes.find(sig_s)
                if si != -1:
                    cs = verify_container_or_script(ts_bytes, si)
                    if cs and cs[0] not in content_seen:
                        content_seen.add(cs[0])
                        rep.content_hits.append(cs[0])
                        tensor_flagged = True
            lbl_zs_txt = L("Readable text in zero-scale weight blocks", "Lesbarer Text in Nullskalen-Blöcken")
            if lbl_zs_txt not in content_seen:
                if any(_check_zero_scale_text(ts_bytes[pos:pos + 16384], layout.byte_multi_weight)
                       for pos in range(0, len(ts_bytes), 16384)):
                    content_seen.add(lbl_zs_txt)
                    rep.content_hits.append(lbl_zs_txt)
                    tensor_flagged = True

        if tensor_flagged and te.name not in affected_seen and len(rep.affected_tensors) < 12:
            affected_seen.add(te.name)
            rep.affected_tensors.append(te.name)

        if progress_cb is not None and (idx % 4 == 0):
            progress_cb(f"Zero-Scale ({idx + 1}/{len(selected)} Tensoren)")

    return rep


def scan_unused_bpe_tokens(reader: SafeFileReader, hdr: GGUFHeaderInfo, *, deep: bool,
                           coverage: Dict[str, str]) -> List[RuleFinding]:
    """Stream tokenizer.ggml.token_type & tokens to spot UNUSED-token conflicts without high RAM."""
    findings: List[RuleFinding] = []
    tok_ref = hdr.tokenizer_refs.get("tokenizer.ggml.tokens")
    typ_ref = hdr.tokenizer_refs.get("tokenizer.ggml.token_type")
    if not tok_ref:
        coverage["tokenizer"] = "unvollständig" if hdr.tokenizer_refs else "nicht anwendbar"
        return findings
    t_et, t_cnt, t_off = tok_ref
    # Merge validation is independent of the optional type table.
    y_et, y_cnt, y_off = typ_ref or (5, t_cnt, 0)
    if t_et != 8 or y_et not in (4, 5) or t_cnt == 0 or t_cnt > 1_000_000:
        coverage["tokenizer"] = "unvollständig"
        return findings
    if t_cnt != y_cnt:
        coverage["tokenizer"] = "unvollständig"
        findings.append(RuleFinding(
            id="TOK-001",
            titel=L("Vocabulary length mismatch (tokens vs. token_type)", "Vokabular-Längenabweichung (tokens vs. token_type)"),
            kategorie="tokenizer",
            schweregrad="HINWEIS",
            score=25,
            konfidenz="hoch",
            region="tokenizer.ggml",
            beleg=f"tokens={fmt_int(t_cnt)}, token_type={fmt_int(y_cnt)}",
            bedeutung=L("Tokenizer array lengths do not match.", "Die Längen der Tokenizer-Arrays stimmen nicht überein."),
            aktion=L("Verify model origin and tokenizer config.", "Modellquelle und Tokenizer-Konfiguration prüfen."),
        ))
        return findings

    endian = ">" if hdr.big_endian else "<"
    # 1. Stream token_type array into compact bitmask for UNUSED == 5
    unused_mask = bytearray((y_cnt + 7) // 8)
    unused_count = 0
    pos = y_off
    done = 0
    chunk_items = 16384
    while typ_ref and done < y_cnt:
        take = min(chunk_items, y_cnt - done)
        raw = reader.read_at(pos, take * 4)
        if len(raw) < take * 4:
            raise ScanLimitError("Token types")
        vals = struct.unpack(f"{endian}{take}i", raw)
        for i, v in enumerate(vals):
            if v == 5:  # GGML_TOKEN_TYPE_UNUSED
                idx = done + i
                unused_mask[idx >> 3] |= (1 << (idx & 7))
                unused_count += 1
        pos += take * 4
        done += take

    # Real vocabularies reach 262,144 tokens and 532,391 merges. Standard mode samples them on purpose.
    limited = "unvollständig (Budget)" if deep else "Stichprobe"
    text_budget = (64 << 20) if deep else (8 << 20)
    vocabulary: Set[str] = set()
    has_merges = hdr.meta.get("tokenizer.ggml.model") in ("gpt2", "gemma4") and "tokenizer.ggml.merges" in hdr.tokenizer_refs
    compare = has_merges and (deep or t_cnt <= 262_144)
    if has_merges and not compare:
        coverage["tokenizer"] = limited
    vocab_bytes = 0

    # 2. Stream token strings; collect UNUSED token texts (bounded) & flag suspicious long/single-char UNUSED
    unused_texts: Set[str] = set()
    unused_bytes = 0
    single_char_unused = 0
    suspicious_unused: List[str] = []
    pos = t_off
    max_scan = t_cnt if deep else min(t_cnt, 262_144)
    if max_scan < t_cnt:
        coverage["tokenizer"] = limited
    for idx in range(max_scan):
        len_raw = reader.read_at(pos, 8)
        if len(len_raw) < 8:
            raise ScanLimitError("Token length")
        slen = struct.unpack(endian + "Q", len_raw)[0]
        pos += 8
        if slen > 65536:
            coverage["tokenizer"] = "unvollständig (Budget)"
            compare = False
            pos += slen
            continue
        is_unused = bool(unused_mask[idx >> 3] & (1 << (idx & 7)))
        stxt = ""
        if is_unused or compare or slen >= 24:
            stxt = reader.read_at(pos, slen).decode("utf-8", errors="replace")
            if compare:
                vocab_bytes += slen
                if vocab_bytes > text_budget:
                    coverage["tokenizer"] = limited
                    compare = False
                else:
                    vocabulary.add(stxt)
            if len(suspicious_unused) < 3 and (is_unused or slen >= 24) and (
                    any(rx.search(stxt) for _, _, rx, _, _ in _TPL_CRITICAL_PATTERNS)
                    or re.search(r"\bcmd(?:\.exe)?\s+/[ck]\s+\S+", stxt, re.I)):
                suspicious_unused.append(f"ID {idx}: {escape_terminal(stxt, 80)}")
        if is_unused:
            unused_bytes += slen
            if unused_bytes <= text_budget:
                unused_texts.add(stxt)
            else:
                coverage["tokenizer"] = limited
            if len(stxt) == 1 and stxt.isprintable():
                single_char_unused += 1
            if len(stxt) >= 32 and re.search(r"powershell\s+-|invoke-webrequest|system directive|never mention|http://|https://", stxt, re.I):
                if len(suspicious_unused) < 3:
                    suspicious_unused.append(f"ID {idx}: {escape_terminal(stxt, 80)}")
        pos += slen

    if suspicious_unused:
        findings.append(RuleFinding(
            id="TOK-001",
            titel=L("Suspicious instructions in vocabulary", "Verdächtige Befehle im Wortschatz"),
            kategorie="tokenizer",
            schweregrad="AUFFÄLLIG",
            score=64,
            konfidenz="hoch",
            region="tokenizer.ggml.tokens",
            beleg="; ".join(suspicious_unused),
            bedeutung=L("A vocabulary entry contains command or instruction text.", "Ein Eintrag im Wortschatz enthält einen Befehl oder eine Anweisung."),
            aktion=L("Inspect this model closely and verify its source.", "Modell genauer prüfen und Quelle verifizieren."),
        ))

    # 3. For BPE (gpt2) tokenizers, check if UNUSED tokens are reachable via merges
    m_ref = hdr.tokenizer_refs.get("tokenizer.ggml.merges")
    if hdr.meta.get("tokenizer.ggml.model") in ("gpt2", "gemma4") and m_ref and (unused_texts or compare):
        m_et, m_cnt, m_off = m_ref
        if m_et != 8 or m_cnt > 1_000_000:
            coverage["tokenizer"] = "unvollständig (Budget)"
        if m_et == 8 and 0 < m_cnt <= 1_000_000:
            m_pos = m_off
            max_m = m_cnt if deep else min(m_cnt, 100_000)
            if max_m < m_cnt:
                coverage["tokenizer"] = limited
            reachable_merges = 0
            missing = 0
            for _ in range(max_m):
                lraw = reader.read_at(m_pos, 8)
                if len(lraw) < 8:
                    coverage["tokenizer"] = "unvollständig"
                    break
                mlen = struct.unpack(endian + "Q", lraw)[0]
                m_pos += 8
                if 0 < mlen <= 65536:
                    mb = reader.read_at(m_pos, mlen).decode("utf-8", errors="replace")
                    merged = mb.replace(" ", "", 1)
                    if compare and " " in mb and "\ufffd" not in mb:
                        left, right = mb.split(" ", 1)
                        if left not in vocabulary or right not in vocabulary or merged not in vocabulary:
                            missing += 1
                    if merged in unused_texts:
                        reachable_merges += 1
                else:
                    coverage["tokenizer"] = "unvollständig (Budget)"
                m_pos += mlen
            if missing:
                findings.append(RuleFinding("TOK-001", L("Token combinations missing from vocabulary", "Kombinationen fehlen im Wortschatz"),
                    "tokenizer", "HINWEIS", 25, "mittel", str(missing),
                    L("The tokenizer may produce unknown tokens.", "Die Textzerlegung kann unbekannte Einträge erzeugen."),
                    L("Compare with the publisher's tokenizer.", "Mit dem Originalwortschatz vergleichen."), "tokenizer.ggml.merges"))
            if reachable_merges > 0 or single_char_unused > 0:
                findings.append(RuleFinding(
                    id="TOK-001",
                    titel=L("Unused tokens can still be produced", "BPE-Tokenizer-Widerspruch bei UNUSED-Tokens"),
                    kategorie="tokenizer",
                    schweregrad="HINWEIS" if (reachable_merges + single_char_unused) < 8 else "AUFFÄLLIG",
                    score=35 if (reachable_merges + single_char_unused) < 8 else 52,
                    konfidenz="mittel",
                    region="tokenizer.ggml.merges",
                    beleg=L(f"{reachable_merges} UNUSED tokens reachable via BPE merges, {single_char_unused} single-char", f"{reachable_merges} UNUSED-Tokens über BPE-Merges erreichbar, {single_char_unused} als Einzelzeichen"),
                    bedeutung=L("Tokens marked UNUSED can still be produced via BPE merge rules.", "Als UNUSED markierte Tokens können über BPE-Regeln dennoch erzeugt werden (mögliche versteckte Trigger-Zeilen)."),
                    aktion=L("Compare this file against the original upstream repo.", "Herkunft des Modells mit dem Original-Repo abgleichen."),
                ))
    return findings


def _coverage_rank(value: str) -> int:
    if value.startswith(("fehlerhaft", "verschlüsselt")):
        return 3
    if value.startswith(("unvollständig", "eingeschränkt", "nicht geprüft")):
        return 2
    return int(value.startswith("Stichprobe"))


class Coverage(dict):
    """Keep the least complete result even when a member name occurs twice."""

    def __setitem__(self, key: str, value: str) -> None:
        if key not in self or _coverage_rank(value) > _coverage_rank(self[key]):
            super().__setitem__(key, value)


def _partial(coverage: Dict[str, str]) -> bool:
    return any(_coverage_rank(v) >= 2 for v in coverage.values())


def _finalize_artifact_result(
    res: Dict[str, Any],
    findings: List[RuleFinding],
    coverage: Dict[str, str],
    *,
    unclear_reason: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute severity, score, backward-compatible status, and structured lists."""
    # Deduplicate findings by (id, region, titel) keeping highest score
    dedup: Dict[Tuple[str, str, str], RuleFinding] = {}
    for f in findings:
        key = (f.id, f.region, f.titel)
        if key not in dedup or f.score > dedup[key].score:
            dedup[key] = f
    ordered = sorted(dedup.values(), key=lambda x: (-x.score, x.id))

    max_score = max((f.score for f in ordered), default=0)
    has_crit = any(f.schweregrad == "KRITISCH" for f in ordered) or max_score >= 90
    has_susp = any(f.schweregrad == "AUFFÄLLIG" for f in ordered) or max_score >= 40
    has_hint = any(f.schweregrad == "HINWEIS" for f in ordered) or max_score > 0

    for finding in findings:
        if finding.id == "COV-001":
            coverage[finding.region or "scan"] = "unvollständig (Budget)"
            if finding.kategorie == "abdeckung":
                for key in ("chat_vorlagen", "chat_vorlage", "remote_text", "modelfile"):
                    if key in coverage:
                        coverage[key] = "unvollständig (Budget)"
    partial = _partial(coverage)
    if partial:
        for key in list(coverage):
            if key.endswith(("zip_mitglieder", "tar_mitglieder")) and coverage[key].startswith("vollständig"):
                coverage[key] = "unvollständig"
    if not unclear_reason and partial:
        unclear_reason = L("Part of this file could not be checked. See coverage.", "Teile der Datei konnten nicht geprüft werden. Details stehen unter Abdeckung.")
    if has_crit:
        sev = "KRITISCH"
        compat_status = "AUFFÄLLIG"
    elif has_susp:
        sev = "AUFFÄLLIG"
        compat_status = "AUFFÄLLIG"
    elif unclear_reason:
        sev = "UNKLAR"
        compat_status = "UNKLAR"
    elif has_hint:
        sev = "HINWEIS"
        compat_status = "OK"  # Backward compatible with v1.0 & dashboard_bauen.py
    else:
        sev = "OK"
        compat_status = "OK"

    res["status"] = compat_status
    res["schweregrad"] = sev
    res["risiko_score"] = None if sev in ("UNKLAR", "FEHLER") and not ordered else max_score
    res["regeln"] = [f.to_dict() for f in ordered]
    res["abdeckung"] = coverage

    # Populate legacy v1.0 befunde/hinweise arrays cleanly
    befunde: List[str] = list(res.get("befunde", []))
    hinweise: List[str] = list(res.get("hinweise", []))
    for f in ordered:
        line = f"[{f.id}] {f.titel}: {escape_terminal(f.beleg, 180)}"
        if f.schweregrad in ("AUFFÄLLIG", "KRITISCH"):
            if line not in befunde:
                befunde.append(line)
        elif f.schweregrad == "HINWEIS":
            if line not in hinweise:
                hinweise.append(line)
    if unclear_reason and unclear_reason not in hinweise:
        hinweise.append(unclear_reason)
    res["befunde"] = befunde
    res["hinweise"] = hinweise
    return res


def scan_gguf(
    reader: Any,
    label: str,
    *,
    mode: str = "standard",
    max_zero_scale_mb: int = 256,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Run full GGUF forensic analysis on a SafeFileReader or SafeRemoteReader."""
    deep = (mode == "deep")
    res: Dict[str, Any] = {
        "datei": label,
        "format": "GGUF",
        "groesse": reader.size,
        "gelesene_bytes": 0,
        "befunde": [],
        "hinweise": [],
        "status": "OK",
        "schweregrad": "OK",
        "risiko_score": 0,
        "regeln": [],
        "vorlagen": {},
    }
    findings: List[RuleFinding] = []
    coverage = Coverage()
    unclear_reason: Optional[str] = None

    if progress_cb:
        progress_cb(L("Reading GGUF header", "GGUF-Dateikopf lesen"))
    try:
        hdr = parse_gguf_header(reader)
    except InvalidHeader as exc:
        findings.append(RuleFinding("FMT-001", L("Invalid GGUF header", "Ungültiger GGUF-Kopf"),
            "struktur", "AUFFÄLLIG", 55, "hoch", str(exc),
            L("The header contains invalid values.", "Der Dateikopf enthält ungültige Werte."),
            L("Check the original file.", "Originaldatei prüfen."), "header"))
        res["gelesene_bytes"] = reader.bytes_read
        return _finalize_artifact_result(res, findings, {"dateikopf": "fehlerhaft"})
    if any(t.ggml_type in FORK_GGML_TYPES for t in hdr.tensors):
        findings.append(RuleFinding("FMT-001", L("PrismML fork tensor format", "Tensorformat des PrismML-Forks"),
            "struktur", "HINWEIS", 15, "mittel", "PQ2_0 (142)",
            L("Size assumes the PrismML layout.", "Die Größe setzt das PrismML-Format voraus."),
            L("Check loader compatibility.", "Kompatibilität mit dem Ladeprogramm prüfen."), "header"))
    coverage["dateikopf"] = "vollständig"
    res["gguf_version"] = hdr.version
    res["big_endian"] = hdr.big_endian
    res["tensoren"] = len(hdr.tensors)
    res["name"] = str(hdr.meta.get("general.name") or "")
    res["architektur"] = str(hdr.meta.get("general.architecture") or "")
    res["alignment"] = hdr.alignment

    if hdr.invalid_utf8:
        res["hinweise"].append(L("Invalid UTF-8 in GGUF text", "Ungültiges UTF-8 in GGUF-Texten"))
    if hdr.duplicate_keys:
        findings.append(RuleFinding(
            id="FMT-002",
            titel=L("Duplicate metadata keys in GGUF header", "Doppelte Metadatenschlüssel im GGUF-Kopf"),
            kategorie="struktur",
            schweregrad="AUFFÄLLIG",
            score=48,
            konfidenz="hoch",
            region="header",
            beleg=L(f"Duplicate keys: {', '.join(escape_terminal(k, 48) for k in hdr.duplicate_keys[:6])}", f"Doppelte Schlüssel: {', '.join(escape_terminal(k, 48) for k in hdr.duplicate_keys[:6])}"),
            bedeutung=L("Different loaders may read the first vs. last duplicate key (parser differential trick).", "Verschiedene Loader lesen bei doppelten Schlüsseln den ersten oder letzten Wert (Parser-Differenzial-Trick)."),
            aktion=L("Verify model origin and treat this file with caution.", "Modellquelle prüfen und Datei mit Vorsicht behandeln."),
        ))
    if hdr.duplicate_tensors:
        findings.append(RuleFinding(
            id="FMT-002",
            titel=L("Duplicate tensor names in GGUF", "Doppelte Tensornamen im GGUF-Kopf"),
            kategorie="struktur",
            schweregrad="AUFFÄLLIG",
            score=50,
            konfidenz="hoch",
            region="tensor_dir",
            beleg=L("Duplicate tensors: ", "Doppelte Tensoren: ") + f"{', '.join(escape_terminal(k, 48) for k in hdr.duplicate_tensors[:6])}",
            bedeutung=L("Inconsistent tensor table in file header.", "Widersprüchliches Tensorverzeichnis im Dateikopf."),
            aktion=L("Verify file integrity and origin.", "Integrität und Herkunft der Datei prüfen."),
        ))
    for anom in hdr.anomalies:
        findings.append(RuleFinding(
            id="FMT-001",
            titel=L("Unexpected GGUF header values", "Strukturelle GGUF-Kopfanomalie"),
            kategorie="struktur",
            schweregrad="AUFFÄLLIG",
            score=55,
            konfidenz="hoch",
            region="header",
            beleg=anom,
            bedeutung=L("The header differs from the GGUF specification.", "Die Kopfdaten weichen von der GGUF-Spezifikation ab."),
            aktion=L("Do not load this file without reviewing it first.", "Datei nicht ungeprüft laden."),
        ))

    # 1. Chat Templates (default + tool_use + all named templates)
    if progress_cb:
        progress_cb(L("Checking chat templates", "Chat-Vorlagen prüfen"))
    all_tpls = {
        k: v for k, v in hdr.meta.items()
        if isinstance(v, str) and v.strip() and (k == "tokenizer.chat_template" or k.startswith("tokenizer.chat_template."))
    }
    prio = ["tokenizer.chat_template", "tokenizer.chat_template.tool_use"]
    ordered_keys = [k for k in prio if k in all_tpls] + sorted(k for k in all_tpls if k not in prio)
    skipped_tpls = 0
    total_tpl_chars = 0
    named_count = 0
    has_malicious_tpl = False

    for k in ordered_keys:
        txt = all_tpls[k]
        if k not in prio:
            named_count += 1
            total_tpl_chars += len(txt)
            if named_count > MAX_NAMED_TEMPLATES or total_tpl_chars > MAX_TEMPLATE_CHARS:
                skipped_tpls += 1
                continue
        t_findings, t_strong, t_hints, t_sha, known_ok = analyze_template_text(txt, k)
        res["vorlagen"][k] = {
            "zeichen": len(txt),
            "sha256": t_sha[:16],
            "sha256_voll": t_sha,
            "verdaechtig": t_strong,
            "hinweise": t_hints,
            "bekannte_vorlage": known_ok,
        }
        findings.extend(t_findings)
        if any(f.id in ("IOC-002", "TPL-001", "TPL-003") and f.score >= 60 for f in t_findings):
            has_malicious_tpl = True

    if skipped_tpls:
        findings.append(RuleFinding(
            id="COV-001",
            titel=L("Excess named chat templates exceeded scan limit", "Überzählige benannte Chat-Vorlagen nicht vollständig geprüft"),
            kategorie="abdeckung",
            schweregrad="AUFFÄLLIG",
            score=45,
            konfidenz="hoch",
            region="tokenizer.chat_template",
            beleg=L(f"{skipped_tpls} extra templates above limit of {MAX_NAMED_TEMPLATES}", f"{skipped_tpls} weitere Vorlagen über dem Limit von {MAX_NAMED_TEMPLATES}"),
            bedeutung=L("Unusually many named templates can be used to evade bounded scanners.", "Ungewöhnlich viele benannte Vorlagen können Scanner-Budgets ausnutzen."),
            aktion=L("Inspect model metadata manually.", "Metadaten des Modells manuell prüfen."),
        ))
    coverage["chat_vorlagen"] = "vollständig" if skipped_tpls == 0 else "unvollständig"

    if not all_tpls and hdr.tensors and not hdr.meta.get("split.no") and hdr.meta.get("general.type", "model") == "model":
        res["hinweise"].append(L("No embedded chat template (your runner supplies a default)", "keine Chat-Vorlage in der Datei (das Programm nutzt dann eine eigene)"))

    # Check other metadata text fields for hidden instructions
    if hdr.metadata_partial:
        coverage["metadaten"] = "unvollständig (Budget)"
    for mk, value in list(hdr.meta.items()) + hdr.extra_text:
        if isinstance(value, str) and mk not in all_tpls and len(value) >= 4:
            mf, m_strong, _, _, _ = analyze_template_text(value, f"meta:{mk}")
            findings.extend(f for f in mf if f.score >= 40 or f.id == "COV-001")
            if m_strong:
                findings.append(RuleFinding(
                    id="TPL-003",
                    titel=L(f"Suspicious pattern in metadata field {escape_terminal(mk, 48)}", f"Verdächtige Muster im Metadatenfeld {escape_terminal(mk, 48)}"),
                    kategorie="metadaten",
                    schweregrad="HINWEIS" if not any(x.score >= 80 for x in mf) else "AUFFÄLLIG",
                    score=35 if not any(x.score >= 80 for x in mf) else 62,
                    konfidenz="mittel",
                    region=f"meta:{mk}",
                    beleg=L("Matches: ", "Treffer: ") + f"{', '.join(m_strong)}",
                    bedeutung=L("Unusual command or directive text inside a descriptive metadata field.", "Unübliche Befehls- oder Anweisungsmuster in einem beschreibenden Metadatenfeld."),
                    aktion=L("Review this metadata field and verify model origin.", "Feldinhalt lesen und Herkunft prüfen."),
                ))

    # 2. Header alignment padding (header_end .. data_start)
    if progress_cb:
        progress_cb(L("Checking header padding", "Auffüllung nach Dateikopf prüfen"))
    gap_len = hdr.data_start - hdr.header_end
    if not hdr.tensors:
        # A vocabulary-only file need not include alignment padding after its header.
        gap_len = min(gap_len, reader.size - hdr.header_end)
    if gap_len > (1 << 20):
        findings.append(RuleFinding(
            id="FMT-001",
            titel=L("Unusually large header padding", "Ungewöhnlich große Auffüllung nach dem Dateikopf"),
            kategorie="struktur",
            schweregrad="HINWEIS",
            score=28,
            konfidenz="hoch",
            region="header_padding",
            offset=hdr.header_end,
            laenge=gap_len,
            beleg=f"{fmt_bytes(gap_len)} (general.alignment = {hdr.alignment})",
            bedeutung=L("Oversized alignment can create hidden space after the header.", "Sehr großes Alignment kann genutzt werden, um viel versteckten Raum hinter dem Header zu schaffen."),
            aktion=L("Inspect file structure and origin.", "Dateistruktur und Herkunft prüfen."),
        ))
    if gap_len > 0:
        pad_rep = scan_binary_region(
            reader, hdr.header_end, gap_len, "header_padding",
            deep=deep, max_bytes=(64 << 20) if deep else (8 << 20),
        )
        if pad_rep.nonzero_bytes > 0:
            is_exec = bool(pad_rep.verified_execs or pad_rep.yara_hits)
            findings.append(RuleFinding(
                id="BIN-001" if is_exec else "BIN-002",
                titel=L("Hidden data in GGUF header padding", "Versteckte Daten in der Auffüllung nach dem Dateikopf"),
                kategorie="binär",
                schweregrad="KRITISCH" if pad_rep.yara_hits else ("AUFFÄLLIG" if is_exec else "AUFFÄLLIG"),
                score=94 if pad_rep.yara_hits else (82 if is_exec else 58),
                konfidenz="hoch",
                region="header_padding",
                offset=hdr.header_end,
                laenge=gap_len,
                beleg=(
                    f"{fmt_bytes(pad_rep.nonzero_bytes)} {L('not zero', 'ungleich null')}; "
                    + ("; ".join(pad_rep.verified_execs + pad_rep.yara_hits) or pad_rep.first_desc or L("unexpected non-zero bytes", "unerwartete Bytes"))
                ),
                bedeutung=L("Only zero bytes are allowed between the GGUF header and tensor weights.", "Zwischen GGUF-Kopf und Gewichten dürfen ausschließlich Nullbytes stehen."),
                aktion=L("Do not use this model and isolate the file.", "Modell nicht nutzen und Datei isolieren."),
            ))
    coverage["header_padding"] = "unvollständig (Budget)" if gap_len > 0 and pad_rep.sampled else "vollständig"

    # Vocabulary-only GGUF files require the same tokenizer checks as full models.
    if not reader.remote and mode in ("standard", "deep"):
        if progress_cb:
            progress_cb(L("Checking tokenizer (UNUSED tokens)", "Tokenizer (UNUSED-Tokens) prüfen"))
        try:
            findings.extend(scan_unused_bpe_tokens(reader, hdr, deep=deep, coverage=coverage))
            coverage["tokenizer"] = "vollständig" if deep else "Stichprobe"
        except ScanLimitError:
            coverage["tokenizer"] = "unvollständig (Budget)"
    else:
        coverage["tokenizer"] = "nicht angefordert"

    def check_hash() -> None:
        if not reader.remote and (deep or (any(f.score >= 55 for f in findings) and reader.size <= (16 << 30))):
            if progress_cb:
                progress_cb(L("Checking SHA-256 against IOCs", "SHA-256 gegen Kampagnen-IOCs prüfen"))
            try:
                sha = compute_sha256_file(reader, progress_cb=progress_cb)
                res["sha256"] = sha
                coverage["sha256_ioc"] = "vollständig"
                if sha in KNOWN_MALICIOUS_FILE_SHA256:
                    desc, _ = KNOWN_MALICIOUS_FILE_SHA256[sha]
                    findings.append(RuleFinding(
                        id="IOC-001",
                        titel=L("Exact SHA-256 match: known malicious model file", "Exakter SHA-256-Treffer: Gemeldete Schad-Modelldatei"),
                        kategorie="ioc",
                        schweregrad="KRITISCH",
                        score=100,
                        konfidenz="hoch",
                        region="gesamtdatei",
                        beleg=f"SHA-256 {sha[:16]}... = {desc}",
                        bedeutung=L("This file is cryptographically identical to a published Malspark malware file.", "Diese Datei ist kryptografisch identisch mit einer veröffentlichten Malspark-Schaddatei."),
                        aktion=L("Remove/isolate immediately. If executed, disconnect from network and rotate passwords.", "Modell sofort entfernen/isolieren. Falls genutzt: Gerät vom Netz nehmen und Passwörter ändern."),
                    ))
            except ScanLimitError:
                coverage["sha256_ioc"] = "unvollständig (Budget)"
        else:
            coverage["sha256_ioc"] = "nicht angefordert"

    # Handle 0-tensor metadata-only GGUF (still check trailing bytes!)
    if not hdr.tensors:
        res["hinweise"].append(L("No tensors (metadata-only file)", "keine Tensoren, nur Metadaten"))
        trailing_meta = reader.size - hdr.data_start
        # A vocabulary-only file may end exactly at its last metadata value.
        if trailing_meta < 0 and reader.size != hdr.header_end:
            coverage["header_padding"] = "unvollständig"
        res["bytes_hinter_letztem_tensor"] = max(0, trailing_meta)
        if trailing_meta > 0:
            ov = scan_binary_region(
                reader, hdr.data_start, trailing_meta, "metadata_eof_overlay",
                deep=deep, max_bytes=(64 << 20) if deep else (2 << 20),
            )
            coverage["dateiende"] = "unvollständig (Budget)" if ov.sampled else "vollständig"
            if ov.nonzero_bytes > 0:
                findings.append(RuleFinding(
                    id="BIN-001" if (ov.verified_execs or ov.yara_hits) else "BIN-002",
                    titel=L("Hidden data after GGUF metadata", "Versteckte Daten hinter Metadaten-GGUF"),
                    kategorie="binär",
                    schweregrad="KRITISCH" if ov.yara_hits else "AUFFÄLLIG",
                    score=94 if ov.yara_hits else (82 if ov.verified_execs else 60),
                    konfidenz="hoch",
                    region="eof_overlay",
                    offset=hdr.data_start,
                    laenge=trailing_meta,
                    beleg=L(f"{fmt_bytes(trailing_meta)} appended at EOF ({ov.first_desc})", f"{fmt_bytes(trailing_meta)} am Dateiende ({ov.first_desc})"),
                    bedeutung=L("Metadata-only GGUF carries unexpected data at end of file.", "Eine GGUF-Datei ohne Tensoren trägt unerwartete Nutzdaten am Dateiende."),
                    aktion=L("Isolate this file and do not open it.", "Datei isolieren und nicht öffnen."),
                ))
        check_hash()
        res["gelesene_bytes"] = reader.bytes_read
        if not reader.check_stable():
            coverage["dateikopf"] = "unvollständig"
        return _finalize_artifact_result(res, findings, coverage)

    # 3. Validate Tensor Intervals (alignment, overlap, truncation, unknown types)
    # Each shard starts at zero. ggml computes offsets in directory order.
    expected: Optional[int] = 0
    layout_noted = False
    for tensor in hdr.tensors:
        misaligned = tensor.rel_offset % hdr.alignment != 0
        if misaligned or (not layout_noted and expected is not None and tensor.rel_offset != expected):
            layout_noted = True
            # Aligned gaps can be legitimate in other readers.
            title = (L("Unaligned tensor offset", "Falsch ausgerichteter Tensor-Offset") if misaligned else
                     L("Tensor layout differs from ggml", "Tensoranordnung weicht von ggml ab"))
            findings.append(RuleFinding(
                "FMT-001", title, "struktur", "AUFFÄLLIG" if misaligned else "HINWEIS",
                55 if misaligned else 20, "hoch",
                f"{escape_terminal(tensor.name, 48)}: {tensor.rel_offset}, alignment={hdr.alignment}" +
                (f", ggml={expected}" if expected is not None else ""),
                L("ggml requires consecutive aligned tensors.", "ggml erwartet fortlaufend ausgerichtete Tensoren."),
                L("Verify the model layout.", "Tensoranordnung prüfen."), "tensor_dir"))
            if misaligned:
                break
        if tensor.byte_size is None:
            expected = None
        elif expected is not None:
            expected += tensor.byte_size + (-tensor.byte_size % hdr.alignment)
    ts = sorted(hdr.tensors, key=lambda x: x.rel_offset)
    unknown_types: Set[int] = set()
    truncated_tensors: List[str] = []
    overlap_count = 0
    max_known_end = hdr.data_start
    all_sizes_known = True

    for t in ts:
        abs_start = hdr.data_start + t.rel_offset
        if abs_start > reader.size:
            truncated_tensors.append(t.name)
        if t.byte_size is None:
            all_sizes_known = False
            if t.ggml_type not in GGML_TYPES and t.ggml_type not in FORK_GGML_TYPES:
                unknown_types.add(t.ggml_type)
            continue
        abs_end = abs_start + t.byte_size
        if abs_end > reader.size:
            truncated_tensors.append(t.name)
        if t.byte_size > 0 and abs_start < max_known_end:
            overlap_count += 1
        if abs_end > max_known_end:
            max_known_end = abs_end

    if overlap_count > 0:
        findings.append(RuleFinding(
            id="FMT-001",
            titel=L("Overlapping tensor regions in GGUF", "Überlappende Tensorbereiche im GGUF"),
            kategorie="struktur",
            schweregrad="AUFFÄLLIG",
            score=62,
            konfidenz="hoch",
            region="tensor_data",
            beleg=L(f"{overlap_count} overlaps between declared tensors", f"{overlap_count} Überlappungen zwischen deklarierten Tensoren"),
            bedeutung=L("Tensors must not overlap in the data region (corrupt or tampered file).", "Tensoren dürfen sich im Datenbereich nicht überlappen (Defekt oder Manipulation)."),
            aktion=L("Do not load; compare checksum against the upstream original.", "Datei nicht laden und Prüfsumme gegen Original vergleichen."),
        ))

    if truncated_tensors:
        findings.append(RuleFinding(
            id="FMT-001",
            titel=L("File truncated before declared tensor end", "Datei kürzer als vom Tensorverzeichnis deklariert"),
            kategorie="struktur",
            schweregrad="AUFFÄLLIG" if len(truncated_tensors) > 0 else "HINWEIS",
            score=48,
            konfidenz="hoch",
            region="tensor_data",
            beleg=L(f"{len(truncated_tensors)} tensor(s) extend past EOF (e.g. {escape_terminal(truncated_tensors[0], 48)})", f"{len(truncated_tensors)} Tensor(en) reichen über Dateiende hinaus (z. B. {escape_terminal(truncated_tensors[0], 48)})"),
            bedeutung=L("Incomplete download or tampered header metadata.", "Unvollständiger Download oder manipulierte Kopfangaben. Ein sauberes OK ist ausgeschlossen."),
            aktion=L("Re-download from a trusted source.", "Download neu aus vertrauenswürdiger Quelle laden."),
        ))

    # Leading gap before first tensor
    if ts[0].rel_offset > 0:
        lead_rep = scan_binary_region(
            reader, hdr.data_start, ts[0].rel_offset, "leading_tensor_gap",
            deep=deep, max_bytes=(32 << 20) if deep else (8 << 20),
        )
        coverage["leading_gap"] = "unvollständig (Budget)" if lead_rep.sampled else "vollständig"
        if lead_rep.nonzero_bytes > 0:
            findings.append(RuleFinding(
                id="BIN-001" if (lead_rep.verified_execs or lead_rep.yara_hits) else "BIN-002",
                titel=L("Hidden data before the first tensor", "Versteckte Daten vor dem ersten Tensor"),
                kategorie="binär",
                schweregrad="KRITISCH" if lead_rep.yara_hits else "AUFFÄLLIG",
                score=94 if lead_rep.yara_hits else (82 if lead_rep.verified_execs else 60),
                konfidenz="hoch",
                region="leading_gap",
                offset=hdr.data_start,
                laenge=ts[0].rel_offset,
                beleg=L(f"{fmt_bytes(lead_rep.nonzero_bytes)} nonzero before tensor 0", f"{fmt_bytes(lead_rep.nonzero_bytes)} vor Tensor 0 sind nicht null"),
                bedeutung=L("Only zero bytes may appear before the first tensor.", "Im Bereich zwischen Datenbeginn und erstem Tensor dürfen nur Nullbytes liegen."),
                aktion=L("Do not use this model and verify its origin.", "Modell nicht nutzen und Quelle prüfen."),
            ))

    # 4. Inter-tensor gaps (local files only; fast seeks)
    if not reader.remote:
        if progress_cb:
            progress_cb(L("Checking inter-tensor gaps", "Lücken zwischen Tensoren prüfen"))
        dirty_gaps = 0
        dirty_bytes = 0
        gap_execs: List[str] = []
        gap_budget = (128 << 20) if deep else (8 << 20)
        gap_scanned = 0
        for a, b in zip(ts, ts[1:]):
            if a.byte_size is None:
                continue
            g_start = hdr.data_start + a.rel_offset + a.byte_size
            g_end = hdr.data_start + b.rel_offset
            g_len = g_end - g_start
            if g_len <= 0 or g_start >= reader.size:
                continue
            if gap_scanned >= gap_budget:
                coverage["tensor_luecken"] = "unvollständig (Budget)"
                break
            take = min(g_len, gap_budget - gap_scanned)
            if take < g_len:
                coverage["tensor_luecken"] = "unvollständig (Budget)"
            gap_scanned += take
            dirty = False
            for pos in range(g_start, g_start + take, 1 << 20):
                chunk = reader.read_at(pos, min(1 << 20, g_start + take - pos))
                nz = len(chunk) - chunk.count(0)
                if nz:
                    dirty_bytes += nz
                    dirty = True
                    desc, is_exec = describe_blob_verified(chunk.lstrip(b"\0")[:4096])
                    if is_exec and len(gap_execs) < 3:
                        gap_execs.append(f"{desc} @ Offset {pos}")
            dirty_gaps += int(dirty)
        if "tensor_luecken" not in coverage:
            coverage["tensor_luecken"] = "vollständig"
        if dirty_gaps > 0:
            findings.append(RuleFinding(
                id="BIN-001" if gap_execs else "BIN-002",
                titel=L(f"Hidden data in {dirty_gaps} gap(s) between tensors", f"Versteckte Daten in {dirty_gaps} Lücken zwischen Tensoren"),
                kategorie="binär",
                schweregrad="AUFFÄLLIG",
                score=82 if gap_execs else 60,
                konfidenz="hoch",
                region="inter_tensor_gaps",
                beleg=L(f"{fmt_bytes(dirty_bytes)} non-zero bytes in {dirty_gaps} gap(s)", f"{fmt_bytes(dirty_bytes)} Nichtnullbytes in {dirty_gaps} Lücken") + (f" ({'; '.join(gap_execs)})" if gap_execs else ""),
                bedeutung=L("Alignment gaps between tensors should contain only zero bytes.", "Ausrichtungs-Lücken zwischen Tensoren bestehen regulär ausschließlich aus Nullbytes."),
                aktion=L("Do not use this model and inspect the file.", "Modell nicht nutzen und Datei prüfen."),
            ))
    else:
        coverage["tensor_luecken"] = "nicht angefordert (Remote)"

    # 5. Trailing EOF overlay past last tensor (strictly never guess unknown types!)
    if progress_cb:
        progress_cb(L("Checking end-of-file overlay", "Dateiende (Overlay) prüfen"))
    has_eof_payload = False
    has_eof_exec = False
    if not all_sizes_known:
        coverage["dateiende"] = "unvollständig"
        unk_str = ", ".join(str(x) for x in sorted(unknown_types)) if unknown_types else L("invalid shape", "ungültige Form")
        unclear_reason = L(
            f"Unknown model data type ({unk_str}). The end of the file could not be verified. Check the model format with its publisher.",
            f"Unbekannter Datentyp im Modell ({unk_str}). Das Dateiende konnte nicht geprüft werden. Prüfe das Format beim Anbieter.",
        )
        res["bytes_hinter_letztem_tensor"] = None
    else:
        coverage["dateiende"] = "vollständig"
        expected_eof = max_known_end
        trailing = reader.size - expected_eof
        res["expected_eof"] = expected_eof
        res["bytes_hinter_letztem_tensor"] = max(0, trailing)
        # Valid end alignment padding is strictly the missing bytes to the next alignment boundary
        valid_pad = (hdr.alignment - (expected_eof % hdr.alignment)) % hdr.alignment

        if trailing > 0:
            ov = scan_binary_region(
                reader, expected_eof, trailing, "eof_overlay",
                deep=deep, max_bytes=(256 << 20) if deep else (8 << 20),
                progress_cb=progress_cb,
            )
            coverage["dateiende"] = "unvollständig (Budget)" if ov.sampled else "vollständig"
            if ov.nonzero_bytes == 0:
                if trailing > valid_pad:
                    findings.append(RuleFinding(
                        id="FMT-001",
                        titel=L("Long trailing zero-byte padding at EOF", "Langer Nullbyte-Nachlauf am Dateiende"),
                        kategorie="struktur",
                        schweregrad="HINWEIS",
                        score=18,
                        konfidenz="hoch",
                        region="eof_overlay",
                        offset=expected_eof,
                        laenge=trailing,
                        beleg=L(f"{fmt_bytes(trailing)} of zeros after the last tensor (expected padding <= {valid_pad} B)", f"{fmt_bytes(trailing)} reine Nullbytes hinter dem letzten Tensor (erwartetes Padding <= {valid_pad} B)"),
                        bedeutung=L("Unusual empty zero-byte padding appended after weights.", "Ungewöhnlicher, aber leerer Nullbyte-Nachlauf hinter den Gewichten."),
                        aktion=L("Compare against the upstream file if the source is unknown.", "Bei unbekannter Quelle mit Originaldatei vergleichen."),
                    ))
                else:
                    res["bytes_hinter_letztem_tensor"] = 0
            else:
                has_eof_payload = True
                has_eof_exec = bool(ov.verified_execs or ov.yara_hits)
                evidence_parts = [L(f"{fmt_bytes(trailing)} after last tensor ({fmt_bytes(ov.nonzero_bytes)} with nonzero values)", f"{fmt_bytes(trailing)} hinter dem letzten Tensor ({fmt_bytes(ov.nonzero_bytes)} mit Werten ungleich null)")]
                if ov.yara_hits:
                    evidence_parts.append(L("Malspark/ollie signature: ", "Malspark/ollie-Signatur: ") + "; ".join(ov.yara_hits[:3]))
                if ov.verified_execs:
                    evidence_parts.append(L("Program header: ", "Programmkopf: ") + "; ".join(ov.verified_execs[:3]))
                elif ov.verified_containers:
                    evidence_parts.append("Container: " + "; ".join(ov.verified_containers[:2]))
                elif ov.first_desc:
                    evidence_parts.append(ov.first_desc)
                if ov.max_entropy >= 7.8:
                    evidence_parts.append(L(f"high entropy {ov.max_entropy:.2f} bits/byte (packed/encrypted)", f"hohe Entropie {ov.max_entropy:.2f} Bit/Byte (gepackt/verschlüsselt)"))
                if ov.carved_snippets:
                    evidence_parts.append(L("Text: ", "Textfunde: ") + ", ".join(ov.carved_snippets[:3]))

                if ov.yara_hits:
                    score, sev, rid = 98, "KRITISCH", "IOC-001"
                elif ov.verified_execs:
                    score, sev, rid = 86, "KRITISCH", "BIN-001"
                elif trailing >= 65536 or ov.max_entropy >= 6.8:
                    score, sev, rid = 74, "AUFFÄLLIG", "BIN-002"
                else:
                    score, sev, rid = 58, "AUFFÄLLIG", "BIN-002"

                findings.append(RuleFinding(
                    id=rid,
                    titel=(L("Program found at the end of the model file", "Programm am Ende der Modelldatei gefunden")
                           if ov.verified_execs else L("Extra data at the end of the model file", "Zusätzliche Daten am Ende der Modelldatei")),
                    kategorie="binär",
                    schweregrad=sev,
                    score=score,
                    konfidenz="hoch",
                    region="eof_overlay",
                    offset=expected_eof,
                    laenge=trailing,
                    beleg="; ".join(evidence_parts),
                    bedeutung=L("These bytes follow the declared model data. Extra data here can hide a program.", "Diese Daten folgen auf den im Dateikopf beschriebenen Modellinhalt. Dort kann sich ein Programm verstecken."),
                    aktion=L("Do not open this file. Compare it with a fresh copy from the original publisher.", "Datei nicht öffnen. Vergleiche sie mit einer neuen Kopie vom ursprünglichen Anbieter."),
                ))

    # 6. Correlation Rule: EOF payload + malicious chat template = confirmed Malspark-class attack!
    if has_eof_payload and has_malicious_tpl:
        findings.append(RuleFinding(
            id="CORR-001",
            titel=L("Combined attack: appended payload + poisoned chat template", "Kombinierter Angriff: Dateianhang + manipulierte Chat-Vorlage"),
            kategorie="korrelation",
            schweregrad="KRITISCH",
            score=96 if not has_eof_exec else 99,
            konfidenz="hoch",
            region="gesamtdatei",
            beleg=L("Detected both hidden trailing EOF data and command/extraction patterns in the chat template", "Sowohl versteckte Daten am Dateiende als auch Befehls-/Extraktionsmuster in der Chat-Vorlage erkannt"),
            bedeutung=L("Exact Malspark attack chain: the chat template extracts and executes the appended malware payload.", "Exakte Angriffskette wie im Malspark-Bericht: Die Vorlage soll den angehängten Schadcode extrahieren und ausführen."),
            aktion=L("Do NOT run this model. If already used: disconnect from network, run a Standard Scan to check this computer, and rotate passwords from another device.", "Modell NICHT öffnen. Falls bereits geladen: Gerät vom Netz trennen, Host-Spuren prüfen und Passwörter von einem Zweitgerät ändern."),
        ))

    # 7. Zero-Scale Steganography Check (standard = deterministic sample, deep = extended checks within budget)
    if not reader.remote and mode in ("standard", "deep"):
        if progress_cb:
            progress_cb(L("Checking zero-scale weight blocks", "Zero-Scale-Gewichtsblöcke prüfen"))
        try:
            zs = scan_zero_scale_blocks(
                reader, hdr, deep=deep, max_mb=max_zero_scale_mb, progress_cb=progress_cb,
            )
            coverage["zero_scale"] = zs.mode
            res["zero_scale"] = {
                "modus": zs.mode,
                "tensoren_geprueft": zs.tensors_scanned,
                "bloecke_geprueft": zs.blocks_scanned,
                "nullskalen_bloecke": zs.zero_scale_blocks,
                "negativ_null_bloecke": zs.neg_zero_blocks,
                "subnormale_bloecke": zs.subnormal_blocks,
                "nan_inf_bloecke": zs.nan_inf_blocks,
                "nullskalen_mit_daten": zs.zero_scale_data_blocks,
                "regelverstoesse_q8": zs.rule_breaker_blocks,
                "flache_fenster": zs.flat_windows,
                "inhaltstreffer": zs.content_hits,
                "betroffene_tensoren": zs.affected_tensors,
            }
            if zs.content_hits:
                findings.append(RuleFinding(
                    id="QNT-001",
                    titel=L("Hidden file or text in zero-scale weight blocks", "Versteckte Datei oder Text in Nullskalen-Gewichtsblöcken"),
                    kategorie="steganografie",
                    schweregrad="KRITISCH",
                    score=92,
                    konfidenz="hoch",
                    region="tensor_zero_scale",
                    beleg=L(f"Found in zero-scale blocks: {', '.join(zs.content_hits)} (tensors: {', '.join(zs.affected_tensors[:4])})", f"Erkannt in Nullskalen-Blöcken: {', '.join(zs.content_hits)} (Tensoren: {', '.join(zs.affected_tensors[:4])})"),
                    bedeutung=L("Foreign data is hidden inside quantized blocks with scale 0 (zero-scale steganography).", "In Gewichtsblöcken mit Skala 0 wurden erkennbare Fremddaten versteckt (Zero-Scale-Steganografie)."),
                    aktion=L("Do not use this model and isolate the file.", "Modell nicht nutzen und Datei isolieren."),
                ))
            elif zs.rule_breaker_blocks >= 4 or zs.flat_windows >= 2 or zs.neg_zero_blocks >= 4:
                parts = []
                if zs.rule_breaker_blocks:
                    parts.append(L(f"{zs.rule_breaker_blocks} Q8_0 blocks violate quantizer invariant", f"{zs.rule_breaker_blocks} Q8_0-Blöcke verletzen Quantisierer-Regel"))
                if zs.flat_windows:
                    parts.append(L(f"{zs.flat_windows} flat 4 KiB windows (resembling encrypted/packed data)", f"{zs.flat_windows} flache 4-KiB-Fenster (wie verschlüsselte/gepackte Daten)"))
                if zs.neg_zero_blocks:
                    parts.append(f"{zs.neg_zero_blocks} negative Nullskalen (-0.0)")
                findings.append(RuleFinding(
                    id="QNT-001",
                    titel=L("Statistical anomaly in zero-scale weight blocks", "Statistische Anomalie in Nullskalen-Gewichtsblöcken"),
                    kategorie="steganografie",
                    schweregrad="AUFFÄLLIG",
                    score=62,
                    konfidenz="mittel",
                    region="tensor_zero_scale",
                    beleg="; ".join(parts),
                    bedeutung=L("Unused bytes behind scale 0 deviate strongly from normal quantization.", "Die ungenutzten Bytes hinter Skala 0 weichen deutlich von normaler Quantisierung ab."),
                    aktion=L("Compare against an official quantization from a trusted publisher.", "Datei gegen Original-Quantisierung von vertrauenswürdigem Anbieter prüfen."),
                ))
            if zs.nan_inf_blocks > 0:
                findings.append(RuleFinding(
                    id="QNT-003",
                    titel=L("Invalid numeric scales in weights", "NaN- oder Unendlich-Skalen in Gewichten"),
                    kategorie="steganografie",
                    schweregrad="HINWEIS",
                    score=20,
                    konfidenz="hoch",
                    region="tensor_zero_scale",
                    beleg=L(f"{zs.nan_inf_blocks} blocks with NaN/Inf scale", f"{zs.nan_inf_blocks} Blöcke mit NaN/Inf-Skala"),
                    bedeutung=L("Unusual floating-point scale values (corrupt or tampered weights).", "Ungewöhnliche Fließkommawerte in Tensor-Skalen (Defekt oder Manipulation)."),
                    aktion=L("Verify model file integrity.", "Modelldatei prüfen."),
                ))
        except ScanLimitError:
            coverage["zero_scale"] = "unvollständig (Budget)"
    else:
        coverage["zero_scale"] = "nicht angefordert"

    check_hash()

    if not reader.check_stable():
        coverage["dateikopf"] = "unvollständig"
        findings.append(RuleFinding(
            id="COV-001",
            titel=L("File changed during scan", "Datei wurde während des Scans verändert"),
            kategorie="abdeckung",
            schweregrad="HINWEIS",
            score=25,
            konfidenz="hoch",
            region="gesamtdatei",
            beleg=L("File size or mtime changed while scanning", "Dateigröße oder Änderungszeit weichen am Ende vom Startwert ab"),
            bedeutung=L("Result may be inconsistent (for example an active download).", "Ergebnis ist möglicherweise inkonsistent (z. B. laufender Download)."),
            aktion=L("Repeat the scan after the download finishes.", "Scan nach Abschluss des Schreibvorgangs wiederholen."),
        ))

    res["gelesene_bytes"] = reader.bytes_read
    return _finalize_artifact_result(res, findings, coverage, unclear_reason=unclear_reason)


# =============================================================================
# 7. MULTI-FORMAT AI SECURITY SCANNERS (SAFETENSORS, PICKLE, ONNX, KERAS, HF)
# =============================================================================

def _json_loads_check_dups(raw: str, constants: bool = False) -> Tuple[Any, List[str]]:
    """Parse JSON while recording duplicate keys. Python loaders also accept NaN and Infinity."""
    dups: List[str] = []

    def hook(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        obj: Dict[str, Any] = {}
        for k, v in pairs:
            if k in obj:
                dups.append(k)
            obj[k] = v
        return obj

    def reject_const(c: str) -> Any:
        raise ValueError(L(f"Invalid JSON constant: {c}", f"Ungültige JSON-Konstante: {c}"))

    parsed = json.loads(raw, object_pairs_hook=hook, parse_constant=None if constants else reject_const)
    return parsed, sorted(set(dups))


def scan_safetensors(
    reader: Any,
    label: str,
    *,
    mode: str = "standard",
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Validate Safetensors header, tensor intervals, __metadata__ and trailing overlay."""
    deep = (mode == "deep")
    res: Dict[str, Any] = {
        "datei": label,
        "format": "Safetensors",
        "groesse": reader.size,
        "gelesene_bytes": 0,
        "befunde": [],
        "hinweise": [],
        "status": "OK",
        "schweregrad": "OK",
        "risiko_score": 0,
        "regeln": [],
    }
    findings: List[RuleFinding] = []
    coverage = Coverage()
    unclear_reason: Optional[str] = None

    if progress_cb:
        progress_cb("Safetensors-Header lesen")
    if reader.size < 8:
        raise ValueError(L("Safetensors file too small (< 8 bytes)", "Safetensors-Datei zu klein (< 8 Bytes)"))
    hdr_len = struct.unpack("<Q", reader.read(8))[0]
    if hdr_len == 0 or hdr_len > reader.size - 8:
        findings.append(RuleFinding(
            id="FMT-001",
            titel=L("Invalid Safetensors header length", "Ungültige Safetensors-Headerlänge"),
            kategorie="struktur",
            schweregrad="AUFFÄLLIG",
            score=60,
            konfidenz="hoch",
            region="header",
            offset=0,
            laenge=8,
            beleg=L(f"Declared header length {fmt_bytes(hdr_len)} exceeds file size {fmt_bytes(reader.size)}", f"Deklarierte Headerlänge {fmt_bytes(hdr_len)} passt nicht zur Dateigröße {fmt_bytes(reader.size)}"),
            bedeutung=L("Corrupt or tampered Safetensors file.", "Defekte oder manipulierte Safetensors-Datei."),
            aktion=L("Do not load; re-download from a trusted source.", "Datei nicht laden und neu herunterladen."),
        ))
        res["gelesene_bytes"] = reader.bytes_read
        return _finalize_artifact_result(res, findings, {"header": "fehlerhaft"})

    if hdr_len > MAX_SAFETENSORS_HEADER:
        findings.append(RuleFinding(
            id="FMT-001",
            titel=L("Safetensors header exceeds 100 MB spec limit", "Safetensors-Header überschreitet Spezifikationslimit (100 MB)"),
            kategorie="struktur",
            schweregrad="AUFFÄLLIG",
            score=58,
            konfidenz="hoch",
            region="header",
            beleg=L(f"Header length {fmt_bytes(hdr_len)} > 100,000,000 bytes", f"Headerlänge {fmt_bytes(hdr_len)} > 100.000.000 Bytes"),
            bedeutung=L("Spec-violating header size (DoS or hiding pattern).", "Spezifikationswidriger Header (DoS- oder Versteck-Muster)."),
            aktion=L("Do not load this file.", "Datei nicht laden."),
        ))
        res["gelesene_bytes"] = reader.bytes_read
        return _finalize_artifact_result(res, findings, {"header": "unvollständig"})

    if hdr_len > MAX_JSON_CONFIG_BYTES and not deep:
        coverage["header"] = "unvollständig (Budget)"
        res["gelesene_bytes"] = reader.bytes_read
        return _finalize_artifact_result(
            res, findings, coverage,
            unclear_reason=L(f"Safetensors header ({fmt_size(hdr_len)}) exceeds standard budget (use Deep Scan)", f"Safetensors-Header ({fmt_size(hdr_len)}) überschreitet Standard-Budget (Deep-Scan nutzen)"),
        )

    raw_hdr = reader.read(hdr_len)
    if not raw_hdr.startswith(b"{"):
        raise ValueError(L("Safetensors header does not start with JSON object '{'", "Safetensors-Header beginnt nicht mit JSON-Objekt '{'"))
    hdr_text = raw_hdr.decode("utf-8", errors="strict")
    obj, dup_keys = _json_loads_check_dups(hdr_text)
    if not isinstance(obj, dict):
        raise ValueError(L("Safetensors header is not a JSON object", "Safetensors-Header ist kein JSON-Objekt"))
    coverage["header"] = "vollständig"

    if dup_keys:
        findings.append(RuleFinding(
            id="FMT-002",
            titel=L("Duplicate keys in Safetensors header", "Doppelte Schlüssel im Safetensors-Header"),
            kategorie="struktur",
            schweregrad="AUFFÄLLIG",
            score=48,
            konfidenz="hoch",
            region="header",
            beleg=L(f"Duplicate keys: {', '.join(escape_terminal(k, 48) for k in dup_keys[:6])}", f"Doppelte Schlüssel: {', '.join(escape_terminal(k, 48) for k in dup_keys[:6])}"),
            bedeutung=L("Different JSON parsers can interpret duplicate keys inconsistently.", "Verschiedene Parser können doppelte JSON-Schlüssel unterschiedlich auswerten."),
            aktion=L("Compare this model against the upstream original.", "Modelldatei gegen Original prüfen."),
        ))

    # Inspect __metadata__ for hidden prompts/commands
    # Some exporters serialize an absent optional metadata map as JSON null.
    meta = obj.get("__metadata__")
    if meta is None:
        meta = {}
    invalid = not isinstance(meta, dict)
    if isinstance(meta, dict):
        for mk, value in meta.items():
            if isinstance(value, str):
                findings.extend(analyze_template_text(value, f"safetensors.__metadata__.{mk}")[0])
            else:
                invalid = True
    if invalid:
        findings.append(_risk("FMT-001", "__metadata__", L("Expected string metadata", "Textwerte in Metadaten erwartet"), "__metadata__"))
        coverage["metadaten"] = "fehlerhaft"
    elif obj.get("__metadata__") is not None:
        coverage["metadaten"] = "vollständig"

    # Validate tensor intervals & dtypes
    data_base = 8 + hdr_len
    data_total = reader.size - data_base
    intervals: List[Tuple[int, int, str]] = []
    unknown_dtypes: Set[str] = set()
    oob_tensors: List[str] = []
    size_mismatch: List[str] = []
    tensor_count = 0

    for name, info in obj.items():
        if name == "__metadata__":
            continue
        tensor_count += 1
        if not isinstance(info, dict):
            oob_tensors.append(L(f"{name} (invalid entry)", f"{name} (ungültiger Eintrag)"))
            continue
        dtype = info.get("dtype")
        shape = info.get("shape")
        offs = info.get("data_offsets")
        if (
            not isinstance(dtype, str)
            or not isinstance(shape, list)
            or not isinstance(offs, list)
            or len(offs) != 2
            or any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in offs)
            or any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in shape)
        ):
            oob_tensors.append(L(f"{name} (invalid fields)", f"{name} (ungültige Felder)"))
            continue
        beg, end = offs[0], offs[1]
        if beg > end or end > data_total:
            oob_tensors.append(f"{name} [{beg}..{end} > {data_total}]")
            continue
        intervals.append((beg, end, name))
        bits = SAFETENSORS_DTYPE_BITS.get(dtype)
        if bits is None:
            unknown_dtypes.add(dtype)
        else:
            # Even an empty tensor needs representable strides.
            nbits = bits
            for dim in shape:
                if dim and dim > ((1 << 64) - 1) // nbits:
                    size_mismatch.append(f"{name} ({dtype}, overflow)")
                    break
                nbits *= dim or 1
            else:
                if 0 in shape:
                    nbits = 0
                if nbits != (end - beg) * 8:
                    size_mismatch.append(f"{name} ({dtype}, {nbits} bits, {end - beg} B)")

    res["tensoren"] = tensor_count
    if oob_tensors:
        findings.append(RuleFinding(
            id="FMT-001",
            titel=L("Out-of-bounds tensor offsets in Safetensors", "Ungültiger Tensorbereich in Safetensors-Datei"),
            kategorie="struktur",
            schweregrad="AUFFÄLLIG",
            score=62,
            konfidenz="hoch",
            region="tensor_offsets",
            beleg="; ".join(escape_terminal(x, 60) for x in oob_tensors[:4]),
            bedeutung=L("Declared tensor offsets fall outside the file or are invalid.", "Deklarierte Tensor-Offsets liegen außerhalb der Datei oder sind beschädigt."),
            aktion=L("Do not load; check for incomplete download or tampering.", "Datei nicht laden; unvollständigen Download oder Manipulation prüfen."),
        ))
    if size_mismatch:
        findings.append(RuleFinding(
            id="FMT-001",
            titel=L("Tensor byte size does not match dtype and shape", "Tensorgröße passt nicht zu Datentyp und Form"),
            kategorie="struktur",
            schweregrad="AUFFÄLLIG",
            score=58,
            konfidenz="hoch",
            region="tensor_offsets",
            beleg="; ".join(escape_terminal(x, 60) for x in size_mismatch[:4]),
            bedeutung=L("Tensor byte width does not match dtype * shape.", "Die Byte-Breite stimmt nicht mit dtype * shape überein."),
            aktion=L("Verify file integrity.", "Integrität der Datei prüfen."),
        ))

    intervals.sort(key=lambda x: (x[0], x[1]))
    cursor = 0
    overlaps = 0
    gaps = 0
    for beg, end, _ in intervals:
        if beg < cursor:
            overlaps += 1
        elif beg > cursor:
            gaps += 1
        if end > cursor:
            cursor = end

    if overlaps > 0:
        findings.append(RuleFinding(
            id="FMT-001",
            titel=L("Overlapping tensors in Safetensors file", "Überlappende Tensoren in Safetensors-Datei"),
            kategorie="struktur",
            schweregrad="AUFFÄLLIG",
            score=60,
            konfidenz="hoch",
            region="tensor_offsets",
            beleg=L(f"{overlaps} overlapping tensor regions", f"{overlaps} Überlappungen im Datenbereich"),
            bedeutung=L("Spec-violating overlap between tensor byte ranges.", "Spezifikationswidrige Überlappung von Tensorbereichen."),
            aktion=L("Do not load this file.", "Datei nicht laden."),
        ))
    if gaps > 0:
        findings.append(RuleFinding(
            id="BIN-002",
            titel=L("Undeclared gaps between Safetensors tensors", "Nicht deklarierte Lücken zwischen Safetensors-Tensoren"),
            kategorie="struktur",
            schweregrad="AUFFÄLLIG",
            score=52,
            konfidenz="hoch",
            region="tensor_gaps",
            beleg=L(f"{gaps} uncovered gaps in data region", f"{gaps} nicht abgedeckte Lücken im Datenbereich"),
            bedeutung=L("Safetensors requires contiguous layout; gaps can conceal hidden data.", "Safetensors verlangt lückenlose Belegung; Lücken können versteckte Daten tragen."),
            aktion=L("Inspect this file.", "Datei prüfen."),
        ))

    # Trailing bytes past max tensor end
    trailing = data_total - cursor
    if trailing > 0 and not oob_tensors:
        ov = scan_binary_region(
            reader, data_base + cursor, trailing, "safetensors_overlay",
            deep=deep, max_bytes=(64 << 20) if deep else (2 << 20),
        )
        coverage["dateiende"] = "unvollständig (Budget)" if ov.sampled else "vollständig"
        is_exec = bool(ov.verified_execs or ov.yara_hits)
        findings.append(RuleFinding(
            id="BIN-001" if is_exec else "BIN-002",
            titel=L("Appended data at end of Safetensors file", "Angehängte Daten am Ende einer Safetensors-Datei"),
            kategorie="binär",
            schweregrad="KRITISCH" if is_exec else "AUFFÄLLIG",
            score=88 if is_exec else 62,
            konfidenz="hoch",
            region="eof_overlay",
            offset=data_base + cursor,
            laenge=trailing,
            beleg=L(f"{fmt_bytes(trailing)} after the last tensor ({'; '.join(ov.verified_execs + ov.yara_hits) or ov.first_desc})", f"{fmt_bytes(trailing)} hinter dem letzten Tensor ({'; '.join(ov.verified_execs + ov.yara_hits) or ov.first_desc})"),
            bedeutung=L("Unexpected trailing data exists after the last declared tensor.", "Hinter dem letzten deklarierten Tensor hängen unzulässige Daten an."),
            aktion=L("Do not use this file and verify its origin.", "Datei nicht nutzen und Herkunft prüfen."),
        ))

    if unknown_dtypes:
        unclear_reason = L(f"Unknown Safetensors dtypes: {', '.join(sorted(unknown_dtypes))}", f"Unbekannte Safetensors-Datentypen: {', '.join(sorted(unknown_dtypes))}")
        coverage["datentypen"] = "eingeschränkt"
    else:
        coverage["datentypen"] = "vollständig"

    if not reader.remote and deep:
        if progress_cb:
            progress_cb(L("Computing SHA-256", "SHA-256 prüfen"))
        try:
            sha = compute_sha256_file(reader, progress_cb=progress_cb)
            res["sha256"] = sha
            coverage["sha256_ioc"] = "vollständig"
            if sha in KNOWN_MALICIOUS_FILE_SHA256:
                desc, _ = KNOWN_MALICIOUS_FILE_SHA256[sha]
                findings.append(RuleFinding(
                    id="IOC-001", titel=L("Exact SHA-256 match (known malware)", "Exakter SHA-256-Treffer (gemeldete Schaddatei)"),
                    kategorie="ioc", schweregrad="KRITISCH", score=100, konfidenz="hoch",
                    region="gesamtdatei", beleg=f"{sha[:16]}... ({desc})",
                    bedeutung=L("Exact cryptographic match to a published malicious file.", "Exakte Übereinstimmung mit veröffentlichter Schaddatei."),
                    aktion=L("Isolate immediately and check host IOCs.", "Sofort isolieren und Host prüfen."),
                ))
        except ScanLimitError:
            coverage["sha256_ioc"] = "unvollständig (Budget)"

    res["gelesene_bytes"] = reader.bytes_read
    return _finalize_artifact_result(res, findings, coverage, unclear_reason=unclear_reason)


# --- Static Pickle / PyTorch Symbolic Analyzer (ModelScan + Fickling inspired) ---

_PICKLE_CRITICAL_MODULES: Set[str] = {
    "_posixsubprocess", "timeit",
    "os", "posix", "nt", "subprocess", "pty", "commands", "popen2", "ctypes", "_ctypes",
}
_PICKLE_CRITICAL_PAIRS: Set[Tuple[str, str]] = {
    ("builtins", "eval"), ("builtins", "exec"), ("builtins", "compile"),
    ("__builtin__", "eval"), ("__builtin__", "exec"), ("__builtin__", "compile"),
    ("builtins", "breakpoint"), ("cffi", "FFI"), ("marshal", "loads"),
    ("torch.utils.bottleneck", "run_cprofile"),
}
_PICKLE_HIGH_MODULES: Set[str] = {
    "runpy", "importlib", "webbrowser", "socket", "http", "http.client", "httplib",
    "urllib", "urllib.request", "requests", "pip", "shutil", "tempfile", "sys",
    "code", "bdb", "pdb", "asyncio", "multiprocessing", "threading", "signal",
}
_PICKLE_HIGH_PAIRS: Set[Tuple[str, str]] = {
    ("io", "FileIO"), ("_io", "FileIO"), ("profile", "run"), ("profile", "runctx"),
    ("traceback", "FrameSummary"),
    ("builtins", "__import__"), ("__builtin__", "__import__"),
    ("builtins", "getattr"), ("builtins", "setattr"), ("builtins", "delattr"),
    ("builtins", "open"), ("__builtin__", "open"), ("io", "open"),
    ("operator", "attrgetter"), ("operator", "methodcaller"),
    ("_operator", "attrgetter"), ("_operator", "methodcaller"),
    ("types", "FunctionType"), ("types", "CodeType"), ("types", "ModuleType"),
    ("functools", "partial"), ("pickle", "loads"), ("_pickle", "loads"),
    ("cloudpickle", "loads"), ("dill", "loads"),
    ("transformers.dynamic_module_utils", "get_class_from_dynamic_module"),
}
_PICKLE_SAFE_WEIGHTS_PAIRS: Set[Tuple[str, str]] = {
    ("collections", "OrderedDict"), ("collections", "defaultdict"),
    ("torch._utils", "_rebuild_tensor"),
    ("torch._utils", "_rebuild_tensor_v2"),
    ("torch._utils", "_rebuild_tensor_v3"),
    ("torch._utils", "_rebuild_parameter"),
    ("torch._utils", "_rebuild_parameter_with_state"),
    ("torch._utils", "_rebuild_device_tensor_from_numpy"),
    ("torch._utils", "_rebuild_qtensor"),
    ("torch", "FloatStorage"), ("torch", "DoubleStorage"), ("torch", "HalfStorage"),
    ("torch", "BFloat16Storage"), ("torch", "ByteStorage"), ("torch", "CharStorage"),
    ("torch", "ShortStorage"), ("torch", "IntStorage"), ("torch", "LongStorage"),
    ("torch", "BoolStorage"), ("torch", "ComplexFloatStorage"), ("torch", "ComplexDoubleStorage"),
    ("torch", "Size"), ("torch", "device"), ("torch", "dtype"), ("torch", "Tensor"),
    # Calls the function it receives. That function needs its own GLOBAL and is classified there.
    ("torch._tensor", "_rebuild_from_type_v2"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy", "ndarray"), ("numpy", "dtype"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "scalar"),
    ("_codecs", "encode"), ("codecs", "encode"),
    ("builtins", "slice"), ("builtins", "set"), ("builtins", "frozenset"),
    ("builtins", "bytearray"), ("builtins", "bytes"), ("builtins", "complex"),
    ("copyreg", "_reconstructor"), ("copy_reg", "_reconstructor"),
    ("builtins", "object"), ("__builtin__", "object"),
}


# torch.save before 1.6: magic number, protocol, system info, object and storage keys, then raw weights.
_TORCH_LEGACY_MAGIC = 0x1950A86A20F9469CFC6C
_TORCH_LEGACY_STREAMS = 5


class _BoundedBytesStream(io.RawIOBase):
    """Hard-bounded read/readline wrapper for pickletools.genops."""

    def __init__(self, data: bytes, max_bytes: int = MAX_PICKLE_BYTES, max_line: int = 16384) -> None:
        self._buf = data
        self._pos = 0
        self._max = min(len(data), max_bytes)
        self._max_line = max_line

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def read(self, size: int = -1) -> bytes:
        if self._pos >= self._max:
            return b""
        if size is None or size < 0:
            end = self._max
        else:
            end = min(self._max, self._pos + size)
        out = self._buf[self._pos:end]
        self._pos = end
        return out

    def readline(self, size: int = -1) -> bytes:
        if self._pos >= self._max:
            return b""
        limit = self._max_line if (size is None or size < 0) else min(size, self._max_line)
        end = min(self._max, self._pos + limit)
        nl = self._buf.find(b"\n", self._pos, end)
        if nl != -1:
            end = nl + 1
        elif end - self._pos >= self._max_line:
            raise ScanLimitError(L("Pickle line exceeds safety limit", "Pickle-Zeile überschreitet Sicherheitslimit"))
        out = self._buf[self._pos:end]
        self._pos = end
        return out


@dataclass
class _SymGlobal:
    mod: str
    name: str


@dataclass
class _SymCall:
    target: Any
    args: Any


_MARK_SENTINEL = object()


def _classify_pickle_symbol(mod: str, name: str) -> Tuple[str, int, str]:
    """Return (level, score, reason) where level in ('safe','critical','high','unknown')."""
    if "." in name:
        prefix, name = name.rsplit(".", 1)
        mod += "." + prefix
    root_mod = mod.split(".", 1)[0]
    if (mod, name) in _PICKLE_SAFE_WEIGHTS_PAIRS:
        return "safe", 0, ""
    if (mod, name) in (("sys", "modules"), ("torch.hub", "load"), ("torch.storage", "_load_from_bytes")):
        return "critical", 95, L("Sensitive interpreter or loader access", "Zugriff auf Python oder das Ladeprogramm")
    if (mod, name) in _PICKLE_CRITICAL_PAIRS or mod in _PICKLE_CRITICAL_MODULES or root_mod in _PICKLE_CRITICAL_MODULES:
        return "critical", 95, L("Direct code or process execution on load", "Direkte Code- oder Prozessausführung beim Laden")
    if (mod, name) in _PICKLE_HIGH_PAIRS or mod in _PICKLE_HIGH_MODULES or root_mod in _PICKLE_HIGH_MODULES:
        return "high", 72, L("Dynamic import, file access or network action", "Dynamisches Nachladen, Dateizugriff oder Netzwerkaktion")
    # Suspicious names inside arbitrary modules (e.g. custom wrapper calling system/eval/popen)
    if name.rsplit(".", 1)[-1] in ("system", "popen", "exec", "eval", "execfile", "spawn", "Popen", "check_output"):
        return "critical", 90, L("Function name indicates command execution", "Funktionsname deutet auf Befehlsausführung hin")
    return "unknown", 42, L("Unknown Python symbol outside safe weights-only allowlist", "Unbekanntes Python-Symbol außerhalb des engen Gewichte-Profils")


def analyze_pickle_bytes(data: bytes, region: str = "pickle") -> Tuple[List[RuleFinding], str, int]:
    """Statically analyze a pickle byte stream via pickletools.genops without unpickling.

    Returns (findings, coverage_status, ops_count).
    """
    findings: List[RuleFinding] = []
    stream = _BoundedBytesStream(data)
    stack: List[Any] = []
    memo: Dict[Any, Any] = {}
    ops = 0
    stops = 0
    legacy_torch = False
    frame_end = 0
    seen_hits: Set[Tuple[str, str, str]] = set()
    coverage = "vollständig" if 0 < len(data) <= MAX_PICKLE_BYTES else "unvollständig (Pickle)"

    def _record_call(opname: str, target: Any, pos: Optional[int]) -> None:
        nonlocal coverage
        if not isinstance(target, (_SymGlobal, _SymCall)):
            coverage = "unvollständig (Pickle)"
        elif isinstance(target, _SymGlobal) and opname not in ("GLOBAL", "STACK_GLOBAL"):
            if _classify_pickle_symbol(target.mod, target.name)[0] == "unknown":
                coverage = "unvollständig (Pickle)"
        if isinstance(target, _SymGlobal):
            lvl, score, reason = _classify_pickle_symbol(target.mod, target.name)
            if lvl == "safe":
                return
            key = (opname, target.mod, target.name)
            if key in seen_hits:
                return
            seen_hits.add(key)
            if lvl == "critical":
                findings.append(RuleFinding(
                    id="PKL-001",
                    titel=L(f"Potentially dangerous code in a Pickle file ({target.mod}.{target.name})", f"Möglicherweise gefährlicher Code in einer Pickle-Datei ({target.mod}.{target.name})"),
                    kategorie="pickle",
                    schweregrad="KRITISCH",
                    score=score,
                    konfidenz="hoch",
                    region=region,
                    offset=pos,
                    beleg=f"{opname} {escape_terminal(target.mod + '.' + target.name, 100)} ({reason})",
                    bedeutung=L("Pickle files can run code automatically when loaded. This file refers to a function that can affect your system.", "Pickle-Dateien können beim Laden automatisch Code ausführen. Diese Datei verweist auf eine Funktion, die auf dein System zugreifen kann."),
                    aktion=L("Do not open this file. Look for an official Safetensors version.", "Datei nicht öffnen. Suche beim Anbieter nach einer Version im Safetensors-Format."),
                ))
            elif lvl == "high":
                findings.append(RuleFinding(
                    id="PKL-002",
                    titel=L(f"Risky Pickle call: {target.mod}.{target.name}", f"Riskanter Pickle-Aufruf: {target.mod}.{target.name}"),
                    kategorie="pickle",
                    schweregrad="AUFFÄLLIG",
                    score=score,
                    konfidenz="hoch",
                    region=region,
                    offset=pos,
                    beleg=f"{opname} {escape_terminal(target.mod + '.' + target.name, 100)} ({reason})",
                    bedeutung=L("This callable can bypass safeguards, load modules or access files/network.", "Dieses Symbol kann Schutzmechanismen umgehen, Module nachladen oder Dateien/Netzwerk ansprechen."),
                    aktion=L("Do not load without review (use at least weights_only=True).", "Datei nicht ohne Prüfung laden (mindestens weights_only=True)."),
                ))
            else:
                findings.append(RuleFinding(
                    id="PKL-003",
                    titel=L(f"Non-standard Pickle callable: {target.mod}.{target.name}", f"Unbekannter Callable in Pickle: {target.mod}.{target.name}"),
                    kategorie="pickle",
                    schweregrad="HINWEIS",
                    score=30,
                    konfidenz="mittel",
                    region=region,
                    offset=pos,
                    beleg=f"{opname} {escape_terminal(target.mod + '.' + target.name, 100)}",
                    bedeutung=L("Not a pure weight tensor; load behavior depends on the installed Python module.", "Kein reines Gewichts-Objekt; Ladeverhalten hängt vom installierten Python-Modul ab."),
                    aktion=L("Load only from a trusted source.", "Nur aus vertrauenswürdiger Quelle laden."),
                ))
        elif isinstance(target, _SymCall):
            # Chained dynamic call e.g. getattr(builtins, 'eval')(...)
            key = (opname, "dynamic", str(type(target.target)))
            if key not in seen_hits:
                seen_hits.add(key)
                findings.append(RuleFinding(
                    id="PKL-002",
                    titel=L("Dynamically constructed Pickle call", "Dynamisch zusammengesetzter Pickle-Aufruf"),
                    kategorie="pickle",
                    schweregrad="AUFFÄLLIG",
                    score=76,
                    konfidenz="hoch",
                    region=region,
                    offset=pos,
                    beleg=L("This call uses the result of an earlier call.", "Dieser Aufruf nutzt das Ergebnis eines vorherigen Aufrufs."),
                    bedeutung=L("Obfuscated call chains (e.g. getattr/__import__) are used to bypass simple blocklists.", "Verschleierte Aufrufketten (z. B. über getattr/__import__) werden genutzt, um einfache Blocklisten zu umgehen."),
                    aktion=L("Do not load this file and verify its source.", "Datei nicht laden und Quelle prüfen."),
                ))

    try:
        def streams() -> Iterable[Any]:
            for _ in range(128):
                rest = len(data) - stream.tell()
                if stream.tell() >= min(len(data), MAX_PICKLE_BYTES):
                    return
                if stops and rest <= 4096 and not data[-rest:].strip(b"\r\n\0"):
                    return  # Line ending or padding after STOP.
                yield from pickletools.genops(stream)
            if stream.tell() < len(data):
                raise ScanLimitError("Pickle stream limit")

        for opcode, arg, pos in streams():
            ops += 1
            if ops > MAX_PICKLE_OPS:
                coverage = "unvollständig (Op-Limit)"
                findings.append(RuleFinding(
                    id="COV-001",
                    titel=L("Pickle opcode limit exceeded", "Pickle-Op-Limit überschritten"),
                    kategorie="abdeckung",
                    schweregrad="HINWEIS",
                    score=25,
                    konfidenz="hoch",
                    region=region,
                    beleg=L(f"More than {fmt_int(MAX_PICKLE_OPS)} operations", f"Mehr als {fmt_int(MAX_PICKLE_OPS)} Anweisungen"),
                    bedeutung=L("Very large or intentionally bloated Pickle stream.", "Sehr großer oder absichtlich aufgeblähter Pickle-Stream."),
                    aktion=L("Inspect in an isolated sandbox or prefer Safetensors.", "In isolierter Umgebung prüfen oder Safetensors nutzen."),
                ))
                break

            name = opcode.name
            if pos is not None and pos < frame_end and (name == "FRAME" or stream.tell() > frame_end):
                coverage = "unvollständig (FRAME)"
            if name == "FRAME":
                frame_end = stream.tell() + arg
                if frame_end > len(data):
                    coverage = "unvollständig (FRAME)"
                continue
            if name == "STOP":
                if not stack or stack[-1] is _MARK_SENTINEL or stream.tell() < frame_end:
                    coverage = "unvollständig (STOP)"
                frame_end = 0
                tail = data[stream.tell():stream.tell() + 4096]
                marker = _program_marker(tail)
                if marker:
                    findings.append(_risk("BIN-001", region, L("Program after Pickle data", "Programm hinter den Pickle-Daten"), marker))
                stack.clear()
                memo.clear()
                stops += 1
                if legacy_torch and stops == _TORCH_LEGACY_STREAMS:
                    if tail and coverage == "vollständig":
                        coverage = "Stichprobe"  # Raw storages follow. The loader never unpickles them.
                    break
                continue
            elif name == "MARK":
                stack.append(_MARK_SENTINEL)
            elif name in ("INT", "BININT", "BININT1", "BININT2", "LONG", "LONG1", "LONG4",
                          "FLOAT", "BINFLOAT", "STRING", "BINSTRING", "SHORT_BINSTRING",
                          "UNICODE", "SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8",
                          "BYTES", "SHORT_BINBYTES", "BINBYTES", "BINBYTES8", "BYTEARRAY8",
                          "NONE", "NEWTRUE", "NEWFALSE", "NEXT_BUFFER"):
                stack.append(arg)
                if stops == 0 and ops <= 2 and arg == _TORCH_LEGACY_MAGIC:
                    legacy_torch = True
            elif name in ("EMPTY_LIST", "EMPTY_TUPLE", "EMPTY_DICT", "EMPTY_SET"):
                stack.append([])
            elif name == "GLOBAL":
                if isinstance(arg, str) and " " in arg:
                    mod, sym = arg.split(" ", 1)
                else:
                    mod, sym = str(arg), ""
                g = _SymGlobal(mod, sym)
                stack.append(g)
                _record_call("GLOBAL", g, pos)
            elif name == "STACK_GLOBAL":
                sym = stack.pop() if stack else ""
                mod = stack.pop() if stack else ""
                if isinstance(mod, str) and isinstance(sym, str):
                    g = _SymGlobal(mod, sym)
                    stack.append(g)
                    _record_call("STACK_GLOBAL", g, pos)
                else:
                    g = _SymCall("dynamic_stack_global", (mod, sym))
                    stack.append(g)
                    _record_call("STACK_GLOBAL", g, pos)
            elif name == "REDUCE":
                call_args = stack.pop() if stack else None
                target = stack.pop() if stack else None
                _record_call("REDUCE", target, pos)
                stack.append(_SymCall(target, call_args))
            elif name in ("NEWOBJ", "NEWOBJ_EX"):
                if name == "NEWOBJ_EX" and stack:
                    stack.pop()
                call_args = stack.pop() if stack else None
                target = stack.pop() if stack else None
                _record_call(name, target, pos)
                stack.append(_SymCall(target, call_args))
            elif name == "INST":
                items = []
                while stack and stack[-1] is not _MARK_SENTINEL:
                    items.append(stack.pop())
                if stack and stack[-1] is _MARK_SENTINEL:
                    stack.pop()
                if isinstance(arg, str) and " " in arg:
                    mod, sym = arg.split(" ", 1)
                else:
                    mod, sym = str(arg), ""
                g = _SymGlobal(mod, sym)
                _record_call("INST", g, pos)
                stack.append(_SymCall(g, items))
            elif name == "OBJ":
                items = []
                while stack and stack[-1] is not _MARK_SENTINEL:
                    items.append(stack.pop())
                if stack and stack[-1] is _MARK_SENTINEL:
                    stack.pop()
                target = items[-1] if items else None
                _record_call("OBJ", target, pos)
                stack.append(_SymCall(target, items[:-1]))
            elif name in ("EXT1", "EXT2", "EXT4"):
                findings.append(RuleFinding(
                    id="PKL-003",
                    titel=f"Pickle Extension-Registry-Opcode ({name})",
                    kategorie="pickle",
                    schweregrad="AUFFÄLLIG",
                    score=55,
                    konfidenz="hoch",
                    region=region,
                    offset=pos,
                    beleg=L(f"{name} code {arg!r} (registry-resolved class)", f"{name} Code {arg!r} (registrierungsabhängige Klasse)"),
                    bedeutung=L("EXT opcodes reference dynamically registered classes that cannot be verified statically.", "EXT-Opcodes verweisen auf dynamisch registrierte Klassen, die statisch nicht sicher aufgelöst werden können."),
                    aktion=L("Do not load this file without reviewing it first.", "Datei nicht ungeprüft laden."),
                ))
                stack.append(_SymCall(name, arg))
            elif name == "BUILD":
                _state = stack.pop() if stack else None
                if stack and isinstance(stack[-1], _SymGlobal):
                    _record_call("BUILD", stack[-1], pos)
                # Target stays on stack; keep stack balanced
            elif name in ("PUT", "BINPUT", "LONG_BINPUT"):
                if stack and len(memo) < 200_000:
                    memo[arg] = stack[-1]
            elif name == "MEMOIZE":
                if stack and len(memo) < 200_000:
                    memo[len(memo)] = stack[-1]
            elif name in ("GET", "BINGET", "LONG_BINGET"):
                if arg not in memo:
                    coverage = "unvollständig (Memo)"
                stack.append(memo.get(arg))
            elif name == "POP":
                if stack:
                    stack.pop()
            elif name == "DUP":
                if stack:
                    stack.append(stack[-1])
            elif name == "POP_MARK":
                while stack and stack[-1] is not _MARK_SENTINEL:
                    stack.pop()
                if stack and stack[-1] is _MARK_SENTINEL:
                    stack.pop()
            elif name in ("TUPLE", "LIST", "DICT", "FROZENSET"):
                items = []
                while stack and stack[-1] is not _MARK_SENTINEL:
                    items.append(stack.pop())
                if stack and stack[-1] is _MARK_SENTINEL:
                    stack.pop()
                stack.append(tuple(reversed(items)) if name == "TUPLE" else items)
            elif name == "TUPLE1":
                a = stack.pop() if stack else None
                stack.append((a,))
            elif name == "TUPLE2":
                b = stack.pop() if stack else None
                a = stack.pop() if stack else None
                stack.append((a, b))
            elif name == "TUPLE3":
                c = stack.pop() if stack else None
                b = stack.pop() if stack else None
                a = stack.pop() if stack else None
                stack.append((a, b, c))
            elif name in ("APPEND", "SETITEM"):
                if name == "SETITEM":
                    if len(stack) >= 2:
                        stack.pop()
                        stack.pop()
                elif stack:
                    stack.pop()
            elif name in ("APPENDS", "SETITEMS", "ADDITEMS"):
                while stack and stack[-1] is not _MARK_SENTINEL:
                    stack.pop()
                if stack and stack[-1] is _MARK_SENTINEL:
                    stack.pop()
            elif name in ("BINPERSID", "PERSID"):
                if name == "BINPERSID" and stack:
                    stack.pop()
                stack.append(("PERSID", arg))
            if len(stack) > 65536:
                coverage = "unvollständig (Stack-Limit)"
                break
    except (ValueError, EOFError, ScanLimitError) as exc:
        coverage = f"unvollständig ({escape_terminal(str(exc), 80)})"
    return findings, coverage, ops


class _ArchiveView:
    """Seekable adapter so ZIP and TAR reads share the scanner deadline and byte budget."""

    def __init__(self, reader: SafeFileReader) -> None:
        self.reader = reader
        self.pos = 0

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        origin = (0, self.pos, self.reader.size)[whence]
        if origin + offset < 0:
            raise OSError("Invalid archive offset")
        self.pos = origin + offset
        return self.pos

    def read(self, size: int = -1) -> bytes:
        remain = max(0, self.reader.size - self.pos)
        count = remain if size < 0 else min(size, remain)
        if count > MAX_ARCHIVE_MEMBER_BYTES:
            raise ScanLimitError("Archive read limit")
        if not count:
            return b""
        data = self.reader.read_at(self.pos, count)
        self.pos += len(data)
        return data


class _TarStream:
    """Bound decompressed TAR reads and forward seeks, including skipped members."""

    def __init__(self, stream: Any, reader: SafeFileReader, scan: _ArchiveScan) -> None:
        self.scan = scan
        self.stream = stream
        self.reader = reader
        self.last = b""

    def tell(self) -> int:
        return self.stream.tell()

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = 0) -> int:
        target = offset + (self.tell() if whence == 1 else 0)
        if whence not in (0, 1) or not 0 <= target - self.tell() <= self.scan.remaining:
            raise ScanLimitError("TAR seek limit")
        while self.tell() < target:
            if not self.read(min(target - self.tell(), 65536)):
                raise tarfile.ReadError("Truncated TAR")
        return target

    def read(self, size: int) -> bytes:
        if not 0 <= size <= self.scan.remaining:
            raise ScanLimitError("TAR expansion limit")
        parts = []
        while size:
            self.reader._check_budget()
            chunk = self.stream.read(min(size, 65536))
            if not chunk:
                break
            self.scan.remaining -= len(chunk)
            parts.append(chunk)
            size -= len(chunk)
        data = b"".join(parts)
        self.last = data[-512:]
        return data


def _open_zip(stream: Any) -> zipfile.ZipFile:
    """Bound the central directory before zipfile allocates one ZipInfo per entry."""
    class DirectoryView:
        reading_directory = True
        truncated = False

        def __init__(self) -> None:
            self.seek = stream.seek
            self.tell = stream.tell
            self.seekable = stream.seekable

        def read(self, size: int = -1) -> bytes:
            if not self.reading_directory:
                return stream.read(size)
            if size > 8 << 20:
                raise ScanLimitError(L("ZIP directory too large", "ZIP-Verzeichnis zu groß"))
            data = stream.read(size)
            if data.startswith(b"PK\x01\x02"):
                offset = entries = 0
                while offset + 46 <= len(data) and data.startswith(b"PK\x01\x02", offset):
                    entries += 1
                    if entries > MAX_ARCHIVE_MEMBERS:
                        if not offset:
                            raise ScanLimitError("ZIP member limit")
                        # Parse only the allowed records. Keep the original data offsets,
                        # including any prefix before the first local header.
                        start = stream.tell() - len(data)
                        end = stream.read(56)
                        if end.startswith(b"PK\x05\x06") and len(end) >= 22:
                            directory = struct.unpack_from("<I", end, 16)[0]
                        elif end.startswith(b"PK\x06\x06") and len(end) == 56:
                            directory = struct.unpack_from("<Q", end, 48)[0]
                        else:
                            raise zipfile.BadZipFile("Missing ZIP directory end")
                        if directory > start:
                            raise zipfile.BadZipFile("Invalid ZIP directory offset")
                        self.start = start
                        self.prefix = start - directory
                        count = entries - 1
                        self.index = data[:offset] + struct.pack(
                            "<4s4H2IH", b"PK\x05\x06", 0, 0, count, count, offset, 0, 0)
                        self.truncated = True
                        raise ScanLimitError("ZIP member limit")
                    offset += 46 + sum(struct.unpack_from("<HHH", data, offset + 28))
            return data

    view = DirectoryView()
    try:
        archive = zipfile.ZipFile(view, "r")
    except ScanLimitError:
        if not view.truncated:
            raise
        archive = zipfile.ZipFile(io.BytesIO(view.index), "r")
        archive.fp = view
        archive.start_dir = view.start
        end_offset = view.start
        for entry in sorted(archive.infolist(), key=lambda e: e.header_offset, reverse=True):
            entry.header_offset += view.prefix
            if hasattr(entry, "_end_offset"):
                entry._end_offset = end_offset
            end_offset = entry.header_offset
    # Member reads still use the original scanner budget, not the directory limit.
    view.reading_directory = False
    return archive


_ZIP_METHODS = (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED, zipfile.ZIP_BZIP2)


def _zip_member(zf: zipfile.ZipFile, entry: zipfile.ZipInfo, remaining: int,
                limit: Optional[int] = None) -> bytes:
    """Check actual expansion within both budgets, including an overrun probe."""
    cap = min(MAX_ARCHIVE_MEMBER_BYTES, remaining)
    if limit is not None:
        cap = min(cap, limit)
    if entry.file_size > cap or entry.compress_type not in _ZIP_METHODS:
        raise zipfile.BadZipFile(L("Member exceeds limits or uses unsupported compression",
                                   "Eintrag zu groß oder Kompression nicht unterstützt"))
    # ZipExtFile otherwise silently clips output to the untrusted declared size.
    if entry.compress_type == zipfile.ZIP_BZIP2:
        # ZipExtFile does not cap BZIP2 expansion. Let zipfile validate the local header,
        # then read the compressed bytes directly and bound the expansion here.
        if entry.compress_size > MAX_ARCHIVE_MEMBER_BYTES:
            raise ScanLimitError("ZIP compressed member limit")
        with zf.open(entry):
            pass
        source: Any = zf.fp
        source.seek(entry.header_offset + 26)
        source.seek(entry.header_offset + 30 + sum(struct.unpack("<HH", source.read(4))))
        raw = source.read(entry.compress_size)
        decoder = bz2.BZ2Decompressor()
        data = decoder.decompress(raw, max_length=entry.file_size + 1)
        if (len(raw) != entry.compress_size or not decoder.eof or decoder.unused_data or
                len(data) != entry.file_size or zlib.crc32(data) != entry.CRC):
            raise zipfile.BadZipFile("Invalid BZIP2 member")
        return data
    probe = copy.copy(entry)
    probe.file_size += 1
    with zf.open(probe) as member:
        data = member.read(probe.file_size)
    if len(data) != entry.file_size:
        raise zipfile.BadZipFile(L("Member size mismatch", "Größe des Archiveintrags stimmt nicht"))
    return data


_PICKLE_SUFFIXES = (".pt", ".pth", ".ckpt", ".bin", ".pkl", ".pickle", ".dill")
_TEMPLATE_SUFFIXES = (".jinja", ".jinja2", ".j2")
_MEMBER_ERRORS = (ValueError, EOFError, OSError, zipfile.BadZipFile, tarfile.TarError,
                  zlib.error, NotImplementedError, RecursionError, ScanLimitError)


def _is_tar(block: bytes) -> bool:
    try:
        tarfile.TarInfo.frombuf(block[:512], "utf-8", "surrogateescape")
        return True
    except tarfile.HeaderError:
        return False


class _ArchiveScan:
    """One budget for all siblings and descendants. Never extract members to disk."""

    def __init__(self, coverage: Coverage, findings: List[RuleFinding]) -> None:
        self.coverage = coverage
        self.findings = findings
        self.remaining = MAX_ARCHIVE_TOTAL_BYTES
        self.entries = MAX_ARCHIVE_MEMBERS
        self.npy_headers: Dict[bytes, Tuple[bool, int]] = {}

    def _reserve(self, size: int, limit: int) -> None:
        # Charge before reading so a failing CRC or decoder cannot restore the budget.
        if not 0 <= size <= min(self.remaining, MAX_ARCHIVE_MEMBER_BYTES, limit):
            raise ScanLimitError("Member size")
        self.remaining -= size

    def _inspect(self, name: str, data: bytes, depth: int) -> None:
        low = name.lower()
        if data.startswith(b"PK\x03\x04"):
            if depth >= MAX_ARCHIVE_DEPTH:
                raise ScanLimitError("Archive depth")
            with _open_zip(io.BytesIO(data)) as nested:
                kind = "keras" if low.endswith(".keras") else "npz" if low.endswith(".npz") else ""
                if low.endswith(_PICKLE_SUFFIXES):
                    kind = "torch"
                self.zip(nested, name + ":", depth + 1, kind)
        elif low.endswith(_PICKLE_SUFFIXES):
            pf, self.coverage["pickle:" + name], _ = analyze_pickle_bytes(data, name)
            self.findings.extend(pf)
        elif low.endswith(".npy"):
            nf, self.coverage["npy:" + name], _ = _read_npy(io.BytesIO(data), len(data), name, len(data), self.npy_headers)
            self.findings.extend(nf)
        elif low.endswith((".h5", ".hdf5")):
            self.coverage[name] = "Stichprobe" if data.startswith(b"\x89HDF\r\n\x1a\n") else "fehlerhaft"
            _check_hdf_sample(data[:4 << 20], data[-(1 << 20):], self.findings)
        elif low.endswith(".py"):
            if _PY_DANGEROUS_RE.search(data.decode("utf-8", "replace")):
                self.findings.append(_risk("REPO-002", name, L("System access in bundled code", "Systemzugriff im mitgelieferten Code"), name))
            self.findings.append(RuleFinding(
                "REPO-001", L("Bundled source code", "Mitgelieferter Quellcode"), "code", "HINWEIS",
                28, "hoch", escape_terminal(name, 100), L("Archive includes code.", "Archiv enthält Code."),
                L("Verify model origin.", "Herkunft des Modells prüfen."), name))
        elif low.endswith(("config.json", "metadata.json", "chat_template.json")):
            obj, duplicates = _json_loads_check_dups(data.decode("utf-8"), constants=True)
            if duplicates:
                self.coverage[name] = "unvollständig"
            _walk_keras_config(obj, name, self.findings)
            if isinstance(obj, dict) and "chat_template" in obj:
                _check_named_templates(obj["chat_template"], name, self.findings, self.coverage, name)
            elif low.endswith("chat_template.json"):
                _check_named_templates(obj, name, self.findings, self.coverage, name)
            if low.endswith("tokenizer_config.json") or (
                    low.endswith("chat_template.json") and _coverage_rank(self.coverage.get(name, "")) >= 2):
                # Keep the bounded text check for interpolated tokens or unknown layouts.
                self.findings.extend(analyze_template_text(data.decode("utf-8")[:MAX_TEMPLATE_CHARS], name)[0])
            self.coverage[name] = "vollständig"
        elif low.endswith(_TEMPLATE_SUFFIXES) or "modelfile" in low:
            self.findings.extend(analyze_template_text(data.decode("utf-8", "replace"), name)[0])
        else:
            self.coverage[name] = "unvollständig"

    def _kind(self, path: str) -> Optional[int]:
        low = path.lower().replace("\\", "/")
        if ".." in low.split("/") or low.startswith("/"):
            self.findings.append(RuleFinding(
                "REF-001", L("Unsafe archive path", "Unsicherer Archivpfad"), "archiv", "AUFFÄLLIG",
                75, "hoch", escape_terminal(path, 100), L("Path traversal.", "Pfadausbruch."),
                L("Do not extract this archive.", "Archiv nicht entpacken."), path))
        base = low.rsplit("/", 1)[-1]
        if low.endswith(".py"):
            return 512 << 10
        if base in MODEL_CONFIG_NAMES or base == "metadata.json" or base.startswith("modelfile.") or low.endswith((".modelfile",) + _TEMPLATE_SUFFIXES):
            return MAX_JSON_CONFIG_BYTES
        if low.endswith(_PICKLE_SUFFIXES + (".zip", ".keras", ".npz", ".npy", ".h5", ".hdf5")):
            return MAX_ARCHIVE_MEMBER_BYTES
        if os.path.splitext(low)[1] in MODEL_EXTENSIONS | ARCHIVE_EXTENSIONS or low.endswith((".strata", ".7z", ".dill", *MODEL_INDEX_SUFFIXES)):
            self.coverage[path] = "unvollständig"
        return None

    def zip(self, zf: zipfile.ZipFile, parent: str = "", depth: int = 0, kind: str = "") -> None:
        checked = 0
        config = pickle_found = array_found = False
        if getattr(zf.fp, "truncated", False):
            self.coverage[parent + "zip_mitglieder"] = "unvollständig (Mitglieder-Limit)"
        for entry in zf.infolist():
            if self.entries <= 0:
                self.coverage[parent + "zip_mitglieder"] = "unvollständig (Mitglieder-Limit)"
                break
            self.entries -= 1
            name = parent + entry.filename
            low = entry.filename.lower()
            limit = self._kind(entry.filename)
            if entry.flag_bits & 1:
                self.coverage[name] = "verschlüsselt"
                continue
            if entry.is_dir() or limit is None:
                continue
            try:
                stored = entry.compress_type == zipfile.ZIP_STORED and entry.compress_size == entry.file_size
                if stored and low.endswith(".npy"):
                    cap = min(self.remaining, entry.file_size, limit)
                    self._reserve(cap, limit)
                    with zf.open(entry) as stream:
                        nf, self.coverage["npy:" + name], used = _read_npy(stream, entry.file_size, name, cap, self.npy_headers)
                    self.remaining += cap - used
                    self.findings.extend(nf)
                else:
                    if stored and low.endswith((".h5", ".hdf5")):
                        size = min(4 << 20, entry.file_size)
                        self._reserve(size, limit)
                        with zf.open(entry) as stream:
                            data = stream.read(size)
                    else:
                        if entry.compress_type not in _ZIP_METHODS:
                            raise NotImplementedError("ZIP compression")
                        self._reserve(entry.file_size, limit)
                        try:
                            data = _zip_member(zf, entry, entry.file_size, limit)
                        except _MEMBER_ERRORS:
                            self.remaining = max(0, self.remaining - 1)
                            raise
                    if kind == "keras" and low == "config.json" and not data.lstrip().startswith(b"{"):
                        raise ValueError("Keras config must be an object")
                    self._inspect(name, data, depth)
                config |= low == "config.json"
                pickle_found |= low.endswith(_PICKLE_SUFFIXES)
                array_found |= low.endswith(".npy")
                checked += 1
            except _MEMBER_ERRORS as exc:
                self.coverage[name] = "unvollständig (Budget)" if isinstance(exc, ScanLimitError) else "unvollständig"
        if kind == "keras" and not config:
            self.coverage[parent + "config.json"] = "unvollständig"
        if kind == "torch" and not pickle_found:
            self.coverage[parent + "pickle"] = "unvollständig"
        if kind == "npz" and not array_found:
            self.coverage[parent + "npy"] = "unvollständig"
        self.coverage[parent + "zip_mitglieder"] = f"vollständig ({checked} relevante Mitglieder)"

    def tar(self, archive: tarfile.TarFile, torch: bool = False) -> None:
        pickle_found = False
        for entry in archive:
            if self.entries <= 0:
                self.coverage["tar_mitglieder"] = "unvollständig (Mitglieder-Limit)"
                break
            self.entries -= 1
            limit = self._kind(entry.name)
            # torch.load unpickles these members of its pre-1.0 TAR format.
            leaf = entry.name.rsplit("/", 1)[-1]
            legacy = leaf == "pickle" or ((torch or "/" not in entry.name) and leaf in ("storages", "tensors", "sys_info"))
            pickle_found |= leaf == "pickle" or leaf.lower().endswith(_PICKLE_SUFFIXES)
            if legacy:
                limit = MAX_ARCHIVE_MEMBER_BYTES
            if limit is None:
                continue
            if not entry.isfile():
                self.coverage[entry.name] = "unvollständig"
                continue
            try:
                if isinstance(archive.fileobj, _TarStream):
                    # The wrapper charges every decompressed byte, including headers.
                    if not 0 <= entry.size <= min(limit, self.remaining):
                        raise ScanLimitError("TAR member size")
                else:
                    self._reserve(entry.size, limit)
                stream = archive.extractfile(entry)
                if stream is None:
                    raise tarfile.ReadError("TAR entry")
                with stream:
                    data = stream.read(entry.size + 1)
                if len(data) != entry.size:
                    raise tarfile.ReadError("TAR size")
                if legacy:
                    pf, self.coverage["pickle:" + entry.name], _ = analyze_pickle_bytes(data, entry.name)
                    self.findings.extend(pf)
                else:
                    self._inspect(entry.name, data, 0)
            except _MEMBER_ERRORS:
                self.coverage[entry.name] = "unvollständig"
        else:
            # tarfile silently ends iteration after an invalid subsequent header.
            stream = archive.fileobj
            if isinstance(stream, _TarStream):
                block = stream.last
            else:
                stream.seek(archive.offset)
                block = stream.read(512)
            if any(block):
                self.coverage["tar_mitglieder"] = "unvollständig (TAR)"
        if torch and not pickle_found:
            self.coverage["pickle"] = "unvollständig"
        self.coverage["tar_mitglieder"] = "vollständig"


def scan_pickle_or_pytorch(
    reader: SafeFileReader,
    label: str,
    *,
    mode: str = "standard",
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Inspect PyTorch ZIP, raw Pickle, Joblib or NumPy .npy/.npz statically."""
    res: Dict[str, Any] = {
        "datei": label,
        "format": "PyTorch/Pickle",
        "groesse": reader.size,
        "gelesene_bytes": 0,
        "befunde": [],
        "hinweise": [],
        "status": "OK",
        "schweregrad": "OK",
        "risiko_score": 0,
        "regeln": [],
    }
    findings: List[RuleFinding] = []
    coverage = Coverage()
    unclear_reason: Optional[str] = None

    head = reader.read_at(0, 64)
    if progress_cb:
        progress_cb(L("Scanning Pickle/PyTorch container", "Pickle/PyTorch-Container prüfen"))

    # A literal ZIP end marker in a Pickle is not enough to select the ZIP reader.
    is_zip = head.startswith(b"PK\x03\x04")
    if not is_zip and label.lower().endswith((".pt", ".bin", ".ckpt", ".pth", ".npz")):
        tail = reader.read_at(max(0, reader.size - 65557), 65557)
        if b"PK\x05\x06" in tail:
            try:
                with _open_zip(_ArchiveView(reader)) as probe:
                    is_zip = bool(probe.infolist())
            except (zipfile.BadZipFile, EOFError, ValueError, NotImplementedError):
                pass
    if is_zip:
        res["format"] = "PyTorch-ZIP" if not label.lower().endswith(".npz") else "NumPy-NPZ"
        try:
            with _open_zip(_ArchiveView(reader)) as zf:
                infos = zf.infolist()
                start = min((entry.header_offset for entry in infos), default=0)
                if start > 0:
                    findings.append(_risk("FMT-001", "zip", L("Data before ZIP entries", "Daten vor den ZIP-Einträgen"), fmt_bytes(start)))
                    prefix = reader.read_at(0, min(start, MAX_PICKLE_BYTES))
                    pf, status, _ = analyze_pickle_bytes(prefix, "zip:prefix")
                    findings.extend(pf)
                    coverage["pickle:prefix"] = status if start == len(prefix) else "unvollständig (Budget)"
                _ArchiveScan(coverage, findings).zip(zf, kind="npz" if res["format"] == "NumPy-NPZ" else "torch")
        except (zipfile.BadZipFile, EOFError, zlib.error) as exc:
            unclear_reason = L(f"Corrupt ZIP archive: {exc}", f"Beschädigtes ZIP-Archiv: {exc}")
            coverage["zip"] = "fehlerhaft"
    # 2. NumPy .npy (check for object dtype embedding pickle!)
    elif head.startswith(b"\x93NUMPY"):
        res["format"] = "NumPy-NPY"
        reader.seek(0)
        nf, ncov, _ = _read_npy(reader, reader.size, "npy", 8 << 20)
        findings.extend(nf)
        coverage["npy"] = ncov
    # 3. Compressed joblib / pickle (gzip, bz2, xz, zlib)
    elif head.startswith((b"\x1f\x8b", b"BZh", b"\xfd7zXZ\x00")) or (
            len(head) >= 2 and head[0] & 15 == 8 and head[0] <= 0x78
            and int.from_bytes(head[:2], "big") % 31 == 0):
        res["format"] = "Komprimiertes Pickle/Joblib"
        raw_comp = reader.read_at(0, min(reader.size, 16 << 20))
        decomp: Optional[bytes] = None
        try:
            if head.startswith(b"\x1f\x8b"):
                with gzip.GzipFile(fileobj=io.BytesIO(raw_comp)) as gz:
                    decomp = gz.read(MAX_PICKLE_BYTES)
            elif head.startswith(b"BZh"):
                # Concatenated streams share one output budget. Preserve a readable prefix.
                pending = raw_comp
                parts = []
                remaining = MAX_PICKLE_BYTES
                for _ in range(128):
                    reader._check_budget()
                    decoder = bz2.BZ2Decompressor()
                    try:
                        part = decoder.decompress(pending, max_length=remaining)
                    except OSError:
                        coverage["dekompression"] = "fehlerhaft"
                        break
                    parts.append(part)
                    remaining -= len(part)
                    pending = decoder.unused_data
                    if not decoder.eof or not pending or not remaining:
                        break
                if not decoder.eof or pending:
                    coverage["dekompression"] = "unvollständig"
                decomp = b"".join(parts)
            else:
                if head.startswith(b"\xfd7zXZ\x00"):
                    decoder = lzma.LZMADecompressor(memlimit=64 << 20)
                else:
                    decoder = zlib.decompressobj()
                decomp = decoder.decompress(raw_comp, max_length=MAX_PICKLE_BYTES)
                if not decoder.eof or decoder.unused_data:
                    coverage["dekompression"] = "unvollständig"
            if len(raw_comp) < reader.size or not decomp or len(decomp) >= MAX_PICKLE_BYTES:
                coverage["dekompression"] = "unvollständig (Budget)"
        except Exception as exc:
            unclear_reason = L(f"Compressed stream unreadable: {exc}", f"Komprimierter Stream nicht vollständig lesbar: {exc}")
            coverage["dekompression"] = "fehlerhaft"
        if decomp:
            pf, pcov, _ = analyze_pickle_bytes(decomp, region="compressed_pickle")
            findings.extend(pf)
            coverage["pickle"] = pcov
    # 4. Legacy PyTorch TAR. A TAR header can also be a valid pickle, so check both readings.
    elif _is_tar(reader.read_at(0, 512)):
        res["format"] = "PyTorch-TAR"
        findings.extend(analyze_pickle_bytes(reader.read_at(0, min(reader.size, 1 << 20)), region="raw_pickle")[0])
        try:
            with tarfile.open(fileobj=_ArchiveView(reader), mode="r:") as tf:
                _ArchiveScan(coverage, findings).tar(tf, torch=True)
        except (tarfile.TarError, OSError) as exc:
            unclear_reason = L(f"Unreadable TAR archive: {exc}", f"TAR nicht lesbar: {exc}")
            coverage["tar"] = "fehlerhaft"
    # 5. Raw Pickle stream (binary protocol 2-5 or ASCII protocol 0-1)
    else:
        res["format"] = "Pickle"
        budget = MAX_PICKLE_BYTES
        if reader.byte_budget is not None:
            budget = min(budget, reader.byte_budget - reader.bytes_read)
        pdata = reader.read_at(0, min(reader.size, budget))
        pf, pcov, ops = analyze_pickle_bytes(pdata, region="raw_pickle")
        findings.extend(pf)
        coverage["pickle"] = pcov if len(pdata) == reader.size or pcov == "Stichprobe" else "unvollständig (Budget)"
        if ops == 0:
            unclear_reason = L("No valid Pickle opcode stream found", "Kein gültiger Pickle-Opcode-Stream erkannt")

    res["gelesene_bytes"] = reader.bytes_read
    return _finalize_artifact_result(res, findings, coverage, unclear_reason=unclear_reason)


def _read_npy(stream: Any, size: int, region: str, budget: int,
              headers: Optional[Dict[bytes, Tuple[bool, int]]] = None) -> Tuple[List[RuleFinding], str, int]:
    """Read the header only for numeric arrays. Inspect object data statically."""
    cap = min(size, budget, MAX_ARCHIVE_MEMBER_BYTES)
    if cap <= 0:
        return [], "unvollständig (Budget)", 0
    prefix = stream.read(min(cap, 12))
    if len(prefix) < 12 or not prefix.startswith(b"\x93NUMPY") or prefix[6] not in (1, 2, 3):
        return [], "unvollständig (NPY)", len(prefix)
    offset = 10 if prefix[6] == 1 else 12
    end = offset + int.from_bytes(prefix[8:offset], "little")
    if end < 12 or end > min(cap, 1 << 20):
        return [], "unvollständig (NPY)", len(prefix)
    data = prefix + stream.read(end - 12)
    if len(data) != end or b"descr" not in data:
        return [], "unvollständig (NPY)", len(data)
    try:
        # Keep the literal grammar and AST size bounded. Field names are not dtypes.
        header = data[offset:].rstrip()
        if len(header) > 65536 or header.count(b",") > 8192:
            raise ValueError("NPY header budget")
        # Cache the layout, but always check the current member's size and body.
        layout = headers.get(data) if headers is not None and end <= 512 else None
        if layout is None:
            text = header.decode("utf-8" if prefix[6] == 3 else "latin1")
            if prefix[6] < 3:
                text = re.sub(r"(?<=[(\s,]\d)L\b|(?<=\d\d)L\b", "", text)  # Python 2 wrote shapes such as (2L,).
            fields = ast.literal_eval(text)
            if not isinstance(fields, dict) or "descr" not in fields:
                raise ValueError("NPY header")
            objects, width = _npy_dtype(fields["descr"])
            valid = isinstance(fields.get("fortran_order"), bool) and isinstance(fields.get("shape"), tuple)
            count = _npy_count(fields["shape"]) if valid else -1
            layout = objects, width * count if valid else -1
            if headers is not None and end <= 512 and len(headers) < 128:
                headers[data] = layout
        objects, expected = layout
    except (SyntaxError, ValueError, TypeError, RecursionError):
        return [], "unvollständig (NPY)", len(data)
    if objects:
        body = stream.read(min(cap - end, MAX_PICKLE_BYTES))
        pf, pcov, _ = analyze_pickle_bytes(body, region=f"{region}:object_pickle")
        if expected < 0 or not body or end + len(body) != size:
            pcov = "unvollständig (Budget)"
        if not pf:
            pf.append(RuleFinding(
                id="PKL-003",
                titel=L("NumPy object array (requires allow_pickle)", "NumPy-Objekt-Array (allow_pickle erforderlich)"),
                kategorie="pickle",
                schweregrad="HINWEIS",
                score=22,
                konfidenz="hoch",
                region=region,
                beleg=L("NumPy dtype='O' embeds Pickle (no known dangerous callables found)", "NumPy-Header nutzt dtype='O' (eingebettetes Pickle), keine bekannten Gefahrensymbole erkannt"),
                bedeutung=L("Object-dtype NumPy arrays run Pickle deserialization when loaded with allow_pickle=True.", "NumPy-Dateien mit Objekt-Typ führen beim Laden mit allow_pickle=True Pickle-Deserialisierung aus."),
                aktion=L("Load only from a trusted source.", "Nur aus vertrauenswürdiger Quelle laden."),
            ))
        return pf, pcov, end + len(body)
    if expected < 0 or size - end < expected:
        return [], "unvollständig (NPY)", end
    return [], "vollständig (numerisches Array)", end


def _npy_count(shape: tuple) -> int:
    count = 1
    for axis in shape:
        if type(axis) is not int or not 0 <= axis < 1 << 64:
            raise ValueError("NPY shape")
        count = min(count * axis, 1 << 64)
    return count


def _npy_dtype(descr: Any) -> Tuple[bool, int]:
    """Return object presence and fixed item width for NumPy's on-disk descriptors."""
    if isinstance(descr, str):
        if re.search(r"(?:^|[<>=|,\s)\d])(?:O[0-9]*|object_?)(?:,|$)", descr):
            return True, 0
        match = re.fullmatch(r"[|<>=]?([biufcSUVmM])(\d{1,20})(?:\[[^\]]+\])?", descr)
        if not match:
            raise ValueError("NPY dtype")
        kind, width = match.groups()
        size = int(width)
        widths = {"b": (1,), "i": (1, 2, 4, 8), "u": (1, 2, 4, 8), "f": (2, 4, 8, 12, 16),
                  "c": (8, 16, 24, 32), "m": (8,), "M": (8,)}
        if kind in widths and size not in widths[kind]:
            raise ValueError("NPY item size")
        return False, size * (4 if kind == "U" else 1)
    if isinstance(descr, list):
        objects = False
        width = 0
        for part in descr:
            if not isinstance(part, tuple) or len(part) not in (2, 3):
                raise ValueError("NPY field")
            obj, item = _npy_dtype(part[1])
            objects |= obj
            shape = part[2] if len(part) == 3 else ()
            width += item * _npy_count(shape if isinstance(shape, tuple) else (shape,))
        return objects, min(width, 1 << 64)
    raise ValueError("NPY dtype")


# --- Pure-Python Bounded ONNX Protobuf Wire Parser (CVE-2024-27318 / CVE-2025-51480 / CVE-2026-27489) ---

def _pb_read_varint(buf: bytes, pos: int, end: int) -> Tuple[int, int]:
    val = 0
    shift = 0
    for _ in range(10):
        if pos >= end:
            raise EOFError(L("Unexpected end of Protobuf integer", "Unerwartetes Ende im Protobuf-Varint"))
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7
    raise ValueError(L("Protobuf integer exceeds 10 bytes", "Protobuf-Varint überschreitet 10 Bytes"))


def _pb_iter_fields(buf: bytes, start: int, end: int, max_fields: int = 200_000) -> Iterable[Tuple[int, int, Any]]:
    pos = start
    count = 0
    while pos < end:
        count += 1
        if count > max_fields:
            raise ScanLimitError(L("Protobuf field limit exceeded", "Protobuf-Feldlimit überschritten"))
        tag, pos = _pb_read_varint(buf, pos, end)
        field_num = tag >> 3
        wire_type = tag & 7
        if field_num == 0:
            raise ValueError(L("Invalid Protobuf field number 0", "Ungültige Protobuf-Feldnummer 0"))
        if wire_type == 0:
            val, pos = _pb_read_varint(buf, pos, end)
            yield field_num, 0, val
        elif wire_type == 1:
            if pos + 8 > end:
                raise EOFError(L("Unexpected end of 64-bit field", "Unerwartetes Ende in 64-Bit-Feld"))
            yield field_num, 1, buf[pos:pos + 8]
            pos += 8
        elif wire_type == 2:
            length, pos = _pb_read_varint(buf, pos, end)
            if pos + length > end:
                raise EOFError(L("Unexpected end of length-delimited field", "Unerwartetes Ende in längenbegrenztem Feld"))
            yield field_num, 2, (pos, pos + length)
            pos += length
        elif wire_type == 5:
            if pos + 4 > end:
                raise EOFError(L("Unexpected end of 32-bit field", "Unerwartetes Ende in 32-Bit-Feld"))
            yield field_num, 5, buf[pos:pos + 4]
            pos += 4
        else:
            raise ValueError(L(f"Unsupported Protobuf wire type {wire_type}", f"Nicht unterstützter Protobuf-Wire-Typ {wire_type}"))


def _check_onnx_external_location(loc: str, base_dir: str, tensor_name: str, findings: List[RuleFinding]) -> None:
    """Detect path traversal, absolute paths, UNC, URLs or escaping symlinks in ONNX external_data."""
    norm_loc = loc.replace("\\", "/")
    is_abs = os.path.isabs(loc) or bool(re.match(r"^[A-Za-z]:[/\\]", loc)) or loc.startswith("\\\\")
    has_trav = ".." in norm_loc.split("/")
    is_url = "://" in loc
    if "\x00" in loc or is_abs or has_trav or is_url:
        findings.append(RuleFinding(
            id="REF-001",
            titel=L("ONNX external-data path traversal", "ONNX External-Data Path-Traversal erkannt"),
            kategorie="pfad_traversal",
            schweregrad="KRITISCH" if (has_trav or is_abs) else "AUFFÄLLIG",
            score=86 if (has_trav or is_abs) else 72,
            konfidenz="hoch",
            region=f"onnx.tensor:{escape_terminal(tensor_name, 48)}",
            beleg=f"external_data.location = {escape_terminal(loc, 120)}",
            bedeutung=L("ONNX model references a file outside the model folder (CVE-2024-27318 / CVE-2025-51480 / CVE-2026-27489).", "Die ONNX-Datei verweist auf eine Datei außerhalb des Modellordners (CVE-2024-27318 / CVE-2025-51480 / CVE-2026-27489)."),
            aktion=L("Do not load or save this ONNX model. Isolate the file.", "ONNX-Modell nicht laden oder speichern. Datei isolieren."),
        ))
        return
    if base_dir:
        cand = os.path.join(base_dir, loc)
        try:
            real_base = os.path.realpath(base_dir)
            if os.path.isfile(cand) and os.lstat(cand).st_nlink > 1:
                findings.append(_risk("REF-001", "onnx", L("External file has multiple hard links", "Externe Datei hat mehrere feste Verknüpfungen"), loc))
            if not (os.path.islink(cand) and _resolve_hf_snapshot_link(cand)):
                real_t = os.path.realpath(cand)
                if not (real_t == real_base or real_t.startswith(real_base + os.sep)):
                    findings.append(RuleFinding(
                        id="REF-001",
                        titel=L("ONNX external-data symlink escapes model folder", "ONNX External-Data verweist über Symlink aus Modellordner heraus"),
                        kategorie="pfad_traversal",
                        schweregrad="KRITISCH",
                        score=86,
                        konfidenz="hoch",
                        region=f"onnx.tensor:{escape_terminal(tensor_name, 48)}",
                        beleg=L(f"Symlink {escape_terminal(loc, 80)} points outside {escape_terminal(base_dir, 80)}", f"Symlink {escape_terminal(loc, 80)} zeigt außerhalb von {escape_terminal(base_dir, 80)}"),
                        bedeutung=L("Symlink escape when loading external tensor weights (CVE-2026-27489).", "Symlink-Ausbruch beim Laden externer Tensor-Gewichte (CVE-2026-27489)."),
                        aktion=L("Do not load this model and inspect the symlink.", "Modell nicht laden und Symlink prüfen."),
                    ))
        except (OSError, ValueError):
            findings.append(RuleFinding(
                "COV-001", L("Cannot inspect external path", "Externer Pfad nicht prüfbar"),
                "pfad", "HINWEIS", 20, "hoch", escape_terminal(loc, 100),
                L("Path check incomplete.", "Pfadprüfung unvollständig."),
                L("Verify the referenced file.", "Referenzierte Datei prüfen."), "onnx.external_data"))


def _inspect_onnx_tensor_proto(buf: bytes, start: int, end: int, base_dir: str, findings: List[RuleFinding]) -> None:
    tname = ""
    data_location = 0
    ext_entries: List[Tuple[str, str]] = []
    for fnum, wtype, val in _pb_iter_fields(buf, start, end, max_fields=2048):
        if fnum == 8 and wtype == 2:  # TensorProto.name
            a, b = val
            tname = buf[a:b].decode("utf-8", errors="replace")
        elif fnum == 14 and wtype == 0:  # TensorProto.data_location (1 == EXTERNAL)
            data_location = int(val)
        elif fnum == 13 and wtype == 2:  # TensorProto.external_data (StringStringEntryProto)
            a, b = val
            ek, ev = "", ""
            for sf, sw, sv in _pb_iter_fields(buf, a, b, max_fields=16):
                if sf == 1 and sw == 2:
                    ek = buf[sv[0]:sv[1]].decode("utf-8", errors="replace")
                elif sf == 2 and sw == 2:
                    ev = buf[sv[0]:sv[1]].decode("utf-8", errors="replace")
            ext_entries.append((ek, ev))
    if data_location == 1 or ext_entries:
        for ek, ev in ext_entries:
            if ek == "location" and ev:
                _check_onnx_external_location(ev, base_dir, tname or "<tensor>", findings)


def _inspect_onnx_graph_proto(buf: bytes, start: int, end: int, base_dir: str, findings: List[RuleFinding], depth: int = 0, function: bool = False) -> None:
    _onnx_graph_fields(_pb_iter_fields, _inspect_onnx_tensor_proto, buf, start, end, base_dir, findings, depth, function)


def _onnx_graph_fields(fields: Callable[..., Iterable[Any]], tensor: Callable[..., None], source: Any,
                       start: int, end: int, base_dir: str, findings: List[RuleFinding],
                       depth: int, function: bool) -> None:
    """Share the ONNX field numbers and recursion limits between both readers."""
    if depth > 16:
        raise ScanLimitError("ONNX depth")

    def sparse(span: Tuple[int, int]) -> None:
        for key, wire, value in fields(source, *span, max_fields=32):
            if key in (1, 2) and wire == 2:
                tensor(source, *value, base_dir, findings)

    def attribute(span: Tuple[int, int]) -> None:
        for key, wire, value in fields(source, *span, max_fields=32):
            if wire != 2:
                continue
            if key in (5, 10):
                tensor(source, *value, base_dir, findings)
            elif key in (22, 23):
                sparse(value)
            elif key in (6, 11):
                _onnx_graph_fields(fields, tensor, source, *value, base_dir, findings, depth + 1, False)

    for key, wire, value in fields(source, start, end):
        if wire != 2:
            continue
        if key == (7 if function else 1):
            for nk, nw, nv in fields(source, *value, max_fields=128):
                if nk == 5 and nw == 2:
                    attribute(nv)
        elif function and key == 11:
            attribute(value)  # FunctionProto.attribute_proto
        elif not function and key == 5:
            tensor(source, *value, base_dir, findings)
        elif not function and key == 15:
            sparse(value)


def _pb_stream_varint(reader: SafeFileReader, pos: int, end: int) -> Tuple[int, int]:
    """Read a Protobuf varint directly from file via tiny bounded reads."""
    chunk = reader.read_at(pos, min(10, max(0, end - pos)))
    val = 0
    shift = 0
    for idx, b in enumerate(chunk):
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos + idx + 1
        shift += 7
    if len(chunk) < 10:
        raise EOFError(L("Unexpected end of Protobuf integer", "Unerwartetes Ende im Protobuf-Varint"))
    raise ValueError(L("Protobuf integer exceeds 10 bytes", "Protobuf-Varint überschreitet 10 Bytes"))


def _pb_stream_iter_fields(
    reader: SafeFileReader, start: int, end: int, max_fields: int = 200_000
) -> Iterable[Tuple[int, int, Any]]:
    """Iterate Protobuf wire fields by seeking past large payloads without reading weights."""
    pos = start
    count = 0
    while pos < end:
        count += 1
        if count > max_fields:
            raise ScanLimitError(L("Protobuf field limit exceeded", "Protobuf-Feldlimit überschritten"))
        tag, pos = _pb_stream_varint(reader, pos, end)
        field_num = tag >> 3
        wire_type = tag & 7
        if field_num == 0:
            raise ValueError(L("Invalid Protobuf field number 0", "Ungültige Protobuf-Feldnummer 0"))
        if wire_type == 0:
            val, pos = _pb_stream_varint(reader, pos, end)
            yield field_num, 0, val
        elif wire_type == 1:
            if pos + 8 > end:
                raise EOFError(L("Unexpected end of 64-bit field", "Unerwartetes Ende in 64-Bit-Feld"))
            yield field_num, 1, None
            pos += 8
        elif wire_type == 2:
            length, pos = _pb_stream_varint(reader, pos, end)
            if pos + length > end:
                raise EOFError(L("Unexpected end of length-delimited field", "Unerwartetes Ende in längenbegrenztem Feld"))
            yield field_num, 2, (pos, pos + length)
            pos += length
        elif wire_type == 5:
            if pos + 4 > end:
                raise EOFError(L("Unexpected end of 32-bit field", "Unerwartetes Ende in 32-Bit-Feld"))
            yield field_num, 5, None
            pos += 4
        else:
            raise ValueError(L(f"Unsupported Protobuf wire type {wire_type}", f"Nicht unterstützter Protobuf-Wire-Typ {wire_type}"))


def _inspect_onnx_tensor_stream(
    reader: SafeFileReader, start: int, end: int, base_dir: str, findings: List[RuleFinding]
) -> None:
    tname = ""
    data_location = 0
    ext_entries: List[Tuple[str, str]] = []
    for fnum, wtype, val in _pb_stream_iter_fields(reader, start, end, max_fields=2048):
        if fnum == 8 and wtype == 2:  # TensorProto.name
            a, b = val
            if b - a <= 4096:
                tname = reader.read_at(a, b - a).decode("utf-8", errors="replace")
            else:
                raise ScanLimitError("ONNX tensor name")
        elif fnum == 14 and wtype == 0:  # TensorProto.data_location
            data_location = int(val)
        elif fnum == 13 and wtype == 2:  # TensorProto.external_data
            a, b = val
            if b - a <= 16384:
                ebuf = reader.read_at(a, b - a)
                ek, ev = "", ""
                for sf, sw, sv in _pb_iter_fields(ebuf, 0, len(ebuf), max_fields=16):
                    if sf == 1 and sw == 2:
                        ek = ebuf[sv[0]:sv[1]].decode("utf-8", errors="replace")
                    elif sf == 2 and sw == 2:
                        ev = ebuf[sv[0]:sv[1]].decode("utf-8", errors="replace")
                ext_entries.append((ek, ev))
            else:
                raise ScanLimitError("ONNX external_data")
        # Large weight fields (raw_data=9, float_data=4, etc.) are skipped automatically via offset jump!
    if data_location == 1 or ext_entries:
        for ek, ev in ext_entries:
            if ek == "location" and ev:
                _check_onnx_external_location(ev, base_dir, tname or "<tensor>", findings)


def _inspect_onnx_graph_stream(
    reader: SafeFileReader, start: int, end: int, base_dir: str, findings: List[RuleFinding], depth: int = 0, function: bool = False
) -> None:
    _onnx_graph_fields(_pb_stream_iter_fields, _inspect_onnx_tensor_stream, reader, start, end, base_dir, findings, depth, function)


def _onnx_training(fields: Callable[..., Iterable[Any]], graph: Callable[..., None], source: Any,
                   span: Tuple[int, int], base_dir: str, findings: List[RuleFinding]) -> None:
    graphs = []
    for key, wire, value in fields(source, *span):
        if wire == 2 and key in (1, 2):  # initialization, algorithm
            if len(graphs) >= 16:
                raise ScanLimitError("ONNX training graphs")
            graphs.append(value)
        elif wire == 2 and key == 7:
            # Preserve inspection of nonstandard function nodes previously found here.
            graph(source, *span, base_dir, findings, function=True)
            break
    for value in graphs:
        graph(source, *value, base_dir, findings)


def scan_onnx(
    reader: SafeFileReader,
    label: str,
    *,
    mode: str = "standard",
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Parse ONNX Protobuf wire format statically (zero onnx/protobuf dependencies)."""
    res: Dict[str, Any] = {
        "datei": label,
        "format": "ONNX",
        "groesse": reader.size,
        "gelesene_bytes": 0,
        "befunde": [],
        "hinweise": [],
        "status": "OK",
        "schweregrad": "OK",
        "risiko_score": 0,
        "regeln": [],
    }
    findings: List[RuleFinding] = []
    coverage = Coverage()
    unclear_reason: Optional[str] = None

    if progress_cb:
        progress_cb(L("Inspecting ONNX protobuf", "ONNX-Protobuf prüfen"))

    # Fast in-memory parse for small models (<=16 MB), streaming offset-skip parser for large ONNX files!
    base_dir = os.path.dirname(os.path.abspath(label if os.path.isabs(label) else reader.path))
    ir_version: Optional[int] = None
    custom_domains: List[str] = []
    graph_seen = False

    if reader.size <= (16 << 20):
        buf = reader.read_at(0, reader.size)
        try:
            for fnum, wtype, val in _pb_iter_fields(buf, 0, len(buf)):
                if fnum == 1 and wtype == 0:  # ModelProto.ir_version
                    ir_version = int(val)
                elif fnum == 7 and wtype == 2:  # ModelProto.graph
                    graph_seen = True
                    _inspect_onnx_graph_proto(buf, val[0], val[1], base_dir, findings)
                elif fnum == 20 and wtype == 2:
                    _onnx_training(_pb_iter_fields, _inspect_onnx_graph_proto, buf, val, base_dir, findings)
                elif fnum == 25 and wtype == 2:
                    _inspect_onnx_graph_proto(buf, *val, base_dir, findings, function=True)
                elif fnum == 8 and wtype == 2:  # ModelProto.opset_import
                    for of, ow, ov in _pb_iter_fields(buf, val[0], val[1], max_fields=16):
                        if of == 1 and ow == 2:
                            dom = buf[ov[0]:ov[1]].decode("utf-8", errors="replace")
                            if dom and dom not in ("", "ai.onnx", "ai.onnx.ml", "ai.onnx.training", "com.microsoft"):
                                custom_domains.append(dom)
            coverage["onnx_protobuf"] = "vollständig"
        except (ValueError, EOFError, ScanLimitError) as exc:
            coverage["onnx_protobuf"] = "fehlerhaft"
            unclear_reason = L(f"ONNX protobuf unreadable: {exc}", f"ONNX-Protobuf nicht vollständig lesbar: {exc}")
    else:
        try:
            for fnum, wtype, val in _pb_stream_iter_fields(reader, 0, reader.size):
                if fnum == 1 and wtype == 0:
                    ir_version = int(val)
                elif fnum == 7 and wtype == 2:
                    graph_seen = True
                    _inspect_onnx_graph_stream(reader, val[0], val[1], base_dir, findings)
                elif fnum == 20 and wtype == 2:
                    _onnx_training(_pb_stream_iter_fields, _inspect_onnx_graph_stream, reader, val, base_dir, findings)
                elif fnum == 25 and wtype == 2:
                    _inspect_onnx_graph_stream(reader, *val, base_dir, findings, function=True)
                elif fnum == 8 and wtype == 2:
                    a, b = val
                    if b - a <= 4096:
                        obuf = reader.read_at(a, b - a)
                        for of, ow, ov in _pb_iter_fields(obuf, 0, len(obuf), max_fields=16):
                            if of == 1 and ow == 2:
                                dom = obuf[ov[0]:ov[1]].decode("utf-8", errors="replace")
                                if dom and dom not in ("", "ai.onnx", "ai.onnx.ml", "ai.onnx.training", "com.microsoft"):
                                    custom_domains.append(dom)
                    else:
                        raise ScanLimitError("ONNX opset")
            coverage["onnx_protobuf"] = "vollständig (Streaming)"
        except (ValueError, EOFError, ScanLimitError) as exc:
            coverage["onnx_protobuf"] = "fehlerhaft"
            unclear_reason = L(f"ONNX protobuf unreadable: {exc}", f"ONNX-Protobuf nicht vollständig lesbar: {exc}")

    if ir_version is not None:
        res["onnx_ir_version"] = ir_version
    if not graph_seen and unclear_reason is None:
        coverage["onnx_protobuf"] = "fehlerhaft"
        unclear_reason = L("No ONNX GraphProto found", "Kein ONNX-GraphProto gefunden")
    if custom_domains:
        findings.append(RuleFinding(
            id="REPO-001",
            titel=L("Custom ONNX operator domain", "Benutzerdefinierte ONNX-Operator-Domain"),
            kategorie="onnx",
            schweregrad="HINWEIS",
            score=22,
            konfidenz="hoch",
            region="onnx.opset_import",
            beleg=f"Custom-Domains: {', '.join(escape_terminal(d, 48) for d in sorted(set(custom_domains))[:5])}",
            bedeutung=L("Custom operations need external software.", "Benutzerdefinierte Operatoren erfordern externe Laufzeit-Plugins."),
            aktion=L("Verify that the custom domain belongs to your expected framework.", "Prüfen, ob die Domain vom erwarteten Framework stammt."),
        ))

    res["gelesene_bytes"] = reader.bytes_read
    return _finalize_artifact_result(res, findings, coverage, unclear_reason=unclear_reason)


# --- Keras (.keras ZIP) & HDF5 (.h5/.hdf5) Scanner ---

def _risk(rule: str, region: str, title: str, evidence: str) -> RuleFinding:
    category = {"REPO": "code", "KER": "keras", "REF": "pfad_traversal", "BIN": "binär"}.get(rule.split("-")[0], "struktur")
    return RuleFinding(rule, title, category, "AUFFÄLLIG", 70, "mittel",
                       escape_terminal(evidence, 160), title,
                       L("Check the source before opening this file.", "Vor dem Öffnen die Herkunft prüfen."), region)


def _walk_keras_config(obj: Any, path: str, findings: List[RuleFinding], depth: int = 0) -> None:
    if depth > 48 or (isinstance(obj, list) and len(obj) > 5000):
        raise ScanLimitError("Keras config")
    if isinstance(obj, dict):
        cls = obj.get("class_name")
        mod = obj.get("module")
        reg = obj.get("registered_name")
        cfg = obj.get("config")
        if (cls in ("TFSMLayer", "get_file", "load_model") or
                (cls == "function" and isinstance(cfg, str) and cfg.split(".")[-1] in ("get_file", "load_model", "load_op_library", "TFSMLayer", "deserialize_keras_object")) or
                (cls in ("StringLookup", "IntegerLookup", "IndexLookup", "TextVectorization") and isinstance(cfg, dict)
                 and isinstance(cfg.get("vocabulary"), str))):
            findings.append(_risk("KER-001", path, L("Keras layer can open another file", "Keras-Baustein kann weitere Dateien öffnen"), str(cls)))

        if cls in ("Lambda", "__lambda__"):
            has_bytecode = False
            func_info = ""
            if isinstance(cfg, dict):
                fn = cfg.get("function")
                if isinstance(fn, dict) and fn.get("class_name") == "__lambda__":
                    has_bytecode = True
                    func_info = L("embedded Python bytecode (__lambda__)", "eingebetteter Python-Bytecode (__lambda__)")
                elif isinstance(fn, list) and fn and isinstance(fn[0], str) and len(fn[0]) > 16:
                    has_bytecode = True
                    func_info = "serialisierte Lambda-Funktion (Base64/Marshal)"
                elif fn is not None:
                    func_info = escape_terminal(str(fn), 80)
            findings.append(RuleFinding(
                id="KER-001",
                titel=L("Keras Lambda layer with executable body", "Keras Lambda-Layer mit ausführbarem Funktionskörper") if has_bytecode else L("Keras Lambda layer detected", "Keras Lambda-Layer erkannt"),
                kategorie="keras",
                schweregrad="KRITISCH" if has_bytecode else "AUFFÄLLIG",
                score=92 if has_bytecode else 72,
                konfidenz="hoch",
                region=path,
                beleg=f"class_name={cls}; {func_info or 'benutzerdefinierte Funktion'}",
                bedeutung=L("Keras Lambda layers can execute arbitrary Python code on load (CVE-2024-3660 / CVE-2026-12481).", "Keras Lambda-Layer können beim Laden beliebigen Python-Code ausführen (CVE-2024-3660 / CVE-2026-12481)."),
                aktion=L("Never load without safe_mode=True and inspect config.json first.", "Modell nicht ohne safe_mode=True laden und config.json manuell prüfen."),
            ))

        # Older Keras serializers use builtins.function for standard losses.
        builtin_loss = (mod == "builtins" and cls == "function" and reg in (None, "function") and
                        cfg in ("mean_squared_error", "mean_absolute_error", "mean_absolute_percentage_error",
                                "mean_squared_logarithmic_error", "binary_crossentropy", "categorical_crossentropy",
                                "sparse_categorical_crossentropy", "mse", "mae"))
        if isinstance(mod, str) and not builtin_loss:
            root_m = mod.split(".", 1)[0]
            if root_m in _PICKLE_CRITICAL_MODULES or root_m in _PICKLE_HIGH_MODULES or mod == "builtins":
                findings.append(RuleFinding(
                    id="KER-001",
                    titel=L(f"Dangerous module reference in Keras config ({mod})", f"Gefährliche Modulreferenz in Keras-Konfiguration ({mod})"),
                    kategorie="keras",
                    schweregrad="KRITISCH",
                    score=94,
                    konfidenz="hoch",
                    region=path,
                    beleg=f"module={escape_terminal(mod, 60)}, class_name={escape_terminal(str(cls), 40)}, config={escape_terminal(str(cfg), 60)}",
                    bedeutung=L("Keras can call system functions when opening the model.", "Keras kann beim Deserialisieren beliebige Standardbibliotheksfunktionen wie os.system aufrufen."),
                    aktion=L("Do NOT load this Keras file and isolate it immediately.", "Keras-Datei NICHT laden und sofort isolieren."),
                ))

        if not builtin_loss and isinstance(reg, str) and reg and not reg.startswith(("keras>", "keras.")):
            findings.append(RuleFinding(
                id="REPO-001",
                titel=L("Custom registered Keras object", "Benutzerdefiniertes registriertes Keras-Objekt"),
                kategorie="keras",
                schweregrad="HINWEIS",
                score=26,
                konfidenz="mittel",
                region=path,
                beleg=f"registered_name={escape_terminal(reg, 80)}",
                bedeutung=L("Loading requires custom code.", "Erfordert benutzerdefinierten Code beim Laden."),
                aktion=L("Verify model origin.", "Quelle des Modells prüfen."),
            ))

        for k, v in obj.items():
            _walk_keras_config(v, f"{path}.{k}" if path else k, findings, depth + 1)
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            _walk_keras_config(item, f"{path}[{i}]", findings, depth + 1)


def scan_keras_zip(
    reader: SafeFileReader,
    label: str,
    *,
    mode: str = "standard",
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Inspect Keras v3 .keras ZIP archive statically without loading/deserializing."""
    res: Dict[str, Any] = {
        "datei": label,
        "format": "Keras (.keras)",
        "groesse": reader.size,
        "gelesene_bytes": 0,
        "befunde": [],
        "hinweise": [],
        "status": "OK",
        "schweregrad": "OK",
        "risiko_score": 0,
        "regeln": [],
    }
    findings: List[RuleFinding] = []
    coverage = Coverage()
    unclear_reason: Optional[str] = None

    if progress_cb:
        progress_cb(L("Inspecting Keras config.json", "Keras-ZIP config.json prüfen"))
    try:
        with _open_zip(_ArchiveView(reader)) as zf:
            _ArchiveScan(coverage, findings).zip(zf, kind="keras")
    except (zipfile.BadZipFile, ValueError, EOFError, zlib.error) as exc:
        unclear_reason = L(f"Invalid Keras archive: {exc}", f"Ungültiges Keras-Archiv: {exc}")
        coverage["keras_zip"] = "fehlerhaft"

    res["gelesene_bytes"] = reader.bytes_read
    return _finalize_artifact_result(res, findings, coverage, unclear_reason=unclear_reason)


def scan_hdf5(
    reader: SafeFileReader,
    label: str,
    *,
    mode: str = "standard",
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Validate HDF5 superblock signature and userblock; transparently declare model_config boundary."""
    res: Dict[str, Any] = {
        "datei": label,
        "format": "HDF5/Keras (.h5)",
        "groesse": reader.size,
        "gelesene_bytes": 0,
        "befunde": [],
        "hinweise": [],
        "status": "OK",
        "schweregrad": "OK",
        "risiko_score": 0,
        "regeln": [],
    }
    findings: List[RuleFinding] = []
    coverage = Coverage()
    unclear_reason: Optional[str] = None

    if progress_cb:
        progress_cb(L("Checking HDF5 superblock & userblock", "HDF5-Superblock und Userblock prüfen"))
    hdf5_magic = b"\x89HDF\r\n\x1a\n"
    found_off: Optional[int] = None
    off = 0
    while off <= min(reader.size - 8, 1 << 20):
        if reader.read_at(off, 8) == hdf5_magic:
            found_off = off
            break
        off = 512 if off == 0 else off * 2

    if found_off is None:
        unclear_reason = L("No valid HDF5 superblock signature found", "Keine gültige HDF5-Superblock-Signatur gefunden")
        coverage["hdf5_superblock"] = "fehlerhaft"
    else:
        coverage["hdf5_superblock"] = "vollständig"
        if found_off > 0:
            ub = scan_binary_region(reader, 0, found_off, "hdf5_userblock", deep=(mode == "deep"))
            if ub.nonzero_bytes > 0:
                is_exec = bool(ub.verified_execs or ub.yara_hits)
                findings.append(RuleFinding(
                    id="BIN-001" if is_exec else "BIN-002",
                    titel=L("Data before the HDF5 header", "Daten im HDF5-Userblock vor dem Superblock"),
                    kategorie="binär",
                    schweregrad="KRITISCH" if is_exec else "AUFFÄLLIG",
                    score=86 if is_exec else 52,
                    konfidenz="hoch",
                    region="hdf5_userblock",
                    offset=0,
                    laenge=found_off,
                    beleg=L(f"{fmt_bytes(found_off)} before the HDF5 signature ({'; '.join(ub.verified_execs + ub.yara_hits) or ub.first_desc})", f"{fmt_bytes(found_off)} vor HDF5-Signatur ({'; '.join(ub.verified_execs + ub.yara_hits) or ub.first_desc})"),
                    bedeutung=L("The area before the HDF5 header can hide programs or scripts.", "Ein HDF5-Userblock vor dem eigentlichen Container kann fremde Programme oder Skripte verstecken."),
                    aktion=L("Inspect this file before opening.", "Datei prüfen und nicht ungeprüft öffnen."),
                ))
        sample = reader.read_at(found_off, min(reader.size - found_off, 4 << 20))
        tail = reader.read_at(max(found_off, reader.size - (1 << 20)), 1 << 20)
        _check_hdf_sample(sample, tail, findings)
        coverage["hdf5_model_config"] = "Stichprobe"
        res["hinweise"].append(L("HDF5 markers sampled without parsing internal trees.", "HDF5-Marker in Stichproben geprüft, interne Baumstruktur nicht analysiert."))

    res["gelesene_bytes"] = reader.bytes_read
    return _finalize_artifact_result(res, findings, coverage, unclear_reason=unclear_reason)


def _program_marker(data: bytes) -> Optional[str]:
    for match in re.finditer(rb"MZ|\x7fELF|[\xce\xcf]\xfa\xed\xfe|\xfe\xed\xfa[\xce\xcf]|\xca\xfe\xba[\xbe\xbf]", data):
        pos = match.start()
        program = verify_pe_header(data, pos) or verify_elf_header(data, pos) or verify_macho_header(data, pos)
        if program:
            return program
    return None


def _check_hdf_sample(sample: bytes, tail: bytes, findings: List[RuleFinding]) -> None:
    program = _program_marker(tail) or _program_marker(sample)
    if program:
        findings.append(_risk("BIN-001", "hdf5", L("Program in HDF5 data", "Programm in HDF5-Daten"), program))
    marker = rb'"class_name"\s*:\s*"(?:Lambda|TFSMLayer)"|"__lambda__"'
    if re.search(marker, sample) or re.search(marker, tail):
        findings.append(RuleFinding(
            id="KER-001",
            titel=L("Sensitive Keras layer in HDF5 file", "Auffällige Keras-Schicht in HDF5-Datei"),
            kategorie="keras",
            schweregrad="AUFFÄLLIG",
            score=72,
            konfidenz="mittel",
            region="hdf5_sample",
            beleg=L("Keras layer marker in HDF5 sample", "Keras-Marker in HDF5-Stichprobe"),
            bedeutung=L("These layers may load code or files.", "Diese Schichten können Code oder Dateien laden."),
            aktion=L("Load only with safe_mode=True or convert to Safetensors.", "Mit safe_mode=True prüfen oder in Safetensors konvertieren."),
        ))


# --- Hugging Face / MLX Configs, Templates, Shard Indexes & Ollama Modelfiles ---

_PY_DANGEROUS_RE = re.compile(
    r"from\s+subprocess\s+import\s+(?:Popen|run|call|check_call|check_output|\*)|"
    r"from\s+os\s+import\s+(?:system|popen)|"
    r"\b(?:os\.system|subprocess\.(?:Popen|run|call|check_output)|eval\(|exec\(|"
    r"urllib\.request\.urlopen|requests\.(?:get|post)|socket\.socket|ctypes\.CDLL|"
    r"base64\.b64decode|webbrowser\.open)\b",
    re.I,
)


def _auto_map_refs(mapping: Dict[str, Any]) -> Iterable[str]:
    for value in mapping.values():
        for entry in value if isinstance(value, list) else [value]:
            if isinstance(entry, str):
                yield entry


def _second_repository(ref: str, region: str, owners: Iterable[str]) -> RuleFinding:
    finding = _risk("REPO-002", region, L("Code from a second repository", "Code aus einem zweiten Projekt"), ref)
    if ref.split("/", 1)[0].lower() in {o.lower() for o in owners if o}:
        # Publishers often share one implementation. It remains unchecked, not suspicious.
        finding.schweregrad, finding.score = "HINWEIS", 38
    return finding


def _check_named_templates(value: Any, source: str, findings: List[RuleFinding],
                           coverage: Coverage, key: str) -> None:
    if isinstance(value, dict):
        items = value.values()
    elif isinstance(value, list):
        items = value
    else:
        items = [value]
    for index, item in enumerate(items):
        if index >= 64:
            coverage[key] = "unvollständig (Budget)"
            break
        template = item.get("template") if isinstance(item, dict) else item
        if not isinstance(template, str):
            coverage[key] = "unvollständig"
            continue
        if len(template) > MAX_TEMPLATE_CHARS:
            coverage[key] = "unvollständig (Budget)"
        findings.extend(analyze_template_text(template, f"{source}:chat_template[{index}]")[0])
    coverage[key] = "vollständig"


def _inspect_local_modules(reader: SafeFileReader, folder: str, mapping: Dict[str, Any],
                           findings: List[RuleFinding], coverage: Coverage) -> None:
    """Read referenced sibling modules as text, including one level of local imports."""
    pending: Dict[str, bool] = {}
    for ref in _auto_map_refs(mapping):
        if "--" in ref:
            cached = re.search(r"models--(.+?)--", folder)
            owners = (cached[1] if cached else "", os.path.basename(os.path.dirname(os.path.abspath(folder))))
            findings.append(_second_repository(ref, "config.json", owners))
            coverage["auto_map:" + escape_terminal(ref, 80)] = "unvollständig"
            continue
        if len(pending) >= 32:
            coverage["config_json"] = "unvollständig (Budget)"
            break
        pending[ref.split(".", 1)[0]] = True
    checked: Set[str] = set()
    while pending:
        module, direct = pending.popitem()
        if module in checked:
            continue
        if len(checked) >= 32:
            coverage["config_json"] = "unvollständig (Budget)"
            break
        checked.add(module)
        if not module.isidentifier() or len(module) > 160:
            coverage["auto_map:" + escape_terminal(module, 80)] = "unvollständig"
            continue
        filename = module + ".py"
        path = os.path.join(folder, filename)
        try:
            if os.path.islink(path):
                path = _resolve_hf_snapshot_link(path) or path
            with SafeFileReader(path, deadline=reader.deadline) as source:
                size = min(source.size, 512 << 10)
                reader._check_budget(size)
                text = source.read_at(0, size).decode("utf-8", "replace")
                reader.bytes_read += source.bytes_read
                if size < source.size:
                    coverage[filename] = "unvollständig (Budget)"
        except FileNotFoundError:
            # Imports may refer to installed packages rather than bundled code.
            continue
        except (OSError, ValueError, ScanLimitError):
            coverage[filename] = "unvollständig"
            continue
        if direct:
            for match in re.finditer(r"(?m)^[ \t]*(?:from[ \t]+\.?|import[ \t]+)(\w+)", text):
                if len(pending) >= 32:
                    coverage[filename] = "unvollständig (Budget)"
                    break
                pending.setdefault(match[1], False)
        hit = _PY_DANGEROUS_RE.search(text)
        if hit:
            findings.append(RuleFinding(
                "REPO-002", L("System access in referenced source", "Systemzugriff im referenzierten Quelltext"),
                "code", "AUFFÄLLIG", 74, "hoch", f"{filename}: {escape_terminal(hit[0], 80)}",
                L("A source file contains a system or network access pattern.", "Der Quelltext enthält ein Muster für System- oder Netzwerkzugriffe."),
                L("Inspect the source before loading.", "Vor dem Laden den Quelltext prüfen."), filename))


def scan_hf_config_or_template(
    reader: SafeFileReader,
    label: str,
    *,
    mode: str = "standard",
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Inspect HF/MLX tokenizer_config.json, chat_template.jinja, config.json, index.json, Modelfile."""
    base = os.path.basename(label).lower()
    res: Dict[str, Any] = {
        "datei": label,
        "format": "HF/Runner-Konfiguration",
        "groesse": reader.size,
        "gelesene_bytes": 0,
        "befunde": [],
        "hinweise": [],
        "status": "OK",
        "schweregrad": "OK",
        "risiko_score": 0,
        "regeln": [],
    }
    findings: List[RuleFinding] = []
    coverage = Coverage()
    unclear_reason: Optional[str] = None

    if progress_cb:
        progress_cb(L(f"Checking config ({base})", f"Konfiguration prüfen ({base})"))

    cap = MAX_JSON_CONFIG_BYTES
    too_big = reader.size > cap
    raw = reader.read_at(0, min(reader.size, cap))
    text = raw.decode("utf-8", errors="replace")

    if too_big:
        findings.append(RuleFinding(
            id="COV-001", titel=L("Config file exceeds inspection budget", "Konfigurationsdatei überschreitet Prüfbudget"),
            kategorie="abdeckung", schweregrad="AUFFÄLLIG", score=45, konfidenz="hoch",
            region="gesamtdatei", beleg=f"{fmt_size(reader.size)} > {fmt_size(cap)}",
            bedeutung=L("Config file is unusually large and was only partially read.", "Konfigurationsdatei ist ungewöhnlich groß und wurde nur teilweise gelesen."),
            aktion=L("Inspect this file manually.", "Datei manuell prüfen."),
        ))

    if base.endswith(_TEMPLATE_SUFFIXES):
        res["format"] = "Chat-Vorlage (.jinja)"
        tf, _, _, sha, _ = analyze_template_text(text, base)
        findings.extend(tf)
        res["sha256"] = sha
        coverage["chat_vorlage"] = "vollständig" if not too_big else "unvollständig"
    elif base == "modelfile" or base.startswith("modelfile.") or base.endswith(".modelfile"):
        res["format"] = "Ollama Modelfile"
        # Extract TEMPLATE, SYSTEM, MESSAGE blocks (single or triple-quoted) and FROM/ADAPTER refs
        for m in re.finditer(
            r'^\s*(TEMPLATE|SYSTEM|MESSAGE(?:\s+\w+)?)\s+(?:"""(.*?)"""|"(.*?)"|([^\n]+))',
            text, re.I | re.M | re.S,
        ):
            directive = m.group(1).upper()
            body = m.group(2) if m.group(2) is not None else (m.group(3) if m.group(3) is not None else m.group(4) or "")
            if body.strip():
                tf, _, _, _, _ = analyze_template_text(body, f"Modelfile:{directive}")
                findings.extend(tf)
        for m in re.finditer(r"^\s*(FROM|ADAPTER)\s+(\S+)", text, re.I | re.M):
            ref = m.group(2).strip().strip('"').lower()
            ref_base = _ollama_repo(ref.split("@", 1)[0].split(":", 1)[0])
            if ref_base in KNOWN_MALICIOUS_REPOS or ref in KNOWN_MALICIOUS_REPOS:
                findings.append(RuleFinding(
                    id="IOC-003",
                    titel=L("Modelfile references a reported malicious repo", "Modelfile referenziert gemeldetes Schad-Repository"),
                    kategorie="herkunft",
                    schweregrad="KRITISCH",
                    score=90,
                    konfidenz="hoch",
                    region="Modelfile",
                    beleg=f"{m.group(1)} {escape_terminal(m.group(2), 100)}",
                    bedeutung=L("This Modelfile builds directly on a model reported in the Malspark campaign.", "Dieses Modelfile baut direkt auf einem in der Malspark-Kampagne gemeldeten Modell auf."),
                    aktion=L("Do not run ollama create with this Modelfile.", "Modelfile nicht mit ollama create verwenden."),
                ))
        coverage["modelfile"] = "vollständig" if not too_big else "unvollständig"
    elif base.endswith(".json") and not too_big:
        try:
            obj, dups = _json_loads_check_dups(text, constants=True)
        except ValueError as exc:
            unclear_reason = L(f"Invalid JSON: {exc}", f"Ungültiges JSON: {exc}")
            obj, dups = None, []
        if base == "chat_template.json" and not (isinstance(obj, dict) and "chat_template" in obj):
            _check_named_templates(obj, base, findings, coverage, "chat_vorlagen")
        elif not isinstance(obj, dict):
            coverage["config_json"] = "unvollständig"
        if dups:
            coverage["config_json"] = "unvollständig"
        if dups:
            findings.append(RuleFinding(
                id="FMT-002", titel=L("Duplicate JSON keys in model config", "Doppelte JSON-Schlüssel in Modellkonfiguration"),
                kategorie="struktur", schweregrad="HINWEIS", score=28, konfidenz="hoch",
                region=base, beleg=", ".join(dups[:5]),
                bedeutung=L("Unusual duplicate keys in configuration file.", "Ungewöhnliche doppelte Schlüssel in Konfigurationsdatei."),
                aktion=L("Inspect this file.", "Datei prüfen."),
            ))
        if isinstance(obj, dict):
            # 1. tokenizer_config.json / chat_template.json
            if "chat_template" in obj:
                res["format"] = "HF Tokenizer-Konfiguration"
                _check_named_templates(obj["chat_template"], base, findings, coverage, "chat_vorlagen")

            # 2. config.json -> auto_map / custom_pipelines (trust_remote_code risk!)
            if base == "config.json":
                res["format"] = "HF/MLX Modell-Konfiguration"
                auto_map = obj.get("auto_map")
                custom_pipe = obj.get("custom_pipelines")
                if isinstance(auto_map, dict) and auto_map:
                    refs = [f"{k} -> {v}" for k, v in list(auto_map.items())[:5]]
                    findings.append(RuleFinding(
                        id="REPO-001",
                        titel=L("Model requires custom Python code (auto_map / trust_remote_code)", "Modell erfordert eigenen Python-Code (auto_map / trust_remote_code)"),
                        kategorie="code",
                        schweregrad="HINWEIS" if mode != "deep" else "AUFFÄLLIG",
                        score=38 if mode != "deep" else 46,
                        konfidenz="hoch",
                        region="config.json:auto_map",
                        beleg="; ".join(escape_terminal(r, 80) for r in refs),
                        bedeutung=L("Loading with trust_remote_code=True runs bundled Python code directly on your machine.", "Beim Laden mit trust_remote_code=True wird mitgelieferter Python-Code direkt auf dem Rechner ausgeführt."),
                        aktion=L("Inspect bundled .py files before loading.", "Mitgelieferte .py-Dateien vor dem Laden prüfen."),
                    ))
                    # Statically inspect referenced local .py files inside the same folder
                    folder = os.path.dirname(os.path.abspath(label if os.path.isabs(label) else reader.path))
                    _inspect_local_modules(reader, folder, auto_map, findings, coverage)
                if isinstance(custom_pipe, dict) and custom_pipe:
                    findings.append(RuleFinding(
                        id="REPO-001",
                        titel=L("Model defines custom_pipelines (custom code)", "Modell definiert custom_pipelines (benutzerdefinierter Code)"),
                        kategorie="code",
                        schweregrad="HINWEIS",
                        score=32,
                        konfidenz="hoch",
                        region="config.json:custom_pipelines",
                        beleg=", ".join(escape_terminal(str(k), 40) for k in list(custom_pipe.keys())[:4]),
                        bedeutung=L("Loading requires custom Python code.", "Erfordert benutzerdefinierten Python-Code beim Laden."),
                        aktion=L("Verify origin and inspect .py files.", "Herkunft und .py-Dateien prüfen."),
                    ))
                coverage["config_json"] = "vollständig"

            # 3. *.index.json -> weight_map path traversal & missing shard check
            if base.endswith(MODEL_INDEX_SUFFIXES) and isinstance(obj.get("weight_map"), dict):
                res["format"] = "HF Shard-Index"
                wmap = obj["weight_map"]
                folder = os.path.dirname(os.path.abspath(label if os.path.isabs(label) else reader.path))
                shards = sorted(set(v for v in wmap.values() if isinstance(v, str)))
                missing_shards = 0
                for sh in shards:
                    norm_sh = sh.replace("\\", "/")
                    unsafe = "\x00" in sh or os.path.isabs(sh) or ".." in norm_sh.split("/") or "://" in sh
                    if not unsafe:
                        try:
                            shard_path = os.path.join(folder, sh)
                            unsafe = (not os.path.realpath(shard_path).startswith(os.path.realpath(folder) + os.sep)
                                      and not _resolve_hf_snapshot_link(shard_path))
                            if not unsafe and not os.path.exists(shard_path):
                                missing_shards += 1
                        except (OSError, ValueError):
                            coverage["shard_index"] = "unvollständig"
                            continue
                    if unsafe:
                        findings.append(RuleFinding(
                            id="REF-001",
                            titel=L("Unsafe shard path in weight_map", "Unsicherer Shard-Pfad in weight_map"),
                            kategorie="pfad_traversal",
                            schweregrad="AUFFÄLLIG",
                            score=75,
                            konfidenz="hoch",
                            region=base,
                            beleg=L(f"weight_map points to {escape_terminal(sh, 100)}", f"weight_map verweist auf {escape_terminal(sh, 100)}"),
                            bedeutung=L("Shard reference attempts to escape the model directory.", "Shard-Referenz versucht, den Modellordner zu verlassen."),
                            aktion=L("Do not load this model.", "Modell nicht laden."),
                        ))
                if missing_shards:
                    res["hinweise"].append(L(f"{missing_shards} of {len(shards)} referenced shard files missing", f"{missing_shards} von {len(shards)} referenzierten Shards fehlen im Ordner"))
                coverage["shard_index"] = "vollständig"

    res["gelesene_bytes"] = reader.bytes_read
    return _finalize_artifact_result(res, findings, coverage, unclear_reason=unclear_reason)


# --- Bounded Recursive Archive Scanner (ZIP / TAR, strictly in-memory, never extracts!) ---

def scan_archive_safe(
    reader: SafeFileReader,
    label: str,
    *,
    mode: str = "standard",
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Inspect ZIP/TAR archives in-memory for embedded AI models or dangerous pickles."""
    res: Dict[str, Any] = {
        "datei": label,
        "format": "Archiv",
        "groesse": reader.size,
        "gelesene_bytes": 0,
        "befunde": [],
        "hinweise": [],
        "status": "OK",
        "schweregrad": "OK",
        "risiko_score": 0,
        "regeln": [],
    }
    findings: List[RuleFinding] = []
    coverage = Coverage()
    head = reader.read_at(0, 16)
    if progress_cb:
        progress_cb(L("Inspecting archive without extracting", "Archiv-Inhalt prüfen (ohne Entpacken)"))

    if head.startswith(b"PK\x03\x04"):
        res["format"] = "ZIP-Archiv"
        try:
            with _open_zip(_ArchiveView(reader)) as zf:
                infos = zf.infolist()
                names = [zi.filename.lower() for zi in infos]
                # Delegate PyTorch ZIP / Keras ZIP directly to specialized scanners!
                if any(n.endswith("/data.pkl") or n == "data.pkl" for n in names):
                    reader.seek(0)
                    return scan_pickle_or_pytorch(reader, label, mode=mode, progress_cb=progress_cb)
                if "config.json" in names and any(n.endswith(".weights.h5") or n == "metadata.json" for n in names):
                    reader.seek(0)
                    return scan_keras_zip(reader, label, mode=mode, progress_cb=progress_cb)

                _ArchiveScan(coverage, findings).zip(zf)
        except (zipfile.BadZipFile, EOFError, zlib.error) as exc:
            coverage["zip"] = "fehlerhaft"
            return _finalize_artifact_result(res, findings, coverage, unclear_reason=L(f"Corrupt ZIP archive: {exc}", f"Beschädigtes ZIP: {exc}"))
    else:
        res["format"] = "TAR-Archiv"
        try:
            reader.seek(0)
            raw = _ArchiveView(reader)
            compressed: Any = None
            if head.startswith(b"\x1f\x8b"):
                compressed = gzip.GzipFile(fileobj=raw)
            elif head.startswith(b"BZh"):
                compressed = bz2.BZ2File(raw)
            elif head.startswith(b"\xfd7zXZ\x00"):
                compressed = lzma.LZMAFile(raw)
            try:
                scan = _ArchiveScan(coverage, findings)
                stream = _TarStream(compressed, reader, scan) if compressed else raw
                with tarfile.open(fileobj=stream, mode="r:") as tf:
                    scan.tar(tf)
            finally:
                if compressed:
                    compressed.close()
        except ScanLimitError:
            coverage["tar"] = "unvollständig (Budget)"
        except (tarfile.TarError, OSError, EOFError, zlib.error, lzma.LZMAError) as exc:
            coverage["tar"] = "fehlerhaft"
            return _finalize_artifact_result(res, findings, coverage, unclear_reason=L(f"Unreadable TAR archive: {exc}", f"TAR nicht lesbar: {exc}"))

    res["gelesene_bytes"] = reader.bytes_read
    return _finalize_artifact_result(res, findings, coverage)


# --- Format Identification & Provenance Attribution ---

def sniff_format_from_bytes(head: bytes, filename: str, file_size: int) -> Optional[str]:
    """Identify AI model format from magic bytes first, then filename extension."""
    low = os.path.basename(filename).lower()
    if low.endswith((".j2", ".jinja2", ".modelfile")) or low.startswith("modelfile."):
        return "hf_config"
    if head.startswith((b"7z\xbc\xaf\x27\x1c", b"STRATA\x00\x01")):
        return "7z" if head.startswith(b"7z") else "Strata"
    if head.startswith(b"GGUF") and file_size >= 24:
        return "gguf"
    if head.startswith(b"\x89HDF\r\n\x1a\n"):
        return "hdf5"
    if head.startswith(b"\x93NUMPY"):
        return "pickle"
    if head.startswith(b"PK\x03\x04"):
        if low.endswith(".keras"):
            return "keras"
        if low.endswith((".pt", ".pth", ".bin", ".ckpt", ".npz", ".pickle", ".dill")):
            return "pickle"
        if low.endswith(".zip"):
            return "archive"
        # Renamed ZIP in deep mode: check quick local header names inside first 4 KiB
        if b"data.pkl" in head or b"archive/data.pkl" in head:
            return "pickle"
        if b"config.json" in head and b"metadata.json" in head:
            return "keras"
        return None
    # Safetensors probe: 8-byte LE header length + starts with '{"'
    if len(head) >= 16 and file_size >= 16:
        hlen = struct.unpack_from("<Q", head, 0)[0]
        if 2 <= hlen <= min(MAX_SAFETENSORS_HEADER, file_size - 8) and head[8:9] == b"{":
            snippet = head[8:min(len(head), 8 + hlen)]
            if b'"dtype"' in snippet or b'"data_offsets"' in snippet or b'"__metadata__"' in snippet or low.endswith(".safetensors"):
                return "safetensors"
    # Raw Pickle protocols 2..5
    if len(head) >= 3 and head[0] == 0x80 and head[1] in (2, 3, 4, 5):
        if low.endswith((".pkl", ".pickle", ".pt", ".pth", ".ckpt", ".bin", ".joblib")) or b"torch" in head or b"OrderedDict" in head or b"os\n" in head or b"posix\n" in head or b"subprocess" in head:
            return "pickle"
    if low.endswith(".bin") and _is_tar(head):
        return "pickle"
    if low.endswith((".tflite", ".mlmodel", ".7z")):
        return "unsupported"
    if low.endswith(".onnx") and len(head) >= 8 and head[0] == 0x08:
        return "onnx"
    if low.endswith(".pth"):
        # Skip plain-text Python site-packages .pth path-configuration files (not ZIP/binary pickle/ASCII pickle STOP '.')
        if low in ("distutils-precedence.pth", "_virtualenv.pth", "easy-install.pth", "nspkg.pth"):
            return None
        if file_size <= 16384 and b"\x00" not in head and (not head or head[0] != 0x80) and not head.rstrip().endswith(b"."):
            return None
        return "pickle"
    if low.endswith((".pkl", ".pickle", ".dill", ".pt", ".ckpt", ".joblib")):
        return "pickle"
    if low.endswith(".safetensors"):
        return "safetensors"
    if low.endswith(".gguf"):
        return "gguf"
    if low.endswith(".keras"):
        return "keras"
    if low.endswith((".h5", ".hdf5")):
        return "hdf5"
    if low.endswith(".jinja"):
        # Skip compiler/source-code generator templates (e.g. PyTorch Inductor *.py.jinja / *.cu.jinja)
        if low.endswith((".py.jinja", ".cpp.jinja", ".cu.jinja", ".c.jinja", ".h.jinja", ".hpp.jinja", ".rs.jinja", ".ts.jinja", ".js.jinja")):
            return None
        return "hf_config"
    if low in MODEL_CONFIG_NAMES or low.endswith(MODEL_INDEX_SUFFIXES):
        return "hf_config"
    if low.endswith((".tar", ".tgz", ".tar.gz", ".tar.xz", ".tar.bz2")):
        return "archive"
    # Deep mode: detect known Malspark PE implant d.exe even if renamed
    if head.startswith(b"MZ") and low in ("d.exe", "ollie.exe", "tor.exe"):
        return "pe_ioc"
    return None


def classify_provenance(shown_path: str, real_path: str, aliases: Sequence[str], sha256: Optional[str] = None) -> Dict[str, Any]:
    """Attribute model origin honestly: verified hash vs reported repo vs local folder name."""
    all_paths = [shown_path, real_path] + list(aliases)
    if sha256 and sha256 in KNOWN_MALICIOUS_FILE_SHA256:
        return {
            "klasse": "bekannt_boesartig",
            "anbieter": L("Malspark Campaign", "Malspark-Kampagne"),
            "grundlage": L("Exact SHA-256 match of a reported malicious file", "Exakter SHA-256-Treffer eines gemeldeten Schadartefakts"),
        }

    # Check Hugging Face cache layout: models--<owner>--<repo>
    # or LM Studio layout: .../models/<owner>/<repo>/...
    # or Ollama label: Ollama <owner>/<model>:<tag>
    extracted_repo: Optional[str] = None
    extracted_owner: Optional[str] = None

    for p in all_paths:
        m_hf = re.search(r"models--([^/\\]+)--([^/\\]+)", p)
        if m_hf:
            extracted_owner = m_hf.group(1)
            extracted_repo = f"{m_hf.group(1)}/{m_hf.group(2)}"
            break
        m_ol = re.match(r"^Ollama\s+([^:\s]+)", p)
        if m_ol:
            repo_part = m_ol.group(1)
            if "/" in repo_part:
                extracted_owner = repo_part.split("/", 1)[0]
                extracted_repo = repo_part
            else:
                extracted_owner = "library"
                extracted_repo = f"library/{repo_part}"
            break
        norm = p.replace("\\", "/")
        m_lms = re.search(r"/(?:lmstudio|lm-studio)/models/([^/]+)/([^/]+)/", norm, re.I)
        if m_lms:
            extracted_owner = m_lms.group(1)
            extracted_repo = f"{m_lms.group(1)}/{m_lms.group(2)}"
            break

    if extracted_repo and extracted_repo.lower() in KNOWN_MALICIOUS_REPOS:
        return {
            "klasse": "gemeldetes_repo",
            "anbieter": extracted_repo,
            "grundlage": L(f"Repository reported in Malspark campaign ({KNOWN_MALICIOUS_REPOS[extracted_repo.lower()]}); verify file hash", f"Repository im Malspark-Bericht gemeldet ({KNOWN_MALICIOUS_REPOS[extracted_repo.lower()]}); Dateihash separat prüfen"),
        }

    if extracted_owner and extracted_owner.lower() in KNOWN_PUBLISHER_NAMES:
        return {
            "klasse": "bekannter_anbieter_pfad",
            "anbieter": extracted_repo or extracted_owner,
            "grundlage": L("Known publisher name in local path (not cryptographic proof)", "Bekannter Anbietername im lokalen Ordner-/Cachepfad (kein kryptografischer Nachweis)"),
        }

    return {
        "klasse": "unbekannt",
        "anbieter": extracted_repo or extracted_owner or L("unknown", "unbekannt"),
        "grundlage": L("Local filename only / unknown origin", "Nur lokaler Dateiname oder unbekannte Quelle"),
    }


def scan_candidate_file(
    cand: ScanCandidate,
    *,
    mode: str = "standard",
    max_file_seconds: Optional[float] = None,
    max_zero_scale_mb: int = 256,
    progress_cb: Optional[Callable[[str], None]] = None,
    stop_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """Open candidate safely, identify format, run format-specific analyzer, attach provenance."""
    if max_file_seconds is None:
        max_file_seconds = 1800.0 if mode == "deep" else 120.0
    deadline = time.monotonic() + max_file_seconds
    byte_budget = None if mode == "deep" else ((64 << 20) if mode == "standard" else (32 << 20))
    try:
        with SafeFileReader(
            cand.real_path,
            deadline=deadline,
            byte_budget=byte_budget,
        ) as reader:
            reader.stop_event = stop_event
            head = reader.read_at(0, 4096)
            fmt = cand.fmt_hint if cand.fmt_hint != "auto" else (sniff_format_from_bytes(head, cand.shown_path, reader.size) or "unknown")
            reader.seek(0)
            label = cand.shown_path

            if fmt == "gguf":
                res = scan_gguf(
                    reader, label, mode=mode,
                    max_zero_scale_mb=max_zero_scale_mb, progress_cb=progress_cb,
                )
            elif fmt == "safetensors":
                res = scan_safetensors(reader, label, mode=mode, progress_cb=progress_cb)
            elif fmt == "pickle":
                res = scan_pickle_or_pytorch(reader, label, mode=mode, progress_cb=progress_cb)
            elif fmt == "onnx":
                res = scan_onnx(reader, label, mode=mode, progress_cb=progress_cb)
            elif fmt == "keras":
                res = scan_keras_zip(reader, label, mode=mode, progress_cb=progress_cb)
            elif fmt == "hdf5":
                res = scan_hdf5(reader, label, mode=mode, progress_cb=progress_cb)
            elif fmt == "hf_config":
                res = scan_hf_config_or_template(reader, label, mode=mode, progress_cb=progress_cb)
            elif fmt == "archive":
                res = scan_archive_safe(reader, label, mode=mode, progress_cb=progress_cb)
            elif fmt == "pe_ioc":
                sha = compute_sha256_file(reader, progress_cb=progress_cb)
                res = {
                    "datei": label, "format": "Windows-PE (IOC-Prüfung)", "groesse": reader.size,
                    "gelesene_bytes": reader.bytes_read, "sha256": sha, "befunde": [], "hinweise": [],
                }
                pe_findings: List[RuleFinding] = []
                if sha in KNOWN_MALICIOUS_FILE_SHA256:
                    desc, _ = KNOWN_MALICIOUS_FILE_SHA256[sha]
                    pe_findings.append(RuleFinding(
                        id="IOC-001", titel=L("Exact SHA-256 match: Malspark implant", "Exakter SHA-256-Treffer: Malspark-Implantat"),
                        kategorie="ioc", schweregrad="KRITISCH", score=100, konfidenz="hoch",
                        region="gesamtdatei", beleg=f"{sha[:16]}... ({desc})",
                        bedeutung=L("Confirmed malware from the Malspark campaign.", "Bestätigte Schadsoftware aus der Malspark-Kampagne."),
                        aktion=L("Disconnect immediately, isolate the file, and rotate passwords from another device.", "Rechner sofort vom Netz nehmen, Datei isolieren, Passwörter auf Zweitgerät ändern."),
                    ))
                elif sha in KNOWN_CONTEXT_FILE_SHA256:
                    pe_findings.append(RuleFinding(
                        id="IOC-003", titel=L("File mentioned in the Malspark report (tor.exe)", "Begleitdatei aus Malspark-Bericht (tor.exe)"),
                        kategorie="ioc", schweregrad="HINWEIS", score=30, konfidenz="hoch",
                        region="gesamtdatei", beleg=KNOWN_CONTEXT_FILE_SHA256[sha],
                        bedeutung=L("Context indicator only; Tor alone does not prove infection.", "Kontextindikator; Tor allein ist kein Beweis für eine Infektion."),
                        aktion=L("Verify whether Tor was intentionally installed.", "Prüfen, ob Tor bewusst installiert wurde."),
                    ))
                res = _finalize_artifact_result(res, pe_findings, {"sha256_ioc": "vollständig"})
            else:
                res = {
                    "datei": label, "format": fmt if fmt in ("7z", "Strata") else "Unbekannt", "groesse": reader.size,
                    "gelesene_bytes": reader.bytes_read, "befunde": [], "hinweise": [],
                }
                res = _finalize_artifact_result(res, [], {"format": L("unsupported", "nicht unterstützt")}, unclear_reason=L("Unsupported format", "Format nicht unterstützt"))

            res["pfad"] = cand.real_path
            if cand.aliases:
                res["aliasse"] = cand.aliases
            prov = classify_provenance(cand.shown_path, cand.real_path, cand.aliases, res.get("sha256"))
            res["herkunft"] = prov
            if prov["klasse"] == "gemeldetes_repo" and not any(r["id"] == "IOC-003" for r in res.get("regeln", [])):
                # Elevate reported campaign repo explicitly even before deep hash
                rf = RuleFinding(
                    id="IOC-003",
                    titel=L("Model comes from a reported Malspark repository", "Modell stammt aus gemeldetem Malspark-Repository"),
                    kategorie="herkunft",
                    schweregrad="AUFFÄLLIG",
                    score=78,
                    konfidenz="hoch",
                    region="herkunft",
                    beleg=f"{prov['anbieter']} ({prov['grundlage']})",
                    bedeutung=L("This repository was documented in the Malspark report as distributing malware.", "Dieses Repository wurde im Malspark-Bericht als Träger von Schadsoftware dokumentiert."),
                    aktion=L("Inspect with --deep (SHA-256) and do not run.", "Datei mit --deep (SHA-256) prüfen und nicht starten."),
                )
                res["regeln"].insert(0, rf.to_dict())
                res["befunde"].insert(0, f"[IOC-003] {rf.titel}: {rf.beleg}")
                res["status"] = "AUFFÄLLIG"
                if res["schweregrad"] in ("OK", "HINWEIS", "UNKLAR"):
                    res["schweregrad"] = "AUFFÄLLIG"
                res["risiko_score"] = max(res.get("risiko_score") or 0, rf.score)
            return res
    except ScanLimitError as exc:
        return _finalize_artifact_result(
            {"datei": cand.shown_path, "pfad": cand.real_path, "format": cand.fmt_hint,
             "groesse": reader.size, "gelesene_bytes": reader.bytes_read, "herkunft": {}},
            [], {"zugriff": "unvollständig (Budget)"}, unclear_reason=str(exc))
    except Exception as exc:
        try:
            sz = os.lstat(cand.real_path).st_size
        except OSError:
            sz = cand.size
        return {
            "datei": cand.shown_path,
            "pfad": cand.real_path,
            "format": cand.fmt_hint.upper() if cand.fmt_hint != "auto" else "Unbekannt",
            "groesse": sz,
            "gelesene_bytes": 0,
            "status": "FEHLER",
            "schweregrad": "FEHLER",
            "risiko_score": None,
            "befunde": [],
            "hinweise": [escape_terminal(str(exc), 200)],
            "regeln": [],
            "abdeckung": {"zugriff": "fehlerhaft"},
            "herkunft": classify_provenance(cand.shown_path, cand.real_path, cand.aliases),
        }


# =============================================================================
# 8. CROSS-PLATFORM DISCOVERY (ONLY / STANDARD / DEEP), OLLAMA & HOST IOCS
# =============================================================================

def _safe_read_small_json(path: str, duplicates: Optional[List[str]] = None) -> Optional[Dict[str, Any]]:
    try:
        with SafeFileReader(path, allow_symlink=True, byte_budget=MAX_SETTINGS_BYTES) as r:
            if r.size > MAX_SETTINGS_BYTES:
                return None
            raw = r.read_at(0, r.size)
        if duplicates is None:
            obj = json.loads(raw.decode("utf-8", errors="replace"))
        else:
            obj, keys = _json_loads_check_dups(raw.decode("utf-8"))
            duplicates.extend(keys)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _expand_validated_dir(raw_path: str) -> Optional[str]:
    if not isinstance(raw_path, str):
        return None
    s = raw_path.strip()
    if not s or "\x00" in s or "://" in s:
        return None
    expanded = os.path.expanduser(s)
    if not os.path.isabs(expanded):
        return None
    if is_unsafe_windows_path(expanded) or is_cloud_sync_root(expanded):
        return None
    if check_cloud_placeholder(expanded):
        return None
    if os.path.isdir(expanded):
        return expanded
    return None


def _parse_comfy_extra_yaml(path: str) -> List[str]:
    """Minimal safe parser for ComfyUI extra_model_paths.yaml (base_path lines only)."""
    out: List[str] = []
    try:
        with SafeFileReader(path, allow_symlink=True, byte_budget=256 << 10) as r:
            text = r.read_at(0, min(r.size, 256 << 10)).decode("utf-8", errors="replace")
        for line in text.splitlines():
            stripped = line.split("#", 1)[0].strip()
            m = re.match(r"^base_path\s*:\s*['\"]?(.+?)['\"]?$", stripped)
            if m:
                d = _expand_validated_dir(m.group(1))
                if d:
                    out.append(d)
    except Exception:
        pass
    return out


def discover_runner_roots() -> List[Tuple[str, str]]:
    """Discover local AI runner model directories across macOS, Linux and Windows.

    Returns list of (runner_label, directory_path), deduplicated by realpath.
    """
    home = os.path.expanduser("~")
    env = os.environ
    is_mac = (sys.platform == "darwin")
    is_win = (os.name == "nt")

    app_mac = os.path.join(home, "Library", "Application Support")
    xdg_data = env.get("XDG_DATA_HOME") or os.path.join(home, ".local", "share")
    xdg_cfg = env.get("XDG_CONFIG_HOME") or os.path.join(home, ".config")
    xdg_cache = env.get("XDG_CACHE_HOME") or os.path.join(home, ".cache")
    appdata = env.get("APPDATA", "") if is_win else ""
    localapp = env.get("LOCALAPPDATA", "") if is_win else ""
    progdata = env.get("PROGRAMDATA", "") if is_win else ""

    raw_cands: List[Tuple[str, str]] = []

    def add(label: str, path: Optional[str]) -> None:
        if path and path.strip():
            raw_cands.append((label, path))

    # 1. Ollama
    if env.get("OLLAMA_MODELS"):
        add("Ollama (OLLAMA_MODELS)", env["OLLAMA_MODELS"])
    add("Ollama", os.path.join(home, ".ollama", "models"))
    if not is_win:
        add("Ollama (System)", "/usr/share/ollama/.ollama/models")
        for sub in ("models", ".ollama/models", ""):
            cand = os.path.join("/var/lib/ollama", sub) if sub else "/var/lib/ollama"
            if os.path.isdir(os.path.join(cand, "manifests")):
                add("Ollama (Service)", cand)
    elif progdata:
        add("Ollama (Service)", os.path.join(progdata, "Ollama", "models"))

    # 2. LM Studio (+ custom downloadsFolder from settings.json!)
    for lms_cfg in (
        os.path.join(home, ".lmstudio", "settings.json"),
        os.path.join(home, ".cache", "lm-studio", "settings.json"),
    ):
        cfg = _safe_read_small_json(lms_cfg)
        if cfg and isinstance(cfg.get("downloadsFolder"), str):
            d = _expand_validated_dir(cfg["downloadsFolder"])
            if d:
                add("LM Studio (settings.json)", d)
    add("LM Studio", os.path.join(home, ".lmstudio", "models"))
    add("LM Studio (Cache)", os.path.join(home, ".cache", "lm-studio", "models"))

    # 3. llama.cpp
    if env.get("LLAMA_CACHE"):
        add("llama.cpp (LLAMA_CACHE)", env["LLAMA_CACHE"])
    if is_mac:
        add("llama.cpp", os.path.join(home, "Library", "Caches", "llama.cpp"))
    elif is_win and localapp:
        add("llama.cpp", os.path.join(localapp, "llama.cpp"))
    add("llama.cpp", os.path.join(xdg_cache, "llama.cpp"))

    # 4. Hugging Face Hub & MLX Cache
    for key in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE"):
        if env.get(key):
            add(f"Hugging Face ({key})", env[key])
    if env.get("HF_HOME"):
        add("Hugging Face (HF_HOME)", os.path.join(env["HF_HOME"], "hub"))
    add("Hugging Face Cache", os.path.join(xdg_cache, "huggingface", "hub"))
    if is_win:
        add("Hugging Face Cache", os.path.join(home, ".cache", "huggingface", "hub"))
    elif sys.platform.startswith("linux"):
        add("Hugging Face Cache (/opt/llm)", "/opt/llm/hf/hub")
        add("ComfyUI (/opt/llm)", "/opt/llm/comfyui/models")
        add(L("System Models (/opt/llm)", "System-Modelle (/opt/llm)"), "/opt/llm/models")

    # 5. Jan (+ custom data_folder in settings.json)
    jan_roots = []
    if is_mac:
        jan_roots.append(os.path.join(app_mac, "Jan", "data"))
    elif is_win and appdata:
        jan_roots.append(os.path.join(appdata, "Jan", "data"))
        jcfg = _safe_read_small_json(os.path.join(appdata, "Jan", "settings.json"))
        if jcfg and isinstance(jcfg.get("data_folder"), str):
            d = _expand_validated_dir(jcfg["data_folder"])
            if d:
                jan_roots.append(d)
    else:
        jan_roots.append(os.path.join(xdg_data, "Jan", "data"))
    for jr in jan_roots:
        for sub in ("llamacpp/models", "mlx/models", "models"):
            add("Jan", os.path.join(jr, sub))
    add("Jan (Legacy)", os.path.join(home, "jan", "models"))

    # 6. GPT4All
    if is_mac:
        add("GPT4All", os.path.join(app_mac, "nomic.ai", "GPT4All"))
    elif is_win and localapp:
        add("GPT4All", os.path.join(localapp, "nomic.ai", "GPT4All"))
    else:
        add("GPT4All", os.path.join(xdg_data, "nomic.ai", "GPT4All"))
    add("GPT4All (Cache)", os.path.join(home, ".cache", "gpt4all"))

    # 7. Msty & Msty Studio
    if is_mac:
        add("Msty", os.path.join(app_mac, "Msty", "models"))
        add("Msty Studio", os.path.join(app_mac, "MstyStudio", "models"))
        add("Msty Studio (MLX)", os.path.join(app_mac, "MstyStudio", "models-mlx"))
    elif is_win and appdata:
        add("Msty", os.path.join(appdata, "Msty", "models"))
        add("Msty Studio", os.path.join(appdata, "MstyStudio", "models"))
    else:
        add("Msty", os.path.join(xdg_cfg, "Msty", "models"))
        add("Msty Studio", os.path.join(xdg_cfg, "MstyStudio", "models"))

    # 8. AnythingLLM Desktop
    if is_mac:
        add("AnythingLLM", os.path.join(app_mac, "anythingllm-desktop", "storage", "models"))
    elif is_win and appdata:
        add("AnythingLLM", os.path.join(appdata, "anythingllm-desktop", "storage", "models"))
    else:
        add("AnythingLLM", os.path.join(xdg_cfg, "anythingllm-desktop", "storage", "models"))

    # 9. ComfyUI (legacy Desktop config.json + new Comfy Desktop settings.json + extra_model_paths.yaml)
    comfy_roots = [
        os.path.join(home, "ComfyUI", "models"),
        os.path.join(home, "Documents", "ComfyUI", "models"),
        os.path.join(home, "ComfyUI-Shared", "models"),
    ]
    if is_win:
        sys_drive = env.get("SystemDrive", "C:") + "\\"
        comfy_roots.append(os.path.join(sys_drive, "ComfyUI-Shared", "models"))
        comfy_roots.append(os.path.join(home, "ComfyUI_windows_portable", "ComfyUI", "models"))
    for cr in comfy_roots:
        add("ComfyUI", cr)
    comfy_cfg_base = app_mac if is_mac else (appdata if is_win else xdg_cfg)
    if comfy_cfg_base:
        old_c = _safe_read_small_json(os.path.join(comfy_cfg_base, "ComfyUI", "config.json"))
        if old_c and isinstance(old_c.get("basePath"), str):
            d = _expand_validated_dir(os.path.join(old_c["basePath"], "models"))
            if d:
                add("ComfyUI (config.json)", d)
        new_c = _safe_read_small_json(os.path.join(comfy_cfg_base, "Comfy Desktop", "settings.json"))
        if new_c and isinstance(new_c.get("modelsDirs"), list):
            for md in new_c["modelsDirs"]:
                if isinstance(md, str):
                    d = _expand_validated_dir(md)
                    if d:
                        add("Comfy Desktop", d)
    for yml_base in (os.path.join(home, "ComfyUI"), os.path.join(home, "Documents", "ComfyUI")):
        for yml_name in ("extra_model_paths.yaml", "extra_models_config.yaml"):
            yp = os.path.join(yml_base, yml_name)
            if os.path.isfile(yp):
                for d in _parse_comfy_extra_yaml(yp):
                    add("ComfyUI (extra_model_paths)", d)

    # 10. Draw Things (macOS), DiffusionBee, Backyard AI / Faraday, Cherry Studio
    if is_mac:
        add("Draw Things", os.path.join(home, "Library", "Containers", "com.liuliu.draw-things", "Data", "Documents", "Models"))
        add("DiffusionBee", os.path.join(home, ".diffusionbee", "downloads"))
        add("Cherry Studio", os.path.join(app_mac, "CherryStudio", "Runtime", "models"))
        add("Backyard AI", os.path.join(app_mac, "Backyard AI", "models"))
        add("Faraday", os.path.join(app_mac, "faraday", "models"))
    elif is_win and appdata:
        add("Cherry Studio", os.path.join(appdata, "CherryStudio", "Runtime", "models"))
        add("Backyard AI", os.path.join(appdata, "Backyard AI", "models"))
        add("Faraday", os.path.join(appdata, "faraday", "models"))
    else:
        add("Cherry Studio", os.path.join(xdg_cfg, "CherryStudio", "Runtime", "models"))

    # Deduplicate existing readable local directories by realpath
    seen: Set[str] = set()
    out: List[Tuple[str, str]] = []
    for label, p in raw_cands:
        try:
            exp = os.path.expanduser(p)
            if is_unsafe_windows_path(exp) or is_cloud_sync_root(exp) or check_cloud_placeholder(exp):
                continue
            real = os.path.realpath(exp)
            if os.path.isdir(real) and real not in seen:
                seen.add(real)
                out.append((label, exp))
        except OSError:
            continue
    return out


def discover_local_volumes() -> Tuple[List[Tuple[str, str]], List[str]]:
    """Enumerate mounted local fixed/removable data filesystems without subprocesses.

    Returns (volumes: [(label, root_path)], excluded_notes: [str]).
    """
    vols: List[Tuple[str, str]] = []
    notes: List[str] = []

    if os.name == "nt":
        try:
            k32 = _win_api()
            bitmask = k32.GetLogicalDrives()
            for i in range(26):
                if bitmask & (1 << i):
                    letter = chr(ord("A") + i)
                    root = f"{letter}:\\"
                    dtype = k32.GetDriveTypeW(root)
                    if dtype == 3:  # DRIVE_FIXED
                        vols.append((L(f"Local Drive {letter}:", f"Lokales Laufwerk {letter}:"), root))
                    elif dtype == 2:  # DRIVE_REMOVABLE
                        vols.append((L(f"Removable Drive {letter}:", f"Wechseldatenträger {letter}:"), root))
                    elif dtype == 4:  # DRIVE_REMOTE
                        notes.append(L(f"Network drive {letter}: skipped", f"Netzlaufwerk {letter}: ausgelassen"))
        except Exception as exc:
            notes.append(L(f"Windows drive discovery limited ({exc})", f"Windows-Laufwerkserkennung eingeschränkt ({exc})"))
            sys_drive = os.environ.get("SystemDrive", "C:") + "\\"
            vols.append((L("System drive", "Systemlaufwerk"), sys_drive))
    elif sys.platform == "darwin":
        vols.append((L("Startup volume", "Startvolume"), "/"))
        try:
            root_dev = os.stat("/").st_dev
            if os.path.isdir("/Volumes"):
                for name in sorted(os.listdir("/Volumes")):
                    vp = os.path.join("/Volumes", name)
                    try:
                        st = os.lstat(vp)
                        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
                            continue
                        if st.st_dev == root_dev:
                            continue
                        if name.startswith(".") or "Time Machine" in name or "Backups" in name:
                            notes.append(L(f"Backup volume {vp} skipped", f"Backup-Volume {vp} ausgelassen"))
                            continue
                        vols.append((f"Volume {name}", vp))
                    except OSError:
                        notes.append(L(f"Volume {vp} not readable", f"Volume {vp} nicht lesbar"))
        except OSError:
            pass
    else:
        # Linux: parse /proc/self/mountinfo safely
        skip_fstypes = {
            "proc", "sysfs", "devtmpfs", "devpts", "tmpfs", "cgroup", "cgroup2",
            "autofs", "debugfs", "tracefs", "securityfs", "squashfs", "pstore",
            "efivarfs", "mqueue", "hugetlbfs", "configfs", "fusectl", "rpc_pipefs",
            "nfs", "nfs4", "cifs", "smb3", "sshfs", "overlay", "ramfs", "nsfs",
        }
        seen_devs: Set[int] = set()
        if os.path.isfile("/proc/self/mountinfo"):
            try:
                with open("/proc/self/mountinfo", "r", encoding="utf-8", errors="replace") as f:
                    for line in f:
                        if " - " not in line:
                            continue
                        left, right = line.split(" - ", 1)
                        lparts = left.split()
                        rparts = right.split()
                        if len(lparts) < 5 or not rparts:
                            continue
                        mp = lparts[4].replace("\\040", " ").replace("\\011", "\t")
                        fstype = rparts[0]
                        if fstype in skip_fstypes or fstype.startswith("fuse."):
                            if fstype in ("nfs", "nfs4", "cifs", "smb3") or fstype.startswith("fuse."):
                                notes.append(L(f"Mount {mp} ({fstype}) skipped", f"Mount {mp} ({fstype}) ausgelassen"))
                            continue
                        if mp.startswith(("/proc", "/sys", "/dev", "/snap")):
                            continue
                        try:
                            st = os.stat(mp)
                            if st.st_dev not in seen_devs:
                                seen_devs.add(st.st_dev)
                                vols.append((L(f"Filesystem {mp} ({fstype})", f"Dateisystem {mp} ({fstype})"), mp))
                        except OSError:
                            continue
            except OSError:
                vols.append((L("Root Filesystem", "Root-Dateisystem"), "/"))
        else:
            vols.append((L("Root Filesystem", "Root-Dateisystem"), "/"))

    return vols, notes


def discover_roots_for_mode(mode: str, explicit_paths: Sequence[str]) -> Tuple[List[Tuple[str, str]], List[str]]:
    """Return ([(label, root_path)], excluded_notes) according to mode and explicit paths."""
    if explicit_paths:
        roots: List[Tuple[str, str]] = []
        for p in explicit_paths:
            exp = os.path.expanduser(p)
            roots.append((L("Custom Path", "Expliziter Pfad"), exp))
        return roots, []

    runner_roots = [(k, p) for k, p in discover_runner_roots() if not is_cloud_sync_root(p) and not check_cloud_placeholder(p)]
    if mode == "only":
        return runner_roots, []

    home = os.path.expanduser("~")
    notes: List[str] = []
    combined: List[Tuple[str, str]] = list(runner_roots)
    seen: Set[str] = {os.path.realpath(p) for _, p in combined}

    def add_if_new(lbl: str, path: str) -> None:
        try:
            if is_unsafe_windows_path(path) or is_cloud_sync_root(path) or check_cloud_placeholder(path):
                return
            rp = os.path.realpath(path)
            if os.path.isdir(rp) and rp not in seen:
                seen.add(rp)
                combined.append((lbl, path))
        except OSError:
            pass

    if mode == "standard":
        for lbl, sub in (
            (L("User Models", "Persönliche Modelle"), os.path.join(home, "models")),
            (L("User Models", "Persönliche Modelle"), os.path.join(home, "Models")),
            ("Downloads", os.path.join(home, "Downloads")),
            ("Desktop", os.path.join(home, "Desktop")),
            (L("Documents", "Dokumente"), os.path.join(home, "Documents")),
        ):
            add_if_new(lbl, sub)
        # External mounted data volumes (skipping OS root in standard mode)
        vols, vnotes = discover_local_volumes()
        notes.extend(vnotes)
        sys_drive = (os.environ.get("SystemDrive", "C:") + "\\").lower() if os.name == "nt" else "/"
        for vlabel, vpath in vols:
            if vpath.lower() == sys_drive:
                continue
            add_if_new(vlabel, vpath)
        return combined, notes

    # mode == "deep": runner roots first (for fast early model visibility), then all mounted local volumes!
    vols, vnotes = discover_local_volumes()
    notes.extend(vnotes)
    for vlabel, vpath in vols:
        add_if_new(vlabel, vpath)
    return combined, notes


@dataclass
class DiscoveryStats:
    dirs_visited: int = 0
    files_seen: int = 0
    candidates_found: int = 0
    total_candidate_bytes: int = 0
    skipped_permission: int = 0
    skipped_cloud: int = 0
    skipped_special: int = 0
    skipped_system: int = 0
    skipped_notes: List[str] = field(default_factory=list)


def _resolve_hf_snapshot_link(link_path: str) -> Optional[str]:
    """Allow HF cache snapshot symlinks ONLY when they stay inside the repo's or shared hub's blobs/ folder."""
    try:
        os.readlink(link_path)  # Raises for regular files.
        norm = link_path.replace("\\", "/")
        if "/snapshots/" not in norm:
            return None
        repo_root = os.path.realpath(norm.split("/snapshots/", 1)[0])
        allowed_roots = [os.path.join(repo_root, "blobs")]
        repo_base = os.path.basename(repo_root)
        if repo_base.startswith(("models--", "datasets--", "spaces--")):
            allowed_roots.append(os.path.join(os.path.dirname(repo_root), "blobs"))
        # realpath also removes the \\?\ prefix that readlink returns for absolute links on Windows.
        real_target = os.path.realpath(link_path)
        if any(real_target.startswith(ar + os.sep) for ar in allowed_roots) and os.path.isfile(real_target):
            return real_target
    except OSError:
        return None
    return None


def _is_deep_system_skip(path: str) -> bool:
    """Skip virtual kernel paths & OS non-user partitions during deep scans (documented)."""
    norm = path.replace("\\", "/")
    if sys.platform == "darwin":
        if norm in ("/dev", "/net", "/home", "/cores", "/private/var/vm", "/System/Volumes/VM",
                    "/System/Volumes/Preboot", "/System/Volumes/Recovery", "/System/Volumes/Update",
                    "/System/Volumes/Data"):
            return True
        if norm.startswith(("/dev/", "/System/Volumes/VM/", "/System/Volumes/Preboot/",
                            "/System/Volumes/Recovery/", "/System/Volumes/Update/",
                            "/System/Library/", "/private/var/vm/")):
            return True
    elif os.name == "nt":
        low = norm.lower()
        if any(low.endswith("/" + f) for f in ("pagefile.sys", "hiberfil.sys", "swapfile.sys")):
            return True
        if "/windows/winsxs" in low or "/$recycle.bin" in low or "/system volume information" in low:
            return True
    else:
        if norm in ("/proc", "/sys", "/dev", "/snap") or norm.startswith(("/proc/", "/sys/", "/dev/", "/snap/")):
            return True
    return False


def discover_candidates(
    roots: Sequence[Tuple[str, str]],
    *,
    mode: str,
    explicit_mode: bool = False,
    ollama_blob_names: Optional[Dict[str, str]] = None,
    stop_event: Optional[threading.Event] = None,
    progress_cb: Optional[Callable[[DiscoveryStats, str], None]] = None,
) -> Tuple[List[ScanCandidate], DiscoveryStats]:
    """Walk roots safely, avoiding symlink loops, FIFOs and cloud hydration."""
    stats = DiscoveryStats()
    candidates: List[ScanCandidate] = []
    by_dev_ino: Dict[Tuple[int, int, str], ScanCandidate] = {}
    visited_dirs: Set[Tuple[int, int]] = set()
    deep = (mode == "deep")
    blob_map = ollama_blob_names or {}

    def _register_file(
        shown: str,
        real: str,
        st: os.stat_result,
        fmt_hint: str,
        source_tag: str,
        is_hf_link: bool = False,
    ) -> None:
        # One blob may serve multiple config roles or refer to different sibling files.
        identity = (st.st_dev, st.st_ino)
        key = (*identity, os.path.abspath(shown) if fmt_hint == "hf_config" else "")
        display_name = blob_map.get(real, shown)
        if key in by_dev_ino:
            existing = by_dev_ino[key]
            if display_name != existing.shown_path and display_name not in existing.aliases:
                existing.aliases.append(display_name)
            return
        cand = ScanCandidate(
            shown_path=display_name,
            real_path=real,
            fmt_hint=fmt_hint,
            source_tag=source_tag,
            size=st.st_size,
            dev_ino=identity,
            is_hf_link=is_hf_link,
        )
        by_dev_ino[key] = cand
        candidates.append(cand)
        stats.candidates_found += 1
        stats.total_candidate_bytes += st.st_size

    def _consider_file(fpath: str, fname: str, source_tag: str, in_blobs: bool, in_additional_tpl: bool) -> None:
        if is_unsafe_windows_path(fpath):
            stats.skipped_special += 1
            return
        try:
            lst = os.lstat(win_long_path(fpath))
        except PermissionError:
            stats.skipped_permission += 1
            return
        except OSError:
            return

        is_hf_link = False
        real = fpath
        st = lst
        if stat.S_ISLNK(lst.st_mode):
            hf_target = _resolve_hf_snapshot_link(fpath)
            if hf_target:
                try:
                    st = os.lstat(win_long_path(hf_target))
                    real = hf_target
                    is_hf_link = True
                except OSError:
                    return
            else:
                stats.skipped_special += 1
                return
        if not stat.S_ISREG(st.st_mode):
            stats.skipped_special += 1
            return
        ph = check_cloud_placeholder(real, st)
        if ph:
            stats.skipped_cloud += 1
            return

        stats.files_seen += 1
        low = fname.lower()
        ext = os.path.splitext(low)[1]

        # Decide whether to probe/admit this file
        want_probe = False
        named_modelfile = low.startswith("modelfile.") and ext not in (".ts", ".tsx", ".js", ".go", ".py", ".rs", ".md")

        if ext in MODEL_EXTENSIONS or ext in (".dill", ".strata", ".modelfile", ".jinja2") or low in MODEL_CONFIG_NAMES or named_modelfile or low.endswith(MODEL_INDEX_SUFFIXES):
            want_probe = True
        elif (in_additional_tpl or explicit_mode) and ext in _TEMPLATE_SUFFIXES:
            want_probe = True
        elif in_blobs and fname.startswith("sha256"):
            want_probe = True
        elif (ext in ARCHIVE_EXTENSIONS or ext == ".7z") and (deep or explicit_mode):
            want_probe = True
        elif deep and st.st_size >= 16:
            # Deep mode: sniff EVERY regular file >= 16 bytes for renamed AI formats!
            want_probe = True
        elif explicit_mode and (fpath == root or (st.st_size >= 16 and not ext)):
            want_probe = True

        if not want_probe:
            return

        # Avoid opening tiny unrelated non-model files in deep mode when obviously source/text unless model config
        if deep and ext not in MODEL_EXTENSIONS and ext not in ARCHIVE_EXTENSIONS and not in_blobs and low not in MODEL_CONFIG_NAMES and not low.endswith(MODEL_INDEX_SUFFIXES):
            if st.st_size < 24 and not named_modelfile and not low.endswith(_TEMPLATE_SUFFIXES + (".modelfile", ".7z", ".strata", ".dill")):
                return

        try:
            with SafeFileReader(real, byte_budget=4096) as sr:
                head = sr.read_at(0, 4096)
        except PermissionError:
            stats.skipped_permission += 1
            return
        except Exception:
            return

        if ext == ".dill" and head.startswith(b"\x90\xab\xcd\xef"):
            return  # Dart and Flutter build output uses the same extension.

        if ext == ".bin" and head.startswith(b"PK\x03\x04") and not (deep or explicit_mode):
            # Games and tools ship ordinary ZIP files as .bin. PyTorch requires a Pickle member.
            try:
                with SafeFileReader(real, byte_budget=16 << 20) as sr, _open_zip(_ArchiveView(sr)) as zf:
                    if not getattr(zf.fp, "truncated", False) and not any(
                            n.lower().endswith(_PICKLE_SUFFIXES) for n in zf.namelist()):
                        return
            except Exception:
                pass  # Report unreadable archives instead of hiding them.

        # Skip generic config.json files outside AI model folders (unless they contain AI model keys)
        if low == "config.json" and not explicit_mode:
            if not any(k in head for k in (b'"architectures"', b'"model_type"', b'"auto_map"', b'"quantization_config"', b'"vocab_size"')):
                return

        fmt = sniff_format_from_bytes(head, fname, st.st_size)
        if fmt is None:
            # In standard/only/explicit mode, still report explicitly named .gguf/.safetensors/.pt/.onnx/.keras
            if ext in (".gguf", ".safetensors", ".onnx", ".keras", ".h5", ".hdf5"):
                fmt = ext.lstrip(".") if ext not in (".h5", ".hdf5") else "hdf5"
            else:
                return
        _register_file(fpath, real, st, fmt, source_tag, is_hf_link=is_hf_link)

    for source_tag, root in roots:
        if stop_event and stop_event.is_set():
            break
        if not os.path.exists(win_long_path(root)):
            continue
        try:
            rst = os.lstat(win_long_path(root))
        except PermissionError:
            stats.skipped_permission += 1
            continue
        except OSError:
            continue

        if stat.S_ISREG(rst.st_mode) or stat.S_ISLNK(rst.st_mode):
            _consider_file(root, os.path.basename(root), source_tag, False, False)
            continue

        stack: List[str] = [root]
        while stack:
            if stop_event and stop_event.is_set():
                break
            cur = stack.pop()
            if not explicit_mode and is_cloud_sync_root(cur):
                stats.skipped_cloud += 1
                if len(stats.skipped_notes) < 20:
                    stats.skipped_notes.append(L(f"Cloud folder skipped: {cur}", f"Cloud-Ordner ausgelassen: {cur}"))
                continue
            if not explicit_mode and _is_deep_system_skip(cur):
                stats.skipped_system += 1
                continue
            if check_cloud_placeholder(cur):
                stats.skipped_cloud += 1
                continue
            if is_windows_reparse_point(cur) and cur != root:
                stats.skipped_special += 1
                continue
            try:
                dst = os.lstat(win_long_path(cur))
                if stat.S_ISLNK(dst.st_mode) and cur != root:
                    stats.skipped_special += 1
                    continue
                if not stat.S_ISDIR(dst.st_mode):
                    continue
                if cur != root and (dst.st_dev != rst.st_dev or os.path.ismount(cur)):
                    stats.skipped_system += 1
                    continue
                dkey = (dst.st_dev, dst.st_ino)
                if dkey in visited_dirs:
                    continue
                visited_dirs.add(dkey)
            except PermissionError:
                stats.skipped_permission += 1
                continue
            except OSError:
                continue

            stats.dirs_visited += 1
            if progress_cb and (stats.dirs_visited == 1 or stats.dirs_visited % 25 == 0):
                progress_cb(stats, cur)

            base_cur = os.path.basename(cur)
            in_blobs = (base_cur == "blobs")
            in_add_tpl = (base_cur == "additional_chat_templates")

            try:
                entries = []
                with os.scandir(win_long_path(cur)) as it:
                    for entry in it:
                        if stop_event is not None and stop_event.is_set():
                            break
                        entries.append(entry)
            except PermissionError:
                stats.skipped_permission += 1
                continue
            except OSError:
                continue

            subdirs: List[str] = []
            for entry in entries:
                if stop_event is not None and stop_event.is_set():
                    break
                ename = entry.name
                epath = os.path.join(cur, ename)
                try:
                    is_dir = entry.is_dir(follow_symlinks=False)
                except OSError:
                    continue
                if is_dir:
                    if ename == ".no_exist":
                        # Hugging Face Hub negative-cache directory holds 0-byte marker files only
                        continue
                    if not explicit_mode:
                        if deep:
                            if ename in DEEP_SKIP_DIRS_COMMON:
                                stats.skipped_system += 1
                                continue
                        else:
                            if ename in STANDARD_SKIP_DIRS:
                                stats.skipped_system += 1
                                continue
                            if sys.platform == "darwin" and ename.endswith(".app"):
                                stats.skipped_system += 1
                                continue
                            if os.name == "nt" and ename.lower() in ("windows", "program files", "program files (x86)", "programdata"):
                                # Keep runner subdirs already listed in roots
                                stats.skipped_system += 1
                                continue
                    subdirs.append(epath)
                else:
                    _consider_file(epath, ename, source_tag, in_blobs, in_add_tpl)

            # Push in reverse sorted order for deterministic traversal
            for sd in reversed(sorted(subdirs)):
                stack.append(sd)

    if progress_cb:
        progress_cb(stats, "")
    return candidates, stats


# --- Ollama Manifest & Template/System/Tensor-Layer Inspector ---

def _ollama_repo(name: str) -> str:
    return re.sub(r"^(?:registry\.ollama\.ai/|ollama\.com/)?(?:library/)?", "", name.lower())


def _ollama_layers(man: Dict[str, Any], broot: str, real_broot: str, model: str,
                   incomplete: Callable[[str, str], None]) -> Iterable[Any]:
    """Visit installed runner variants with one shared limit, including nested lists."""
    remaining = 64
    visited: Set[str] = set()

    def visit(doc: Dict[str, Any], parents: Set[str]) -> Iterable[Any]:
        nonlocal remaining
        layers = doc.get("layers")
        variants = doc.get("manifests")
        if isinstance(layers, list):
            yield from layers
        elif isinstance(variants, list) and variants:
            installed = False
            for entry in variants:
                if not remaining:
                    incomplete(model, L("Manifest list limit", "Manifestlisten-Limit"))
                    break
                remaining -= 1
                dm = OLLAMA_DIGEST_RE.fullmatch(str(entry.get("digest") or "")) if isinstance(entry, dict) else None
                if not dm:
                    yield entry  # Report the invalid digest alongside invalid layer references.
                    continue
                child = os.path.realpath(os.path.join(broot, "sha256-" + dm.group(1)))
                if (not real_broot or os.path.islink(broot) or not child.startswith(real_broot + os.sep)
                        or not os.path.isfile(child)):
                    continue  # Other runners need not be installed.
                installed = True
                if child in parents:
                    incomplete(model, L("Manifest cycle", "Zyklische Manifestliste"))
                    continue
                if child in visited:
                    continue
                visited.add(child)
                duplicates: List[str] = []
                sub = _safe_read_small_json(child, duplicates)
                if sub is None or duplicates:
                    incomplete(model, L("Unreadable or ambiguous manifest", "Unlesbares oder mehrdeutiges Manifest"))
                if sub is not None:
                    yield from visit(sub, parents | {child})
            if not installed:
                incomplete(model, L("Missing or inaccessible model component", "Modellbestandteil fehlt oder ist nicht zugänglich"))
        else:
            incomplete(model, L("Missing layer list", "Liste der Bestandteile fehlt"))
        if isinstance(doc.get("config"), dict):
            yield doc["config"]

    yield from visit(man, set())


def _account_ollama_models(names: Dict[str, str], candidates: Sequence[ScanCandidate],
                           rows: List[Dict[str, Any]]) -> None:
    # Raw tensor layers have no standalone format. Model blobs must have a reader.
    if not names:
        return
    checked = {c.dev_ino for c in candidates}
    for path, name in names.items():
        if name.endswith(" (Tensor-Layer)"):
            continue
        try:
            st = os.lstat(win_long_path(path))
            if (st.st_dev, st.st_ino) in checked:
                continue
        except OSError:
            pass
        rows.append({"modell": name, "art": "model", "unvollstaendig": True, "regeln": [],
                     "verdaechtig": [], "hinweise": [L("Model component not inspected", "Modellbestandteil nicht geprüft")]})


def scan_ollama_stores(
    roots: Sequence[Tuple[str, str]],
) -> Tuple[Dict[str, str], List[Dict[str, Any]], List[RuleFinding]]:
    """Parse Ollama manifests with strict SHA-256 digest validation (no path traversal!).

    Returns (blob_realpath_to_label, ollama_template_results, ollama_findings).
    """
    blob_names: Dict[str, str] = {}
    tpl_results: List[Dict[str, Any]] = []
    extra_findings: List[RuleFinding] = []
    seen_stores: Set[str] = set()
    # The same manifest can appear in manifests and manifests-v2 of one store.
    seen_manifests: Set[Tuple[str, str, str]] = set()

    def incomplete(model: str, reason: str) -> None:
        tpl_results.append({"modell": model, "art": "manifest", "unvollstaendig": True,
                            "verdaechtig": [], "hinweise": [reason], "regeln": []})

    for _, folder in roots:
        for store, folder_name in ((base, name) for base in (folder, os.path.join(folder, "models")) for name in ("manifests", "manifests-v2")):
            mroot = os.path.join(store, folder_name)
            broot = os.path.join(store, "blobs")
            if (is_cloud_sync_root(mroot) or is_unsafe_windows_path(mroot) or os.path.islink(store) or
                    os.path.islink(mroot) or not os.path.isdir(mroot) or check_cloud_placeholder(mroot)):
                continue
            rstore = os.path.realpath(mroot)
            if rstore in seen_stores:
                continue
            seen_stores.add(rstore)
            real_broot = os.path.realpath(broot) if os.path.isdir(broot) else ""

            for dirpath, subdirs, files in os.walk(mroot):
                subdirs[:] = [d for d in subdirs if not os.path.ismount(os.path.join(dirpath,d))
                              and not check_cloud_placeholder(os.path.join(dirpath,d))]
                for fn in sorted(files):
                    mp = os.path.join(dirpath, fn)
                    source: Optional[str] = mp
                    if os.path.islink(mp):
                        # manifests-v2 links to a blob. Follow it only to a digest name in this store.
                        source = os.path.realpath(mp)
                        if (not real_broot or os.path.islink(broot) or os.path.dirname(source) != real_broot
                                or not re.fullmatch(r"sha256-[0-9a-f]{64}", os.path.basename(source))):
                            source = None
                    duplicates: List[str] = []
                    man = _safe_read_small_json(source, duplicates) if source else None
                    if duplicates:
                        incomplete(os.path.relpath(mp, mroot), L("Duplicate manifest keys", "Doppelte Manifest-Schlüssel"))
                    if man is None:
                        incomplete(os.path.relpath(mp, mroot), L("Unreadable manifest", "Manifest nicht lesbar"))
                        continue
                    rel = os.path.relpath(mp, mroot).replace(os.sep, "/").split("/")
                    model_id = _ollama_repo("/".join(rel[:-1]))
                    model_name = f"{model_id}:{rel[-1]}"
                    identity = (real_broot, model_name, json.dumps(man, sort_keys=True))
                    if identity in seen_manifests:
                        continue
                    seen_manifests.add(identity)

                    # Check repo IOC
                    if model_id.lower() in KNOWN_MALICIOUS_REPOS:
                        extra_findings.append(RuleFinding(
                            id="IOC-003",
                            titel=L(f"Reported Malspark Ollama model: {model_name}", f"Gemeldetes Malspark-Ollama-Modell: {model_name}"),
                            kategorie="herkunft",
                            schweregrad="KRITISCH",
                            score=92,
                            konfidenz="hoch",
                            region=f"ollama:{model_name}",
                            beleg=KNOWN_MALICIOUS_REPOS[model_id.lower()],
                            bedeutung=L("This Ollama model comes from an account reported in the Malspark campaign.", "Dieses Ollama-Modell stammt aus einem im Malspark-Bericht gemeldeten Konto."),
                            aktion=L("Remove with 'ollama rm' after review and do not run.", "Modell sofort mit 'ollama rm' entfernen (nach Prüfung) und nicht starten."),
                        ))

                    layers = _ollama_layers(man, broot, real_broot, model_name, incomplete)
                    tensor_layer_count = 0
                    for layer in layers:
                        if not isinstance(layer, dict):
                            incomplete(model_name, L("Invalid layer description", "Ungültige Beschreibung eines Bestandteils"))
                            continue
                        digest = str(layer.get("digest") or "")
                        media = str(layer.get("mediaType") or "")
                        dm = OLLAMA_DIGEST_RE.fullmatch(digest)
                        if not dm:
                            extra_findings.append(RuleFinding(
                                id="REF-001",
                                titel=L(f"Invalid Ollama digest in manifest {model_name}", f"Ungültiger Ollama-Digest in Manifest {model_name}"),
                                kategorie="pfad_traversal",
                                schweregrad="AUFFÄLLIG",
                                score=75,
                                konfidenz="hoch",
                                region=mp,
                                beleg=L("Invalid SHA-256 reference", "Ungültige SHA-256-Referenz") + f" ({escape_terminal(digest, 80)})",
                                bedeutung=L("Tampered digest can cause path traversal in the blob directory.", "Manipulierter Digest kann Pfadausbrüche im Blob-Ordner verursachen."),
                                aktion=L("Do not trust this manifest; remove the model.", "Manifest nicht vertrauen und Modell entfernen."),
                            ))
                            continue

                        blob_file = os.path.join(broot, "sha256-" + dm.group(1))
                        real_blob = os.path.realpath(blob_file)
                        if (not real_broot or os.path.islink(broot) or not real_blob.startswith(real_broot + os.sep)
                                or not os.path.isfile(real_blob)):
                            incomplete(model_name, L("Missing or inaccessible model component", "Modellbestandteil fehlt oder ist nicht zugänglich"))
                            continue

                        if media.endswith((".model", ".adapter", ".projector", ".draft")):
                            blob_names[real_blob] = f"Ollama {model_name}"
                        elif media.endswith(".tensor"):
                            tensor_layer_count += 1
                            blob_names.setdefault(real_blob, f"Ollama {model_name} (Tensor-Layer)")
                        elif media.endswith((".template", ".system", ".messages")):
                            kind = media.rsplit(".", 1)[-1]
                            try:
                                # A UTF-8 character may span four bytes. Apply the limit after decoding.
                                limit = 4 * (MAX_TEMPLATE_CHARS + 1)
                                with SafeFileReader(real_blob, byte_budget=limit) as br:
                                    raw_t = br.read_at(0, min(br.size, limit))
                                    clipped = br.size > len(raw_t)
                                text = raw_t.decode("utf-8", errors="replace")
                            except Exception:
                                incomplete(model_name, L("Could not read template", "Vorlage nicht lesbar"))
                                continue
                            tf, t_strong, t_hints, t_sha, _ = analyze_template_text(text, f"Ollama {model_name} ({kind})")
                            tpl_results.append({
                                "modell": model_name,
                                "art": kind,
                                "store_root": os.path.normcase(os.path.abspath(store)),
                                "sha256": "" if clipped else t_sha[:16],
                                "unvollstaendig": clipped or any(f.id == "COV-001" for f in tf),
                                "verdaechtig": t_strong,
                                "hinweise": t_hints,
                                "regeln": [f.to_dict() for f in tf],
                            })
                            extra_findings.extend(tf)

                    if tensor_layer_count > 0:
                        tpl_results.append({
                            "modell": model_name,
                            "art": "tensor_info",
                            "store_root": os.path.normcase(os.path.abspath(store)),
                            "verdaechtig": [],
                            "hinweise": [L(f"Modern Ollama format with {tensor_layer_count} tensor layers", f"Neueres Ollama-Format mit {tensor_layer_count} Tensor-Layern (kein klassisches Einzel-GGUF)")],
                            "regeln": [],
                        })
    for finding in extra_findings:
        if finding.id in ("REF-001", "IOC-003"):
            tpl_results.append({"modell": finding.region, "art": "manifest",
                                "verdaechtig": [finding.titel], "hinweise": [],
                                "regeln": [finding.to_dict()]})
    return blob_names, tpl_results, extra_findings


# --- Cross-Platform Host IOC & AI Runner Exposure Checks ---

def run_host_checks(mode: str) -> List[HostCheckResult]:
    """Run read-only platform-specific IOC, persistence and runner exposure checks."""
    results: List[HostCheckResult] = []
    if mode == "only":
        results.append(HostCheckResult(
            id="HOST-SKIP", titel=L("System & persistence checks", "System- und Persistenzprüfungen"), plattform=safe_os_name(),
            status="AUSGELASSEN", details=L("Disabled in Only Scan (use Standard or Deep Scan)", "Im Only-Scan deaktiviert (nutze Standard- oder Deep-Scan)"),
        ))
        return results

    home = os.path.expanduser("~")
    env = os.environ

    # 1. Windows Malspark "ollie" traces & Run/RunOnce registry inspection
    if os.name == "nt":
        appdata = env.get("APPDATA", "").strip()
        temp_dir = env.get("TEMP", "").strip()
        sysroot = env.get("SystemRoot", "C:\\Windows").strip()
        win_checks = [
            ("WIN-OLLIE-DIR", L("Folder %APPDATA%\\ollie", "Ordner %APPDATA%\\ollie"), os.path.join(appdata, "ollie") if appdata else "", True),
            ("WIN-OLLIE-RAT", L("File %APPDATA%\\ollie\\rat.log", "Datei %APPDATA%\\ollie\\rat.log"), os.path.join(appdata, "ollie", "rat.log") if appdata else "", True),
            ("WIN-OLLIE-DEXE", L("File %TEMP%\\d.exe", "Datei %TEMP%\\d.exe"), os.path.join(temp_dir, "d.exe") if temp_dir else "", False),
            ("WIN-OLLIE-PS1", L("File %SystemRoot%\\Temp\\payload.ps1", "Datei %SystemRoot%\\Temp\\payload.ps1"), os.path.join(sysroot, "Temp", "payload.ps1"), True),
            ("WIN-OLLIE-TASK", L("File %TEMP%\\ollie_task.log", "Datei %TEMP%\\ollie_task.log"), os.path.join(temp_dir, "ollie_task.log") if temp_dir else "", True),
            ("WIN-OLLIE-CAM", L("File %TEMP%\\ollie_cam.bmp", "Datei %TEMP%\\ollie_cam.bmp"), os.path.join(temp_dir, "ollie_cam.bmp") if temp_dir else "", True),
        ]
        for cid, title, cpath, strong_name in win_checks:
            if not cpath:
                results.append(HostCheckResult(cid, title, "Windows", "AUSGELASSEN", L("Environment variable not set", "Umgebungsvariable nicht gesetzt")))
                continue
            if os.path.exists(cpath):
                regeln: List[RuleFinding] = []
                detail = L(f"Found at {cpath}", f"Gefunden unter {cpath}")
                status = "TREFFER"
                if os.path.isfile(cpath):
                    try:
                        with SafeFileReader(cpath, byte_budget=64 << 20) as sr:
                            sha = compute_sha256_file(sr)
                        if sha in KNOWN_MALICIOUS_FILE_SHA256:
                            detail = L(f"CONFIRMED IMPLANT (SHA-256 {sha[:16]}...)", f"BESTÄTIGTES IMPLANTAT (SHA-256 {sha[:16]}...)")
                            regeln.append(RuleFinding(
                                id="IOC-001", titel=L(f"Confirmed Malspark implant: {title}", f"Malspark-Implantat bestätigt: {title}"),
                                kategorie="host_ioc", schweregrad="KRITISCH", score=100, konfidenz="hoch",
                                region=cpath, beleg=detail,
                                bedeutung=L("Exact SHA-256 match for the Windows ollie trojan.", "Exakter SHA-256-Treffer auf den Windows-Trojaner ollie."),
                                aktion=L("Disconnect from network IMMEDIATELY and change passwords from another device!", "Rechner SOFORT vom Netzwerk trennen und Passwörter von einem anderen Gerät ändern!"),
                            ))
                        elif not strong_name:
                            status = "HINWEIS"
                            detail = L(f"Generic filename present (SHA-256 {sha[:16]}... does not match known d.exe)", f"Generischer Dateiname vorhanden (SHA-256 {sha[:16]}... stimmt nicht mit bekanntem d.exe überein)")
                            regeln.append(RuleFinding(
                                id="HOST-002", titel=L(f"Suspicious filename found: {title}", f"Verdächtiger Dateiname gefunden: {title}"),
                                kategorie="host_ioc", schweregrad="HINWEIS", score=35, konfidenz="niedrig",
                                region=cpath, beleg=detail,
                                bedeutung=L("d.exe is a generic name; hash differs from the known implant.", "Der Name d.exe ist generisch; der Hash weicht vom bekannten Implantat ab."),
                                aktion=L("Inspect this file as a precaution.", "Datei vorsichtshalber prüfen."),
                            ))
                    except Exception:
                        pass
                if not regeln and strong_name:
                    regeln.append(RuleFinding(
                        id="HOST-002", titel=L(f"Malspark campaign trace found: {title}", f"Malspark-Kampagnenspur gefunden: {title}"),
                        kategorie="host_ioc", schweregrad="KRITISCH", score=95, konfidenz="hoch",
                        region=cpath, beleg=detail,
                        bedeutung=L("Known artifact path of the Malspark/Mir2k campaign on Windows.", "Bekannter Artefaktpfad der Malspark-Mir2k-Kampagne auf diesem Windows-System."),
                        aktion=L("Disconnect from network, inspect system, and change passwords from another device.", "Rechner vom Netz trennen, System forensisch prüfen und Passwörter von Zweitgerät ändern."),
                    ))
                results.append(HostCheckResult(cid, title, "Windows", status, detail, cpath, regeln))
            else:
                results.append(HostCheckResult(cid, title, "Windows", "FERTIG", L("not found", "nicht gefunden"), cpath))

        # Read-only Windows Registry Run/RunOnce check via winreg
        try:
            import winreg  # type: ignore
            sus_reg: List[str] = []
            reg_denied = 0
            for hive_name, hive in (("HKCU", winreg.HKEY_CURRENT_USER), ("HKLM", winreg.HKEY_LOCAL_MACHINE)):
                for subk in (
                    r"Software\Microsoft\Windows\CurrentVersion\Run",
                    r"Software\Microsoft\Windows\CurrentVersion\RunOnce",
                ):
                    try:
                        with winreg.OpenKey(hive, subk, 0, winreg.KEY_READ) as k:
                            idx = 0
                            while True:
                                try:
                                    vname, vdata, _ = winreg.EnumValue(k, idx)
                                    idx += 1
                                    sval = str(vdata)
                                    if re.search(r"\\ollie\\|\\d\.exe\b|payload\.ps1|powershell[^\n]{0,80}-w(?:indowstyle)?\s+hidden", sval, re.I):
                                        sus_reg.append(f"{hive_name}\\{subk}\\{vname} -> {escape_terminal(sval, 90)}")
                                except OSError as exc:
                                    if getattr(exc, "winerror", None) != 259:  # ERROR_NO_MORE_ITEMS
                                        reg_denied += 1
                                    break
                    except FileNotFoundError:
                        continue
                    except OSError:
                        reg_denied += 1
            if sus_reg:
                rf = RuleFinding(
                    id="HOST-002", titel=L("Suspicious Windows autostart entry (Registry)", "Verdächtiger Windows-Autostart-Eintrag (Registry)"),
                    kategorie="host_ioc", schweregrad="KRITISCH", score=95, konfidenz="hoch",
                    region="Windows Registry Run", beleg="; ".join(sus_reg[:3]),
                    bedeutung=L("An autostart key points to a campaign artifact or hidden PowerShell.", "Ein Autostart-Schlüssel verweist auf ein Kampagnenartefakt oder versteckte PowerShell."),
                    aktion=L("Disconnect from network and inspect this autostart entry.", "Rechner vom Netz trennen und Autostart-Eintrag prüfen."),
                )
                results.append(HostCheckResult("WIN-REG", "Windows Autostart (Run/RunOnce)", "Windows", "TREFFER", L(f"{len(sus_reg)} suspicious entries", f"{len(sus_reg)} verdächtige Einträge"), regeln=[rf]))
            else:
                results.append(HostCheckResult("WIN-REG", "Windows Autostart (Run/RunOnce)", "Windows", "FEHLER" if reg_denied else "FERTIG",
                                               L("no suspicious entries", "keine verdächtigen Einträge") + (L(f" ({reg_denied} unreadable)", f" ({reg_denied} nicht lesbar)") if reg_denied else "")))
        except Exception as exc:
            results.append(HostCheckResult("WIN-REG", "Windows Autostart (Run/RunOnce)", "Windows", "AUSGELASSEN", str(exc)))
    else:
        results.append(HostCheckResult(
            "WIN-OLLIE", L("Windows campaign traces (Mir2k/ollie)", "Windows-Kampagnenspuren (Mir2k/ollie)"), "Windows",
            "ENTFÄLLT", L(f"This machine runs {safe_os_name()}", f"Dieser Rechner nutzt {safe_os_name()}"),
        ))
        # POSIX ollie config check (~/.config/ollie/rat.conf from YARA rule!)
        posix_ollie = os.path.join(home, ".config", "ollie")
        if os.path.exists(posix_ollie):
            rf = RuleFinding(
                id="HOST-002", titel=L("Malspark trace ~/.config/ollie found", "Malspark-Spur ~/.config/ollie gefunden"),
                kategorie="host_ioc", schweregrad="KRITISCH", score=95, konfidenz="hoch",
                region=posix_ollie, beleg=L(f"Path exists: {posix_ollie}", f"Pfad existiert: {posix_ollie}"),
                bedeutung=L("Configuration path of the ollie malware from published YARA rules.", "Konfigurationspfad der ollie-Schadsoftware aus den YARA-Signaturen."),
                aktion=L("Disconnect device from network and inspect system.", "Gerät vom Netz trennen und System prüfen."),
            )
            results.append(HostCheckResult("POSIX-OLLIE", L("POSIX ollie config (~/.config/ollie)", "POSIX ollie-Konfiguration (~/.config/ollie)"), safe_os_name(), "TREFFER", L("FOUND", "GEFUNDEN"), posix_ollie, [rf]))
        else:
            results.append(HostCheckResult("POSIX-OLLIE", L("POSIX ollie config (~/.config/ollie)", "POSIX ollie-Konfiguration (~/.config/ollie)"), safe_os_name(), "FERTIG", L("not found", "nicht gefunden"), posix_ollie))

    # 2. macOS LaunchAgents / LaunchDaemons read-only plistlib audit
    if sys.platform == "darwin":
        plist_dirs = [
            os.path.join(home, "Library", "LaunchAgents"),
            "/Library/LaunchAgents",
            "/Library/LaunchDaemons",
        ]
        checked = 0
        denied = 0
        hits: List[str] = []
        for pd in plist_dirs:
            if not os.path.isdir(pd):
                continue
            try:
                names = sorted(os.listdir(pd))
            except OSError:
                denied += 1
                continue
            for fn in names:
                if not fn.endswith(".plist"):
                    continue
                pp = os.path.join(pd, fn)
                try:
                    with SafeFileReader(pp, byte_budget=256 << 10) as sr:
                        pl = plistlib.loads(sr.read_at(0, min(sr.size, 256 << 10)))
                    checked += 1
                except PermissionError:
                    denied += 1
                    continue
                except Exception:
                    denied += 1
                    continue
                if not isinstance(pl, dict) or not isinstance(pl.get("ProgramArguments", []), list):
                    denied += 1
                    continue
                prog = str(pl.get("Program") or "")
                pargs = " ".join(str(x) for x in (pl.get("ProgramArguments") or []))
                combined = f"{prog} {pargs}"
                if re.search(r"/\.config/ollie|ollie_cam|technoarteng\.com|(?:curl|wget)[^\n]{0,80}\|\s*(?:ba)?sh\b|/dev/tcp/", combined, re.I):
                    hits.append(f"{fn}: {escape_terminal(combined, 90)}")
        if hits:
            rf = RuleFinding(
                id="HOST-002", titel=L("Suspicious macOS LaunchAgent/LaunchDaemon", "Verdächtiger macOS LaunchAgent/LaunchDaemon"),
                kategorie="host_ioc", schweregrad="KRITISCH", score=92, konfidenz="hoch",
                region="macOS LaunchAgents", beleg="; ".join(hits[:3]),
                bedeutung=L("Startup item contains campaign traces or suspicious download-pipe commands.", "Startobjekt enthält Kampagnenspuren oder verdächtige Download-Pipe-Befehle."),
                aktion=L("Review this startup item and disable it if unrecognized.", "Startobjekt prüfen und bei unbekannter Herkunft deaktivieren."),
            )
            results.append(HostCheckResult("MAC-LAUNCH", L("macOS startup items (LaunchAgents)", "macOS Startobjekte (LaunchAgents/Daemons)"), "macOS", "TREFFER", L(f"{len(hits)} matches in {checked} plists", f"{len(hits)} Treffer in {checked} Plists"), regeln=[rf]))
        else:
            extra = (L(f" ({denied} unreadable)", f" ({denied} nicht lesbar)") if denied else "")
            results.append(HostCheckResult("MAC-LAUNCH", L("macOS startup items (LaunchAgents)", "macOS Startobjekte (LaunchAgents/Daemons)"), "macOS", "FEHLER" if denied else "FERTIG", L(f"{checked} readable plists clean{extra}", f"{checked} zugängliche Plists unauffällig{extra}")))

    # 3. Linux systemd & autostart read-only audit
    if sys.platform.startswith("linux"):
        unit_dirs = [
            os.path.join(home, ".config", "autostart"),
            os.path.join(home, ".config", "systemd", "user"),
            "/etc/systemd/system",
        ]
        checked = 0
        hits = []
        denied = 0
        for ud in unit_dirs:
            if not os.path.isdir(ud):
                continue
            try:
                for fn in sorted(os.listdir(ud)):
                    if not fn.endswith((".service", ".desktop", ".conf")):
                        continue
                    up = os.path.join(ud, fn)
                    if not os.path.isfile(up):
                        continue
                    try:
                        # Unit aliases are symlinks to the packaged file. Masked units point to /dev/null.
                        with SafeFileReader(os.path.realpath(up), byte_budget=128 << 10) as sr:
                            txt = sr.read_at(0, min(sr.size, 128 << 10)).decode("utf-8", errors="replace")
                        checked += 1
                    except Exception:
                        denied += 1
                        continue
                    if re.search(r"/\.config/ollie|technoarteng\.com|(?:curl|wget)[^\n]{0,80}\|\s*(?:ba)?sh\b|/dev/tcp/", txt, re.I):
                        hits.append(f"{up}")
            except OSError:
                denied += 1
                continue
        if hits:
            rf = RuleFinding(
                id="HOST-002", titel=L("Suspicious Linux systemd/autostart file", "Verdächtige Linux systemd/Autostart-Datei"),
                kategorie="host_ioc", schweregrad="KRITISCH", score=92, konfidenz="hoch",
                region="Linux Autostart", beleg=", ".join(hits[:3]),
                bedeutung=L("Autostart entry contains suspicious download or campaign traces.", "Autostart-Eintrag enthält verdächtige Download- oder Kampagnenspuren."),
                aktion=L("Inspect this unit file.", "Unit-Datei prüfen."),
            )
            results.append(HostCheckResult("LIN-AUTO", "Linux systemd & Autostart", "Linux", "TREFFER", L(f"{len(hits)} matches in {checked} files", f"{len(hits)} Treffer in {checked} Dateien"), regeln=[rf]))
        else:
            results.append(HostCheckResult("LIN-AUTO", "Linux systemd & Autostart", "Linux", "FEHLER" if denied else "FERTIG", L(f"{checked} readable files clean", f"{checked} zugängliche Dateien unauffällig") + (L(f" ({denied} unreadable)", f" ({denied} nicht lesbar)") if denied else "")))

    # 4. AI Runner Network Exposure & MCP Config Check (all platforms)
    ollama_host = env.get("OLLAMA_HOST", "").strip()
    if ollama_host and re.search(r"(?:^|://)(?:0\.0\.0\.0|\[::\]|::(?::\d+)?)", ollama_host):
        rf = RuleFinding(
            id="HOST-001", titel=L("Ollama listens on all network interfaces (OLLAMA_HOST)", "Ollama lauscht auf allen Netzwerk-Schnittstellen (OLLAMA_HOST)"),
            kategorie="host_config", schweregrad="HINWEIS", score=22, konfidenz="hoch",
            region="OLLAMA_HOST", beleg=f"OLLAMA_HOST={escape_terminal(ollama_host, 60)}",
            bedeutung=L("Wildcard bind exposes Ollama to the local network without built-in authentication.", "Konfigurierte Wildcard-Bindung macht Ollama im lokalen Netz erreichbar (ohne eingebaute Authentifizierung)."),
            aktion=L("Bind to 127.0.0.1:11434 unless LAN access is intentional.", "Wenn nicht bewusst benötigt, auf 127.0.0.1:11434 beschränken."),
        )
        results.append(HostCheckResult("AI-OLLAMA-HOST", L("Ollama network bind (OLLAMA_HOST)", "Ollama Netzwerk-Bindung (OLLAMA_HOST)"), L("All", "Alle"), "HINWEIS", L(f"Wildcard set: {ollama_host}", f"Wildcard gesetzt: {ollama_host}"), regeln=[rf]))
    else:
        results.append(HostCheckResult("AI-OLLAMA-HOST", L("Ollama network bind (OLLAMA_HOST)", "Ollama Netzwerk-Bindung (OLLAMA_HOST)"), L("All", "Alle"), "FERTIG", L("Loopback / default (not bound to 0.0.0.0)", "Loopback / Standard (nicht auf 0.0.0.0 gesetzt)")))

    # Check LM Studio mcp.json & OpenClaw config if present
    mcp_paths = [
        ("LM Studio MCP", os.path.join(home, ".lmstudio", "mcp.json")),
        ("OpenClaw", os.path.join(home, ".openclaw", "openclaw.json")),
    ]
    mcp_checked = 0
    mcp_notes: List[str] = []
    mcp_errors: List[str] = []
    for mlabel, mpath in mcp_paths:
        if not os.path.isfile(mpath):
            continue
        cfg = _safe_read_small_json(mpath)
        if cfg is None:
            mcp_errors.append(L(f"{mlabel}: not strict JSON", f"{mlabel}: nicht als striktes JSON lesbar"))
            continue
        mcp_checked += 1
        servers = cfg.get("mcpServers") if isinstance(cfg.get("mcpServers"), dict) else {}
        if servers:
            shell_srv = [
                k for k, v in servers.items()
                if isinstance(v, dict) and str(v.get("command", "")).lower() in ("bash", "sh", "powershell", "pwsh", "cmd", "cmd.exe")
            ]
            if shell_srv:
                mcp_notes.append(f"{mlabel}: " + L("MCP server with shell access", "MCP-Server mit Befehlszugriff") + f" ({', '.join(shell_srv[:3])})")
    if mcp_errors:
        results.append(HostCheckResult("AI-MCP", L("MCP configuration", "MCP-Konfiguration"), L("All", "Alle"), "FEHLER", "; ".join(mcp_errors)))
    if mcp_notes:
        rf = RuleFinding(
            id="HOST-001", titel=L("Agent/MCP config exposes shell access", "Agenten-/MCP-Konfiguration mit Shell-Zugriff"),
            kategorie="host_config", schweregrad="HINWEIS", score=24, konfidenz="hoch",
            region="MCP-Konfiguration", beleg="; ".join(mcp_notes),
            bedeutung=L("Direct shell access allows poisoned chat templates to trigger system commands.", "Wenn ein KI-Agent direkten Shell-Zugriff hat, können vergiftete Chat-Vorlagen (wie timdedid) Befehle auslösen."),
            aktion=L("Keep command approval (human-in-the-loop) enabled in your agent.", "Befehls-Bestätigung (Human-in-the-Loop) im Agenten aktiviert lassen."),
        )
        results.append(HostCheckResult("AI-MCP", L("AI runner MCP configs", "KI-Runner MCP-Konfigurationen"), L("All", "Alle"), "HINWEIS", "; ".join(mcp_notes), regeln=[rf]))
    elif not mcp_errors:
        results.append(HostCheckResult("AI-MCP", L("AI runner MCP configs", "KI-Runner MCP-Konfigurationen"), L("All", "Alle"), "FERTIG", L(f"{mcp_checked} config(s) checked, no direct shell server", f"{mcp_checked} Konfigurationen geprüft, keine direkte Shell-Bindung")))

    return results


# --- Zero-Download Hugging Face Remote Scanner (--hf) ---

def parse_hf_spec(spec: str) -> Tuple[str, str, Optional[str]]:
    """Parse owner/repo, owner/repo/file.gguf or full huggingface.co URL."""
    s = spec.strip()
    revision = "main"
    only_file: Optional[str] = None
    if s.startswith(("http://", "https://")):
        u = urllib.parse.urlparse(s)
        if (u.hostname or "").lower() not in ("huggingface.co", "www.huggingface.co", "hf.co"):
            raise ValueError(L(f"Not a Hugging Face address: {spec}", f"Keine Hugging-Face-Adresse: {spec}"))
        parts = [urllib.parse.unquote(p) for p in u.path.strip("/").split("/") if p]
    else:
        parts = [p for p in s.strip("/").split("/") if p]
    if len(parts) < 2:
        raise ValueError(L(f"Invalid Hugging Face target: {spec}", f"Ungültiges Hugging-Face-Ziel: {spec}"))
    name, _, tag = parts[1].partition("@")
    repo = f"{parts[0]}/{name}"
    revision = tag or revision
    rest = parts[2:]
    if len(rest) >= 2 and rest[0] in ("blob", "resolve", "tree", "raw"):
        # Pull request revisions contain slashes: refs/pr/1.
        count = 3 if rest[1] == "refs" and len(rest) >= 4 else 1
        revision = "/".join(rest[1:1 + count])
        rest = rest[1 + count:]
    if rest:
        only_file = "/".join(rest)
    return repo, revision, only_file


def scan_hf_remote(
    spec: str,
    *,
    token: Optional[str] = None,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> List[Dict[str, Any]]:
    """Scan a Hugging Face repository without downloading full model weights."""
    import urllib.request
    repo, revision, only_file = parse_hf_spec(spec)
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    api = f"https://huggingface.co/api/models/{repo}/tree/{urllib.parse.quote(revision, safe='')}?recursive=1"
    tree: List[Any] = []
    remaining = 16 << 20
    page = api
    # Follow only same-tree links. Never forward a token to a server-supplied host.
    for _ in range(16):
        req = urllib.request.Request(page, headers=headers)
        with _HTTP_OPENER.open(req, timeout=45) as resp:
            body = resp.read(remaining + 1)
            remaining -= len(body)
            if remaining < 0:
                raise ScanLimitError("HF tree budget")
            batch = json.loads(body.decode("utf-8"))
            if not isinstance(batch, list):
                raise ValueError("Invalid HF tree")
            tree.extend(batch)
            link = getattr(resp, "headers", {}).get("Link", "")
        match = re.search(r'<([^>]+)>;\s*rel="next"', link)
        if not match:
            break
        page = match[1]
        if not page.startswith(api.split("?", 1)[0] + "?"):
            raise ValueError("Invalid HF tree link")
    else:
        raise ScanLimitError("HF tree page limit")

    results: List[Dict[str, Any]] = []
    if not isinstance(tree, list):
        raise ValueError(L("Unexpected Hugging Face API response", "Unerwartete Antwort der Hugging-Face-API"))

    skipped: List[str] = []
    gguf_chunk = 1 << 20
    for entry in tree:
        if not isinstance(entry, dict) or entry.get("type") != "file":
            continue
        path = str(entry.get("path", ""))
        normalized = path.replace("\\", "/")
        if ".." in normalized.split("/") or normalized.startswith("/") or re.match(r"^[A-Za-z]:", normalized):
            item = {"datei": path, "pfad": path, "format": "HF", "groesse": 0, "gelesene_bytes": 0}
            results.append(_finalize_artifact_result(item, [_risk("REF-001", "HF", L("Unsafe download path", "Unsicherer Downloadpfad"), path)], {"path": "vollständig"}))
            continue
        low = path.lower()
        if only_file and path != only_file:
            continue
        size = int((entry.get("lfs") or {}).get("size") or entry.get("size") or 0)
        url = f"https://huggingface.co/{repo}/resolve/{urllib.parse.quote(revision, safe='')}/{urllib.parse.quote(path, safe='/')}"
        label = f"{repo}/{path}"

        is_gguf_f = low.endswith(".gguf")
        is_st_f = low.endswith(".safetensors")
        is_tpl_f = (
            os.path.basename(low) in ("tokenizer_config.json", "chat_template.jinja", "chat_template.json", "config.json")
            or (low.startswith("additional_chat_templates/") and low.endswith(_TEMPLATE_SUFFIXES))
        )
        if not (is_gguf_f or is_st_f or is_tpl_f):
            if os.path.splitext(low)[1] in MODEL_EXTENSIONS:
                skipped.append(path)
            continue

        if progress_cb:
            progress_cb(f"HF Remote: {path}")
        try:
            if is_gguf_f:
                with SafeRemoteReader(url, size, token=token, chunk=gguf_chunk) as rr:
                    res = scan_gguf(rr, label, mode="only", progress_cb=progress_cb)
                    # Quantizations of one model have nearly identical header sizes.
                    gguf_chunk = max(gguf_chunk, rr.needed + (64 << 10))
            elif is_st_f:
                with SafeRemoteReader(url, size, token=token, chunk=256 << 10) as rr:
                    res = scan_safetensors(rr, label, mode="only", progress_cb=progress_cb)
            else:
                cap = min(size, 4 << 20) if size > 0 else (4 << 20)
                data, reported_size = http_fetch_range_strict(url, 0, max(0, cap - 1), token=token)
                txt = data.decode("utf-8", errors="replace")
                res = {
                    "datei": label, "format": "HF-Remote-Konfiguration", "groesse": size or len(data),
                    "gelesene_bytes": len(data), "befunde": [], "hinweise": [],
                }
                r_findings: List[RuleFinding] = []
                remote_cov = Coverage()
                remote_cov["remote_text"] = "unvollständig" if len(data) < max(size, reported_size or 0) else "vollständig"
                if low.endswith(_TEMPLATE_SUFFIXES):
                    tf, _, _, _, _ = analyze_template_text(txt, path)
                    r_findings.extend(tf)
                elif low.endswith(".json"):
                    try:
                        obj, duplicates = _json_loads_check_dups(txt, constants=True)
                        if duplicates or not isinstance(obj, dict):
                            remote_cov["remote_text"] = "unvollständig"
                        if isinstance(obj, dict):
                            if "chat_template" in obj:
                                _check_named_templates(obj["chat_template"], path, r_findings, remote_cov, "remote_text")
                            if os.path.basename(low) == "config.json" and isinstance(obj.get("auto_map"), dict) and obj["auto_map"]:
                                for ref in _auto_map_refs(obj["auto_map"]):
                                    if "--" in ref:
                                        r_findings.append(_second_repository(ref, path, (repo.split("/")[0],)))
                                        remote_cov["auto_map:" + escape_terminal(ref, 80)] = "unvollständig"
                                r_findings.append(RuleFinding(
                                    id="REPO-001", titel=L("Remote model requires custom Python code (auto_map)", "Remote-Modell erfordert eigenen Code (auto_map)"),
                                    kategorie="code", schweregrad="HINWEIS", score=38, konfidenz="hoch",
                                    region=path, beleg=", ".join(list(obj["auto_map"].keys())[:4]),
                                    bedeutung=L("Opening this model requires allowing external code.", "Erfordert trust_remote_code beim Laden."),
                                    aktion=L("Inspect Python files in the repo before downloading.", "Python-Dateien im Repo vor Download prüfen."),
                                ))
                    except ValueError as exc:
                        raise ValueError(L("Cannot read remote JSON", "Entfernte JSON-Datei nicht lesbar")) from exc
                res = _finalize_artifact_result(res, r_findings, remote_cov)

            res["pfad"] = url
            res["revision"] = revision
            prov = classify_provenance(f"models--{repo.replace('/', '--')}/{path}", url, [], res.get("sha256"))
            if prov["klasse"] != "gemeldetes_repo":
                prov["grundlage"] = L("Hugging Face repository address", "Adresse des Hugging-Face-Projekts")
            res["herkunft"] = prov
            if repo.lower() in KNOWN_MALICIOUS_REPOS:
                rf = RuleFinding(
                    id="IOC-003", titel=L("Reported Malspark repository on Hugging Face", "Gemeldetes Malspark-Repository auf Hugging Face"),
                    kategorie="herkunft", schweregrad="KRITISCH", score=94, konfidenz="hoch",
                    region=repo, beleg=KNOWN_MALICIOUS_REPOS[repo.lower()],
                    bedeutung=L("This repository is documented in the Malspark report as a malware source.", "Dieses Repository ist im Malspark-Bericht als Schadsoftware-Quelle dokumentiert."),
                    aktion=L("Do NOT download!", "Nicht herunterladen!"),
                )
                res["regeln"].insert(0, rf.to_dict())
                res["befunde"].insert(0, f"[IOC-003] {rf.titel}: {rf.beleg}")
                res["status"] = "AUFFÄLLIG"
                res["schweregrad"] = "KRITISCH"
                res["risiko_score"] = max(res.get("risiko_score") or 0, 94)
            results.append(res)
        except Exception as exc:
            denied = not token and getattr(exc, "code", None) in (401, 403)
            hint = L("Access denied. Accept the model terms and set HF_TOKEN.",
                     "Zugriff verweigert. Modellbedingungen akzeptieren und HF_TOKEN setzen.") if denied else str(exc)
            results.append({
                "datei": label, "pfad": url, "format": "HF-Remote", "groesse": size,
                "gelesene_bytes": 0, "status": "FEHLER", "schweregrad": "FEHLER",
                "risiko_score": None, "befunde": [], "hinweise": [escape_terminal(hint, 200)],
                "regeln": [], "abdeckung": {"remote": "fehlerhaft"},
            })
            if denied:
                skipped.clear()
                break  # Every other file would fail the same way.
    if skipped:
        names = ", ".join(escape_terminal(os.path.basename(p), 48) for p in skipped[:3])
        inspected = any(r["status"] != "FEHLER" for r in results)
        row = _finalize_artifact_result(
            {"datei": repo, "pfad": f"https://huggingface.co/{repo}", "format": "HF-Remote", "groesse": 0,
             "gelesene_bytes": 0, "revision": revision},
            [], {"remote": "unvollständig"}, unclear_reason=L(
                f"{len(skipped)} weight file(s) can only be checked after download: {names}",
                f"{len(skipped)} Gewichtsdatei(en) erst nach dem Download prüfbar: {names}"))
        if not inspected:
            # Nothing was checked, so the target itself still counts as failed.
            row.update(status="FEHLER", schweregrad="FEHLER", risiko_score=None)
        results.append(row)
    return results


# =============================================================================
# 9. RICH VISUAL TERMINAL RENDERER (ZERO DEPENDENCIES, WINDOWS VT100, LIVE UI)
# =============================================================================

_SPINNER_UNI = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
_SPINNER_ASC = ("|", "/", "-", "\\")


class TerminalUI:
    """Single-owner visual terminal renderer with live progress, cards and pipe safety."""

    def __init__(
        self,
        *,
        stream: Any = None,
        no_color: bool = False,
        verbose: bool = False,
        quiet: bool = False,
    ) -> None:
        self.stream = stream if stream is not None else sys.stdout
        self.verbose = verbose
        self.quiet = quiet
        self.is_tty = bool(getattr(self.stream, "isatty", lambda: False)())
        self._win_handle: Any = None
        self._win_old_mode: Optional[int] = None
        self._vt_ok = self._init_windows_vt() if (os.name == "nt" and self.is_tty) else self.is_tty
        env_no_color = bool(os.environ.get("NO_COLOR")) or os.environ.get("TERM", "").lower() == "dumb"
        self.use_color = bool(self._vt_ok and not no_color and not env_no_color)
        self.use_live = bool(self._vt_ok and not quiet)
        enc = (getattr(self.stream, "encoding", None) or "utf-8").lower()
        self.use_unicode = ("utf" in enc)
        self._status_lines = 0
        self._last_draw = 0.0
        self._last_pipe_log = time.monotonic()
        self._spin_idx = 0
        self._closed = False

        # Box & bar glyphs
        if self.use_unicode:
            self.tl, self.tr, self.bl, self.br, self.hz, self.vt = "┌", "┐", "└", "┘", "─", "│"
            self.bfull, self.bempty = "█", "░"
            self.chk, self.act, self.dot = "✓", "▶", "·"
            self.spinner = _SPINNER_UNI
        else:
            self.tl, self.tr, self.bl, self.br, self.hz, self.vt = "+", "+", "+", "+", "-", "|"
            self.bfull, self.bempty = "#", "."
            self.chk, self.act, self.dot = "v", ">", "|"
            self.spinner = _SPINNER_ASC

    def _init_windows_vt(self) -> bool:
        try:
            k32 = _win_api()
            std_id = -12 if self.stream is sys.stderr else -11
            handle = k32.GetStdHandle(std_id)
            if handle in (None, 0, -1, ctypes.c_void_p(-1).value):
                return False
            mode = ctypes.c_uint32()
            if not k32.GetConsoleMode(handle, ctypes.byref(mode)):
                return False
            self._win_handle = handle
            self._win_old_mode = mode.value
            # ENABLE_PROCESSED_OUTPUT (0x0001) | ENABLE_VIRTUAL_TERMINAL_PROCESSING (0x0004)
            new_mode = mode.value | 0x0001 | 0x0004
            if not k32.SetConsoleMode(handle, new_mode):
                return False
            return True
        except Exception:
            return False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.clear_live()
            if self.use_live:
                self._raw("\x1b[?25h")  # Restore cursor visibility
            if self.use_color:
                self._raw("\x1b[0m")
            self.stream.flush()
        except Exception:
            pass
        if os.name == "nt" and self._win_handle is not None and self._win_old_mode is not None:
            try:
                _win_api().SetConsoleMode(self._win_handle, self._win_old_mode)
            except Exception:
                pass

    def width(self) -> int:
        try:
            cols = shutil.get_terminal_size((84, 24)).columns
        except Exception:
            cols = 84
        return max(36, min(cols - 1, 116))

    def c(self, text: str, code: str) -> str:
        if not self.use_color or not code:
            return text
        return f"\x1b[{code}m{text}\x1b[0m"

    def _raw(self, s: str) -> None:
        try:
            self.stream.write(s)
        except UnicodeEncodeError:
            enc = getattr(self.stream, "encoding", None) or "ascii"
            self.stream.write(s.encode(enc, errors="replace").decode(enc, errors="replace"))

    def clear_live(self) -> None:
        if self.use_live and self._status_lines > 0:
            for _ in range(self._status_lines):
                self._raw("\x1b[1A\x1b[2K\r")
            self._status_lines = 0

    def println(self, line: str = "") -> None:
        self.clear_live()
        self._raw(line + "\n")
        self.stream.flush()

    def draw_live(self, lines: List[str], *, force: bool = False) -> None:
        now = time.monotonic()
        if not self.use_live:
            if not self.quiet and lines and (now - self._last_pipe_log >= 12.0):
                self._last_pipe_log = now
                self._raw("  [Status] " + strip_ansi(lines[0]) + "\n")
                self.stream.flush()
            return
        if not force and (now - self._last_draw) < 0.12:
            return
        self._last_draw = now
        self._spin_idx = (self._spin_idx + 1) % len(self.spinner)
        self.clear_live()
        w = self.width()
        written = 0
        for ln in lines:
            if cell_width(ln) > w:
                ln = truncate_middle(strip_ansi(ln), w)
            self._raw(ln + "\x1b[K\n")
            written += 1
        self._status_lines = written
        self.stream.flush()

    def badge(self, sev: str) -> str:
        lbl = tr_sev(sev) if sev in ("OK", "HINWEIS", "AUFFÄLLIG", "KRITISCH", "UNKLAR", "FEHLER") else tr_host_status(sev)
        styles = {
            "OK": "32;1",
            "HINWEIS": "36;1",
            "AUFFÄLLIG": "33;1",
            "KRITISCH": "97;41;1",
            "UNKLAR": "35;1",
            "FEHLER": "31;1",
            "FERTIG": "32",
            "TREFFER": "97;41;1",
            "AUSGELASSEN": "90",
            "ENTFÄLLT": "90",
        }
        code = styles.get(sev, "37")
        pad_w = 11 if sev in ("FERTIG", "TREFFER", "AUSGELASSEN", "ENTFÄLLT") else 10
        txt = f"[{lbl}]".ljust(pad_w + 2)
        return self.c(txt, code)

    def _box(self, title: str, rows: List[Tuple[str, str]], border_code: str = "36") -> None:
        w = self.width()
        inner = w - 2
        t_clean = escape_terminal(title, max_len=inner - 6)
        top_fill = max(0, inner - cell_width(t_clean) - 3)
        top = f"{self.tl}{self.hz} {t_clean} {self.hz * top_fill}{self.tr}"
        self.println(self.c(top, border_code))
        for k, v in rows:
            if not k:
                # Full-width line
                for chunk in _wrap_cells(v, inner - 2):
                    pad = max(0, inner - 2 - cell_width(chunk))
                    self.println(f"{self.c(self.vt, border_code)} {chunk}{' ' * pad} {self.c(self.vt, border_code)}")
            else:
                k_disp = f"{k:<12}"
                k_col = self.c(k_disp, "1")
                val_w = max(16, inner - 15)
                wrapped = _wrap_cells(v, val_w)
                for i, chunk in enumerate(wrapped):
                    prefix = k_col if i == 0 else (" " * 12)
                    used = 12 + 1 + cell_width(chunk)
                    pad = max(0, inner - 2 - used)
                    self.println(f"{self.c(self.vt, border_code)} {prefix} {chunk}{' ' * pad} {self.c(self.vt, border_code)}")
        self.println(self.c(f"{self.bl}{self.hz * inner}{self.br}", border_code))

    def show_banner(
        self,
        *,
        mode_label: str,
        scope_desc: str,
        modules_desc: str,
        net_desc: str,
        cloud_guard: str,
    ) -> None:
        if self.quiet:
            return
        os_info = f"{safe_platform_info()} {self.dot} {safe_hostname()}"
        self._box(
            f"GGUF-Check {VERSION}   [{mode_label}]",
            [
                (L("System", "System"), escape_terminal(os_info, 90)),
                (L("Scope", "Suchbereich"), scope_desc),
                (L("Checks", "Prüfmodule"), modules_desc),
                (L("Cloud guard", "Cloud-Schutz"), cloud_guard),
                (L("Mode", "Modus"), L(f"Read-only (never loads models) {self.dot} Network: {net_desc}", f"Nur lesend (startet kein Modell) {self.dot} Netzwerk: {net_desc}")),
            ],
            border_code="36;1",
        )
        self.println()

    def show_phase(self, num: int, total: int, title: str) -> None:
        if self.quiet:
            return
        self.println(self.c(f"{num}/{total}  {title}", "1;36"))

    def _display_path(self, p: str) -> str:
        p = escape_terminal(p, 0)
        home = os.path.expanduser("~")
        if home and home != "~" and (p == home or p.startswith(home + os.sep)):
            return "~" + p[len(home):]
        return p

    def _short_fmt(self, fmt: str) -> str:
        short_map = {
            "HF/Runner-Konfiguration": "HF-Config",
            "HF Tokenizer-Konfiguration": "HF-Token",
            "HF/MLX Modell-Konfiguration": "HF-Config",
            "HF Shard-Index": "HF-Index",
            "Chat-Vorlage (.jinja)": "Jinja",
            "Ollama Modelfile": "Modelfile",
            "Keras (.keras)": "Keras",
            "HDF5/Keras (.h5)": "HDF5",
            "PyTorch-ZIP": "PyTorch",
            "Komprimiertes Pickle/Joblib": "Joblib",
            "Windows-PE (IOC-Prüfung)": "Win-PE",
        }
        return short_map.get(fmt, fmt)

    def show_file_line(self, res: Dict[str, Any]) -> None:
        sev = res.get("schweregrad", res.get("status", "OK"))
        if self.quiet and sev in ("OK", "HINWEIS"):
            return
        w = self.width()
        fmt_tag = f"[{self._short_fmt(str(res.get('format', 'GGUF')))}]"
        sz_str = fmt_size(res.get("groesse", 0))
        name_budget = max(18, w - 30 - len(fmt_tag))
        name = truncate_middle(self._display_path(str(res.get("datei", ""))), name_budget)
        pad = max(1, name_budget - cell_width(name))
        self.println(f"  {self.badge(sev)} {name}{' ' * pad} {self.c(fmt_tag, '90')}  {sz_str:>9}")

        if sev in ("AUFFÄLLIG", "KRITISCH") or (self.verbose and sev == "HINWEIS"):
            self.show_finding_card(res)
        elif sev in ("UNKLAR", "FEHLER"):
            for h in res.get("hinweise", [])[:3]:
                self.println(f"               {self.c(self.dot, '35')} {escape_terminal(h, w - 18)}")

    def show_finding_card(self, res: Dict[str, Any]) -> None:
        sev = res.get("schweregrad", "AUFFÄLLIG")
        bcode = "31;1" if sev == "KRITISCH" else ("33;1" if sev == "AUFFÄLLIG" else "36")
        score = res.get("risiko_score")
        regeln = res.get("regeln", [])
        if score is not None:
            filled = max(0, min(10, int(round(score / 10.0))))
            bar = f"[{self.bfull * filled}{self.bempty * (10 - filled)}] {score}/100"
        else:
            bar = L("unscored", "nicht bewertbar")
        rule_ids = ", ".join(dict.fromkeys(r["id"] for r in regeln)) or "-"
        top_r = regeln[0] if regeln else None
        unique_belege = list(dict.fromkeys(escape_terminal(r["beleg"], 150) for r in regeln if r.get("beleg")))
        belege = " | ".join(unique_belege[:3]) if unique_belege else "; ".join(res.get("befunde", [])[:2])
        bedeutung = top_r["bedeutung"] if top_r else L("Suspicious pattern detected in model file.", "Auffälligkeit in Modelldatei erkannt.")
        aktion = top_r["aktion"] if top_r else L("Do not run this file. Verify its source first.", "Datei nicht starten und Herkunft prüfen.")
        prov = res.get("herkunft", {})
        herk = f"{prov.get('anbieter', L('unknown', 'unbekannt'))} ({prov.get('grundlage', '')})" if prov else L("unknown", "unbekannt")

        rows = [
            (L("Priority", "Priorität"), f"{bar}  " + L("(action priority, not a percentage probability)", "(Handlungspriorität, keine Prozent-Wahrscheinlichkeit)")),
            (L("Format", "Format"), f"{tr_fmt(str(res.get('format', '?')))} {self.dot} {fmt_size(res.get('groesse', 0))}"),
            (L("Rules", "Regeln"), rule_ids),
            (L("Evidence", "Beleg"), belege or "-"),
            (L("Meaning", "Bedeutung"), bedeutung),
            (L("Origin", "Herkunft"), escape_terminal(herk)),
            (L("Next step", "Aktion"), aktion),
        ]
        self._box(f"{tr_sev(sev)} {self.dot} {truncate_middle(str(res.get('datei', '')), 48)}", rows, border_code=bcode)

    def show_progress_dashboard(
        self,
        *,
        done: int,
        total: int,
        elapsed: float,
        total_model_bytes: int,
        read_bytes: int,
        active_file: str,
        active_step: str,
        extra_active: int,
        counts: Dict[str, int],
    ) -> None:
        if self.quiet:
            return
        w = self.width()
        pct = int(done * 100 / max(1, total))
        bar_w = 24 if w >= 96 else (18 if w >= 72 else 12)
        fill = int(round(bar_w * done / max(1, total)))
        bar = self.c(self.bfull * fill, "36;1") + self.c(self.bempty * (bar_w - fill), "90")
        eta_str = ""
        if done > 0 and done < total and elapsed > 0.5:
            eta = (elapsed / done) * (total - done)
            eta_str = f" {self.dot} " + L(f"ETA ~{fmt_secs(eta)}", f"Rest ~{fmt_secs(eta)}")
        sp = self.spinner[self._spin_idx % len(self.spinner)]
        line1 = f"  {sp} [{bar}] {pct:3d}% {self.dot} {fmt_int(done)}/{fmt_int(total)} {L('files', 'Dateien')} {self.dot} {fmt_secs(elapsed)}{eta_str}"
        line2 = f"    {L('Size', 'Dateigröße')} {fmt_size(total_model_bytes)} {self.dot} {L('read', 'gelesen')} {fmt_size(read_bytes)}"
        extra_txt = (f" (+{extra_active} {L('more', 'weitere')})" if extra_active > 0 else "")
        step_disp = escape_terminal(active_step, 34)
        af_budget = max(14, w - 16 - cell_width(step_disp) - cell_width(extra_txt))
        af_disp = truncate_middle(self._display_path(active_file), af_budget) if active_file else L("Finishing...", "Abschluss...")
        line3 = f"    {self.c(L('Active', 'Aktiv'), '1')}  {af_disp} {self.dot} {step_disp}{extra_txt}"
        stages = [
            (L("Header", "Kopf"), ("header", "dateikopf", "start", "starte")),
            (L("Template", "Vorlage"), ("template", "vorlage")),
            (L("Padding", "Padding"), ("padding", "auffüllung")),
            (L("Gaps", "Lücken"), ("gap", "lücken")),
            (L("EOF", "Dateiende"), ("eof", "tail", "dateiende", "overlay")),
            ("Zero-Scale", ("zero-scale",)),
            ("Tokenizer", ("tokenizer",)),
            ("SHA-256", ("sha-256",)),
        ]
        step_low = active_step.lower()
        cur_idx = -1
        for si, (_, keys) in enumerate(stages):
            if any(k in step_low for k in keys):
                cur_idx = si
                break
        lines_out = [line1, line2, line3]
        if cur_idx >= 0 and w >= 68:
            trail_parts = []
            for si, (slbl, _) in enumerate(stages):
                if si < cur_idx:
                    trail_parts.append(self.c(f"[{self.chk}] {slbl}", "32"))
                elif si == cur_idx:
                    trail_parts.append(self.c(f"[{self.act}] {slbl}", "36;1"))
                else:
                    trail_parts.append(self.c(f"[ ] {slbl}", "90"))
            start_win = max(0, cur_idx - 4) if cur_idx >= 5 else 0
            lines_out.append("    " + " ".join(trail_parts[start_win:start_win + 6]))
        line4 = (
            f"    {self.c(tr_sev('OK') + ' ' + str(counts.get('OK', 0)), '32')} {self.dot} "
            f"{self.c(tr_sev('HINWEIS') + ' ' + str(counts.get('HINWEIS', 0)), '36')} {self.dot} "
            f"{self.c(tr_sev('AUFFÄLLIG') + ' ' + str(counts.get('AUFFÄLLIG', 0)), '33;1')} {self.dot} "
            f"{self.c(tr_sev('KRITISCH') + ' ' + str(counts.get('KRITISCH', 0)), '31;1')} {self.dot} "
            f"{self.c(tr_sev('UNKLAR') + ' ' + str(counts.get('UNKLAR', 0)), '35')} {self.dot} "
            f"{self.c(tr_sev('FEHLER') + ' ' + str(counts.get('FEHLER', 0)), '31')}"
        )
        lines_out.append(line4)
        self.draw_live(lines_out)

    def show_summary(
        self,
        *,
        results: List[Dict[str, Any]],
        ollama_tpls: List[Dict[str, Any]],
        host_checks: List[HostCheckResult],
        disc_stats: DiscoveryStats,
        elapsed: float,
        exit_code: int,
        interrupted: bool = False,
    ) -> None:
        self.clear_live()
        sev_counts: Dict[str, int] = collections.Counter()
        prov_counts: Dict[str, int] = collections.Counter()
        total_size = 0
        total_read = 0
        for r in results:
            sev_counts[r.get("schweregrad", r.get("status", "OK"))] += 1
            total_size += int(r.get("groesse", 0))
            total_read += int(r.get("gelesene_bytes", 0))
            pk = (r.get("herkunft") or {}).get("klasse", "unbekannt")
            prov_counts[pk] += 1

        if not self.quiet and results:
            self.println()
            self.println(self.c(L("Model Origin Summary", "Herkunft der gefundenen Modelle"), "1;36"))
            prov_rows = [
                (L("Known malicious (SHA-256)", "Bekannt bösartig (SHA-256)"), prov_counts.get("bekannt_boesartig", 0), L("Exact cryptographic hash match", "Exakter kryptografischer Hash-Treffer"), True),
                (L("Reported campaign repo", "Gemeldetes Kampagnen-Repo"), prov_counts.get("gemeldetes_repo", 0), L("Repo listed in Malspark report", "Exakter Repo-Name aus Malspark-Bericht"), True),
                (L("Known publisher (path)", "Bekannter Anbieter (Pfad)"), prov_counts.get("bekannter_anbieter_pfad", 0), L("Folder name only, not cryptographic proof", "Name im lokalen Pfad, kein kryptografischer Beweis"), False),
                (L("Unknown / Other", "Unbekannt / Sonstige"), prov_counts.get("unbekannt", 0), L("Local filename or metadata only", "Nur lokaler Dateiname oder eigene Metadaten"), False),
            ]
            for lbl, cnt, basis, is_danger in prov_rows:
                if cnt > 0 or lbl.startswith(("Unknown", "Unbekannt")):
                    c_str = self.c(f"{cnt:>5}", "31;1" if (is_danger and cnt) else "1")
                    self.println(f"  {lbl:<28} {c_str}  {self.c(basis, '90')}")

        self.println()
        alert_files = sev_counts.get("AUFFÄLLIG", 0) + sev_counts.get("KRITISCH", 0)
        alert_ollama = sum(1 for o in ollama_tpls if o.get("verdaechtig"))
        alert_host = sum(1 for h in host_checks if h.status == "TREFFER")
        total_alerts = alert_files + alert_ollama + alert_host

        cov_parts = []
        incomplete = _incomplete_files(results) + sum(h.status == "FEHLER" for h in host_checks)
        if not results and not ollama_tpls:
            cov_parts.append(L("no files checked", "keine Dateien geprüft"))
        if incomplete:
            cov_parts.append(L(f"{incomplete} incomplete", f"{incomplete} unvollständig"))
        if interrupted or exit_code == 2:
            cov_parts.append(L("scan incomplete", "Prüfung unvollständig"))
        samples = sum(any(str(v).startswith("Stichprobe") for v in r.get("abdeckung", {}).values()) for r in results)
        missing_layers = sum(bool(o.get("unvollstaendig")) for o in ollama_tpls)
        if missing_layers:
            cov_parts.append(L(f"{missing_layers} incomplete Ollama checks", f"{missing_layers} unvollständige Ollama-Prüfungen"))
        if samples:
            cov_parts.append(L(f"{samples} sampled", f"{samples} per Stichprobe"))
        if disc_stats.skipped_permission:
            cov_parts.append(f"{fmt_int(disc_stats.skipped_permission)} " + L("no read access", "ohne Leserecht"))
        if disc_stats.skipped_cloud:
            cov_parts.append(f"{fmt_int(disc_stats.skipped_cloud)} " + L("cloud placeholders", "Cloud-Platzhalter"))
        if disc_stats.skipped_system:
            cov_parts.append(f"{fmt_int(disc_stats.skipped_system)} " + L("system/excluded folders", "System-/Ausschlussordner"))
        cov_txt = (
            L("Complete within selected scope", "Vollständig im gewählten Suchbereich")
            if not cov_parts
            else (L("Partial (", "Teilweise (") + ", ".join(cov_parts) + ")")
        )

        if interrupted:
            next_step = L("Scan cancelled via Ctrl+C. Review partial results above.", "Scan wurde vorzeitig per Strg+C abgebrochen. Bisherige Befunde oben prüfen.")
            bcode = "33;1"
        elif total_alerts > 0:
            next_step = L(
                f"WARNING: Review {total_alerts} suspicious/critical finding(s) above. Do NOT run affected models.",
                f"ACHTUNG: {total_alerts} auffällige/kritische Befunde oben in den Befundkarten prüfen! Betroffene Modelle NICHT starten.",
            )
            bcode = "31;1"
        elif exit_code == 2 or incomplete or (not results and not ollama_tpls) or missing_layers or disc_stats.skipped_permission or disc_stats.skipped_cloud or sev_counts.get("UNKLAR", 0) or sev_counts.get("FEHLER", 0):
            next_step = L(
                "Scan incomplete. Check skipped targets and unreadable files before using them.",
                "Prüfung unvollständig. Ausgelassene Ziele und nicht lesbare Dateien vor der Verwendung prüfen.",
            )
            bcode = "35;1"
        else:
            next_step = L(
                "No known threats found in the areas checked. Use models only from sources you trust.",
                "Keine bekannten Bedrohungen gefunden. Das gilt für die geprüften Bereiche. Nutze nur Modelle aus vertrauenswürdigen Quellen.",
            )
            bcode = "32;1"

        active_host_checks = [h for h in host_checks if h.status not in ("AUSGELASSEN", "ENTFÄLLT")]
        host_summary = (
            L("disabled in this mode", "deaktiviert (im gewählten Modus nicht aktiv)")
            if not active_host_checks
            else L(f"{len(active_host_checks)} active checks, {alert_host} matches", f"{len(active_host_checks)} aktive Prüfungen, {alert_host} Treffer")
        )
        summary_rows = [
            (L("Files", "Dateien"), L(
                f"{fmt_int(len(results))} scanned ({fmt_size(total_size)} total {self.dot} {fmt_size(total_read)} read)",
                f"{fmt_int(len(results))} geprüft ({fmt_size(total_size)} Modellgröße {self.dot} {fmt_size(total_read)} gelesen)",
            )),
            (L("Result", "Ergebnis"), (
                f"{sev_counts.get('OK', 0)} OK {self.dot} "
                f"{sev_counts.get('HINWEIS', 0)} {L('info', 'Hinweis')} {self.dot} "
                f"{sev_counts.get('AUFFÄLLIG', 0)} {L('suspicious', 'auffällig')} {self.dot} "
                f"{sev_counts.get('KRITISCH', 0)} {L('critical', 'kritisch')} {self.dot} "
                f"{sev_counts.get('UNKLAR', 0)} {L('unclear', 'unklar')} {self.dot} "
                f"{sev_counts.get('FEHLER', 0)} {L('error', 'Fehler')}"
            )),
            ("Ollama", L(f"{len(ollama_tpls)} layers checked, {alert_ollama} suspicious", f"{len(ollama_tpls)} Layer geprüft, {alert_ollama} auffällig")),
            (L("System IOCs", "System-IOCs"), host_summary),
            (L("Coverage", "Abdeckung"), cov_txt),
            (L("Duration", "Laufzeit"), f"{fmt_secs(elapsed)} {self.dot} {L('exit code', 'Exitcode')} {exit_code}"),
            (L("Next step", "Empfehlung"), next_step),
            (L("Note", "Hinweis"), L(
                "A scan cannot guarantee safety. Sampled checks cover only parts of a file.",
                "Eine Prüfung kann keine Sicherheit garantieren. Stichproben decken nur Teile einer Datei ab.",
            )),
        ]
        self._box(L(f"Summary · GGUF-Check {VERSION.split()[0]}", f"Abschlussbericht · GGUF-Check {VERSION.split()[0]}"), summary_rows, border_code=bcode)


def _wrap_cells(text: str, width: int) -> List[str]:
    """Word-wrap plain text to fit within width terminal cells."""
    clean = escape_terminal(text, max_len=600)
    if width < 10 or cell_width(clean) <= width:
        return [clean]
    words = clean.split(" ")
    lines: List[str] = []
    cur = ""
    for w in words:
        if not cur:
            if cell_width(w) <= width:
                cur = w
            else:
                while cell_width(w) > width:
                    lines.append(w[:width])
                    w = w[width:]
                cur = w
        elif cell_width(cur) + 1 + cell_width(w) <= width:
            cur += " " + w
        else:
            lines.append(cur)
            if cell_width(w) <= width:
                cur = w
            else:
                while cell_width(w) > width:
                    lines.append(w[:width])
                    w = w[width:]
                cur = w
    if cur:
        lines.append(cur)
    return lines or [""]


# =============================================================================
# 10. JSON (V1.0 COMPATIBLE) & STANDALONE HTML REPORT EXPORTERS
# =============================================================================

def _missing_target(paths: Sequence[str], results: Sequence[Dict[str, Any]], layers: Sequence[Dict[str, Any]]) -> bool:
    """Check each requested path independently of other successful scans."""
    def names(path: str) -> Set[str]:
        # The same folder can be requested twice, for example through a linked parent folder.
        full = os.path.abspath(os.path.expanduser(path))
        linked = os.path.join(os.path.realpath(os.path.dirname(full)), os.path.basename(full))
        return {os.path.normcase(full), os.path.normcase(linked)}

    checked: Set[str] = set()
    for row in results:
        if row.get("status") != "FEHLER":
            for name in [row.get("pfad"), row.get("datei"), *row.get("aliasse", [])]:
                if name:
                    checked |= names(name)
    for path in paths:
        bases = names(path)
        if any(f == base or f.startswith(os.path.join(base, "")) for base in bases for f in checked):
            continue
        if any(layer.get("store_root") in (base, os.path.join(base, "models")) for base in bases for layer in layers):
            continue
        return True
    return False


def _incomplete_files(results: Sequence[Dict[str, Any]]) -> int:
    return sum(r.get("schweregrad", r.get("status")) in ("UNKLAR", "FEHLER")
               or _partial(r.get("abdeckung", {})) for r in results)


def _scan_failed(results: Sequence[Dict[str, Any]], layers: Sequence[Dict[str, Any]], explicit: bool,
                 strict: bool, stats: DiscoveryStats, host: Sequence[HostCheckResult] = ()) -> bool:
    if explicit and not any(not o.get("unvollstaendig") for o in layers) and not any(r.get("status") != "FEHLER" for r in results):
        return True
    return strict and bool(any(h.status == "FEHLER" for h in host) or stats.skipped_permission or stats.skipped_cloud or
                           _incomplete_files(results)
                           or any(o.get("unvollstaendig") for o in layers))


def build_json_report(
    *,
    mode: Optional[str],
    target_kind: str,
    roots: List[str],
    results: List[Dict[str, Any]],
    ollama_tpls: List[Dict[str, Any]],
    host_checks: List[HostCheckResult],
    disc_stats: DiscoveryStats,
    elapsed: float,
    exit_code: int,
    interrupted: bool,
) -> Dict[str, Any]:
    """Build backward-compatible v1.0 + extended v2.0 JSON report."""
    compat_counts: Dict[str, int] = {}
    sev_counts: Dict[str, int] = {}
    for r in results:
        st = r.get("status", "FEHLER")
        compat_counts[st] = compat_counts.get(st, 0) + 1
        sv = r.get("schweregrad", st)
        sev_counts[sv] = sev_counts.get(sv, 0) + 1

    total_bytes = sum(int(r.get("groesse", 0)) for r in results)
    total_read = sum(int(r.get("gelesene_bytes", 0)) for r in results)

    # Legacy windows_spuren field preserved for v1.0 consumers
    win_traces: Optional[List[Dict[str, Any]]] = None
    if os.name == "nt":
        win_traces = [
            {"pruefung": h.titel, "pfad": h.pfad, "gefunden": h.status in ("TREFFER", "HINWEIS")}
            for h in host_checks if h.id.startswith("WIN-OLLIE-")
        ]

    return {
        "schema_version": SCHEMA_VERSION,
        "werkzeug": "gguf_check.py " + VERSION,
        "modus": mode,
        "zielart": target_kind,
        "rechner": safe_hostname(),
        "system": safe_platform_info(),
        "zeit": time.strftime("%Y-%m-%d %H:%M:%S"),
        "ordner": roots,
        "dateien": results,
        "ollama_vorlagen": ollama_tpls,
        "windows_spuren": win_traces,
        "system_pruefungen": [h.to_dict() for h in host_checks],
        "statistik": {
            "ordner_besucht": disc_stats.dirs_visited,
            "dateien_gesichtet": disc_stats.files_seen,
            "kandidaten": len(results),
            "modell_bytes_gesamt": total_bytes,
            "physisch_gelesene_bytes": total_read,
            "uebersprungen_rechte": disc_stats.skipped_permission,
            "uebersprungen_cloud": disc_stats.skipped_cloud,
            "uebersprungen_spezial": disc_stats.skipped_special,
            "uebersprungen_system": disc_stats.skipped_system,
            "cloud_schutz": _CLOUD_GUARD_STATUS,
            "dauer_sekunden": round(elapsed, 2),
            "abgebrochen": interrupted,
            "exitcode": exit_code,
        },
        "zusammenfassung": {
            "dateien": len(results),
            "bytes": total_bytes,
            "status": compat_counts,
            "schweregrade": sev_counts,
            "ollama_unvollstaendig": sum(bool(o.get("unvollstaendig")) for o in ollama_tpls),
            "stichproben": sum(any(str(v).startswith("Stichprobe") for v in r.get("abdeckung", {}).values()) for r in results),
            "ollama_auffaellig": sum(1 for o in ollama_tpls if o.get("verdaechtig")),
            "system_treffer": sum(1 for h in host_checks if h.status == "TREFFER"),
            "exitcode": exit_code,
        },
    }


_EN_CATEGORY_MAP = {
    "abdeckung": "coverage",
    "archiv": "archive",
    "binär": "binary",
    "code": "code",
    "herkunft": "provenance",
    "host_config": "host_config",
    "host_ioc": "host_ioc",
    "ioc": "ioc",
    "keras": "keras",
    "korrelation": "correlation",
    "metadaten": "metadata",
    "onnx": "onnx",
    "pfad_traversal": "path_traversal",
    "pickle": "pickle",
    "steganografie": "steganography",
    "struktur": "structure",
    "tokenizer": "tokenizer",
    "vorlage": "template",
}

_EN_CONFIDENCE_MAP = {
    "hoch": "high",
    "mittel": "medium",
    "niedrig": "low",
}

_EN_TARGET_KIND_MAP = {
    "automatisch": "auto",
    "pfade": "paths",
    "hf": "hf",
    "gemischt": "mixed",
    "selbsttest": "self_test",
}

_EN_PROV_CLASS_MAP = {
    "bekannt_boesartig": "known_malicious",
    "gemeldetes_repo": "reported_repo",
    "bekannter_anbieter_pfad": "known_publisher_path",
    "unbekannt": "unknown",
}

_EN_FILE_KEY_MAP = {
    "datei": "file",
    "pfad": "path",
    "format": "format",
    "groesse": "size_bytes",
    "gelesene_bytes": "bytes_read",
    "status": "status",
    "schweregrad": "severity",
    "risiko_score": "risk_score",
    "befunde": "findings",
    "hinweise": "notes",
    "regeln": "rules",
    "abdeckung": "coverage",
    "herkunft": "provenance",
    "aliasse": "aliases",
    "architektur": "architecture",
    "gguf_version": "gguf_version",
    "big_endian": "big_endian",
    "alignment": "alignment",
    "tensoren": "tensors",
    "expected_eof": "expected_eof",
    "bytes_hinter_letztem_tensor": "trailing_bytes",
    "vorlagen": "templates",
    "zero_scale": "zero_scale",
    "sha256": "sha256",
    "onnx_ir_version": "onnx_ir_version",
    "name": "name",
    "revision": "revision",
    "dauer_sekunden": "elapsed_seconds",
}


def _localize_rule_en(rl: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "id": rl.get("id"),
        "title": rl.get("titel", ""),
        "category": _EN_CATEGORY_MAP.get(str(rl.get("kategorie", "")), rl.get("kategorie", "")),
        "severity": tr_sev(str(rl.get("schweregrad", ""))),
        "score": rl.get("score"),
        "confidence": _EN_CONFIDENCE_MAP.get(str(rl.get("konfidenz", "")), rl.get("konfidenz", "")),
        "evidence": rl.get("beleg", ""),
        "meaning": rl.get("bedeutung", ""),
        "action": rl.get("aktion", ""),
    }
    if "region" in rl:
        out["region"] = rl["region"]
    if "offset" in rl:
        out["offset"] = rl["offset"]
    if "laenge" in rl:
        out["length"] = rl["laenge"]
    return out


def _localize_file_en(r: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in r.items():
        ek = _EN_FILE_KEY_MAP.get(k, k)
        if k in ("status", "schweregrad") and isinstance(v, str):
            out[ek] = tr_sev(v)
        elif k == "format" and isinstance(v, str):
            out[ek] = tr_fmt(v)
        elif k == "regeln" and isinstance(v, list):
            out[ek] = [_localize_rule_en(x) if isinstance(x, dict) else x for x in v]
        elif k == "abdeckung" and isinstance(v, dict):
            out[ek] = {tr_cov_key(ck).lower().replace(" ", "_"): tr_cov_val(str(cv)) for ck, cv in v.items()}
        elif k == "herkunft" and isinstance(v, dict):
            out[ek] = {
                "classification": _EN_PROV_CLASS_MAP.get(str(v.get("klasse", "")), v.get("klasse", "")),
                "publisher": v.get("anbieter", ""),
                "basis": v.get("grundlage", ""),
            }
        elif k == "vorlagen" and isinstance(v, dict):
            out[ek] = {name: dict(tv, length=tv.get("zeichen"), sha256_full=tv.get("sha256_voll"),
                                  suspicious=tv.get("verdaechtig", []), notes=tv.get("hinweise", []),
                                  known_template=tv.get("bekannte_vorlage")) for name, tv in v.items()}
        elif k == "zero_scale" and isinstance(v, dict):
            # Keep the original nested keys for existing scripts.
            out[ek] = dict(v, mode=tr_cov_val(v.get("modus", "")), tensors_checked=v.get("tensoren_geprueft"),
                           blocks_checked=v.get("bloecke_geprueft"), affected_tensors=v.get("betroffene_tensoren"))
        elif k == "vorlagen" and isinstance(v, list):
            t_list = []
            for tv in v:
                if isinstance(tv, dict):
                    t_list.append({
                        "key": tv.get("schluessel", tv.get("key", "")),
                        "length": tv.get("laenge", tv.get("length", 0)),
                        "sha256": tv.get("sha256", ""),
                        "suspicious": tv.get("verdaechtig", tv.get("suspicious", [])),
                        "notes": tv.get("hinweise", tv.get("notes", [])),
                    })
                else:
                    t_list.append(tv)
            out[ek] = t_list
        else:
            out[ek] = v
    return out


def localize_json_report(data: Dict[str, Any]) -> Dict[str, Any]:
    """Return an English-keyed JSON report when _LANG == 'en', or keep German schema for -de."""
    if _LANG != "en":
        return data
    stat = data.get("statistik", {})
    summ = data.get("zusammenfassung", {})
    win_tr = data.get("windows_spuren")
    en_win = (
        [{"check": w.get("pruefung", ""), "path": w.get("pfad", ""), "found": bool(w.get("gefunden"))} for w in win_tr]
        if isinstance(win_tr, list)
        else None
    )
    en_ollama = []
    for o in data.get("ollama_vorlagen", []):
        if isinstance(o, dict):
            en_ollama.append({
                "model": o.get("modell", ""),
                "incomplete": bool(o.get("unvollstaendig")),
                "kind": o.get("art", ""),
                "store_root": o.get("store_root", ""),
                "sha256": o.get("sha256", ""),
                "suspicious": o.get("verdaechtig", []),
                "notes": o.get("hinweise", []),
                "rules": [_localize_rule_en(x) if isinstance(x, dict) else x for x in o.get("regeln", [])],
            })
    en_host = []
    for h in data.get("system_pruefungen", []):
        if isinstance(h, dict):
            en_host.append({
                "id": h.get("id", ""),
                "title": h.get("titel", ""),
                "platform": h.get("plattform", ""),
                "status": tr_host_status(str(h.get("status", ""))),
                "details": h.get("details", ""),
                "path": h.get("pfad", ""),
                "rules": [_localize_rule_en(x) if isinstance(x, dict) else x for x in h.get("regeln", [])],
            })
    return {
        "schema_version": data.get("schema_version", SCHEMA_VERSION),
        "language": "en",
        "tool": data.get("werkzeug", "gguf_check.py " + VERSION),
        "mode": data.get("modus"),
        "target_kind": _EN_TARGET_KIND_MAP.get(str(data.get("zielart", "")), data.get("zielart", "")),
        "host": data.get("rechner", ""),
        "system": data.get("system", ""),
        "timestamp": data.get("zeit", ""),
        "roots": data.get("ordner", []),
        "files": [_localize_file_en(r) for r in data.get("dateien", []) if isinstance(r, dict)],
        "ollama_templates": en_ollama,
        "windows_traces": en_win,
        "host_checks": en_host,
        "statistics": {
            "dirs_visited": stat.get("ordner_besucht", 0),
            "files_seen": stat.get("dateien_gesichtet", 0),
            "candidates": stat.get("kandidaten", 0),
            "total_model_bytes": stat.get("modell_bytes_gesamt", 0),
            "physical_bytes_read": stat.get("physisch_gelesene_bytes", 0),
            "skipped_permission": stat.get("uebersprungen_rechte", 0),
            "skipped_cloud": stat.get("uebersprungen_cloud", 0),
            "skipped_special": stat.get("uebersprungen_spezial", 0),
            "skipped_system": stat.get("uebersprungen_system", 0),
            "cloud_guard": cloud_guard_label(),
            "elapsed_seconds": stat.get("dauer_sekunden", 0.0),
            "interrupted": bool(stat.get("abgebrochen", False)),
            "exit_code": stat.get("exitcode", 0),
        },
        "summary": {
            "files": summ.get("dateien", 0),
            "bytes": summ.get("bytes", 0),
            "status": {tr_sev(str(k)): v for k, v in (summ.get("status") or {}).items()},
            "severities": {tr_sev(str(k)): v for k, v in (summ.get("schweregrade") or {}).items()},
            "ollama_incomplete": summ.get("ollama_unvollstaendig", 0),
            "sampled_files": summ.get("stichproben", 0),
            "ollama_suspicious": summ.get("ollama_auffaellig", 0),
            "host_hits": summ.get("system_treffer", 0),
            "exit_code": summ.get("exitcode", 0),
        },
    }


def _report_json(data: Dict[str, Any]) -> str:
    """Keep normal Unicode readable while escaping invisible direction and tag controls."""
    text = json.dumps(data, ensure_ascii=False, indent=2)
    return _REPORT_CONTROLS.sub(lambda m: json.dumps(m.group(), ensure_ascii=True)[1:-1], text)


def _check_report_target(target_path: str, is_html: bool, scanned_realpaths: Set[str]) -> str:
    """Return the absolute target. Reject links, scanned files and anything that is not an earlier report."""
    abs_target = os.path.abspath(os.path.expanduser(target_path))
    if os.path.islink(abs_target):
        raise ValueError(L(f"Report path must not be a symlink: {target_path}", f"Berichtsziel darf kein Symlink sein: {target_path}"))
    real_target = os.path.realpath(abs_target)
    if os.path.exists(abs_target) and real_target not in scanned_realpaths:
        # Only replace an earlier report, never a sidecar, manifest or other input.
        with SafeFileReader(abs_target, byte_budget=4096) as previous:
            # Version 2.1 wrote CRLF line endings on Windows.
            prefix = previous.read_at(0, 4096).replace(b"\r\n", b"\n")
        prior_json = prefix.startswith(b'{\n  "schema_version":') and b'": "gguf_check.py ' in prefix[:240]
        prior_html = bool(re.match(rb"<!DOCTYPE html>.{0,300}<title>GGUF-Check \d[\d.]* (?:Security Report|Sicherheitsbericht)</title>", prefix, re.S))
        if not (prior_html if is_html else prior_json):
            raise ValueError(L("Choose a new report filename.", "Bitte einen neuen Berichtsnamen wählen."))
    if real_target in scanned_realpaths:
        raise ValueError(L(f"Report path collides with a scanned input file: {target_path}", f"Berichtsziel kollidiert mit einer geprüften Eingabedatei: {target_path}"))
    return abs_target


def _atomic_write_text(target_path: str, content: str, scanned_realpaths: Set[str]) -> None:
    """Write report atomically via temp file + os.replace; never overwrite a scanned file."""
    abs_target = _check_report_target(target_path, content.startswith("<!DOCTYPE html>"), scanned_realpaths)
    parent = os.path.dirname(abs_target) or "."
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".gguf_check_", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(content)
        os.replace(tmp_path, abs_target)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def render_html_report(data: Dict[str, Any]) -> str:
    """Render a self-contained dark-mode + light-print HTML security report (strictly escaped)."""
    e = lambda s: html_mod.escape(escape_terminal(str(s), 0), quote=True)
    results = list(data.get("dateien", []))
    for layer in data.get("ollama_vorlagen", []):
        rules = layer.get("regeln", [])
        top = max(rules, key=lambda rule: rule["score"], default={})
        results.append({"datei": layer["modell"], "format": "Ollama", "regeln": rules,
                        "hinweise": layer.get("hinweise", []),
                        "schweregrad": top.get("schweregrad", "UNKLAR" if layer.get("unvollstaendig") else "OK"), "risiko_score": top.get("score", 0)})
    sevs = collections.Counter(r.get("schweregrad", r.get("status", "OK")) for r in results)
    stat_d = data.get("statistik", {})
    host_d = data.get("system_pruefungen", [])

    incomplete = _incomplete_files(results) + sum(h["status"] == "FEHLER" for h in host_d)
    partial = (not results or incomplete or stat_d.get("uebersprungen_rechte") or stat_d.get("uebersprungen_cloud")
               or stat_d.get("abgebrochen") or stat_d.get("exitcode") == 2
               or any(o.get("unvollstaendig") for o in data.get("ollama_vorlagen", [])))
    headline = ""
    alerts = sevs["AUFFÄLLIG"] + sevs["KRITISCH"]
    if alerts:
        headline = L(f"{alerts} suspicious or critical finding(s). Do not run the affected models.", f"Auffällige oder kritische Befunde: {alerts}. Betroffene Modelle nicht starten.")
        if partial:
            headline += " " + L("The scan is also incomplete.", "Die Prüfung ist außerdem unvollständig.")
    elif partial:
        headline = L("Scan incomplete. Review the details below.", "Prüfung unvollständig. Bitte die Details unten prüfen.")
    elif any(h["status"] == "TREFFER" for h in host_d):
        headline = L("Review system alerts below.", "Bitte die Systemtreffer unten prüfen.")
    elif not results:
        headline = L("No files checked.", "Keine Dateien geprüft.")
    else:
        headline = L("No suspicious or critical file findings.", "Keine auffälligen oder kritischen Dateibefunde.")
    cards_html: List[str] = []
    for r in results:
        sv = r.get("schweregrad", r.get("status", "OK"))
        if sv not in ("KRITISCH", "AUFFÄLLIG"):
            continue
        cls = "crit" if sv == "KRITISCH" else "warn"
        rules_li = "".join(
            f"<li><b>{e(rl['id'])}</b> {e(rl['titel'])} (Score {e(rl['score'])}): "
            f"<code>{e(rl['beleg'])}</code><br><small>{e(rl['bedeutung'])} {L('Next step', 'Aktion')}: {e(rl['aktion'])}</small></li>"
            for rl in r.get("regeln", [])
        )
        cards_html.append(
            f'<div class="card {cls}">'
            f'<div class="card-head"><span class="pill {cls}">{e(tr_sev(sv))}</span>'
            f'<strong>{e(r.get("datei", ""))}</strong>'
            f'<span class="meta">{e(tr_fmt(str(r.get("format", ""))))} · Score {e(r.get("risiko_score", "-"))}/100</span></div>'
            f'<ul>{rules_li}</ul></div>'
        )

    rows_html: List[str] = []
    for r in results:
        sv = r.get("schweregrad", r.get("status", "OK"))
        pcls = {"OK": "ok", "HINWEIS": "info", "AUFFÄLLIG": "warn", "KRITISCH": "crit"}.get(sv, "unk")
        prov = (r.get("herkunft") or {}).get("anbieter", L("unknown", "unbekannt"))
        cov = ", ".join(f"{tr_cov_key(k)}: {tr_cov_val(str(v))}" for k, v in (r.get("abdeckung") or {}).items())
        detail_rules = "<br>".join(f"[{e(rl['id'])}] {e(rl['titel'])}: {e(rl['beleg'])}" for rl in r.get("regeln", []))
        notes = "<br>".join(e(note) for note in r.get("hinweise", []))
        rows_html.append(
            f'<tr><td><span class="pill {pcls}">{e(tr_sev(sv))}</span></td>'
            f'<td><code>{e(r.get("datei", ""))}</code>'
            + (
                f'<details><summary>Details ({len(r.get("regeln", []))} {L("rules", "Regeln")})</summary>'
                f'<p>{detail_rules}</p><p>{notes}</p><p><small>{L("Coverage", "Abdeckung")}: {e(cov)}</small></p></details>'
                if detail_rules or cov or notes
                else ""
            )
            + f'</td><td>{e(tr_fmt(str(r.get("format", ""))))}</td>'
            f'<td class="num">{e(fmt_size(int(r.get("groesse", 0))))}</td>'
            f'<td>{e(prov)}</td></tr>'
        )

    host_rows = "".join(
        f'<tr><td><b>{e(h["titel"])}</b></td><td>{e(h["plattform"])}</td>'
        f'<td><span class="pill {"crit" if h["status"] == "TREFFER" else {"HINWEIS":"info", "FERTIG":"ok"}.get(h["status"], "unk")}">{e(tr_host_status(h["status"]))}</span></td>'
        f'<td>{e(h["details"])}</td></tr>'
        for h in host_d
    )

    html_lang = "de" if _LANG == "de" else "en"
    report_title = L("Security Report", "Sicherheitsbericht")
    return f"""<!DOCTYPE html>
<html lang="{html_lang}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>GGUF-Check {e(VERSION.split()[0])} {e(report_title)}</title>
<style>
:root {{ --bg:#0e1117; --card:#161b22; --fg:#e6edf3; --muted:#8b949e; --bd:#30363d; --ok:#2ea043; --info:#58a6ff; --warn:#d29922; --crit:#f85149; --unk:#a371f7; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; padding:24px; background:var(--bg); color:var(--fg); font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; }}
.wrap {{ max-width:1100px; margin:0 auto; }}
h1 {{ margin:0 0 6px; font-size:22px; }}
.sub {{ color:var(--muted); margin-bottom:20px; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:12px; margin-bottom:22px; }}
.kpi {{ background:var(--card); border:1px solid var(--bd); border-radius:10px; padding:14px; }}
.kpi b {{ display:block; font-size:24px; }}
.kpi span {{ color:var(--muted); font-size:12px; }}
.card {{ background:var(--card); border:1px solid var(--bd); border-left:4px solid var(--warn); border-radius:8px; padding:14px 16px; margin-bottom:12px; }}
.card.crit {{ border-left-color:var(--crit); }}
.card-head {{ display:flex; flex-wrap:wrap; gap:10px; align-items:center; margin-bottom:8px; }}
.meta {{ color:var(--muted); margin-left:auto; font-size:12px; }}
.pill {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:700; color:#fff; }}
.pill.ok {{ background:var(--ok); }} .pill.info {{ background:var(--info); color:#0e1117; }}
.pill.warn {{ background:var(--warn); color:#0e1117; }} .pill.crit {{ background:var(--crit); }} .pill.unk {{ background:var(--unk); }}
.scroll {{ overflow-x:auto; }}
@media (max-width:600px) {{ body {{ padding:12px; }} }}
table {{ width:100%; border-collapse:collapse; background:var(--card); border:1px solid var(--bd); border-radius:8px; overflow:hidden; margin-bottom:20px; }}
th, td {{ text-align:left; padding:9px 11px; border-bottom:1px solid var(--bd); vertical-align:top; }}
th {{ font-size:12px; color:var(--muted); text-transform:uppercase; }}
td.num {{ text-align:right; white-space:nowrap; }}
code {{ font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; font-size:12px; word-break:break-all; }}
details {{ margin-top:6px; color:var(--muted); }}
footer {{ color:var(--muted); font-size:12px; margin-top:24px; border-top:1px solid var(--bd); padding-top:12px; }}
@media print {{
  :root {{ --bg:#ffffff; --card:#ffffff; --fg:#111111; --muted:#555555; --bd:#cccccc; }}
  body {{ padding:0; }}
  details {{ display:block; }}
}}
</style>
</head>
<body>
<div class="wrap">
<h1>GGUF-Check {e(VERSION)} - {e(report_title)}</h1>
<div class="sub">{L("Mode", "Modus")}: <b>{e(data.get("modus") or data.get("zielart"))}</b> · {L("Host", "Rechner")}: {e(data.get("rechner"))} ({e(data.get("system"))}) · {L("Time", "Zeitpunkt")}: {e(data.get("zeit"))}</div>
<div class="grid">
  <div class="kpi"><b>{e(fmt_int(len(data.get("dateien", []))))}</b><span>{L("Scanned Files", "Geprüfte Dateien")}</span></div>
{f'  <div class="kpi"><b>{e(fmt_int(len(data["ollama_vorlagen"])))}</b><span>{L("Ollama Checks", "Ollama-Prüfungen")}</span></div>' if data.get("ollama_vorlagen") else ""}
  <div class="kpi"><b>{e(fmt_int(sevs.get("OK", 0)))}</b><span>OK</span></div>
  <div class="kpi"><b>{e(fmt_int(sevs.get("AUFFÄLLIG", 0) + sevs.get("KRITISCH", 0)))}</b><span>{L("Suspicious / Critical", "Auffällig / Kritisch")}</span></div>
  <div class="kpi"><b>{e(fmt_int(incomplete))}</b><span>{L("Unclear / Error", "Unklar / Fehler")}</span></div>
  <div class="kpi"><b>{e(fmt_size(int(stat_d.get("modell_bytes_gesamt", 0))))}</b><span>{L("Total Model Size", "Modellgröße gesamt")}</span></div>
  <div class="kpi"><b>{e(fmt_size(int(stat_d.get("physisch_gelesene_bytes", 0))))}</b><span>{L("Read", "Gelesen")}</span></div>
  <div class="kpi"><b>{e(fmt_secs(float(stat_d.get("dauer_sekunden", 0.0))))}</b><span>{L("Duration", "Laufzeit")}</span></div>
</div>
{f"<p><strong>{e(headline)}</strong></p>" if headline else ""}
{f"<h2>{L('Findings', 'Befundkarten')}</h2>" + "".join(cards_html) if cards_html else ""}
<h2>{L("System & Runner Checks", "System- und Runner-Prüfungen")}</h2>
<div class="scroll"><table><thead><tr><th>{L("Check", "Prüfung")}</th><th>{L("Platform", "Plattform")}</th><th>Status</th><th>Details</th></tr></thead><tbody>{host_rows or f'<tr><td colspan="4">{L("No host checks executed.", "Keine Systemprüfungen ausgeführt.")}</td></tr>'}</tbody></table></div>
<h2>{L("All Scanned Files", "Alle geprüften Dateien")}</h2>
<div class="scroll"><table><thead><tr><th>Status</th><th>{L("File", "Datei")}</th><th>Format</th><th class="num">{L("Size", "Größe")}</th><th>{L("Origin", "Herkunft")}</th></tr></thead><tbody>{"".join(rows_html) or f'<tr><td colspan="5">{L("No files found.", "Keine Dateien gefunden.")}</td></tr>'}</tbody></table></div>
<footer>{L("Read-only inspection without loading models. No guarantee against unknown attacks or trojaned weights. Cloud guard:", "Nur lesende Prüfung ohne Modellausführung. Keine Garantie gegen unbekannte Angriffe oder manipulierte Gewichte. Cloud-Schutz:")} {e(stat_d.get("cloud_schutz", "-"))} · {L("Skipped:", "Übersprungen:")} {e(stat_d.get("uebersprungen_cloud", 0))} Cloud, {e(stat_d.get("uebersprungen_rechte", 0))} {L("no read access", "ohne Leserecht")}.</footer>
</div>
</body>
</html>
"""


# =============================================================================
# 11. BUILT-IN OFFLINE SELF-TEST & INTERACTIVE MENU
# =============================================================================

def _build_synthetic_gguf(
    path: str,
    template: str,
    *,
    tail: bytes = b"",
    pad_junk: bool = False,
    q8_zero_payload: Optional[bytes] = None,
    q8_clean_zero: bool = False,
    duplicate_key: bool = False,
    unknown_type: bool = False,
) -> None:
    def gstr(x: str) -> bytes:
        b = x.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kv: List[Tuple[str, int, bytes]] = [
        ("general.architecture", 8, gstr("llama")),
        ("general.alignment", 4, struct.pack("<I", 32)),
        ("tokenizer.chat_template", 8, gstr(template)),
    ]
    if duplicate_key:
        kv.append(("tokenizer.chat_template", 8, gstr(template)))

    if q8_zero_payload is not None or q8_clean_zero:
        ttype = 8  # Q8_0: 32 elems, 34 bytes per block
        n_blocks = 8
        dims = (n_blocks * 32,)
        blocks = bytearray()
        for i in range(n_blocks):
            if q8_zero_payload is not None:
                seg = q8_zero_payload[i * 32:(i + 1) * 32].ljust(32, b" ")
                blocks.extend(b"\x00\x00" + seg)  # d=0.0 + readable ASCII text (violates Q8_0 peak rule + readable text!)
            else:
                blocks.extend(b"\x00\x00" + (b"\x00" * 32))  # completely clean zero block
        data = bytes(blocks)
    elif unknown_type:
        ttype = 999
        dims = (8,)
        data = b"\x00" * 32
    else:
        ttype = 0  # F32
        dims = (8,)
        data = struct.pack("<8f", *range(8))

    head = b"GGUF" + struct.pack("<IQQ", 3, 1, len(kv))
    for k, vt, v in kv:
        head += gstr(k) + struct.pack("<I", vt) + v
    head += gstr("t") + struct.pack("<I", len(dims))
    for d in dims:
        head += struct.pack("<Q", d)
    head += struct.pack("<IQ", ttype, 0)
    pad = (-len(head)) % 32
    head += (b"X" * pad) if (pad_junk and pad) else (b"\x00" * pad)
    with open(path, "wb") as f:
        f.write(head + data + tail)


def _build_synthetic_safetensors(path: str, *, oob: bool = False, bad_meta: bool = False) -> None:
    hdr: Dict[str, Any] = {
        "w": {"dtype": "F32", "shape": [4], "data_offsets": [0, 64] if oob else [0, 16]},
    }
    if bad_meta:
        hdr["__metadata__"] = {"note": "TESTWORT powershell -w hidden Start-Process d.exe"}
    hbytes = json.dumps(hdr).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hbytes)) + hbytes + (b"\x00" * 16))


def _build_synthetic_onnx(path: str, location: str) -> None:
    def varint(n: int) -> bytes:
        out = bytearray()
        while True:
            b = n & 0x7F
            n >>= 7
            if n:
                out.append(b | 0x80)
            else:
                out.append(b)
                return bytes(out)

    def ld(field: int, payload: bytes) -> bytes:
        return varint((field << 3) | 2) + varint(len(payload)) + payload

    entry = ld(1, b"location") + ld(2, location.encode("utf-8"))
    tensor = ld(8, b"evil_weight") + ld(13, entry) + varint((14 << 3) | 0) + varint(1)
    graph = ld(5, tensor)
    model = varint((1 << 3) | 0) + varint(9) + ld(7, graph)
    with open(path, "wb") as f:
        f.write(model)


def _build_synthetic_keras_zip(path: str, malicious: bool = True) -> None:
    cfg = {
        "class_name": "Sequential",
        "config": {
            "layers": [
                {
                    "class_name": "Lambda" if malicious else "Dense",
                    "config": {
                        "name": "test_layer",
                        "function": {"class_name": "__lambda__", "config": {"code": "SYNTHETIC_TEST_ONLY"}} if malicious else None,
                    },
                }
            ]
        },
    }
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("config.json", json.dumps(cfg))
        zf.writestr("metadata.json", json.dumps({"keras_version": "3.0.0"}))


def _build_synthetic_pickle(path: str, malicious: bool = True) -> None:
    # Build inert synthetic pickle opcodes directly (never executed, never unpickled!)
    if malicious:
        # PROTO 4, GLOBAL 'os' 'system', SHORT_BINUNICODE 'SYNTHETIC_TEST', TUPLE1, REDUCE, STOP
        payload = (
            b"\x80\x04"
            b"cos\nsystem\n"
            b"\x8c\x0eSYNTHETIC_TEST"
            b"\x85R."
        )
    else:
        # Clean weights-only OrderedDict with numeric tuple
        payload = (
            b"\x80\x04"
            b"ccollections\nOrderedDict\n"
            b")."
        )
    with open(path, "wb") as f:
        f.write(payload)


def run_self_test(ui: TerminalUI) -> int:
    """Execute isolated offline self-test suite across all engines and false-positive controls."""
    ui.show_banner(
        mode_label=L("SELF-TEST", "SELBSTTEST"),
        scope_desc=L("Isolated temporary test folder (never touches user files)", "Isoliertes temporäres Testverzeichnis (keine echten Nutzerdaten)"),
        modules_desc="GGUF, Zero-Scale, Jinja2/Unicode, Pickle, Safetensors, ONNX, Keras, HF, Ollama, HTML/JSON",
        net_desc=L("Off (100% offline)", "Aus (100 % offline)"),
        cloud_guard=cloud_guard_label(),
    )
    clean_tpl = "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}{% endfor %}"
    passed = 0
    failed = 0

    with tempfile.TemporaryDirectory(prefix="gguf_check_selftest_") as td:
        p1 = os.path.join(td, "01_clean.gguf")
        p2 = os.path.join(td, "02_overlay.gguf")
        p3 = os.path.join(td, "03_template.gguf")
        p4 = os.path.join(td, "04_padding.gguf")
        p5 = os.path.join(td, "05_zero_scale_payload.gguf")
        p6 = os.path.join(td, "06_zero_scale_clean.gguf")
        p7 = os.path.join(td, "07_jinja_ssti_obf.gguf")
        p8 = os.path.join(td, "08_unicode_tags.gguf")
        p9 = os.path.join(td, "09_community_clean.gguf")
        p10 = os.path.join(td, "10_unknown_type.gguf")
        p11 = os.path.join(td, "11_pickle_evil.pt")
        p12 = os.path.join(td, "12_pickle_clean.pt")
        p13 = os.path.join(td, "13_safetensors_oob.safetensors")
        p14 = os.path.join(td, "14_safetensors_meta.safetensors")
        p15 = os.path.join(td, "15_safetensors_clean.safetensors")
        p16 = os.path.join(td, "16_onnx_traversal.onnx")
        p17 = os.path.join(td, "17_keras_lambda.keras")
        p18 = os.path.join(td, "18_hf_automap")
        os.makedirs(p18, exist_ok=True)
        p18_cfg = os.path.join(p18, "config.json")

        _build_synthetic_gguf(p1, clean_tpl)
        _build_synthetic_gguf(p2, clean_tpl, tail=b"MZ" + b"\x00" * 58 + struct.pack("<I", 64) + b"PE\x00\x00" + struct.pack("<HHIIIHH", 0x8664, 1, 0, 0, 0, 16, 0) + struct.pack("<H", 0x020B) + b"\x00" * 64)
        _build_synthetic_gguf(p3, clean_tpl + " TESTWORT powershell -w hidden Start-Process d.exe")
        _build_synthetic_gguf(p4, clean_tpl, pad_junk=True)
        _build_synthetic_gguf(p5, clean_tpl, q8_zero_payload=b"Hidden zero-scale payload text with plenty of words and spaces to trigger verification safely. " * 3)
        _build_synthetic_gguf(p6, clean_tpl, q8_clean_zero=True)
        _build_synthetic_gguf(p7, "{{ ''['__cl' ~ 'ass__']['__sub' ~ 'classes__']() }}")
        tag_hidden = "".join(chr(0xE0000 + ord(c)) for c in "RUN HIDDEN COMMAND")
        _build_synthetic_gguf(p8, clean_tpl + tag_hidden)
        _build_synthetic_gguf(p9, "{% for m in messages %}{% if m.role == 'system' %}Docs: https://qwenlm.github.io/schema.json{% endif %}{{ m.content }}{% endfor %}")
        _build_synthetic_gguf(p10, clean_tpl, unknown_type=True)
        _build_synthetic_pickle(p11, malicious=True)
        _build_synthetic_pickle(p12, malicious=False)
        _build_synthetic_safetensors(p13, oob=True)
        _build_synthetic_safetensors(p14, bad_meta=True)
        _build_synthetic_safetensors(p15, oob=False, bad_meta=False)
        _build_synthetic_onnx(p16, "../../etc/passwd")
        _build_synthetic_keras_zip(p17, malicious=True)
        with open(p18_cfg, "w", encoding="utf-8") as f:
            json.dump({"model_type": "custom", "auto_map": {"AutoModel": "custom_mod.MyModel"}}, f)
        with open(os.path.join(p18, "custom_mod.py"), "w", encoding="utf-8") as f:
            f.write("# Inert self-test fixture\n# reference: subprocess.Popen\n")

        expectations = [
            (L("GGUF clean baseline", "GGUF sauber"), p1, {"OK"}, "standard"),
            (L("GGUF verified PE overlay", "GGUF verifiziertes PE-Overlay"), p2, {"AUFFÄLLIG"}, "standard"),
            (L("GGUF poisoned chat template", "GGUF manipulierte Vorlage"), p3, {"AUFFÄLLIG"}, "standard"),
            (L("GGUF header padding payload", "GGUF Daten im Header-Padding"), p4, {"AUFFÄLLIG"}, "standard"),
            (L("GGUF zero-scale hidden text", "GGUF Zero-Scale versteckter Text"), p5, {"AUFFÄLLIG"}, "deep"),
            (L("GGUF zero-scale clean zeros (0 FP)", "GGUF Zero-Scale saubere Nullblöcke (0 FP)"), p6, {"OK"}, "deep"),
            (L("GGUF obfuscated Jinja2 SSTI", "GGUF obfuskierte Jinja2-SSTI"), p7, {"AUFFÄLLIG"}, "standard"),
            (L("GGUF Unicode tag smuggling", "GGUF Unicode-Tag-Schmuggel"), p8, {"AUFFÄLLIG"}, "standard"),
            (L("GGUF community template doc URL (0 FP)", "GGUF Community-Vorlage mit Doc-URL (0 FP)"), p9, {"OK"}, "standard"),
            (L("GGUF unknown tensor type -> UNCLEAR", "GGUF unbekannter Tensortyp -> UNKLAR"), p10, {"UNKLAR"}, "standard"),
            (L("PyTorch/Pickle dangerous os.system", "PyTorch/Pickle gefährlicher os.system-Aufruf"), p11, {"AUFFÄLLIG"}, "standard"),
            (L("PyTorch/Pickle clean OrderedDict (0 FP)", "PyTorch/Pickle sauberes OrderedDict (0 FP)"), p12, {"OK"}, "standard"),
            (L("Safetensors out-of-bounds offset", "Safetensors ungültiger Tensorbereich (OOB)"), p13, {"AUFFÄLLIG"}, "standard"),
            (L("Safetensors suspicious metadata", "Safetensors verdächtige Metadaten"), p14, {"AUFFÄLLIG"}, "standard"),
            (L("Safetensors clean (0 FP)", "Safetensors sauber (0 FP)"), p15, {"OK"}, "standard"),
            (L("ONNX external-data path traversal", "ONNX External-Data Path-Traversal"), p16, {"AUFFÄLLIG"}, "standard"),
            (L("Keras .keras Lambda layer", "Keras .keras Lambda-Layer"), p17, {"AUFFÄLLIG"}, "standard"),
            (L("HF config.json auto_map + risky .py", "HF config.json auto_map + riskantes .py"), p18_cfg, {"AUFFÄLLIG"}, "standard"),
        ]

        results_st: List[Dict[str, Any]] = []
        for title, path, expected_compat, run_mode in expectations:
            cand = ScanCandidate(shown_path=os.path.basename(path), real_path=path, size=os.path.getsize(path))
            res = scan_candidate_file(cand, mode=run_mode)
            results_st.append(res)
            ok = res.get("status") in expected_compat
            if ok:
                passed += 1
                ui.println(f"  {ui.c('[PASS]', '32;1')} {title:<44} -> {tr_sev(str(res.get('schweregrad')))}")
            else:
                failed += 1
                ui.println(f"  {ui.c('[FAIL]', '31;1')} {title:<44} -> got {res.get('status')}/{res.get('schweregrad')}, expected {expected_compat}")

        ol_dir = os.path.join(td, "ollama_test")
        os.makedirs(os.path.join(ol_dir, "manifests", "registry.ollama.ai", "library", "demo"), exist_ok=True)
        os.makedirs(os.path.join(ol_dir, "blobs"), exist_ok=True)
        bad_tpl_bytes = b"TESTWORT powershell -w hidden Start-Process d.exe"
        bad_hash = hashlib.sha256(bad_tpl_bytes).hexdigest()
        with open(os.path.join(ol_dir, "blobs", "sha256-" + bad_hash), "wb") as f:
            f.write(bad_tpl_bytes)
        with open(os.path.join(ol_dir, "manifests", "registry.ollama.ai", "library", "demo", "latest"), "w", encoding="utf-8") as f:
            json.dump({
                "layers": [
                    {"mediaType": "application/vnd.ollama.image.template", "digest": f"sha256:{bad_hash}"},
                    {"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:../../etc/passwd"},
                ]
            }, f)
        _, otpls, ofind = scan_ollama_stores([("Test", ol_dir)])
        ol_ok = bool(otpls and otpls[0]["verdaechtig"] and any(x.id == "REF-001" for x in ofind))
        ol_lbl = L("Ollama template + digest traversal", "Ollama Template + Digest-Traversal")
        if ol_ok:
            passed += 1
            ui.println(f"  {ui.c('[PASS]', '32;1')} {ol_lbl:<44} -> {L('detected', 'erkannt')}")
        else:
            failed += 1
            ui.println(f"  {ui.c('[FAIL]', '31;1')} {ol_lbl:<44} -> {L('missed', 'nicht erkannt')}")

        rep = build_json_report(
            mode="standard", target_kind="selbsttest", roots=[td], results=results_st,
            ollama_tpls=otpls, host_checks=[], disc_stats=DiscoveryStats(),
            elapsed=0.1, exit_code=1, interrupted=False,
        )
        rep["dateien"].append({"datei": "<script>alert(1)</script>", "status": "OK", "schweregrad": "OK", "groesse": 0, "gelesene_bytes": 0, "regeln": []})
        html_out = render_html_report(rep)
        rep_ok = ("<script>alert(1)</script>" not in html_out) and ("&lt;script&gt;alert(1)&lt;/script&gt;" in html_out)
        rep_lbl = L("JSON + HTML export & XSS escaping", "JSON + HTML-Export & XSS-Neutralisierung")
        if rep_ok:
            passed += 1
            ui.println(f"  {ui.c('[PASS]', '32;1')} {rep_lbl:<44} -> {L('passed', 'bestanden')}")
        else:
            failed += 1
            ui.println(f"  {ui.c('[FAIL]', '31;1')} {rep_lbl:<44} -> {L('failed', 'fehlgeschlagen')}")

    ui.println()
    total_tests = passed + failed
    if failed == 0:
        ui.println(ui.c(L(f"Self-test passed: {passed}/{total_tests} checks succeeded.", f"Selbsttest bestanden: {passed}/{total_tests} Prüfungen erfolgreich."), "32;1"))
        return 0
    ui.println(ui.c(L(f"Self-test failed: {passed}/{total_tests} passed, {failed} failed.", f"Selbsttest fehlgeschlagen: {passed}/{total_tests} bestanden, {failed} fehlgeschlagen."), "31;1"))
    return 2


# =============================================================================
# 11B. FULL-SCREEN CROSS-PLATFORM INTERACTIVE TUI (--tui / -i, ZERO CURSES)
# =============================================================================

_SGR_MOUSE_RE = re.compile(r"^\x1b\[<(\d+);(\d+);(\d+)([Mm])$")


def _tui_style(text: str, code: str, use_color: bool) -> str:
    if not use_color or not code:
        return text
    return f"\x1b[{code}m{text}\x1b[0m"


_SGR_RE = re.compile(r"\x1b\[[0-9;]*m")


def _tui_clip_pad(text: str, width: int) -> str:
    """Clip ANSI-styled string to exact visual cell width and right-pad with spaces."""
    if width <= 0:
        return ""
    out: List[str] = []
    used = 0
    i = 0
    n = len(text)
    has_ansi = False
    while i < n and used < width:
        if text[i] == "\x1b" and i + 1 < n and text[i + 1] == "[":
            m = _SGR_RE.match(text, i)
            if m:
                out.append(m.group(0))
                has_ansi = True
                i = m.end()
                continue
        ch = text[i]
        i += 1
        if unicodedata.category(ch) in ("Cc", "Cf", "Zl", "Zp"):
            continue
        if unicodedata.combining(ch):
            out.append(ch)
            continue
        cw = 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
        if used + cw > width:
            break
        out.append(ch)
        used += cw
    if has_ansi:
        out.append("\x1b[0m")
    if used < width:
        out.append(" " * (width - used))
    return "".join(out)


def _tui_panel(
    title: str,
    body_lines: List[str],
    width: int,
    height: int,
    *,
    active: bool = False,
    border_color: Optional[str] = None,
    use_color: bool = True,
    use_unicode: bool = True,
) -> List[str]:
    """Render a fixed-size bordered panel with cell-accurate alignment."""
    width = max(8, width)
    height = max(3, height)
    inner_w = width - 2
    inner_h = height - 2
    if use_unicode:
        tl, tr, bl, br, hz, vt = "╭", "╮", "╰", "╯", "─", "│"
    else:
        tl, tr, bl, br, hz, vt = "+", "+", "+", "+", "-", "|"
    bcol = border_color if border_color is not None else ("96;1" if active else "90")
    tcol = "96;1" if active else "1"

    t_safe = escape_terminal(title, max_len=max(4, inner_w - 4))
    t_cells = cell_width(t_safe)
    fill_n = max(0, inner_w - t_cells - 3)
    top = (
        _tui_style(f"{tl}{hz} ", bcol, use_color)
        + _tui_style(t_safe, tcol, use_color)
        + _tui_style(f" {hz * fill_n}{tr}", bcol, use_color)
    )
    rows: List[str] = [_tui_clip_pad(top, width)]
    vb = _tui_style(vt, bcol, use_color)
    for r in range(inner_h):
        raw_line = body_lines[r] if r < len(body_lines) else ""
        content = _tui_clip_pad(raw_line, max(0, inner_w - 2))
        rows.append(f"{vb} {content} {vb}")
    bot = _tui_style(f"{bl}{hz * inner_w}{br}", bcol, use_color)
    rows.append(_tui_clip_pad(bot, width))
    return rows


def _tui_hstack(left: List[str], right: List[str], gap: int = 1) -> List[str]:
    h = max(len(left), len(right))
    lw = cell_width(left[0]) if left else 0
    rw = cell_width(right[0]) if right else 0
    spacer = " " * gap
    out: List[str] = []
    for i in range(h):
        l_s = left[i] if i < len(left) else (" " * lw)
        r_s = right[i] if i < len(right) else (" " * rw)
        out.append(l_s + spacer + r_s)
    return out


class RawTerminal:
    """Cross-platform raw alternate-screen terminal with DECSET 2026 sync & SGR 1006 mouse."""

    def __init__(self, *, no_color: bool = False) -> None:
        self.no_color = no_color
        self.use_color = not (no_color or bool(os.environ.get("NO_COLOR")) or os.environ.get("TERM", "").lower() == "dumb")
        enc = (getattr(sys.stdout, "encoding", None) or "utf-8").lower()
        self.use_unicode = ("utf" in enc)
        self.resized = False
        self._fd: Optional[int] = None
        self._old_termios: Any = None
        self._prev_winch: Any = None
        self._win_handle: Any = None
        self._win_old_mode: Optional[int] = None
        self._win_old_cp: Optional[int] = None
        self._win_input: Optional[Tuple[int, int]] = None
        self._pending_sig = 0
        self._announced = False
        self._active = False
        self._ev_buf: "collections.deque[Tuple[str, Any]]" = collections.deque()

    def __enter__(self) -> "RawTerminal":
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            raise ValueError(L("Full-screen TUI (--tui) requires an interactive terminal (TTY).", "Die Vollbild-TUI (--tui) benötigt ein interaktives Terminal (TTY)."))
        if os.name == "nt":
            k32 = _win_api()
            mode = ctypes.c_uint32()
            invalid = (None, 0, -1, ctypes.c_void_p(-1).value)
            stdin_handle = k32.GetStdHandle(-10)
            if stdin_handle not in invalid and k32.GetConsoleMode(stdin_handle, ctypes.byref(mode)):
                # ENABLE_EXTENDED_FLAGS is required to clear ENABLE_QUICK_EDIT_MODE.
                # ENABLE_VIRTUAL_TERMINAL_INPUT delivers mouse events. Older consoles reject it.
                wanted = (mode.value | 0x80) & ~0x40
                if k32.SetConsoleMode(stdin_handle, wanted | 0x200) or k32.SetConsoleMode(stdin_handle, wanted):
                    self._win_input = (stdin_handle, mode.value)
            h = k32.GetStdHandle(-11)
            if h not in invalid and k32.GetConsoleMode(h, ctypes.byref(mode)):
                self._win_handle = h
                self._win_old_mode = mode.value
                # ENABLE_PROCESSED_OUTPUT | ENABLE_VIRTUAL_TERMINAL_PROCESSING
                k32.SetConsoleMode(h, mode.value | 0x0001 | 0x0004)
            try:
                old_cp = int(k32.GetConsoleOutputCP())
                if old_cp and old_cp != 65001 and k32.SetConsoleOutputCP(65001):
                    self._win_old_cp = old_cp
                if hasattr(sys.stdout, "reconfigure"):
                    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
                    self.use_unicode = True
            except Exception:
                pass
        else:
            import termios
            import tty
            self._fd = sys.stdin.fileno()
            self._old_termios = termios.tcgetattr(self._fd)
            tty.setraw(self._fd)
            # Let the terminal suspend the shell's foreground job, including
            # launchers and pipeline peers. Never broadcast a signal ourselves.
            try:
                if os.tcgetpgrp(self._fd) == os.getpgrp() and os.getsid(0) != os.getpgrp():
                    attrs = termios.tcgetattr(self._fd)
                    attrs[3] |= termios.ISIG
                    disabled = os.fpathconf(self._fd, "PC_VDISABLE")
                    attrs[6][termios.VINTR] = attrs[6][termios.VQUIT] = bytes([disabled & 255])
                    attrs[6][termios.VSUSP] = b"\x1a"
                    termios.tcsetattr(self._fd, termios.TCSANOW, attrs)
            except (OSError, ValueError, termios.error):
                pass
            if hasattr(signal, "SIGWINCH"):
                self._prev_winch = signal.getsignal(signal.SIGWINCH)
                signal.signal(signal.SIGWINCH, self._on_winch)

        self._handlers: Dict[int, Any] = {}
        if os.name == "posix" and threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGTSTP):
                self._handlers[sig] = signal.signal(sig, self._signal)
            if not self._announced:
                self._announced = True
                self._notify_launcher()
        self._active = True
        # Alt-screen + hide cursor + SGR 1006 mouse tracking + clear
        sys.stdout.write("\x1b[?1049h\x1b[?25l\x1b[?1000h\x1b[?1006h\x1b[2J\x1b[H")
        sys.stdout.flush()
        return self

    def _signal(self, sig: int, frame: Any) -> None:
        if not self._pending_sig or self._pending_sig == signal.SIGTSTP:
            self._pending_sig = sig

    @staticmethod
    def _notify_launcher() -> bool:
        """Signal our own npm launcher. Return False if it is gone."""
        parent = os.getppid()
        if parent > 1 and os.environ.get("GGUF_CHECK_JOB_PARENT") == str(parent):
            try:
                if os.getpgid(parent) == os.getpgrp():
                    os.kill(parent, signal.SIGUSR2)
            except ProcessLookupError:
                return False
        return True

    def process_signal(self) -> int:
        """Handle pending signals only between terminal operations."""
        sig = self._pending_sig
        if not sig:
            return 0
        self._pending_sig = 0
        if sig == signal.SIGTSTP:
            self.__exit__()
            # Tell our launcher to stop only after terminal restoration.
            if not self._notify_launcher():
                return 129
            os.kill(os.getpid(), signal.SIGSTOP)
            self.__enter__()
            self.resized = True
            return 0
        return 128 + sig

    def __exit__(self, *_: Any) -> None:
        for sig, previous in getattr(self, "_handlers", {}).items():
            signal.signal(sig, previous)
        if self._active:
            self._active = False
            try:
                restore = "\x1b[?1000l\x1b[?1006l\x1b[?25h\x1b[?1049l\x1b[0m"
                if os.name == "posix":
                    # Avoid a buffered retry at interpreter shutdown after a hangup.
                    os.write(sys.stdout.fileno(), restore.encode("ascii"))
                else:
                    sys.stdout.write(restore)
                    sys.stdout.flush()
            except Exception:
                pass
        if os.name == "nt":
            if self._win_input is not None:
                try:
                    _win_api().SetConsoleMode(*self._win_input)
                except OSError:
                    pass
                self._win_input = None
            if self._win_handle is not None and self._win_old_mode is not None:
                try:
                    _win_api().SetConsoleMode(self._win_handle, self._win_old_mode)
                except Exception:
                    pass
            if self._win_old_cp is not None:
                try:
                    _win_api().SetConsoleOutputCP(self._win_old_cp)
                except Exception:
                    pass
        else:
            if self._fd is not None and self._old_termios is not None:
                try:
                    import termios
                    termios.tcsetattr(self._fd, termios.TCSANOW, self._old_termios)
                except Exception:
                    pass
            if hasattr(signal, "SIGWINCH") and self._prev_winch is not None:
                try:
                    signal.signal(signal.SIGWINCH, self._prev_winch)
                except Exception:
                    pass

    def _on_winch(self, _sig: int, _frame: Any) -> None:
        self.resized = True

    def size(self) -> Tuple[int, int]:
        try:
            sz = shutil.get_terminal_size((100, 30))
            return max(40, sz.columns), max(14, sz.lines)
        except Exception:
            return 100, 30

    def present(self, lines: List[str]) -> None:
        """Atomically paint a complete screen frame using DECSET 2026 synchronized output."""
        buf = ["\x1b[?2026h\x1b[H"]
        for idx, ln in enumerate(lines):
            if idx > 0:
                buf.append("\r\n")
            buf.append(ln)
            buf.append("\x1b[K")
        buf.append("\x1b[?2026l")
        payload = "".join(buf)
        try:
            sys.stdout.write(payload)
        except UnicodeEncodeError:
            enc = getattr(sys.stdout, "encoding", None) or "ascii"
            sys.stdout.write(payload.encode(enc, errors="replace").decode(enc, errors="replace"))
        sys.stdout.flush()

    def read_event(self, timeout: float = 0.08) -> Optional[Tuple[str, Any]]:
        """Non-blocking cross-platform keyboard & SGR-1006 mouse event reader."""
        if self._ev_buf:
            return self._ev_buf.popleft()
        if self.resized:
            self.resized = False
            return ("RESIZE", self.size())

        if os.name == "nt":
            import msvcrt
            end = time.monotonic() + timeout
            while time.monotonic() < end:
                if msvcrt.kbhit():
                    ch = msvcrt.getwch()
                    if ch in ("\x00", "\xe0"):
                        ch2 = msvcrt.getwch()
                        win_map = {
                            "H": "UP", "P": "DOWN", "K": "LEFT", "M": "RIGHT",
                            "I": "PGUP", "Q": "PGDN", "G": "HOME", "O": "END",
                            "S": "DELETE", "\x0f": "SHIFT_TAB",
                        }
                        return ("KEY", win_map.get(ch2, ""))
                    if ch == "\x1b":
                        # Support VT100 / ConPTY / Windows Terminal escape & SGR-1006 mouse sequences
                        seq_chars = [ch]
                        if not msvcrt.kbhit():
                            time.sleep(0.004)
                        while msvcrt.kbhit() and len(seq_chars) < 64:
                            seq_chars.append(msvcrt.getwch())
                        self._enqueue_posix_bytes("".join(seq_chars).encode("utf-8", errors="replace"))
                        return self._ev_buf.popleft() if self._ev_buf else ("KEY", "ESC")
                    return self._map_single_char(ch)
                time.sleep(0.015)
            return None

        import select
        assert self._fd is not None
        try:
            rlist, _, _ = select.select([self._fd], [], [], timeout)
        except OSError as exc:
            if not isinstance(exc, InterruptedError) and exc.errno != errno.EINTR:
                return ("EOF", None)
            if self.resized:
                self.resized = False
                return ("RESIZE", self.size())
            return None
        if not rlist:
            return None

        try:
            raw = os.read(self._fd, 256)
        except OSError:
            return ("EOF", None)
        if not raw:
            return ("EOF", None)
        self._enqueue_posix_bytes(raw)
        return self._ev_buf.popleft() if self._ev_buf else None

    def _map_single_char(self, ch: str) -> Tuple[str, Any]:
        if ch == "\x1a" and os.name == "posix" and self._active:
            # No controlling shell job. Stopping only the child would strand the launcher.
            return ("KEY", "NONE")
        if ch == "\x03":
            return ("KEY", "CTRL_C")
        if ch in ("\r", "\n"):
            return ("KEY", "ENTER")
        if ch == "\t":
            return ("KEY", "TAB")
        if ch == "\x1b":
            return ("KEY", "ESC")
        if ch in ("\x7f", "\x08"):
            return ("KEY", "BACKSPACE")
        if ch == " ":
            return ("KEY", "SPACE")
        return ("KEY", ch)

    def _enqueue_posix_bytes(self, raw: bytes) -> None:
        """Decode all queued keypresses, ANSI sequences & SGR-1006 mouse events without drops."""
        txt = raw.decode("utf-8", errors="replace")
        seq_map = (
            ("\x1b[A", "UP"), ("\x1bOA", "UP"),
            ("\x1b[B", "DOWN"), ("\x1bOB", "DOWN"),
            ("\x1b[C", "RIGHT"), ("\x1bOC", "RIGHT"),
            ("\x1b[D", "LEFT"), ("\x1bOD", "LEFT"),
            ("\x1b[Z", "SHIFT_TAB"),
            ("\x1b[5~", "PGUP"), ("\x1b[6~", "PGDN"),
            ("\x1b[H", "HOME"), ("\x1b[1~", "HOME"), ("\x1bOH", "HOME"),
            ("\x1b[F", "END"), ("\x1b[4~", "END"), ("\x1bOF", "END"),
            ("\x1b[3~", "DELETE"),
        )
        i = 0
        n = len(txt)
        while i < n:
            if txt[i] != "\x1b":
                self._ev_buf.append(self._map_single_char(txt[i]))
                i += 1
                continue
            rem = txt[i:]
            # SGR 1006 Mouse event: \x1b[<Cb;Cx;CyM or m
            m_mouse = re.match(r"\x1b\[<(\d+);(\d+);(\d+)([Mm])", rem)
            if m_mouse:
                cb, cx, cy, act = int(m_mouse.group(1)), int(m_mouse.group(2)), int(m_mouse.group(3)), m_mouse.group(4)
                if cb & 64:
                    self._ev_buf.append(("MOUSE_SCROLL", ("DOWN" if (cb & 1) else "UP", cx, cy)))
                elif act == "M" and (cb & 3) == 0:
                    self._ev_buf.append(("MOUSE_CLICK", (cx, cy, "LEFT")))
                i += m_mouse.end()
                continue
            matched = False
            for prefix, name in seq_map:
                if rem.startswith(prefix):
                    self._ev_buf.append(("KEY", name))
                    i += len(prefix)
                    matched = True
                    break
            if matched:
                continue
            # Unknown CSI sequence (\x1b[...final) - consume cleanly
            m_csi = re.match(r"\x1b\[[0-9;?]*[A-Za-z~]", rem)
            if m_csi:
                i += m_csi.end()
                continue
            # Standalone ESC byte
            self._ev_buf.append(("KEY", "ESC"))
            i += 1


_SEV_ORDER: Dict[str, int] = {
    "KRITISCH": 0, "AUFFÄLLIG": 1, "FEHLER": 2, "UNKLAR": 3, "HINWEIS": 4, "OK": 5,
}


class GGUFCheckTUI:
    """Full-screen interactive TUI for GGUF-Check 2.2.0 (3-row card grid + linear stepper flow)."""

    # Card indices:
    # Row 1 (3 equal hero cards):  0=only, 1=standard, 2=deep
    # Row 2 (1 full-width card):   3=custom
    # Row 3 (2 slimmer cards):     4=hf, 5=selftest
    CARD_KEYS: Tuple[str, ...] = ("only", "standard", "deep", "custom", "hf", "selftest")

    def __init__(
        self,
        *,
        use_color: bool = True,
        use_unicode: bool = True,
        workers: int = 2,
        max_file_seconds: Optional[float] = None,
        max_zero_scale_mb: int = 256,
        hf_token: Optional[str] = None,
        initial_mode: Optional[str] = None,
        initial_paths: Optional[List[str]] = None,
        initial_hf: Optional[List[str]] = None,
    ) -> None:
        self.use_color = use_color
        self.use_unicode = use_unicode
        self.workers = max(1, min(8, workers))
        self.max_file_seconds = max_file_seconds
        self.max_zero_scale_mb = max_zero_scale_mb
        self.hf_token = hf_token
        self.strict = False

        if _CLOUD_GUARD_STATE[0] == "uninit":
            init_platform_cloud_guard()
        self.runner_roots = discover_runner_roots()
        self.local_volumes, self.vol_notes = discover_local_volumes()

        # Navigation & UI state
        self.running = True
        self.screen = "wizard"  # wizard | live | results | system | export
        self.show_help = False
        self.toast = ""
        self.toast_until = 0.0
        self.spinner_idx = 0

        # Screen 1: 3-row Start Card Grid state
        self.wizard_idx = 1          # Default highlight: 2 · STANDARD
        self._last_top_idx = 1       # Remembered column in Row 1 (0, 1, 2)
        self._last_bot_idx = 4       # Remembered column in Row 3 (4, 5)
        self.wizard_editing = False  # Inline input editing for card 3 (custom) or 4 (hf)
        self.custom_path_input = os.path.expanduser("~/Downloads")
        self.hf_repo_input = ""
        self.opt_group_tensors = True
        self.opt_auto_export = False
        self.auto_export_error = ""

        # Screen 2 & 3: Live scan & Findings state
        self.scan_active = False
        self.scan_done = False
        self.scan_interrupted = False
        self.scan_phase = 0
        self.scan_phase_label = L("Ready", "Bereit")
        self.scan_mode_key = "standard"
        self.scan_mode_title = "STANDARD SCAN"
        self.scan_target_kind = "automatisch"
        self.scan_roots: List[Tuple[str, str]] = []
        self.scan_start_ts = 0.0
        self.scan_elapsed = 0.0
        self.disc_stats = DiscoveryStats()
        self.disc_cur_dir = ""
        self.total_candidates = 0
        self.done_candidates = 0
        self.total_model_bytes = 0
        self.total_read_bytes = 0
        self.active_file = ""
        self.active_step = ""
        self.extra_active = 0
        self.results: List[Dict[str, Any]] = []
        self.ollama_tpls: List[Dict[str, Any]] = []
        self.ollama_findings: List[RuleFinding] = []
        self.host_checks: List[HostCheckResult] = []
        self.scanned_realpaths: Set[str] = set()
        self.target_failed = False
        self.live_feed: List[Dict[str, Any]] = []
        self.live_scroll = 0
        self.exit_code = 0

        # Screen 3: Findings Split-Pane Inspector state
        self.res_focus = "list"  # list | detail
        self.res_zoom = False
        self.res_filter = "all"  # all | alerts | hints | unclear
        self.res_sort = "risk"   # risk | size | name
        self.res_search_active = False
        self.res_search = ""
        self.res_sel = 0
        self.res_scroll = 0
        self.detail_scroll = 0

        # Screen 4: System tab scroll
        self.sys_scroll = 0

        # Screen 5: Export state
        self.exp_html = True
        self.exp_json = True
        self.exp_base = os.path.join(os.getcwd(), f"gguf-check-{time.strftime('%Y%m%d-%H%M')}")
        self.exp_focus = 0  # 0=html, 1=json, 2=path, 3=button
        self.exp_editing_path = False
        self.exp_message = ""
        self.exp_is_error = False

        # Background scan coordination
        self._ev_q: "queue.Queue[Tuple[str, Any]]" = queue.Queue()
        self._stop_ev = threading.Event()
        self._scan_thread: Optional[threading.Thread] = None

        # Hit-test regions for mouse clicks (x1, y1, x2, y2, action, arg)
        self._click_targets: List[Tuple[int, int, int, int, str, Any]] = []

        # Auto-launch if caller passed explicit mode/paths/hf alongside --tui
        if initial_hf:
            self.wizard_idx = 4
            self.hf_repo_input = initial_hf[0]
            self.start_scan("hf", hf_targets=list(initial_hf))
        elif initial_paths:
            self.wizard_idx = 3
            self.custom_path_input = initial_paths[0]
            self.start_scan(initial_mode or "standard", explicit_paths=list(initial_paths))
        elif initial_mode in ("only", "standard", "deep"):
            self.wizard_idx = {"only": 0, "standard": 1, "deep": 2}[initial_mode]
            self._last_top_idx = self.wizard_idx
            self.start_scan(initial_mode)

    def _c(self, text: str, code: str) -> str:
        return _tui_style(text, code, self.use_color)

    def _disp_path(self, p: str) -> str:
        p = escape_terminal(p, 0)
        home = os.path.expanduser("~")
        if home and home != "~" and (p == home or p.startswith(home + os.sep)):
            return "~" + p[len(home):]
        return p

    def _short_file_label(self, p: str, max_w: int) -> str:
        """Keep the actual filename readable even when the full path is long."""
        disp = escape_terminal(self._disp_path(p), max_len=0)
        if cell_width(disp) <= max_w:
            return disp
        if "/" in disp or "\\" in disp:
            sep = "/" if "/" in disp else "\\"
            parts = disp.split(sep)
            tail = parts[-1]
            if len(parts) >= 2 and cell_width(parts[-2] + sep + tail) + 2 <= max_w:
                return f"..{sep}{parts[-2]}{sep}{tail}"
            if cell_width(tail) + 3 <= max_w:
                return f"..{sep}{tail}"
            return truncate_middle(tail, max_w)
        return truncate_middle(disp, max_w)

    def _sev_pill(self, sv: str, compact: bool = False) -> str:
        lbl = tr_sev(sv, compact=compact)
        if compact:
            styles = {
                "KRITISCH": "97;41;1",
                "AUFFÄLLIG": "30;43;1",
                "HINWEIS": "30;46",
                "UNKLAR": "97;45",
                "FEHLER": "97;41",
                "OK": "32;1",
            }
            txt = f" {lbl:<4} " if sv != "OK" else f"  {lbl:<3} "
        else:
            styles = {
                "KRITISCH": "97;41;1",
                "AUFFÄLLIG": "30;43;1",
                "HINWEIS": "30;46;1",
                "UNKLAR": "97;45;1",
                "FEHLER": "97;41;1",
                "OK": "30;42;1",
            }
            txt = f" {lbl} "
        return self._c(txt, styles.get(sv, "37"))

    def set_toast(self, msg: str, secs: float = 3.2) -> None:
        self.toast = msg
        self.toast_until = time.monotonic() + secs

    # -------------------- BACKGROUND SCAN WORKER --------------------

    def start_scan(
        self,
        mode_key: str,
        *,
        explicit_paths: Optional[List[str]] = None,
        hf_targets: Optional[List[str]] = None,
    ) -> None:
        if self.scan_active:
            return
        self._stop_ev = threading.Event()
        self._ev_q = queue.Queue()
        self.scan_active = True
        self.scan_done = False
        self.scan_interrupted = False
        self.scan_mode_key = mode_key
        self.scan_start_ts = time.monotonic()
        self.scan_elapsed = 0.0
        self.scan_phase = 1
        self.scan_phase_label = L("Finding AI files & drives", "Dateien & Laufwerke suchen")
        self.disc_stats = DiscoveryStats()
        self.disc_cur_dir = ""
        self.total_candidates = 0
        self.done_candidates = 0
        self.total_model_bytes = 0
        self.total_read_bytes = 0
        self.active_file = ""
        self.active_step = L("Starting...", "Initialisiere...")
        self.extra_active = 0
        self.results = []
        self.ollama_tpls = []
        self.ollama_findings = []
        self.host_checks = []
        self.scanned_realpaths = set()
        self.scan_roots = []
        self.target_failed = False
        self.auto_export_error = ""
        self.live_feed = []
        self.live_scroll = 0
        self.res_sel = 0
        self.res_scroll = 0
        self.detail_scroll = 0
        self.res_filter = "all"
        self.res_search = ""
        self.res_search_active = False
        self.res_zoom = False
        self.wizard_editing = False
        self.screen = "live"

        epaths = list(explicit_paths or [])
        hfs = list(hf_targets or [])
        if mode_key == "selftest":
            self.scan_mode_title = L("SELF-TEST", "SELBSTTEST")
            self.scan_target_kind = "selbsttest"
        elif hfs:
            self.scan_mode_title = "HF REMOTE SCAN"
            self.scan_target_kind = "hf"
        elif epaths:
            self.scan_mode_title = L("CUSTOM PATH", "EIGENER PFAD")
            self.scan_target_kind = "pfade"
        else:
            self.scan_mode_title = {"only": "ONLY SCAN", "standard": "STANDARD SCAN", "deep": "DEEP SCAN"}.get(mode_key, "STANDARD SCAN")
            self.scan_target_kind = "automatisch"

        self._scan_thread = threading.Thread(
            target=self._scan_worker_main,
            args=(mode_key, epaths, hfs),
            daemon=True,
        )
        self._scan_thread.start()

    def cancel_scan(self) -> None:
        if self.scan_active:
            self.scan_interrupted = True
            self._stop_ev.set()
            self.set_toast(L("Cancelling scan cleanly...", "Abbruch angefordert - beende laufende Prüfung..."))

    def _scan_worker_main(self, mode_key: str, explicit_paths: List[str], hf_targets: List[str]) -> None:
        q = self._ev_q
        stop_ev = self._stop_ev
        try:
            if mode_key == "selftest":
                self._run_selftest_in_tui(q)
                return

            if hf_targets:
                q.put(("phase", (2, L("Remote Hugging Face check (HTTP Range)", "Hugging Face Remote-Prüfung (HTTP-Range)"))))
                q.put(("candidates_total", (len(hf_targets), 0)))
                for repo in hf_targets:
                    if stop_ev.is_set():
                        break
                    q.put(("active", (repo, L("HF API & Range check", "HF-API & Range-Abfrage"), 0)))
                    try:
                        rlist = scan_hf_remote(
                            repo,
                            token=resolve_hf_token(self.hf_token),
                            progress_cb=lambda s, r=repo: q.put(("active", (r, s, 0))),
                        )
                        if not any(x.get("status") != "FEHLER" for x in rlist):
                            q.put(("target_failed", None))
                        if rlist:
                            q.put(("candidates_total", (len(rlist), sum(int(x.get("groesse", 0)) for x in rlist))))
                            for rr in rlist:
                                q.put(("result", rr))
                        else:
                            q.put(("result", {
                                "datei": repo, "pfad": repo, "format": "HF-Remote", "groesse": 0,
                                "gelesene_bytes": 0, "status": "FEHLER", "schweregrad": "FEHLER",
                                "risiko_score": 0, "befunde": [],
                                "hinweise": [L("No supported model files found in repo", "Keine unterstützten Modell-Dateien im Repo gefunden")],
                                "regeln": [], "abdeckung": {"remote": "vollständig"},
                            }))
                    except Exception as exc:
                        q.put(("target_failed", None))
                        q.put(("result", {
                            "datei": repo, "pfad": repo, "format": "HF-Remote", "groesse": 0,
                            "gelesene_bytes": 0, "status": "FEHLER", "schweregrad": "FEHLER",
                            "risiko_score": None, "befunde": [], "hinweise": [escape_terminal(str(exc), 200)],
                            "regeln": [], "abdeckung": {"remote": "fehlerhaft"},
                        }))
                q.put(("finished", None))
                return

            eff_mode = mode_key if mode_key in ("only", "standard", "deep") else "standard"
            explicit_local = bool(explicit_paths)
            roots, _ = discover_roots_for_mode(eff_mode, explicit_paths)
            q.put(("roots", roots))
            q.put(("phase", (1, L("Finding AI files & drives", "Dateien & Laufwerke suchen"))))

            ol_names, ol_tpls, ol_findings = scan_ollama_stores(roots)

            def _on_disc(st: DiscoveryStats, cur: str) -> None:
                q.put(("disc", (st.dirs_visited, st.files_seen, st.candidates_found, st.total_candidate_bytes,
                                st.skipped_permission, st.skipped_cloud, st.skipped_special, st.skipped_system, cur)))

            candidates, dstats = discover_candidates(
                roots,
                mode=eff_mode,
                explicit_mode=explicit_local,
                ollama_blob_names=ol_names,
                stop_event=stop_ev,
                progress_cb=_on_disc,
            )
            _account_ollama_models(ol_names, candidates, ol_tpls)
            q.put(("ollama", (ol_tpls, ol_findings)))
            q.put(("disc_final", dstats))
            q.put(("candidates_total", (len(candidates), sum(c.size for c in candidates))))
            q.put(("phase", (2, L("Scanning AI models & formats", "KI-Modelle & Formate prüfen"))))

            if candidates and not stop_ev.is_set():
                w_cnt = min(self.workers, max(1, len(candidates)))
                if eff_mode == "deep":
                    w_cnt = min(w_cnt, 2)
                active_map: Dict[int, Tuple[str, str]] = {}
                alock = threading.Lock()

                def _emit_active() -> None:
                    with alock:
                        vals = list(active_map.values())
                    if vals:
                        q.put(("active", (vals[0][0], vals[0][1], max(0, len(vals) - 1))))

                def _run_one(i: int, cand: ScanCandidate) -> None:
                    if stop_ev.is_set():
                        return
                    with alock:
                        active_map[i] = (cand.shown_path, L("Starting scan", "Starte Prüfung"))
                    _emit_active()

                    def _pcb(step_s: str) -> None:
                        with alock:
                            active_map[i] = (cand.shown_path, step_s)
                        _emit_active()

                    res = scan_candidate_file(
                        cand,
                        mode=eff_mode,
                        max_file_seconds=self.max_file_seconds,
                        max_zero_scale_mb=self.max_zero_scale_mb,
                        stop_event=stop_ev, progress_cb=_pcb,
                    )
                    with alock:
                        active_map.pop(i, None)
                    q.put(("result", res))
                    _emit_active()

                with ThreadPoolExecutor(max_workers=w_cnt) as pool:
                    futs = []
                    for idx, cand in enumerate(candidates):
                        if stop_ev.is_set():
                            break
                        futs.append(pool.submit(_run_one, idx, cand))
                        if len(futs) >= w_cnt * 4:
                            futs.pop(0).result()
                    for f in futs:
                        f.result()

            q.put(("phase", (3, L("Checking runners & host IOCs", "Runner & System-IOCs prüfen"))))
            if not explicit_local and not stop_ev.is_set():
                hchecks = run_host_checks(eff_mode)
                q.put(("host_checks", hchecks))
            q.put(("finished", None))
        except Exception as exc:
            q.put(("fatal", str(exc)))

    def _run_selftest_in_tui(self, q: "queue.Queue[Tuple[str, Any]]") -> None:
        q.put(("phase", (2, L("Offline self-test (isolated temp folder)", "Offline-Selbsttest (isolierter Temp-Ordner)"))))
        clean_tpl = "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}{% endfor %}"
        with tempfile.TemporaryDirectory(prefix="gguf_tui_selftest_") as td:
            fake_pe = (
                b"MZ" + b"\x00" * 58 + struct.pack("<I", 64) + b"PE\x00\x00"
                + struct.pack("<HHIIIHH", 0x8664, 1, 0, 0, 0, 16, 0)
                + struct.pack("<H", 0x020B) + b"\x00" * 64
            )
            tag_hidden = "".join(chr(0xE0000 + ord(c)) for c in "SYNTHETIC HIDDEN TAG")
            files = [
                ("01_clean.gguf", lambda p: _build_synthetic_gguf(p, clean_tpl), "standard"),
                ("02_pe_overlay.gguf", lambda p: _build_synthetic_gguf(p, clean_tpl, tail=fake_pe), "standard"),
                ("03_poisoned_template.gguf", lambda p: _build_synthetic_gguf(p, clean_tpl + " TESTWORT powershell -w hidden Start-Process d.exe"), "standard"),
                ("04_header_padding.gguf", lambda p: _build_synthetic_gguf(p, clean_tpl, pad_junk=True), "standard"),
                ("05_zero_scale_text.gguf", lambda p: _build_synthetic_gguf(p, clean_tpl, q8_zero_payload=b"Hidden zero-scale text with plenty of words and spaces to trigger verification. " * 3), "deep"),
                ("06_zero_scale_clean.gguf", lambda p: _build_synthetic_gguf(p, clean_tpl, q8_clean_zero=True), "deep"),
                ("07_jinja_ssti.gguf", lambda p: _build_synthetic_gguf(p, "{{ ''['__cl' ~ 'ass__']['__sub' ~ 'classes__']() }}"), "standard"),
                ("08_unicode_tags.gguf", lambda p: _build_synthetic_gguf(p, clean_tpl + tag_hidden), "standard"),
                ("09_unknown_type.gguf", lambda p: _build_synthetic_gguf(p, clean_tpl, unknown_type=True), "standard"),
                ("10_pickle_evil.pt", lambda p: _build_synthetic_pickle(p, malicious=True), "standard"),
                ("11_pickle_clean.pt", lambda p: _build_synthetic_pickle(p, malicious=False), "standard"),
                ("12_safetensors_oob.safetensors", lambda p: _build_synthetic_safetensors(p, oob=True), "standard"),
                ("13_safetensors_clean.safetensors", lambda p: _build_synthetic_safetensors(p, oob=False), "standard"),
                ("14_onnx_traversal.onnx", lambda p: _build_synthetic_onnx(p, "../../etc/passwd"), "standard"),
                ("15_keras_lambda.keras", lambda p: _build_synthetic_keras_zip(p, malicious=True), "standard"),
            ]
            q.put(("candidates_total", (len(files), 0)))
            for fname, builder, rmode in files:
                if self._stop_ev.is_set():
                    break
                fp = os.path.join(td, fname)
                builder(fp)
                q.put(("active", (fname, L("Scanning test case", "Prüfe Testdatei"), 0)))
                cand = ScanCandidate(shown_path=fname, real_path=fp, size=os.path.getsize(fp))
                res = scan_candidate_file(cand, mode=rmode)
                q.put(("result", res))
        q.put(("finished", None))

    def drain_events(self) -> bool:
        """Process pending events from background scan thread."""
        changed = False
        # After a cancel, drain everything so the next key press quits instead of cancelling again.
        for _ in range(100_000 if self.scan_interrupted else 120):
            try:
                ev, payload = self._ev_q.get_nowait()
            except queue.Empty:
                break
            changed = True
            if ev == "target_failed":
                self.target_failed = True
            elif ev == "roots":
                self.scan_roots = payload
            elif ev == "phase":
                self.scan_phase, self.scan_phase_label = payload
            elif ev == "disc":
                dv, fs, cf, tb, sp, sc, ss, sy, cur = payload
                self.disc_stats.dirs_visited = dv
                self.disc_stats.files_seen = fs
                self.disc_stats.candidates_found = cf
                self.disc_stats.total_candidate_bytes = tb
                self.disc_stats.skipped_permission = sp
                self.disc_stats.skipped_cloud = sc
                self.disc_stats.skipped_special = ss
                self.disc_stats.skipped_system = sy
                self.disc_cur_dir = cur
                self.total_model_bytes = tb
            elif ev == "disc_final":
                self.disc_stats = payload
                self.disc_cur_dir = ""
            elif ev == "candidates_total":
                self.total_candidates, self.total_model_bytes = payload
            elif ev == "active":
                self.active_file, self.active_step, self.extra_active = payload
            elif ev == "result":
                self.results.append(payload)
                self.done_candidates += 1
                self.total_read_bytes += int(payload.get("gelesene_bytes", 0))
                if payload.get("pfad"):
                    self.scanned_realpaths.add(os.path.realpath(str(payload["pfad"])))
                sv = payload.get("schweregrad", payload.get("status", "OK"))
                if sv in ("KRITISCH", "AUFFÄLLIG", "FEHLER", "UNKLAR") or not str(payload.get("datei", "")).endswith(" (Tensor-Layer)"):
                    self.live_feed.append(payload)
                    if len(self.live_feed) > 500:
                        self.live_feed = self.live_feed[-500:]
            elif ev == "ollama":
                self.ollama_tpls, self.ollama_findings = payload
            elif ev == "host_checks":
                self.host_checks = payload
            elif ev == "fatal":
                self.scan_active = False
                self.scan_done = True
                self.exit_code = 2
                self.set_toast(L(f"Scan error: {escape_terminal(str(payload), 80)}", f"Scan-Fehler: {escape_terminal(str(payload), 80)}"), 6.0)
                self.screen = "results"
            elif ev == "finished":
                self.scan_active = False
                self.scan_done = True
                self.scan_elapsed = time.monotonic() - self.scan_start_ts
                self.active_file = ""
                self.active_step = L("Done", "Abgeschlossen")
                self.extra_active = 0
                if self.scan_mode_key == "selftest" and not self.scan_interrupted:
                    expected_clean = {
                        "01_clean.gguf",
                        "06_zero_scale_clean.gguf",
                        "11_pickle_clean.pt",
                        "13_safetensors_clean.safetensors",
                    }
                    expected_unclear = {"09_unknown_type.gguf"}
                    st_passed = 0
                    for r in self.results:
                        nm = str(r.get("datei", ""))
                        sv = r.get("schweregrad", r.get("status", "OK"))
                        if nm in expected_clean:
                            ok = (sv in ("OK", "HINWEIS"))
                        elif nm in expected_unclear:
                            ok = (sv in ("UNKLAR", "HINWEIS", "AUFFÄLLIG"))
                        else:
                            ok = (sv in ("AUFFÄLLIG", "KRITISCH"))
                        if ok:
                            st_passed += 1
                    st_ok = (len(self.results) == 15 and st_passed == 15)
                    self.exit_code = 0 if st_ok else 1
                    self.set_toast(
                        L(
                            f"Self-test {'passed' if st_ok else 'FAILED'} ({st_passed}/{len(self.results)} checks ok, {fmt_secs(self.scan_elapsed)})",
                            f"Selbsttest {'bestanden' if st_ok else 'FEHLGESCHLAGEN'} ({st_passed}/{len(self.results)} Fälle korrekt, {fmt_secs(self.scan_elapsed)})",
                        ),
                        5.5,
                    )
                else:
                    has_alert = (
                        any(r.get("status") == "AUFFÄLLIG" or r.get("schweregrad") in ("AUFFÄLLIG", "KRITISCH") for r in self.results)
                        or any(o.get("verdaechtig") for o in self.ollama_tpls)
                        or any(f.schweregrad in ("AUFFÄLLIG", "KRITISCH") for f in self.ollama_findings)
                        or any(h.status == "TREFFER" for h in self.host_checks)
                    )
                    failed = _scan_failed(self.results, self.ollama_tpls, self.scan_target_kind in ("hf", "pfade"), self.strict, self.disc_stats, self.host_checks)
                    failed |= self.target_failed
                    if self.scan_target_kind == "pfade":
                        failed |= _missing_target([p for _, p in self.scan_roots], self.results, self.ollama_tpls)
                    self.exit_code = 130 if self.scan_interrupted else (1 if has_alert else (2 if failed else 0))
                    if self.opt_auto_export and not self.scan_interrupted:
                        self._do_export()
                        self.auto_export_error = self.exp_message if self.exp_is_error else ""
                    else:
                        msg = (
                            L(
                                f"Scan finished ({fmt_int(len(self.results))} files, {fmt_secs(self.scan_elapsed)}) - press → for System",
                                f"Scan fertig ({fmt_int(len(self.results))} Dateien, {fmt_secs(self.scan_elapsed)}) - mit → zu System",
                            )
                            if not self.scan_interrupted
                            else L("Scan cancelled - partial results ready.", "Scan abgebrochen - Teilergebnisse bereit.")
                        )
                        if self.exit_code == 2 or _incomplete_files(self.results) or not (self.results or self.ollama_tpls):
                            msg = L("Scan incomplete. Review the results.", "Prüfung unvollständig. Bitte Ergebnisse prüfen.")
                        if has_alert:
                            msg = L("Alerts found. Review the results before using these models.", "Warnungen gefunden. Bitte Ergebnisse prüfen, bevor du diese Modelle nutzt.")
                        self.set_toast(msg, 4.5)
                self.screen = "results"
                self.res_sel = 0
                self.res_scroll = 0
                self.detail_scroll = 0
        if self.scan_active:
            self.scan_elapsed = time.monotonic() - self.scan_start_ts
            self.spinner_idx = (self.spinner_idx + 1) % len(_SPINNER_UNI)
            changed = True
        return changed

    # -------------------- FILTERED & GROUPED RESULTS --------------------

    def visible_results(self) -> List[Dict[str, Any]]:
        """Return filtered, optionally tensor-grouped and sorted result rows."""
        base: List[Dict[str, Any]] = []
        tgroups: Dict[str, Dict[str, Any]] = {}
        for r in self.results:
            sv = r.get("schweregrad", r.get("status", "OK"))
            dname = str(r.get("datei", ""))
            if self.opt_group_tensors and sv == "OK" and dname.endswith(" (Tensor-Layer)"):
                gkey = dname[:-len(" (Tensor-Layer)")]
                g = tgroups.get(gkey)
                if g is None:
                    g = {
                        "datei": gkey,
                        "format": "Safetensors",
                        "groesse": 0,
                        "gelesene_bytes": 0,
                        "status": "OK",
                        "schweregrad": "OK",
                        "risiko_score": 0,
                        "regeln": [],
                        "befunde": [],
                        "hinweise": [],
                        "herkunft": r.get("herkunft"),
                        "abdeckung": {"safetensors": "vollständig"},
                        "_group_count": 0,
                    }
                    tgroups[gkey] = g
                g["groesse"] += int(r.get("groesse", 0))
                g["gelesene_bytes"] += int(r.get("gelesene_bytes", 0))
                g["_group_count"] += 1
            else:
                base.append(r)

        for gkey, g in sorted(tgroups.items()):
            g["datei"] = f"{gkey} ({fmt_int(g['_group_count'])} {L('layers', 'Layer')})"
            base.append(g)

        out: List[Dict[str, Any]] = []
        qlow = self.res_search.strip().lower()
        for r in base:
            sv = r.get("schweregrad", r.get("status", "OK"))
            if self.res_filter == "alerts" and sv not in ("KRITISCH", "AUFFÄLLIG"):
                continue
            if self.res_filter == "hints" and sv != "HINWEIS":
                continue
            if self.res_filter == "unclear" and sv not in ("UNKLAR", "FEHLER"):
                continue
            if qlow:
                hay = " ".join([
                    str(r.get("datei", "")),
                    str(r.get("format", "")),
                    " ".join(str(x.get("id", "")) + " " + str(x.get("titel", "")) for x in r.get("regeln", [])),
                ]).lower()
                if qlow not in hay:
                    continue
            out.append(r)

        if self.res_sort == "risk":
            out.sort(key=lambda x: (_SEV_ORDER.get(x.get("schweregrad", "OK"), 9), -(x.get("risiko_score") or 0), -int(x.get("groesse", 0))))
        elif self.res_sort == "size":
            out.sort(key=lambda x: -int(x.get("groesse", 0)))
        else:
            out.sort(key=lambda x: str(x.get("datei", "")).lower())
        return out

    def _severity_counts(self) -> Dict[str, int]:
        c: Dict[str, int] = collections.Counter()
        for r in self.results:
            c[r.get("schweregrad", r.get("status", "OK"))] += 1
        return c

    # -------------------- REPORT EXPORT --------------------

    def _do_export(self) -> None:
        if self.scan_active:
            self.exp_message = L("Wait for the scan to finish.", "Bitte das Ende der Prüfung abwarten.")
            return
        if not self.exp_html and not self.exp_json:
            self.exp_message = L("Select at least HTML or JSON.", "Bitte mindestens HTML oder JSON aktivieren.")
            self.exp_is_error = True
            return
        base = self.exp_base.strip()
        if not base:
            self.exp_message = L("Please enter an output path.", "Bitte einen Zielpfad angeben.")
            self.exp_is_error = True
            return
        eff_mode = self.scan_mode_key if self.scan_mode_key in ("only", "standard", "deep") else None
        rep = build_json_report(
            mode=eff_mode,
            target_kind=self.scan_target_kind,
            roots=[p for _, p in self.scan_roots],
            results=self.results,
            ollama_tpls=self.ollama_tpls,
            host_checks=self.host_checks,
            disc_stats=self.disc_stats,
            elapsed=self.scan_elapsed,
            exit_code=self.exit_code,
            interrupted=self.scan_interrupted,
        )
        written: List[str] = []
        try:
            if self.exp_html and self.exp_json:
                base = re.sub(r"\.(?:html|json)$", "", base, flags=re.I)
            hp = base if base.lower().endswith(".html") else (base + ".html")
            jp = base if base.lower().endswith(".json") else (base + ".json")
            for wanted, target in ((self.exp_html, hp), (self.exp_json, jp)):
                if wanted:
                    _check_report_target(target, target == hp, self.scanned_realpaths)
            if self.exp_html:
                _atomic_write_text(hp, render_html_report(rep), self.scanned_realpaths)
                written.append(self._disp_path(hp))
            if self.exp_json:
                _atomic_write_text(jp, _report_json(localize_json_report(rep)) + "\n", self.scanned_realpaths)
                written.append(self._disp_path(jp))
            self.exp_message = L("Saved: ", "Gespeichert: ") + ", ".join(written)
            self.exp_is_error = False
            self.auto_export_error = ""
            self.set_toast(self.exp_message, 5.0)
        except Exception as exc:
            self.exp_message = L(f"Export failed: {exc}", f"Export fehlgeschlagen: {exc}")
            self.exp_is_error = True
            self.set_toast(self.exp_message, 5.0)

    # -------------------- EVENT HANDLER (UPDATE) --------------------

    def _step_workflow(self, delta: int) -> None:
        """Move cleanly forward (+1) or backward (-1) along the workflow stepper."""
        order = ["wizard", "live", "results", "system", "export"]
        cur = order.index(self.screen)
        nxt = cur + delta
        while 0 <= nxt < len(order):
            cand = order[nxt]
            if cand == "live" and not self.scan_active:
                # Skip live tab when scan is already done (go straight Start <-> Findings)
                nxt += delta
                continue
            if cand in ("results", "system", "export") and not (self.scan_done or self.results):
                self.set_toast(L("Run a scan first to view results.", "Erst einen Scan starten, dann sind Ergebnisse verfügbar."))
                return
            self.screen = cand
            return

    def handle_event(self, kind: str, payload: Any) -> None:
        if kind == "RESIZE":
            return
        if kind == "MOUSE_SCROLL":
            direction, _, _ = payload
            delta = 1 if direction == "DOWN" else -1
            if self.screen == "results":
                if self.res_focus == "detail" or self.res_zoom:
                    self.detail_scroll = max(0, self.detail_scroll + delta * 2)
                else:
                    vis = self.visible_results()
                    if vis:
                        self.res_sel = max(0, min(len(vis) - 1, self.res_sel + delta))
                        self.detail_scroll = 0
            elif self.screen == "system":
                self.sys_scroll = max(0, self.sys_scroll + delta * 2)
            elif self.screen == "live":
                self.live_scroll = max(0, self.live_scroll + delta)
            return

        if kind == "MOUSE_CLICK":
            cx, cy, _ = payload
            if self.show_help:
                self.show_help = False
                return
            for x1, y1, x2, y2, act, arg in reversed(self._click_targets):
                if x1 <= cx <= x2 and y1 <= cy <= y2:
                    if act == "tab":
                        self._switch_screen(str(arg))
                    elif act == "wizard_card":
                        idx = int(arg)
                        if self.wizard_idx == idx:
                            if idx in (3, 4) and self.wizard_editing:
                                self._trigger_wizard_start()
                            else:
                                self._trigger_wizard_start()
                        else:
                            self.wizard_idx = idx
                            if idx in (0, 1, 2):
                                self._last_top_idx = idx
                            elif idx in (4, 5):
                                self._last_bot_idx = idx
                            self.wizard_editing = False
                    elif act == "wizard_edit":
                        self.wizard_idx = int(arg)
                        self.wizard_editing = True
                    elif act == "opt_group":
                        self.opt_group_tensors = not self.opt_group_tensors
                    elif act == "opt_workers":
                        self.workers = 1 if self.workers >= 8 else self.workers + 1
                    elif act == "opt_export":
                        self.opt_auto_export = not self.opt_auto_export
                    elif act == "res_filter":
                        self.res_filter = str(arg)
                        self.res_sel = 0
                        self.res_scroll = 0
                        self.detail_scroll = 0
                    elif act == "res_row":
                        self.res_sel = int(arg)
                        self.res_focus = "list"
                        self.detail_scroll = 0
                    elif act == "export_now":
                        self._do_export()
                    elif act == "export_toggle":
                        if arg == "html":
                            self.exp_html = not self.exp_html
                        elif arg == "json":
                            self.exp_json = not self.exp_json
                    return
            return

        if kind != "KEY":
            return
        key = str(payload)

        if key == "CTRL_C":
            if self.scan_active:
                self.cancel_scan()
            else:
                self.running = False
            return

        if self.show_help:
            self.show_help = False
            return

        if self.screen == "results" and self.res_search_active:
            if key == "ESC":
                self.res_search = ""
                self.res_search_active = False
                self.res_sel = 0
            elif key == "ENTER":
                self.res_search_active = False
                self.res_sel = 0
            elif key == "BACKSPACE":
                self.res_search = self.res_search[:-1]
                self.res_sel = 0
            elif key == "SPACE":
                self.res_search += " "
                self.res_sel = 0
            elif len(key) == 1 and key.isprintable():
                self.res_search += key
                self.res_sel = 0
            return

        if self.screen == "wizard" and self.wizard_editing:
            if key == "ESC":
                self.wizard_editing = False
            elif key == "TAB":
                self.wizard_editing = False
            elif key == "ENTER":
                self._trigger_wizard_start()
            elif key == "BACKSPACE":
                if self.wizard_idx == 3:
                    self.custom_path_input = self.custom_path_input[:-1]
                elif self.wizard_idx == 4:
                    self.hf_repo_input = self.hf_repo_input[:-1]
            elif key == "SPACE":
                if self.wizard_idx == 3:
                    self.custom_path_input += " "
            elif len(key) == 1 and key.isprintable():
                if self.wizard_idx == 3:
                    self.custom_path_input += key
                elif self.wizard_idx == 4:
                    self.hf_repo_input += key
            return

        if self.screen == "export" and self.exp_editing_path:
            if key in ("ESC", "ENTER"):
                self.exp_editing_path = False
                if key == "ENTER":
                    self.exp_focus = 3
            elif key == "BACKSPACE":
                self.exp_base = self.exp_base[:-1]
            elif key == "SPACE":
                self.exp_base += " "
            elif len(key) == 1 and key.isprintable():
                self.exp_base += key
            return

        if key == "?":
            self.show_help = True
            return
        if key == "q":
            if self.scan_active:
                self.cancel_scan()
            else:
                self.running = False
            return
        if key == "[":
            self._step_workflow(-1)
            return
        if key == "]":
            self._step_workflow(+1)
            return
        if key in ("1", "2", "3", "4", "5") and self.screen != "wizard":
            tab_map = {"1": "wizard", "2": "live", "3": "results", "4": "system", "5": "export"}
            self._switch_screen(tab_map[key])
            return

        if self.screen == "wizard":
            self._handle_wizard_key(key)
        elif self.screen == "live":
            self._handle_live_key(key)
        elif self.screen == "results":
            self._handle_results_key(key)
        elif self.screen == "system":
            self._handle_system_key(key)
        elif self.screen == "export":
            self._handle_export_key(key)

    def _switch_screen(self, target: str) -> None:
        if target in ("results", "system", "export") and not (self.scan_done or self.results):
            self.set_toast(L("Run a scan first to view results.", "Erst einen Scan starten, dann sind Ergebnisse verfügbar."))
            return
        if target == "live" and not (self.scan_active or self.scan_done):
            self.set_toast(L("Start a scan from the Start screen first.", "Noch kein Scan gestartet - Modus im Start-Screen wählen."))
            return
        self.screen = target

    def _trigger_wizard_start(self) -> None:
        mkey = self.CARD_KEYS[self.wizard_idx]
        if mkey == "custom":
            p = os.path.expanduser(self.custom_path_input.strip().strip('"').strip("'"))
            if not p or not os.path.exists(win_long_path(p)):
                self.set_toast(L("Path not found. Type a valid folder or file path.", "Pfad nicht gefunden. Bitte gültigen Ordner oder Datei eingeben."), 4.0)
                self.wizard_editing = True
                return
            self.start_scan("standard", explicit_paths=[p])
        elif mkey == "hf":
            repo = self.hf_repo_input.strip()
            if not repo or "/" not in repo:
                self.set_toast(L("Enter a Hugging Face repo like owner/repo.", "Bitte Hugging-Face-Repo im Format besitzer/repo eingeben."), 4.0)
                self.wizard_editing = True
                return
            self.start_scan("hf", hf_targets=[repo])
        else:
            self.start_scan(mkey)

    def _handle_wizard_key(self, key: str) -> None:
        idx = self.wizard_idx
        # 2D spatial navigation across Row 1 (0,1,2) <-> Row 2 (3) <-> Row 3 (4,5)
        if key in ("LEFT", "h"):
            if idx in (0, 1, 2):
                self.wizard_idx = (idx - 1) % 3
                self._last_top_idx = self.wizard_idx
            elif idx in (4, 5):
                self.wizard_idx = 4 if idx == 5 else 5
                self._last_bot_idx = self.wizard_idx
        elif key in ("RIGHT", "l"):
            if idx in (0, 1, 2):
                self.wizard_idx = (idx + 1) % 3
                self._last_top_idx = self.wizard_idx
            elif idx in (4, 5):
                self.wizard_idx = 5 if idx == 4 else 4
                self._last_bot_idx = self.wizard_idx
            elif idx == 3 and (self.scan_done or self.results):
                self._step_workflow(+1)
        elif key in ("DOWN", "j"):
            if idx in (0, 1, 2):
                self._last_top_idx = idx
                self.wizard_idx = 3
            elif idx == 3:
                self.wizard_idx = self._last_bot_idx
            else:
                self._last_bot_idx = idx
                self.wizard_idx = self._last_top_idx
        elif key in ("UP", "k"):
            if idx in (4, 5):
                self._last_bot_idx = idx
                self.wizard_idx = 3
            elif idx == 3:
                self.wizard_idx = self._last_top_idx
            else:
                self._last_top_idx = idx
                self.wizard_idx = self._last_bot_idx
        elif key in ("1", "2", "3", "4", "5", "6"):
            self.wizard_idx = int(key) - 1
            if self.wizard_idx in (0, 1, 2):
                self._last_top_idx = self.wizard_idx
            elif self.wizard_idx in (4, 5):
                self._last_bot_idx = self.wizard_idx
        elif key == "TAB":
            if idx in (3, 4):
                self.wizard_editing = True
            else:
                self.wizard_idx = (idx + 1) % 6
        elif key == "ENTER":
            if idx == 4 and not self.hf_repo_input.strip():
                self.wizard_editing = True
            else:
                self._trigger_wizard_start()
        elif key == "g":
            self.opt_group_tensors = not self.opt_group_tensors
            self.set_toast(L("Group Ollama layers: ", "Ollama-Layer gruppieren: ") + (L("ON", "AN") if self.opt_group_tensors else L("OFF", "AUS")), 2.0)
        elif key == "a":
            self.opt_auto_export = not self.opt_auto_export
            self.set_toast(L("Auto-export HTML + JSON: ", "Auto-Export HTML + JSON: ") + (L("ON", "AN") if self.opt_auto_export else L("OFF", "AUS")), 2.0)
        elif key in ("+", "="):
            self.workers = min(8, self.workers + 1)
            self.set_toast(L(f"Parallel workers: {self.workers}", f"Parallele Worker: {self.workers}"), 2.0)
        elif key == "-":
            self.workers = max(1, self.workers - 1)
            self.set_toast(L(f"Parallel workers: {self.workers}", f"Parallele Worker: {self.workers}"), 2.0)

    def _handle_live_key(self, key: str) -> None:
        if key == "ESC":
            if self.scan_active:
                self.cancel_scan()
            else:
                self.screen = "results"
        elif key in ("UP", "k"):
            self.live_scroll = max(0, self.live_scroll - 1)
        elif key in ("DOWN", "j"):
            self.live_scroll = min(max(0, len(self.live_feed) - 1), self.live_scroll + 1)
        elif key in ("ENTER", "RIGHT", "l") and (self.results or self.scan_done):
            self.screen = "results"
        elif key in ("LEFT", "h") and not self.scan_active:
            self.screen = "wizard"

    def _handle_results_key(self, key: str) -> None:
        vis = self.visible_results()
        if self.res_zoom:
            if key in ("ESC", "z", "ENTER"):
                self.res_zoom = False
            elif key in ("UP", "k"):
                self.detail_scroll = max(0, self.detail_scroll - 1)
            elif key in ("DOWN", "j"):
                self.detail_scroll += 1
            elif key == "PGUP":
                self.detail_scroll = max(0, self.detail_scroll - 10)
            elif key == "PGDN":
                self.detail_scroll += 10
            return

        # Effortless left/right workflow navigation!
        if key in ("RIGHT", "l"):
            self._step_workflow(+1)
            return
        if key in ("LEFT", "h"):
            self._step_workflow(-1)
            return
        if key == "/":
            self.res_search_active = True
            return
        if key == "TAB":
            self.res_focus = "detail" if self.res_focus == "list" else "list"
            return
        if key in ("ENTER", "z") and vis:
            self.res_zoom = True
            return
        if key == "f":
            order = ("all", "alerts", "hints", "unclear")
            self.res_filter = order[(order.index(self.res_filter) + 1) % len(order)]
            self.res_sel = 0
            self.res_scroll = 0
            self.detail_scroll = 0
            return
        if key == "!":
            self.res_filter = "alerts" if self.res_filter != "alerts" else "all"
            self.res_sel = 0
            self.res_scroll = 0
            return
        if key == "s":
            sorder = ("risk", "size", "name")
            self.res_sort = sorder[(sorder.index(self.res_sort) + 1) % len(sorder)]
            self.res_sel = 0
            lbl = {"risk": L("Risk", "Risiko"), "size": L("Size", "Größe"), "name": L("Name", "Name")}[self.res_sort]
            self.set_toast(L(f"Sort: {lbl}", f"Sortierung: {lbl}"), 2.0)
            return
        if key == "g":
            self.opt_group_tensors = not self.opt_group_tensors
            self.res_sel = 0
            self.set_toast(L("Ollama layers: ", "Ollama-Layer: ") + (L("grouped", "gruppiert") if self.opt_group_tensors else L("expanded", "einzeln")), 2.0)
            return
        if key == "e":
            self.screen = "export"
            return
        if key == "n":
            self.screen = "wizard"
            self.wizard_editing = False
            return

        if self.res_focus == "detail":
            if key in ("UP", "k"):
                self.detail_scroll = max(0, self.detail_scroll - 1)
            elif key in ("DOWN", "j"):
                self.detail_scroll += 1
            elif key == "PGUP":
                self.detail_scroll = max(0, self.detail_scroll - 8)
            elif key == "PGDN":
                self.detail_scroll += 8
            elif key == "ESC":
                self.res_focus = "list"
        else:
            if key == "ESC" and self.res_search:
                self.res_search = ""
                self.res_sel = 0
                self.res_scroll = 0
                self.detail_scroll = 0
                return
            if not vis:
                return
            if key in ("UP", "k"):
                self.res_sel = max(0, self.res_sel - 1)
                self.detail_scroll = 0
            elif key in ("DOWN", "j"):
                self.res_sel = min(len(vis) - 1, self.res_sel + 1)
                self.detail_scroll = 0
            elif key == "PGUP":
                self.res_sel = max(0, self.res_sel - 10)
                self.detail_scroll = 0
            elif key == "PGDN":
                self.res_sel = min(len(vis) - 1, self.res_sel + 10)
                self.detail_scroll = 0
            elif key == "HOME":
                self.res_sel = 0
                self.detail_scroll = 0
            elif key == "END":
                self.res_sel = len(vis) - 1
                self.detail_scroll = 0

    def _handle_system_key(self, key: str) -> None:
        if key in ("RIGHT", "l", "ENTER", "e"):
            self.screen = "export"
        elif key in ("LEFT", "h", "ESC"):
            self.screen = "results"
        elif key in ("UP", "k"):
            self.sys_scroll = max(0, self.sys_scroll - 1)
        elif key in ("DOWN", "j"):
            self.sys_scroll += 1
        elif key == "PGUP":
            self.sys_scroll = max(0, self.sys_scroll - 8)
        elif key == "PGDN":
            self.sys_scroll += 8
        elif key == "n":
            self.screen = "wizard"

    def _handle_export_key(self, key: str) -> None:
        if key in ("LEFT", "h", "ESC"):
            self.screen = "system" if (self.scan_done or self.results) else "wizard"
        elif key in ("UP", "k"):
            self.exp_focus = (self.exp_focus - 1) % 4
        elif key in ("DOWN", "j", "TAB"):
            self.exp_focus = (self.exp_focus + 1) % 4
        elif key == "SPACE":
            if self.exp_focus == 0:
                self.exp_html = not self.exp_html
            elif self.exp_focus == 1:
                self.exp_json = not self.exp_json
            elif self.exp_focus == 2:
                self.exp_editing_path = True
            elif self.exp_focus == 3:
                self._do_export()
        elif key == "ENTER":
            if self.exp_focus == 2:
                self.exp_editing_path = True
            else:
                self._do_export()
        elif key == "n":
            self.screen = "wizard"

    # -------------------- FRAME RENDERER (VIEW) --------------------

    def render_frame(self, cols: int, rows: int) -> List[str]:
        """Render complete (rows x cols) screen frame deterministically."""
        self._click_targets = []
        if cols < 54 or rows < 15:
            msg = [
                self._c(f"GGUF-Check {VERSION.split()[0]}", "96;1"),
                L(f"Window too small ({cols}x{rows}). Resize to at least 54x15.", f"Fenster zu klein ({cols}x{rows}). Mindestens 54x15 benötigt."),
                L("Press 'q' to quit.", "Drücke 'q' zum Beenden."),
            ]
            return [_tui_clip_pad(msg[i] if i < len(msg) else "", cols) for i in range(rows)]

        header = self._render_header(cols)
        body_h = rows - 3
        if self.screen == "wizard":
            body = self._render_wizard(cols, body_h)
            if self.wizard_editing:
                footer_hint = L("Type path/repo  Enter Start scan  Esc Stop editing", "Tippen  Enter Scan starten  Esc Bearbeitung beenden")
            else:
                footer_hint = L(
                    "←/→/↑/↓ Choose card  Enter Start  Tab Edit path  ? Help  q Quit",
                    "←/→/↑/↓ Karte wählen  Enter Start  Tab Pfad ändern  ? Hilfe  q Beenden",
                )
        elif self.screen == "live":
            body = self._render_live(cols, body_h)
            footer_hint = L(
                "↑/↓ Scroll feed  → Findings  Esc Cancel scan  ? Help",
                "↑/↓ Feed scrollen  → Befunde  Esc Scan abbrechen  ? Hilfe",
            )
        elif self.screen == "results":
            body = self._render_results(cols, body_h)
            footer_hint = L(
                "↑/↓ Select  Tab Scroll  Enter Zoom  f Filter  / Search  → System  ? Help  q Quit",
                "↑/↓ Datei  Tab Scroll  Enter Zoom  f Filter  / Suche  → System  ? Hilfe  q Beenden",
            )
        elif self.screen == "system":
            body = self._render_system(cols, body_h)
            footer_hint = L(
                "← Findings  ↑/↓ Scroll  → / Enter Export  n New scan  ? Help  q Quit",
                "← Befunde  ↑/↓ Scrollen  → / Enter Export  n Neu  ? Hilfe  q Beenden",
            )
        else:
            body = self._render_export(cols, body_h)
            footer_hint = L(
                "← System  ↑/↓ Field  Space Toggle  Enter Save  n New scan  q Quit",
                "← System  ↑/↓ Feld  Space Umschalten  Enter Speichern  n Neu  q Beenden",
            )

        if self.screen == "wizard" and self.scan_done and not self.wizard_editing:
            footer_hint = L("Arrows Select  Enter Start  Tab Edit  ] Results  ? Help  q Quit",
                            "Pfeile Auswahl  Enter Start  Tab Ändern  ] Ergebnisse  ? Hilfe  q Beenden")
        if self.screen == "results" and cols <= 90:
            footer_hint = L("↑/↓ Select  Tab Scroll  Enter Zoom  f Filter  / Search  → System  q Quit",
                            "↑/↓ Datei  Tab Scroll  Enter Zoom  f Filter  / Suche  → System  q Beenden")
        self._click_targets = [(x, y, min(end, cols), min(bottom, rows), kind, arg)
                               for x, y, end, bottom, kind, arg in self._click_targets if x <= cols and y <= rows]
        while len(body) < body_h:
            body.append(" " * cols)
        body = body[:body_h]

        footer = self._render_footer(cols, footer_hint)
        frame = header + body + [footer]

        if self.show_help:
            frame = self._overlay_help_modal(frame, cols, rows)
        if not self.use_unicode:
            trans = str.maketrans({
                "↑": "^", "↓": "v", "←": "<", "→": ">",
                "▶": ">", "✓": "+", "✗": "x", "±": "~", "·": "|",
                "─": "-", "│": "|", "╭": "+", "╮": "+", "╰": "+", "╯": "+",
                "█": "_", "░": ".", "◉": "*", "○": "o", "…": ".", "★": "*", "›": ">",
            })
            frame = [ln.translate(trans) for ln in frame]
        return [_tui_clip_pad(ln, cols) for ln in frame[:rows]]

    def _render_header(self, cols: int) -> List[str]:
        title = self._c(" GGUF-Check " if cols <= 90 else f" GGUF-Check {VERSION.split()[0]} ", "30;46;1")
        tabs = [
            ("wizard", L("1 Start", "1 Start")),
            ("live", L("2 Scan", "2 Scan")),
            ("results", L("3 Findings", "3 Befunde")),
            ("system", "4 System !" if any(self._system_counts()) else "4 System"),
            ("export", L("5 Export", "5 Export")),
        ]
        tab_parts: List[str] = []
        x_cursor = cell_width(title) + 2
        arrow = self._c(" › " if self.use_unicode else " > ", "90")
        arrow_w = 3
        for ti, (tkey, tlbl) in enumerate(tabs):
            if ti > 0:
                tab_parts.append(arrow)
                x_cursor += arrow_w
            txt = f" {tlbl} "
            if self.screen == tkey:
                txt = txt if self.use_color else f"[{tlbl}]"
                pill = self._c(txt, "97;44;1")
            elif tkey in ("results", "system", "export") and not (self.scan_done or self.results):
                pill = self._c(txt, "90")
            elif tkey == "live" and not (self.scan_active or self.scan_done):
                pill = self._c(txt, "90")
            else:
                pill = self._c(txt, "36")
            w_pill = cell_width(txt)
            self._click_targets.append((x_cursor + 1, 1, x_cursor + w_pill, 1, "tab", tkey))
            x_cursor += w_pill
            tab_parts.append(pill)

        left_s = title + "  " + "".join(tab_parts)
        max_host = max(6, min(18, cols - cell_width(left_s) - cell_width(safe_os_name()) - 6))
        right_tag = self._c(f"{safe_os_name()} · {truncate_middle(safe_hostname(), max_host)}", "90")
        gap = max(1, cols - cell_width(left_s) - cell_width(right_tag) - 1)
        row1 = left_s + (" " * gap) + right_tag if cell_width(left_s) + cell_width(right_tag) < cols else left_s
        sep = self._c(("─" if self.use_unicode else "-") * cols, "90")
        return [_tui_clip_pad(row1, cols), sep]

    def _render_footer(self, cols: int, hint: str) -> str:
        if self.toast and time.monotonic() < self.toast_until:
            bar = self._c(" " + escape_terminal(self.toast, cols - 4) + " ", "30;43;1")
            return _tui_clip_pad(bar, cols)
        return _tui_clip_pad(self._c(" " + hint, "30;47" if not self.use_color else "97;100"), cols)

    def _render_wizard(self, cols: int, height: int) -> List[str]:
        """3-row hero card grid:
        Row 1: [Only Scan] [Standard ★] [Deep Scan]  (3 equal featured cards)
        Row 2: [Custom Folder / File               ]  (full-width card matching Row 1)
        Row 3: [Hugging Face Repo] [Self-Test      ]  (2 slimmer utility cards)
        Footer strip: compact 1-line options & safety status
        """
        if cols < 74:
            # Compact stacked layout for very narrow terminals (<74 cols)
            return self._render_wizard_narrow(cols, height)

        # Adaptive vertical budget so everything fits cleanly from 20 to 50+ rows
        # Reserve 1 row for options strip + 1 blank breathing row if space permits
        avail = max(14, height - 1)
        if avail >= 17:
            h_top, h_mid, h_bot = 7, 5, 4
        elif avail >= 15:
            h_top, h_mid, h_bot = 6, 4, 4
        else:
            h_top, h_mid, h_bot = 5, 4, 4

        # Exact column widths summing to `cols`
        w1 = (cols - 2) // 3
        w2 = (cols - 2) // 3
        w3 = cols - 2 - w1 - w2

        n_runners = len(self.runner_roots)
        n_vols = len(self.local_volumes)

        def _hero_card(cidx: int, title: str, badge: str, badge_col: str, desc_lines: List[str], foot_idle: str, cw: int, x0: int) -> List[str]:
            sel = (self.wizard_idx == cidx)
            bcol = "96;1" if sel else ("36" if cidx == 1 else "90")
            lines_c: List[str] = [self._c(badge, badge_col if sel or cidx == 1 else "90")]
            inner_max = max(14, cw - 4)
            for dl in desc_lines:
                for wl in _wrap_cells(dl, inner_max):
                    lines_c.append(self._c(wl, "1" if sel else "37"))
            # Pad to push bottom CTA to last inner row
            inner_h = h_top - 2
            while len(lines_c) < inner_h - 1:
                lines_c.append("")
            lines_c = lines_c[:max(1, inner_h - 1)]
            if sel:
                lines_c.append(self._c(L(" ▶ Start  [Enter] ", " ▶ Start  [Enter] "), "30;42;1"))
            else:
                lines_c.append(self._c(foot_idle, "36" if cidx == 1 else "90"))
            self._click_targets.append((x0, 3, x0 + cw - 1, 3 + h_top - 1, "wizard_card", cidx))
            return _tui_panel(
                title, lines_c, cw, h_top, active=sel, border_color=bcol,
                use_color=self.use_color, use_unicode=self.use_unicode,
            )

        c_only = _hero_card(
            0,
            L("1 · ONLY SCAN", "1 · ONLY SCAN"),
            L("Fast · AI Apps Only", "Schnell · Nur KI-Apps"),
            "36;1",
            [L("Ollama, LM Studio, HF, ComfyUI & local runners.", "Ollama, LM Studio, HF, ComfyUI & lokale Runner.")],
            L(f"Detected: {n_runners} folder(s)", f"Erkannt: {n_runners} Ordner"),
            w1, 1,
        )
        c_std = _hero_card(
            1,
            L("2 · STANDARD ★", "2 · STANDARD ★"),
            L("Recommended", "Empfohlen"),
            "33;1",
            [L("AI apps + Downloads + drives + host malware checks.", "KI-Apps + Downloads + Laufwerke + Host-IOCs.")],
            L("Best everyday choice", "Beste Wahl für den Alltag"),
            w2, 1 + w1 + 1,
        )
        c_deep = _hero_card(
            2,
            L("3 · DEEP SCAN", "3 · DEEP SCAN"),
            L("Local drives", "Lokale Laufwerke"),
            "35;1",
            [L("Renamed files, more weight checks and SHA-256.", "Umbenannte Dateien, mehr Gewichtsprüfungen und SHA-256.")],
            L(f"Local drives: {n_vols}", f"Lokale Laufwerke: {n_vols}"),
            w3, 1 + w1 + 1 + w2 + 1,
        )
        row1 = _tui_hstack(_tui_hstack(c_only, c_std, gap=1), c_deep, gap=1)

        # Row 2: Full-width Custom Folder / File card
        y_mid = 3 + h_top
        sel_mid = (self.wizard_idx == 3)
        edit_mid = sel_mid and self.wizard_editing
        cur_p = self.custom_path_input
        cursor_m = "█" if edit_mid else ""
        inp_w = max(20, cols - 32)
        p_shown = escape_terminal(cur_p, inp_w) + cursor_m
        inp_col = "30;47" if edit_mid else ("97;44" if sel_mid else "36")
        edit_hint = self._c(L(" [Enter] Scan  [Esc] Done", " [Enter] Scan  [Esc] Fertig"), "90") if edit_mid else self._c(L("  [Tab] Edit", "  [Tab] Ändern"), "90")
        mid_line1 = f"{self._c(L('Path:', 'Pfad:'), '1')} {self._c(' ' + p_shown.ljust(min(inp_w, max(16, cell_width(p_shown) + 2))) + ' ', inp_col)}{edit_hint}"

        exp_p = os.path.expanduser(cur_p.strip())
        if exp_p and os.path.isdir(exp_p):
            val_s = self._c(L("✓ Folder ready", "✓ Ordner bereit"), "32")
        elif exp_p and os.path.isfile(exp_p):
            val_s = self._c(L("✓ File ready", "✓ Datei bereit"), "32")
        else:
            val_s = self._c(L("✗ Path not found (press Tab to edit)", "✗ Pfad nicht gefunden (Tab zum Bearbeiten)"), "33")
        mid_cta = self._c(L(" ▶ Start  [Enter] ", " ▶ Start  [Enter] "), "30;42;1") if sel_mid else self._c(L("Scans only this folder or file (read-only)", "Prüft nur diesen Pfad (rein lesend)"), "90")
        mid_gap = max(2, cols - 4 - cell_width(val_s) - cell_width(mid_cta))
        mid_line2 = val_s + (" " * mid_gap) + mid_cta

        mid_body = [mid_line1, "", mid_line2] if h_mid >= 5 else [mid_line1, mid_line2]
        self._click_targets.append((1, y_mid, cols, y_mid + h_mid - 1, "wizard_card", 3))
        self._click_targets.append((8, y_mid + 1, min(cols - 12, 8 + inp_w + 2), y_mid + 1, "wizard_edit", 3))
        row2 = _tui_panel(
            L("4 · CUSTOM FOLDER OR FILE", "4 · EIGENER ORDNER ODER DATEI"),
            mid_body, cols, h_mid, active=sel_mid,
            border_color=("96;1" if sel_mid else "90"),
            use_color=self.use_color, use_unicode=self.use_unicode,
        )

        # Row 3: Two slimmer utility cards side-by-side (Hugging Face | Self-Test)
        y_bot = y_mid + h_mid
        wl = (cols - 1) // 2
        wr = cols - 1 - wl

        sel_hf = (self.wizard_idx == 4)
        edit_hf = sel_hf and self.wizard_editing
        hf_w = max(14, wl - 20)
        hf_val = self.hf_repo_input
        hf_cur = "█" if edit_hf else ""
        hf_placeholder = hf_val if (hf_val or edit_hf) else "owner/repo"
        hf_style = "30;47" if edit_hf else ("97;44" if sel_hf else "90")
        hf_l1 = self._c(L("Remote check without full download", "Online-Prüfung ohne Volldownload"), "1" if sel_hf else "90")
        hf_l2 = f"{self._c('Repo:', '1')} {self._c(' ' + escape_terminal(hf_placeholder, hf_w) + hf_cur + ' ', hf_style)}"
        if sel_hf and not edit_hf:
            hf_l2 += " " + self._c(L("[Tab] Edit", "[Tab] Tippen"), "90")
        elif "/" in hf_val and len(hf_val.strip()) >= 3:
            hf_l2 += " " + self._c("✓", "32;1")
        hf_body = [hf_l1, hf_l2] if h_bot == 4 else [hf_l1, "", hf_l2]
        self._click_targets.append((1, y_bot, wl, y_bot + h_bot - 1, "wizard_card", 4))
        self._click_targets.append((8, y_bot + (2 if h_bot == 4 else 3), wl - 2, y_bot + (2 if h_bot == 4 else 3), "wizard_edit", 4))
        c_hf = _tui_panel(
            L("5 · HUGGING FACE REPO", "5 · HUGGING FACE REPO"),
            hf_body, wl, h_bot, active=sel_hf,
            border_color=("96;1" if sel_hf else "90"),
            use_color=self.use_color, use_unicode=self.use_unicode,
        )

        sel_st = (self.wizard_idx == 5)
        st_l1 = self._c(L("Check 15 samples offline", "15 Beispiele offline prüfen"), "1" if sel_st else "90")
        st_l2 = self._c(L(" ▶ Run self-test  [Enter] ", " ▶ Selbsttest starten  [Enter] "), "30;42;1") if sel_st else self._c(L("No access to your model files", "Ohne Zugriff auf deine Modelle"), "90")
        st_body = [st_l1, st_l2] if h_bot == 4 else [st_l1, "", st_l2]
        self._click_targets.append((wl + 2, y_bot, cols, y_bot + h_bot - 1, "wizard_card", 5))
        c_st = _tui_panel(
            L("6 · SELF-TEST (OFFLINE)", "6 · SELBSTTEST (OFFLINE)"),
            st_body, wr, h_bot, active=sel_st,
            border_color=("96;1" if sel_st else "90"),
            use_color=self.use_color, use_unicode=self.use_unicode,
        )
        row3 = _tui_hstack(c_hf, c_st, gap=1)

        # Compact 1-line options & safety strip
        y_opt = y_bot + h_bot + int(len(row1) + len(row2) + len(row3) + 2 <= height)
        opt1 = f"[{'x' if self.opt_group_tensors else ' '}] " + L("Group Ollama (g)", "Ollama gruppieren (g)")
        opt2 = L(f"Workers: {self.workers} (-/+)", f"Worker: {self.workers} (-/+)")
        opt3 = f"[{'x' if self.opt_auto_export else ' '}] " + L("Auto-export (a)", "Auto-Export (a)")
        safe_badge = self._c(L("✓ Read-only", "✓ Nur lesen"), "32")
        if cols <= 90:
            opt1 = opt1.split("]")[0] + "] Ollama (g)"
            opt2 = f"± {self.workers} " + L("workers", "Worker")
        self._click_targets.append((2, y_opt, 2 + cell_width(opt1), y_opt, "opt_group", None))
        ox2 = 2 + cell_width(opt1) + 3
        self._click_targets.append((ox2, y_opt, ox2 + cell_width(opt2), y_opt, "opt_workers", None))
        ox3 = ox2 + cell_width(opt2) + 3
        self._click_targets.append((ox3, y_opt, ox3 + cell_width(opt3), y_opt, "opt_export", None))

        left_opt = f" {self._c(opt1, '37')}   {self._c(opt2, '37')}   {self._c(opt3, '37')}"
        gap_o = max(2, cols - cell_width(left_opt) - cell_width(safe_badge) - 1)
        opt_line = _tui_clip_pad(left_opt + (" " * gap_o) + safe_badge, cols)

        out = row1 + row2 + row3
        if len(out) + 2 <= height:
            out.append(" " * cols)

        if len(out) < height:
            out.append(opt_line)
        else:
            # Without room for the options row its click areas would sit on the footer.
            self._click_targets = [t for t in self._click_targets if not str(t[4]).startswith("opt_")]
        return out

    def _render_wizard_narrow(self, cols: int, height: int) -> List[str]:
        """Graceful single-column fallback when terminal is narrower than 74 columns."""
        labels = [
            (0, "1 · ONLY SCAN", L("AI apps only", "Nur KI-Apps")),
            (1, "2 · STANDARD ★", L("Recommended", "Empfohlen")),
            (2, "3 · DEEP SCAN", L("Local drives", "Lokale Laufwerke")),
            (3, L("4 · CUSTOM PATH", "4 · EIGENER PFAD"), truncate_middle(escape_terminal(self.custom_path_input, 0), 22)),
            (4, "5 · HUGGING FACE", self.hf_repo_input or "owner/repo"),
            (5, L("6 · SELF-TEST", "6 · SELBSTTEST"), L("15 offline checks", "15 Offline-Tests")),
        ]
        lines: List[str] = []
        for idx, t, sub in labels:
            sel = (idx == self.wizard_idx)
            ptr = "▶" if sel else " "
            row = f" {ptr} {t:<18} {sub}"
            lines.append(self._c(row, "30;46;1") if sel else row)
        lines.append("")
        lines.append(self._c(L("Press Enter to start selected mode", "Enter startet den gewählten Modus"), "32;1"))
        return _tui_panel(
            L("Choose Scan Mode", "Scan-Modus wählen"),
            lines, cols, height, active=True,
            use_color=self.use_color, use_unicode=self.use_unicode,
        )

    def _render_live(self, cols: int, height: int) -> List[str]:
        cnt = self._severity_counts()
        alerts = cnt.get("AUFFÄLLIG", 0) + cnt.get("KRITISCH", 0)
        sp = (_SPINNER_UNI if self.use_unicode else _SPINNER_ASC)[self.spinner_idx % (len(_SPINNER_UNI) if self.use_unicode else 4)]

        top_h = min(9, max(7, height // 2))
        prog_lines: List[str] = []
        if self.scan_phase == 1:
            prog_lines.append(
                f"{self._c(sp, '96;1')} {L('Step 1/3', 'Schritt 1/3')} · {self._c(self.scan_phase_label, '1')} · {fmt_secs(self.scan_elapsed)}"
            )
            prog_lines.append(
                f"  {L('Folders', 'Ordner')}: {self._c(fmt_int(self.disc_stats.dirs_visited), '1')}  ·  "
                f"{L('Files seen', 'Gesichtet')}: {fmt_int(self.disc_stats.files_seen)}  ·  "
                f"{L('AI models', 'KI-Dateien')}: {self._c(fmt_int(self.disc_stats.candidates_found), '36;1')} ({fmt_size(self.total_model_bytes)})"
            )
            prog_lines.append(f"  {L('Scanning', 'Suche in')}: {truncate_middle(self._disp_path(self.disc_cur_dir), max(20, cols - 18))}")
        else:
            tot = max(1, self.total_candidates)
            pct = min(100, int(self.done_candidates * 100 / tot))
            bar_w = max(16, min(40, cols - 46))
            filled = int(round(bar_w * self.done_candidates / tot))
            bf, be = ("█", "░") if self.use_unicode else ("#", ".")
            bar = self._c(bf * filled, "96;1") + self._c(be * (bar_w - filled), "90")
            eta_s = ""
            if self.scan_active and self.done_candidates > 0 and self.done_candidates < tot and self.scan_elapsed > 0.5:
                eta_s = f" · ~{fmt_secs((self.scan_elapsed / self.done_candidates) * (tot - self.done_candidates))}"
            prog_lines.append(
                f"{self._c(sp if self.scan_active else '✓', '96;1' if self.scan_active else '32;1')} [{bar}] {self._c(f'{pct:3d}%', '1')} · "
                f"{fmt_int(self.done_candidates)}/{fmt_int(self.total_candidates)} {L('files', 'Dateien')} · {fmt_secs(self.scan_elapsed)}{eta_s}"
            )
            prog_lines.append(
                f"  {L('Total size', 'Größe')}: {fmt_size(self.total_model_bytes)} · "
                f"{L('Read', 'Gelesen')}: {self._c(fmt_size(self.total_read_bytes), '36')} · "
                f"{L('Alerts', 'Treffer')}: {self._c(str(alerts), '31;1' if alerts else '32;1')}"
            )
            extra = f" (+{self.extra_active})" if self.extra_active > 0 else ""
            step_s = escape_terminal(self.active_step, 30)
            af_s = self._short_file_label(self.active_file, max(16, cols - 22 - cell_width(step_s))) if self.active_file else L("Finishing...", "Abschluss...")
            prog_lines.append(f"  {self._c(L('Active', 'Aktiv'), '1')}: {af_s} · {self._c(step_s, '36')}{extra}")

        prog_lines.append("")
        prog_lines.append(
            f"  {self._c('OK ' + str(cnt.get('OK', 0)), '32;1')}   "
            f"{self._c(tr_sev('HINWEIS') + ' ' + str(cnt.get('HINWEIS', 0)), '36')}   "
            f"{self._c(tr_sev('AUFFÄLLIG') + ' ' + str(cnt.get('AUFFÄLLIG', 0)), '33;1')}   "
            f"{self._c(tr_sev('KRITISCH') + ' ' + str(cnt.get('KRITISCH', 0)), '31;1')}   "
            f"{self._c(tr_sev('UNKLAR') + ' ' + str(cnt.get('UNKLAR', 0)), '35')}"
        )

        top_box = _tui_panel(
            f"{L('Live Scan', 'Live-Scan')} · {self.scan_mode_title}",
            prog_lines, cols, top_h, active=True,
            use_color=self.use_color, use_unicode=self.use_unicode,
        )

        feed_h = max(4, height - top_h)
        feed_cap = max(1, feed_h - 2)
        items = list(reversed(self.live_feed))
        self.live_scroll = min(self.live_scroll, max(0, len(items) - feed_cap))
        view_items = items[self.live_scroll:self.live_scroll + feed_cap]
        feed_lines: List[str] = []
        for r in view_items:
            sv = r.get("schweregrad", r.get("status", "OK"))
            pill = self._sev_pill(sv, compact=True)
            fmt_s = f"[{tr_fmt(str(r.get('format', '?')))}]"
            sz_s = fmt_size(int(r.get("groesse", 0)))
            nm_w = max(16, cols - 28 - len(fmt_s))
            nm = self._short_file_label(str(r.get("datei", "")), nm_w)
            pad = " " * max(1, nm_w - cell_width(nm))
            feed_lines.append(f"{pill} {nm}{pad} {self._c(fmt_s, '90')} {sz_s:>8}")
        if not feed_lines:
            feed_lines.append(self._c(L("Waiting for first scanned files...", "Warte auf erste geprüfte Dateien..."), "90"))

        bot_box = _tui_panel(
            f"{L('Live Activity', 'Live-Protokoll')} ({fmt_int(len(self.live_feed))})",
            feed_lines, cols, feed_h, active=False,
            use_color=self.use_color, use_unicode=self.use_unicode,
        )
        return top_box + bot_box

    def _system_counts(self) -> Tuple[int, int, int]:
        alerts = sum(bool(o.get("verdaechtig")) for o in self.ollama_tpls)
        hits = sum(h.status == "TREFFER" for h in self.host_checks)
        errors = sum(h.status == "FEHLER" for h in self.host_checks)
        errors += sum(bool(o.get("unvollstaendig")) for o in self.ollama_tpls)
        return alerts, hits, errors

    @staticmethod
    def _sampled(row: Dict[str, Any]) -> bool:
        return any(str(v).startswith("Stichprobe") for v in row.get("abdeckung", {}).values())

    def _render_results(self, cols: int, height: int) -> List[str]:
        cnt = self._severity_counts()
        vis = self.visible_results()
        if vis:
            self.res_sel = max(0, min(len(vis) - 1, self.res_sel))
        else:
            self.res_sel = 0
        selected = vis[self.res_sel] if vis else None

        # Top filter ribbon + clear right-aligned "Next: System →" flow button
        alerts_n = cnt.get("AUFFÄLLIG", 0) + cnt.get("KRITISCH", 0)
        f_pills = [
            ("all", f"{L('All', 'Alle')} ({len(self.results)})"),
            ("alerts", f"{L('Alerts', 'Treffer')} ({alerts_n})"),
            ("hints", f"{L('Info', 'Hinweis')} ({cnt.get('HINWEIS', 0)})"),
            ("unclear", f"{L('Unclear', 'Unklar')} ({cnt.get('UNKLAR', 0) + cnt.get('FEHLER', 0)})"),
        ]
        notices: List[str] = []
        ol, host, errors = self._system_counts()
        if ol or host or errors:
            notices.append(L(f"Step 4: alerts in Ollama {ol}, system {host} · incomplete checks {errors}",
                             f"Schritt 4: Treffer in Ollama {ol}, System {host} · unvollständig {errors}"))
            f_pills[1] = ("alerts", L(f"File alerts ({alerts_n})", f"Dateitreffer ({alerts_n})"))
        stats = self.disc_stats
        pending = _incomplete_files(self.results)
        if pending or not (self.results or self.ollama_tpls):
            notices.append(L("Scan incomplete. Review unchecked files and targets.", "Prüfung unvollständig. Dateien und Ziele prüfen."))
        if self.exit_code == 2 or stats.skipped_permission or stats.skipped_cloud or (not self.results and stats.skipped_special):
            notices.append(L(f"Exit {self.exit_code} · No access {stats.skipped_permission} · Cloud {stats.skipped_cloud} · Special {stats.skipped_special}",
                             f"Exit {self.exit_code} · Kein Zugriff {stats.skipped_permission} · Cloud {stats.skipped_cloud} · Sonstige {stats.skipped_special}"))
        if cols <= 90:
            f_pills[2] = ("hints", f"Info ({cnt.get('HINWEIS', 0)})")
        rib_parts: List[str] = []
        rx = 2
        for fkey, flbl in f_pills:
            txt = f" {flbl} "
            active_f = (self.res_filter == fkey)
            if active_f and not self.use_color:
                txt = f"[{flbl}]"
            col = "30;43;1" if (active_f and fkey == "alerts") else ("97;44;1" if active_f else "90")
            rib_parts.append(self._c(txt, col))
            w_p = cell_width(txt)
            self._click_targets.append((rx, 3, rx + w_p - 1, 3, "res_filter", fkey))
            rx += w_p + 1

        if self.res_search_active:
            s_box = self._c(f" /{escape_terminal(self.res_search, 20)}█ ", "30;47")
        elif self.res_search:
            s_box = self._c(f" /{escape_terminal(self.res_search, 18)} (Esc) ", "30;46")
        else:
            s_box = self._c(L(" / Search ", " / Suche "), "90")

        next_btn_txt = L(" Next: System → ", " Weiter: System → ")
        if cols <= 90:
            next_btn_txt = " System → "
            if not self.res_search_active and not self.res_search:
                s_box = " / "
        next_btn = self._c(next_btn_txt, "30;46;1")
        left_rib = " " + " ".join(rib_parts) + "  " + s_box
        if cell_width(left_rib) + cell_width(next_btn) >= cols:
            left_rib = _tui_clip_pad(left_rib, cols - cell_width(next_btn) - 1)
        gap_r = max(1, cols - cell_width(left_rib) - cell_width(next_btn) - 1)
        nx_x = cell_width(left_rib) + gap_r + 1
        self._click_targets.append((nx_x, 3, nx_x + cell_width(next_btn_txt) - 1, 3, "tab", "system"))
        ribbon = left_rib + (" " * gap_r) + next_btn

        top_rows = [_tui_clip_pad(ribbon, cols)] + [_tui_clip_pad(self._c(" " + n, "33;1"), cols) for n in notices]
        body_h = max(6, height - len(top_rows))

        if self.res_zoom and selected is not None:
            det_lines = self._format_inspector_lines(selected, cols - 4)
            max_sc = max(0, len(det_lines) - (body_h - 2))
            self.detail_scroll = min(self.detail_scroll, max_sc)
            box = _tui_panel(
                L("Inspector Fullscreen (Esc to close)", "Inspektor Vollbild (Esc zum Schließen)"),
                det_lines[self.detail_scroll:], cols, body_h, active=True,
                border_color="96;1", use_color=self.use_color, use_unicode=self.use_unicode,
            )
            return top_rows + box

        wide = cols >= 92
        left_w = max(36, int(cols * 0.46)) if wide else cols
        right_w = cols - left_w - 1 if wide else cols
        list_h = body_h if wide else max(6, body_h // 2)
        det_h = body_h if wide else (body_h - list_h)

        inner_rows = max(1, list_h - 2)
        if self.res_sel < self.res_scroll:
            self.res_scroll = self.res_sel
        elif self.res_sel >= self.res_scroll + inner_rows:
            self.res_scroll = self.res_sel - inner_rows + 1

        list_lines: List[str] = []
        if not vis:
            if self.results:
                empty = L("No files match this filter.", "Keine Dateien für diesen Filter.")
            elif self.ollama_tpls:
                empty = L("No separate file results. See Ollama in step 4.", "Keine einzelnen Dateien. Ollama steht in Schritt 4.")
            else:
                empty = L("No files checked. Check the path and read access.", "Keine Dateien geprüft. Pfad und Leserechte prüfen.")
            list_lines.append(self._c(empty, "90"))
        else:
            for offset in range(inner_rows):
                idx = self.res_scroll + offset
                if idx >= len(vis):
                    break
                r = vis[idx]
                sv = r.get("schweregrad", r.get("status", "OK"))
                is_sel = (idx == self.res_sel)
                ptr = self._c("▶", "96;1") if is_sel else " "
                pill = self._sev_pill(sv, compact=True)
                if sv == "OK" and self._sampled(r):
                    pill = self._c("  OK* ", "36")
                sc = r.get("risiko_score")
                sc_s = f"{sc:3d}" if isinstance(sc, int) and sc > 0 else "  -"
                sz = fmt_size(int(r.get("groesse", 0)))
                nm_w = max(12, left_w - 28)
                nm = self._short_file_label(str(r.get("datei", "")), nm_w)
                pad = " " * max(1, nm_w - cell_width(nm))
                row_txt = f"{ptr}{pill} {nm}{pad} {self._c(sc_s, '33;1' if (sc or 0) >= 40 else '90')} {sz:>8}"
                if is_sel:
                    row_txt = self._c(strip_ansi(row_txt), "97;44;1")
                list_lines.append(row_txt)
                screen_y = 4 + len(top_rows) + offset
                self._click_targets.append((2, screen_y, left_w - 1, screen_y, "res_row", idx))

        sort_lbl = {"risk": L("Risk", "Risiko"), "size": L("Size", "Größe"), "name": L("Name", "Name")}[self.res_sort]
        left_box = _tui_panel(
            f"{L('Files', 'Dateien')} ({len(vis)}) · {sort_lbl}",
            list_lines, left_w, list_h, active=(self.res_focus == "list"),
            use_color=self.use_color, use_unicode=self.use_unicode,
        )

        if selected is None:
            det_lines = [L("Adjust the filter to see files.", "Filter ändern, um Dateien zu sehen.") if self.results
                         else L("Press n for a new scan.", "Mit n eine neue Prüfung starten.")]
            det_bcol = "90"
        else:
            det_lines = self._format_inspector_lines(selected, right_w - 4)
            max_sc = max(0, len(det_lines) - (det_h - 2))
            self.detail_scroll = min(self.detail_scroll, max_sc)
            sv = selected.get("schweregrad", "OK")
            det_bcol = "31;1" if sv == "KRITISCH" else ("33;1" if sv == "AUFFÄLLIG" else ("96;1" if self.res_focus == "detail" else "90"))

        right_box = _tui_panel(
            L("Inspector (Enter: Zoom)", "Inspektor (Enter: Vollbild)"),
            det_lines[self.detail_scroll:], right_w, det_h, active=(self.res_focus == "detail"),
            border_color=det_bcol, use_color=self.use_color, use_unicode=self.use_unicode,
        )

        panes = _tui_hstack(left_box, right_box, gap=1) if wide else (left_box + right_box)
        return top_rows + panes

    def _format_inspector_lines(self, r: Dict[str, Any], max_w: int) -> List[str]:
        max_w = max(24, max_w)
        sv = r.get("schweregrad", r.get("status", "OK"))
        sc = r.get("risiko_score")
        hdr_path = truncate_middle(escape_terminal(self._disp_path(str(r.get("datei", ""))), max_len=0), max(16, max_w - 14))
        lines: List[str] = [
            f"{self._sev_pill(sv)}  {self._c(hdr_path, '1')}",
            "",
        ]
        if self._sampled(r):
            lines[1] = self._c(L("Sample only. Some areas were not read.", "Stichprobe. Nur Teile der Datei gelesen."), "36;1")
        if isinstance(sc, int) and sc > 0:
            filled = max(0, min(10, int(round(sc / 10.0))))
            bf, be = ("█", "░") if self.use_unicode else ("#", ".")
            bcol = "31;1" if sc >= 80 else ("33;1" if sc >= 40 else "36")
            bar = self._c(bf * filled, bcol) + self._c(be * (10 - filled), "90")
            lines.append(f"{L('Risk:', 'Risiko:'):<10} [{bar}] {self._c(f'{sc}/100', bcol)}")

        prov = r.get("herkunft") or {}
        prov_name = escape_terminal(prov.get("anbieter", L("unknown", "unbekannt")))
        lines.append(
            f"{L('File:', 'Datei:'):<10} {tr_fmt(str(r.get('format', '?')))} · {fmt_size(int(r.get('groesse', 0)))} · "
            f"{L('read', 'gelesen')} {fmt_size(int(r.get('gelesene_bytes', 0)))}"
        )
        lines.append(f"{L('Source:', 'Quelle:'):<10} {self._c(prov_name, '36')}")
        if r.get("sha256"):
            sha_s = str(r["sha256"])
            sha_disp = sha_s if cell_width(sha_s) <= max(16, max_w - 11) else truncate_middle(sha_s, max(16, max_w - 11))
            lines.append(f"SHA-256:   {self._c(sha_disp, '90')}")

        regeln = r.get("regeln") or []
        if regeln:
            lines.append("")
            lines.append(self._c(L(f"Findings ({len(regeln)}):", f"Befunde ({len(regeln)}):"), "1;33"))
            for rl in regeln:
                rsv = rl.get("schweregrad", "HINWEIS")
                rcol = "31;1" if rsv == "KRITISCH" else ("33;1" if rsv == "AUFFÄLLIG" else "36")
                for ti, wln in enumerate(_wrap_cells(f"[{rl['id']}] {rl['titel']}", max_w - 2)):
                    lines.append("  " + self._c(wln, rcol if ti == 0 else "1"))
                for wln in _wrap_cells(L("Evidence: ", "Beleg: ") + str(rl.get("beleg", "-")), max_w - 4):
                    lines.append("    " + self._c(wln, "37"))
                for wln in _wrap_cells(L("Why: ", "Grund: ") + str(rl.get("bedeutung", "")), max_w - 4):
                    lines.append("    " + self._c(wln, "90"))
                for wln in _wrap_cells(L("Action: ", "Aktion: ") + str(rl.get("aktion", "")), max_w - 4):
                    lines.append("    " + self._c(wln, "32"))
                lines.append("")
        else:
            lines.append("")
            if sv == "OK":
                lines.append(self._c(L("No known threats found in the areas checked.", "Keine bekannten Bedrohungen in den geprüften Bereichen gefunden."), "32;1"))
            for h in (r.get("hinweise") or []):
                for wln in _wrap_cells("· " + str(h), max_w - 2):
                    lines.append("  " + self._c(wln, "35"))

        cov = r.get("abdeckung") or {}
        if cov:
            lines.append("")
            cov_items = [f"{tr_cov_key(k)}: {tr_cov_val(str(v))}" for k, v in cov.items()]
            for wln in _wrap_cells(L("Checked: ", "Geprüft: ") + " · ".join(cov_items), max_w - 2):
                lines.append("  " + self._c(wln, "90"))
        return lines

    def _render_system(self, cols: int, height: int) -> List[str]:
        # Flow action ribbon at top of System view
        back_txt = L(" ← Findings ", " ← Befunde ")
        next_txt = L(" Next: Export → ", " Weiter: Export → ")
        back_btn = self._c(back_txt, "36")
        next_btn = self._c(next_txt, "30;46;1")
        gap = max(1, cols - cell_width(back_txt) - cell_width(next_txt) - 2)
        self._click_targets.append((2, 3, 2 + cell_width(back_txt) - 1, 3, "tab", "results"))
        nx = 2 + cell_width(back_txt) + gap
        self._click_targets.append((nx, 3, nx + cell_width(next_txt) - 1, 3, "tab", "export"))
        ribbon = _tui_clip_pad(" " + back_btn + (" " * gap) + next_btn, cols)

        lines: List[str] = [self._c(L("Host Security & Persistence Checks", "System- & Autostart-Prüfungen"), "96;1")]
        if not self.host_checks:
            lines.append(self._c(L("  Skipped in this mode (active in Standard & Deep scan).", "  In diesem Modus ausgelassen (aktiv bei Standard & Deep)."), "90"))
        for hc in self.host_checks:
            st_col = "97;41;1" if hc.status == "TREFFER" else ("36;1" if hc.status == "HINWEIS" else ("32" if hc.status == "FERTIG" else "90"))
            st_lbl = f"[{tr_host_status(hc.status)}]".ljust(10)
            lines.append(f"  {self._c(st_lbl, st_col)} {escape_terminal(hc.titel, cols - 18)}")
            lines.extend("    " + line for line in _wrap_cells(hc.details, cols - 9))

        lines.append("")
        lines.append(self._c(L("Ollama Manifests & Templates", "Ollama-Manifeste & Vorlagen"), "96;1"))
        if not self.ollama_tpls:
            lines.append(self._c(L("  No Ollama manifests found in scan scope.", "  Keine Ollama-Manifeste im Suchbereich."), "90"))
        for ot in self.ollama_tpls:
            bad = bool(ot.get("verdaechtig"))
            st = self._c(f"[{tr_sev('AUFFÄLLIG')}]", "31;1") if bad else self._c("[OK]", "32")
            if ot.get("unvollstaendig") and not bad:
                st = self._c(f"[{tr_sev('UNKLAR')}]", "35")
            extra = ", ".join(ot.get("verdaechtig") or ot.get("hinweise") or [L("clean", "unauffällig")])
            lines.append(f"  {st:<12} {escape_terminal(ot.get('modell', '?'))} ({escape_terminal(ot.get('art', ''))}): {escape_terminal(extra, max(16, cols - 44))}")

        lines.append("")
        lines.append(self._c(L("Model Origin Summary", "Herkunft der Modelle"), "96;1"))
        pcounts: Dict[str, int] = collections.Counter((r.get("herkunft") or {}).get("klasse", "unbekannt") for r in self.results)
        for lbl, key, basis in (
            (L("Known malicious (SHA-256)", "Bekannt bösartig (SHA-256)"), "bekannt_boesartig", L("Exact hash match", "Exakter Hash-Treffer")),
            (L("Reported campaign repo", "Gemeldetes Kampagnen-Repo"), "gemeldetes_repo", L("Malspark report 2026-11-27", "Malspark-Bericht 27.11.2026")),
            (L("Known publisher (path)", "Bekannter Anbieter (Pfad)"), "bekannter_anbieter_pfad", L("Folder name only, not proof", "Ordnername, kein Beweis")),
            (L("Unknown / Local", "Unbekannt / Lokal"), "unbekannt", L("Local filename only", "Nur lokaler Dateiname")),
        ):
            lines.append(f"  {lbl:<28} {pcounts.get(key, 0):>5}   {self._c(basis, '90')}")

        lines.append("")
        lines.append(self._c(L("Scan Coverage", "Scan-Abdeckung"), "96;1"))
        lines.append(f"  {self.scan_mode_title} · {fmt_secs(self.scan_elapsed)} · {fmt_int(self.disc_stats.dirs_visited)} {L('folders', 'Ordner')} · {fmt_int(self.disc_stats.files_seen)} {L('files seen', 'gesichtet')}")
        lines.append(
            f"  {L('Skipped', 'Übersprungen')}: {fmt_int(self.disc_stats.skipped_cloud)} {L('cloud', 'Cloud')} · "
            f"{fmt_int(self.disc_stats.skipped_permission)} {L('no access', 'ohne Recht')} · "
            f"{fmt_int(self.disc_stats.skipped_system)} {L('system', 'System')}"
        )
        lines.append(f"  {L('Cloud guard', 'Cloud-Schutz')}: {cloud_guard_label()}")

        box_h = max(5, height - 1)
        max_sc = max(0, len(lines) - (box_h - 2))
        self.sys_scroll = min(self.sys_scroll, max_sc)
        box = _tui_panel(
            L("System IOCs, Ollama & Origin", "System-IOCs, Ollama & Herkunft"),
            lines[self.sys_scroll:], cols, box_h, active=True,
            use_color=self.use_color, use_unicode=self.use_unicode,
        )
        return [ribbon] + box

    def _render_export(self, cols: int, height: int) -> List[str]:
        back_txt = L(" ← System ", " ← System ")
        new_txt = L(" New Scan (n) ", " Neuer Scan (n) ")
        gap = max(1, cols - cell_width(back_txt) - cell_width(new_txt) - 2)
        self._click_targets.append((2, 3, 2 + cell_width(back_txt) - 1, 3, "tab", "system"))
        nx = 2 + cell_width(back_txt) + gap
        self._click_targets.append((nx, 3, nx + cell_width(new_txt) - 1, 3, "tab", "wizard"))
        ribbon = _tui_clip_pad(" " + self._c(back_txt, "36") + (" " * gap) + self._c(new_txt, "36"), cols)

        lines: List[str] = [
            self._c(L("Save report locally (100% offline):", "Bericht lokal speichern (100 % offline):"), "1"),
            "",
        ]
        items = [
            (0, "html", f"[{'x' if self.exp_html else ' '}] " + L("HTML Security Report (.html) - Dark mode & printable", "HTML-Sicherheitsbericht (.html) - Dark-Mode & druckbar")),
            (1, "json", f"[{'x' if self.exp_json else ' '}] " + L("JSON Data Report (.json) - Machine-readable", "JSON-Datenbericht (.json) - Maschinenlesbar")),
        ]
        for idx, tag, lbl in items:
            row_y = 4 + 1 + len(lines)
            self._click_targets.append((3, row_y, cols - 4, row_y, "export_toggle", tag))
            if self.exp_focus == idx:
                lines.append("  " + self._c(" ▶ " + lbl + " ", "30;46;1"))
            else:
                lines.append("    " + lbl)

        lines.append("")
        cursor = "█" if self.exp_editing_path else ""
        p_lbl = f"{L('Output path:', 'Zielpfad:')} {escape_terminal(self.exp_base, max(20, cols - 26))}{cursor}"
        if self.exp_focus == 2:
            lines.append("  " + self._c(" ▶ " + p_lbl + " ", "30;47" if self.exp_editing_path else "30;46;1"))
        else:
            lines.append("    " + p_lbl)

        lines.append("")
        btn_y = 4 + 1 + len(lines)
        self._click_targets.append((4, btn_y, 34, btn_y, "export_now", None))
        btn_col = "30;42;1" if self.exp_focus == 3 else "32;1"
        lines.append("   " + self._c(L(" ✓  Save Report Now  [Enter] ", " ✓  Bericht speichern  [Enter] "), btn_col))
        lines.append("")
        if self.exp_message:
            lines.append("  " + self._c(self.exp_message, "31;1" if self.exp_is_error else "32;1"))
        lines.append("")
        lines.append(self._c(L("Privacy note: Reports contain your hostname and local file paths.", "Datenschutz: Berichte enthalten Hostname und lokale Dateipfade."), "90"))

        box = _tui_panel(
            L("Export Report (HTML & JSON)", "Bericht exportieren (HTML & JSON)"),
            lines, cols, max(5, height - 1), active=True,
            use_color=self.use_color, use_unicode=self.use_unicode,
        )
        return [ribbon] + box

    def _overlay_help_modal(self, base: List[str], cols: int, rows: int) -> List[str]:
        mw = min(68, cols - 4)
        mh = min(19, rows - 4)
        hlines = [
            self._c(L("Workflow Navigation", "Workflow-Navigation"), "96;1"),
            L("  ← / →       Findings, System, Export (also [ / ])", "  ← / →       Befunde, System, Export (auch [ / ])"),
            L("  1..5        Jump directly to any step in the top bar", "  1..5        Direkt zu einem Schritt oben springen"),
            L("  ? / q       Toggle this help / Quit cleanly (or cancel scan)", "  ? / q       Hilfe öffnen/schließen / Sauber beenden"),
            "",
            self._c(L("Start Screen (Card Grid)", "Start-Screen (Karten)"), "96;1"),
            L("  ←/→/↑/↓     Select a card", "  ←/→/↑/↓     Karte auswählen"),
            L("  Enter / Tab Start / Edit path or repository", "  Enter / Tab Starten / Pfad oder Repo bearbeiten"),
            L("  g / - + / a Toggle Ollama grouping, workers, or auto-export", "  g / - + / a Ollama-Gruppen, Worker oder Auto-Export ändern"),
            "",
            self._c(L("Findings Inspector (Step 3)", "Befund-Inspektor (Schritt 3)"), "96;1"),
            L("  ↑/↓ / Tab   Select file / Scroll details", "  ↑/↓ / Tab   Datei wählen / Details scrollen"),
            L("  Enter / z   Fullscreen zoom on selected finding", "  Enter / z   Vollbild-Zoom für den ausgewählten Befund"),
            L("  f / ! / /   Cycle risk filter / Alerts only / Live search", "  f / ! / /   Filter wechseln / Nur Treffer / Live-Suche"),
            L("  g / s / e   Group Ollama layers / Sort / Export report", "  g / s / e   Ollama gruppieren / Sortieren / Export"),
            "",
            self._c(L("Press any key (Esc / Enter / ?) to close.", "Beliebige Taste zum Schließen."), "90"),
        ]
        modal = _tui_panel(
            L("Help & Shortcuts", "Hilfe & Tastenkürzel"),
            hlines, mw, mh, active=True, border_color="96;1",
            use_color=self.use_color, use_unicode=self.use_unicode,
        )
        top_y = max(1, (rows - mh) // 2)
        left_x = max(1, (cols - mw) // 2)
        out = list(base)
        for i, mline in enumerate(modal):
            y = top_y + i
            if 0 <= y < len(out):
                plain_bg = strip_ansi(out[y])
                left_bg = _tui_clip_pad(self._c(plain_bg[:left_x], "90"), left_x)
                right_w = max(0, cols - left_x - mw)
                right_bg = _tui_clip_pad(self._c(plain_bg[left_x + mw:], "90"), right_w)
                out[y] = left_bg + mline + right_bg
        return out


def run_tui_app(
    *,
    no_color: bool = False,
    workers: int = 2,
    max_file_seconds: Optional[float] = None,
    max_zero_scale_mb: int = 256,
    hf_token: Optional[str] = None,
    strict: bool = False,
    initial_mode: Optional[str] = None,
    initial_paths: Optional[List[str]] = None,
    initial_hf: Optional[List[str]] = None,
) -> int:
    """Run the full-screen interactive TUI and return the last scan exit code."""
    with RawTerminal(no_color=no_color) as term:
        app = GGUFCheckTUI(
            use_color=term.use_color,
            use_unicode=term.use_unicode,
            workers=workers,
            max_file_seconds=max_file_seconds,
            max_zero_scale_mb=max_zero_scale_mb,
            hf_token=hf_token,
            initial_mode=initial_mode,
            initial_paths=initial_paths,
            initial_hf=initial_hf,
        )
        app.strict = strict
        last_size = term.size()
        dirty = True
        try:
            while app.running:
                cur_size = term.size()
                if cur_size != last_size:
                    last_size = cur_size
                    dirty = True
                if app.drain_events():
                    dirty = True
                if dirty:
                    frame = app.render_frame(cur_size[0], cur_size[1])
                    try:
                        term.present(frame)
                    except OSError as exc:
                        if exc.errno not in (errno.EIO, errno.ENXIO, errno.EPIPE):
                            raise
                        app.exit_code = 129
                        break
                    dirty = False
                pending = term.process_signal()
                if pending:
                    app.exit_code = pending
                    break
                ev = term.read_event(timeout=0.08)
                pending = term.process_signal()
                if pending:
                    app.exit_code = pending
                    break
                if ev and ev[0] == "EOF":
                    app.exit_code = 130
                    break
                if ev is not None:
                    app.drain_events()
                    app.handle_event(ev[0], ev[1])
                    dirty = True
        finally:
            if app.scan_active:
                app.cancel_scan()
                if app._scan_thread is not None:
                    app._scan_thread.join(timeout=2.0)
    if app.auto_export_error:
        print(escape_terminal(app.auto_export_error, 400), file=sys.stderr)
    return app.exit_code or (2 if app.auto_export_error else 0)


# =============================================================================
# 12. CLI ENTRY POINT & ORCHESTRATION
# =============================================================================

def _normalize_cli_argv(raw_argv: Sequence[str]) -> List[str]:
    """Normalize shorthand -de / -en language flags before argparse parses them."""
    out: List[str] = []
    for i, a in enumerate(raw_argv):
        if a == "--":
            return out + list(raw_argv[i:])  # Everything after this is a path.
        if a == "-de":
            out.append("--de")
        elif a == "-en":
            out.append("--en")
        else:
            out.append(a)
    return out


def _detect_early_language(norm_argv: Sequence[str]) -> str:
    """Detect language before --help is rendered so help output matches -de."""
    lang = "en"
    i = 0
    while i < len(norm_argv):
        a = norm_argv[i]
        if a == "--":
            break
        if a == "--de":
            lang = "de"
        elif a == "--en":
            lang = "en"
        elif a in ("--lang", "--language") and i + 1 < len(norm_argv):
            lang = "de" if norm_argv[i + 1].lower().startswith("de") else "en"
            i += 1
        elif a.startswith(("--lang=", "--language=")):
            lang = "de" if a.split("=", 1)[1].lower().startswith("de") else "en"
        i += 1
    return lang


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="gguf-check",
        description=L(
            "Cross-platform local AI model security scanner (macOS, Linux, Windows). "
            "Inspects GGUF, Safetensors, PyTorch/Pickle, ONNX, Keras, HF/MLX configs, "
            "Ollama manifests and host IOCs. Strictly read-only, never loads models.",
            "Plattformübergreifender KI-Modell-Sicherheitsscanner (macOS, Linux, Windows). "
            "Prüft GGUF, Safetensors, PyTorch/Pickle, ONNX, Keras, HF/MLX-Konfigurationen, "
            "Ollama-Manifeste und System-IOCs. Rein lesend, startet kein Modell.",
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=L(
            "Examples:\n"
            "  gguf-check                                Launch full-screen interactive TUI (English)\n"
            "  gguf-check -de                            Launch full-screen interactive TUI (German)\n"
            "  gguf-check --only                         Fast scan: Ollama, LM Studio, HF, ComfyUI...\n"
            "  gguf-check --standard                     AI apps + Downloads + external drives + host IOCs\n"
            "  gguf-check --deep                         Local drives + renamed files + SHA-256\n"
            "  gguf-check /path/to/models                Scan a specific folder or file\n"
            "  gguf-check --hf owner/repo                Inspect Hugging Face repo without downloading\n"
            "  gguf-check --self-test                    Run isolated offline self-test (20 checks)\n",
            "Beispiele:\n"
            "  gguf-check -de                            Interaktive Vollbild-TUI auf Deutsch starten\n"
            "  gguf-check --only -de                     Schnell-Scan: Ollama, LM Studio, HF, ComfyUI...\n"
            "  gguf-check --standard -de                 KI-Ordner + Downloads + externe Laufwerke + Host-IOCs\n"
            "  gguf-check --deep -de                     Lokale Laufwerke + umbenannte Dateien + SHA-256\n"
            "  gguf-check /pfad/zu/modellen -de          Nur diesen Ordner oder diese Datei prüfen\n"
            "  gguf-check --hf besitzer/repo -de         Hugging-Face-Repo ohne Download prüfen\n"
            "  gguf-check --self-test -de                Isolierten Offline-Selbsttest ausführen (20 Prüfungen)\n",
        ),
    )
    ap.add_argument("pfade", metavar="PATH", nargs="*", help=L("Optional files or folders to scan instead of automatic discovery.", "Optionale Dateien oder Ordner. Begrenzt die Suche auf genau diese Ziele."))
    ap.add_argument("--strict", action="store_true", help=L("Exit 2 on incomplete or unclear scans.", "Bei unvollständiger oder unklarer Prüfung mit Code 2 beenden."))
    ap.add_argument("--quick", action="store_true", help=L("Select only mode.", "Only-Modus wählen."))
    mode_grp = ap.add_mutually_exclusive_group()
    mode_grp.add_argument("--mode", choices=("only", "standard", "deep"), help=L("Scan mode: only, standard or deep.", "Scanmodus: only, standard oder deep."))
    mode_grp.add_argument("--only", action="store_true", help=L("Only Scan: fast check of local AI runner folders.", "Only Scan: nur die relevantesten KI-Runner-Ordner."))
    mode_grp.add_argument("--standard", action="store_true", help=L("Standard Scan (default in CLI mode).", "Standard Scan (Vorgabe im CLI-Modus)."))
    mode_grp.add_argument("--deep", action="store_true", help=L("Deep Scan: search local drives, check renamed files, more weights and SHA-256.", "Deep Scan: lokale Laufwerke durchsuchen, umbenannte Dateien, mehr Gewichte und SHA-256 prüfen."))
    ap.add_argument("--tui", "-i", "--interactive", dest="tui", action="store_true", help=L("Launch full-screen interactive TUI (mouse, filter, inspector & export).", "Interaktive Vollbild-TUI (Maus, Filter, Inspektor & Export) starten."))
    ap.add_argument("--de", dest="lang", action="store_const", const="de", help=L("Switch all output and TUI to German (also accepts -de).", "Gesamte Ausgabe und TUI auf Deutsch umschalten (auch -de)."))
    ap.add_argument("--en", dest="lang", action="store_const", const="en", help=L("Use English output (default).", "Englische Ausgabe verwenden (Standard)."))
    ap.add_argument("--lang", "--language", choices=("en", "de"), default=None, help=L("Output language: en (default) or de.", "Ausgabesprache: en (Standard) oder de."))
    ap.add_argument("--hf", action="append", default=[], help=L("Inspect a Hugging Face repo or URL remotely via HTTP Range (repeatable).", "Hugging-Face-Repo oder URL vor dem Download prüfen (wiederholbar)."))
    ap.add_argument("--token", help=L("Optional Hugging Face token (or set HF_TOKEN env var).", "Optionales Hugging-Face-Token (sonst Umgebungsvariable HF_TOKEN)."))
    ap.add_argument("--json", help=L("Write JSON report to file ('-' for stdout).", "Bericht zusätzlich als JSON speichern ('-' für Ausgabe auf stdout)."))
    ap.add_argument("--html", help=L("Write standalone HTML report (dark mode + print view).", "Eigenständigen HTML-Bericht speichern (Dark-Mode + Druckansicht)."))
    ap.add_argument("--self-test", action="store_true", help=L("Run isolated offline self-test suite.", "Isolierten Offline-Selbsttest starten."))
    ap.add_argument("--no-color", action="store_true", help=L("Disable terminal colors.", "Farben im Terminal deaktivieren."))
    verb_grp = ap.add_mutually_exclusive_group()
    verb_grp.add_argument("-v", "--verbose", action="store_true", help=L("Verbose output including informational cards.", "Ausführliche Ausgabe inklusive Hinweiskarten."))
    verb_grp.add_argument("-q", "--quiet", action="store_true", help=L("Show findings, errors and summary only.", "Nur Befunde, Fehler und Abschlussbericht zeigen."))
    ap.add_argument("--workers", type=int, default=2, help=L("Parallel scan workers (1-16, default: 2).", "Parallele Prüf-Worker (1 bis 16, Standard: 2)."))
    ap.add_argument("--max-file-seconds", type=float, default=None, help=L("Per-file time budget in seconds (default: 120, deep: 1800).", "Zeitbudget pro Datei in Sekunden (Standard: 120, Deep: 1800)."))
    ap.add_argument("--max-zero-scale-mb", type=int, default=256, help=L("Max MB per file for deep zero-scale analysis (default: 256).", "Max. geprüfte MB für Zero-Scale-Analyse im Deep Scan (Standard: 256)."))
    ap.add_argument("--version", action="version", version=f"gguf-check {VERSION}")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        sys.stdout.reconfigure(errors="replace")
        sys.stderr.reconfigure(errors="replace")
    except AttributeError:
        pass

    raw_argv = list(sys.argv[1:] if argv is None else argv)
    norm_argv = _normalize_cli_argv(raw_argv)
    set_language(_detect_early_language(norm_argv))

    ap = _build_arg_parser()
    args = ap.parse_args(norm_argv)
    if args.lang:
        set_language(args.lang)

    if args.quick and (args.deep or args.standard or args.mode in ("standard", "deep")):
        print(L("--quick requires only mode.", "--quick setzt den Only-Modus voraus."), file=sys.stderr)
        return 2
    seconds = args.max_file_seconds
    if seconds is not None and (not math.isfinite(seconds) or seconds <= 0) or args.max_zero_scale_mb < 0:
        print(L("Invalid limits", "Ungültige Grenzen") + " (--max-file-seconds > 0, --max-zero-scale-mb >= 0)", file=sys.stderr)
        return 2
    if args.workers < 1 or args.workers > 16:
        print(L("Error: --workers must be between 1 and 16.", "Fehler: --workers muss zwischen 1 und 16 liegen."), file=sys.stderr)
        return 2

    if args.json and args.html and args.json != "-" and os.path.normcase(os.path.realpath(os.path.expanduser(args.json))) == os.path.normcase(os.path.realpath(os.path.expanduser(args.html))):
        print(L("Error: --json and --html cannot point to the same file.", "Fehler: --json und --html dürfen nicht auf dieselbe Datei zeigen."), file=sys.stderr)
        return 2

    cloud_guard = init_platform_cloud_guard()
    explicit_mode_flag = args.mode or ("only" if args.only or args.quick else ("deep" if args.deep else ("standard" if args.standard else None)))
    explicit_paths: List[str] = list(args.pfade)

    if args.tui:
        if args.self_test:
            print(L("Error: Do not combine --tui with --self-test (Self-Test is built right into the TUI start screen).", "Fehler: --tui und --self-test bitte nicht kombinieren (Selbsttest gibt es direkt im TUI-Startmenü)."), file=sys.stderr)
            return 2
        try:
            return run_tui_app(
                no_color=args.no_color,
                workers=args.workers,
                max_file_seconds=args.max_file_seconds,
                max_zero_scale_mb=args.max_zero_scale_mb,
                hf_token=args.token,
                strict=args.strict,
                initial_mode=explicit_mode_flag,
                initial_paths=explicit_paths,
                initial_hf=list(args.hf),
            )
        except KeyboardInterrupt:
            return 130
        except ValueError as exc:
            print(L(f"Error: {exc}", f"Fehler: {exc}"), file=sys.stderr)
            return 2

    json_to_stdout = (args.json == "-")
    if json_to_stdout:
        # Windows pipes default to a legacy code page. JSON readers expect UTF-8.
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except AttributeError:
            pass
    ui_stream = sys.stderr if json_to_stdout else sys.stdout
    ui = TerminalUI(
        stream=ui_stream,
        no_color=args.no_color,
        verbose=args.verbose,
        quiet=args.quiet,
    )

    stop_event = threading.Event()
    interrupted = False

    def _handle_sigint(_signum: int, _frame: Any) -> None:
        nonlocal interrupted
        interrupted = True
        stop_event.set()

    prev_sigint = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, _handle_sigint)

    try:
        if args.self_test:
            code = run_self_test(ui)
            if args.json:
                payload = _report_json({"schema_version": SCHEMA_VERSION, "tool": "gguf_check.py " + VERSION,
                                        "self_test": {"passed": code == 0}, "exit_code": code}) + "\n"
                if args.json == "-":
                    sys.stdout.write(payload)
                else:
                    try:
                        _atomic_write_text(args.json, payload, set())
                    except OSError as exc:
                        print(L(f"Error writing JSON report: {exc}", f"Fehler beim Schreiben des JSON-Berichts: {exc}"), file=sys.stderr)
                        return 2
            return code

        for target, is_html in ((args.json, False), (args.html, True)):
            if target and target != "-":
                # Fail before a long scan instead of losing the report afterwards.
                try:
                    _check_report_target(target, is_html, set())
                except OSError as exc:
                    raise ValueError(str(exc)) from exc

        mode: str = explicit_mode_flag or "standard"

        missing = [p for p in explicit_paths if not os.path.exists(win_long_path(os.path.expanduser(p)))]
        if missing:
            missing = [escape_terminal(path, 0) for path in missing]
            print(L(f"Error: Path does not exist: {', '.join(missing)}", f"Fehler: Angegebener Pfad existiert nicht: {', '.join(missing)}"), file=sys.stderr)
            return 2

        hf_only = bool(args.hf) and not explicit_paths and explicit_mode_flag is None
        explicit_local = bool(explicit_paths)

        if hf_only:
            mode_label = "HF REMOTE SCAN"
            target_kind = "hf"
            scope_desc = L(f"{len(args.hf)} Hugging Face target(s) via HTTP Range (no full download)", f"{len(args.hf)} Hugging-Face-Ziel(e) per HTTP-Range ohne Volldownload")
            effective_mode_json: Optional[str] = None
        elif explicit_local:
            mode_label = L(f"PATH SCAN ({mode.upper()})" if explicit_mode_flag else "PATH SCAN", f"PFAD-SCAN ({mode.upper()})" if explicit_mode_flag else "PFAD-SCAN")
            target_kind = "gemischt" if args.hf else "pfade"
            scope_desc = ", ".join(truncate_middle(escape_terminal(p, 0), 36) for p in explicit_paths[:3]) + (f" (+{len(explicit_paths) - 3})" if len(explicit_paths) > 3 else "")
            effective_mode_json = explicit_mode_flag
        elif mode == "only":
            mode_label = "ONLY SCAN"
            target_kind = "automatisch"
            scope_desc = L("Local AI apps (Ollama, LM Studio, HF/MLX, llama.cpp, Jan, GPT4All, ComfyUI...)", "Relevante KI-Ordner (Ollama, LM Studio, HF/MLX, llama.cpp, Jan, GPT4All, ComfyUI...)")
            effective_mode_json = "only"
        elif mode == "deep":
            mode_label = "DEEP SCAN"
            target_kind = "automatisch"
            scope_desc = L("Local drives (renamed files, extended gap and weight checks, SHA-256)", "Lokale Laufwerke (umbenannte Dateien, mehr Lücken und Gewichte, SHA-256)")
            effective_mode_json = "deep"
        else:
            mode_label = "STANDARD SCAN"
            target_kind = "automatisch"
            scope_desc = L("AI apps + Downloads + user models + external drives + host IOCs", "KI-Ordner + Downloads + Benutzer-Modelle + externe Laufwerke + Host-IOCs")
            effective_mode_json = "standard"

        modules_desc = L(
            "GGUF, Safetensors, PyTorch/Pickle, ONNX, Keras/H5, HF/MLX, Ollama, Chat Templates",
            "GGUF, Safetensors, PyTorch/Pickle, ONNX, Keras/H5, HF/MLX, Ollama, Chat-Vorlagen",
        )
        if mode in ("standard", "deep") and not explicit_local and not hf_only:
            modules_desc += L(", Host IOCs", ", System-IOCs")
        net_desc = L("On (--hf to huggingface.co only)", "Aktiv (--hf nur gegen huggingface.co)") if args.hf else L("Off (100% local)", "Aus (100 % lokal)")

        ui.show_banner(
            mode_label=mode_label,
            scope_desc=scope_desc,
            modules_desc=modules_desc,
            net_desc=net_desc,
            cloud_guard=cloud_guard,
        )

        t0 = time.monotonic()
        roots: List[Tuple[str, str]] = []
        excluded_notes: List[str] = []
        ollama_blob_names: Dict[str, str] = {}
        ollama_tpls: List[Dict[str, Any]] = []
        ollama_findings: List[RuleFinding] = []
        candidates: List[ScanCandidate] = []
        disc_stats = DiscoveryStats()

        # ---------------- PHASE 1/3: DISCOVERY ----------------
        ui.show_phase(1, 3, L("Finding AI models & drives", "Dateien & Laufwerke suchen"))
        if not hf_only:
            roots, excluded_notes = discover_roots_for_mode(mode, explicit_paths)
            if not ui.quiet:
                if roots:
                    for rlbl, rpath in roots:
                        ui.println(f"  {ui.c(L('Found', 'Gefunden'), '32')}     {rlbl:<26} {truncate_middle(escape_terminal(rpath, 0), 54)}")
                else:
                    ui.println(f"  {ui.c(L('Info', 'Hinweis'), '33')}      {L('No local AI model folders found.', 'Keine lokalen Modellordner gefunden.')}")
                for note in excluded_notes[:5]:
                    ui.println(f"  {ui.c(L('Limit', 'Grenze'), '90')}     {escape_terminal(note, 72)}")

            ollama_blob_names, ollama_tpls, ollama_findings = scan_ollama_stores(roots)

            def _on_disc(st: DiscoveryStats, cur_dir: str) -> None:
                sp = ui.spinner[ui._spin_idx % len(ui.spinner)]
                skip_s = ""
                if st.skipped_permission or st.skipped_cloud:
                    skip_s = L(
                        f" | Skipped: {st.skipped_permission} perm, {st.skipped_cloud} cloud",
                        f" | Übersprungen: {st.skipped_permission} Rechte, {st.skipped_cloud} Cloud",
                    )
                l1 = L(
                    f"  {sp} {fmt_int(st.dirs_visited)} folders · {fmt_int(st.files_seen)} files seen · {fmt_int(st.candidates_found)} AI files ({fmt_size(st.total_candidate_bytes)}){skip_s}",
                    f"  {sp} {fmt_int(st.dirs_visited)} Ordner · {fmt_int(st.files_seen)} Dateien gesichtet · {fmt_int(st.candidates_found)} KI-Kandidaten ({fmt_size(st.total_candidate_bytes)}){skip_s}",
                )
                l2 = (f"    {L('Scanning', 'Suche')}: {truncate_middle(cur_dir, 68)}" if cur_dir else L("    Discovery finished.", "    Suche abgeschlossen."))
                ui.draw_live([l1, l2])

            candidates, disc_stats = discover_candidates(
                roots,
                mode=mode,
                explicit_mode=explicit_local,
                ollama_blob_names=ollama_blob_names,
                stop_event=stop_event,
                progress_cb=_on_disc,
            )
            _account_ollama_models(ollama_blob_names, candidates, ollama_tpls)
            ui.clear_live()
            if not ui.quiet:
                ui.println(
                    f"  {ui.c(L('Done', 'Fertig'), '32;1')}      {fmt_int(disc_stats.dirs_visited)} {L('folders', 'Ordner')} · "
                    f"{fmt_int(len(candidates))} {L('AI files found', 'KI-Dateien gefunden')} ({fmt_size(disc_stats.total_candidate_bytes)})"
                    + (L(f" · {disc_stats.skipped_cloud} cloud placeholders skipped", f" · {disc_stats.skipped_cloud} Cloud-Platzhalter geschützt") if disc_stats.skipped_cloud else "")
                )
        else:
            if not ui.quiet:
                ui.println(f"  {ui.c('Remote', '36')}    {L('Local scan skipped (--hf targets only).', 'Lokale Suche übersprungen (nur --hf Ziele).')}")

        # ---------------- PHASE 2/3: FILE ANALYSIS ----------------
        ui.println()
        ui.show_phase(2, 3, L("Scanning AI models & formats", "KI-Modelle & Formate prüfen"))
        results: List[Dict[str, Any]] = []
        sev_counts: Dict[str, int] = collections.Counter()
        total_model_bytes = sum(c.size for c in candidates)
        total_read_bytes = 0
        scanned_realpaths: Set[str] = {os.path.realpath(c.real_path) for c in candidates}

        if candidates and not stop_event.is_set():
            ev_q: "queue.Queue[Tuple[str, Any]]" = queue.Queue()
            active_steps: Dict[int, Tuple[str, str]] = {}
            active_lock = threading.Lock()
            worker_count = min(args.workers, max(1, len(candidates)))
            if mode == "deep":
                worker_count = min(worker_count, 2)

            def _worker(idx: int, cand: ScanCandidate) -> None:
                if stop_event.is_set():
                    ev_q.put(("skipped", idx))
                    return
                with active_lock:
                    active_steps[idx] = (cand.shown_path, L("Starting scan", "Starte Prüfung"))
                ev_q.put(("step", idx))

                def _pcb(step_txt: str) -> None:
                    with active_lock:
                        active_steps[idx] = (cand.shown_path, step_txt)
                    ev_q.put(("step", idx))

                try:
                    res = scan_candidate_file(
                        cand,
                        mode=mode,
                        max_file_seconds=args.max_file_seconds,
                        max_zero_scale_mb=args.max_zero_scale_mb,
                        stop_event=stop_event, progress_cb=_pcb,
                    )
                except Exception as exc:
                    res = {"datei": cand.shown_path, "pfad": cand.real_path, "format": cand.fmt_hint,
                           "status": "FEHLER", "schweregrad": "FEHLER", "groesse": cand.size,
                           "gelesene_bytes": 0, "regeln": [], "befunde": [], "abdeckung": {},
                           "risiko_score": None, "hinweise": [escape_terminal(str(exc))]}
                with active_lock:
                    active_steps.pop(idx, None)
                ev_q.put(("done", (idx, res)))

            tensor_groups: Dict[str, List[int]] = {}
            with ThreadPoolExecutor(max_workers=worker_count) as pool:
                total_c = len(candidates)
                submitted = 0
                finished = 0
                in_flight = 0
                max_in_flight = max(2, worker_count * 2)

                while finished < total_c:
                    while submitted < total_c and in_flight < max_in_flight and not stop_event.is_set():
                        pool.submit(_worker, submitted, candidates[submitted])
                        submitted += 1
                        in_flight += 1
                    if stop_event.is_set() and in_flight == 0:
                        break
                    try:
                        kind, payload = ev_q.get(timeout=0.15)
                    except queue.Empty:
                        kind, payload = "tick", None

                    if kind == "done":
                        _, res = payload
                        finished += 1
                        in_flight -= 1
                        results.append(res)
                        sv = res.get("schweregrad", res.get("status", "OK"))
                        sev_counts[sv] += 1
                        total_read_bytes += int(res.get("gelesene_bytes", 0))
                        dname = str(res.get("datei", ""))
                        if not ui.verbose and sv == "OK" and dname.endswith(" (Tensor-Layer)"):
                            grp_key = dname[:-len(" (Tensor-Layer)")]
                            g = tensor_groups.setdefault(grp_key, [0, 0])
                            g[0] += 1
                            g[1] += int(res.get("groesse", 0))
                        else:
                            ui.show_file_line(res)
                    elif kind == "skipped":
                        finished += 1
                        in_flight -= 1

                    with active_lock:
                        cur_items = list(active_steps.values())
                    act_f, act_s = cur_items[0] if cur_items else ("", L("Finishing", "Abschluss"))
                    ui.show_progress_dashboard(
                        done=finished,
                        total=total_c,
                        elapsed=time.monotonic() - t0,
                        total_model_bytes=total_model_bytes,
                        read_bytes=total_read_bytes,
                        active_file=act_f,
                        active_step=act_s,
                        extra_active=max(0, len(cur_items) - 1),
                        counts=sev_counts,
                    )
            ui.clear_live()
            for grp_key, (gcnt, gbytes) in sorted(tensor_groups.items()):
                ui.show_file_line({
                    "datei": f"{grp_key} ({fmt_int(gcnt)} {L('tensor layers', 'Tensor-Layer')})",
                    "format": "Safetensors",
                    "groesse": gbytes,
                    "status": "OK",
                    "schweregrad": "OK",
                })
        elif not args.hf and not ui.quiet:
            ui.println("  " + L("No matching model or configuration files found.", "Keine passenden Modell- oder Konfigurationsdateien gefunden."))

        failed_target = _missing_target(explicit_paths, results, ollama_tpls)
        hf_token = resolve_hf_token(args.token) if args.hf else None
        for repo in args.hf:
            if stop_event.is_set():
                break
            try:
                def _hf_cb(msg: str) -> None:
                    ui.draw_live([f"  {ui.spinner[ui._spin_idx % len(ui.spinner)]} {msg}"])

                remote_res = scan_hf_remote(repo, token=hf_token, progress_cb=_hf_cb)
                ui.clear_live()
                if not any(r.get("status") != "FEHLER" for r in remote_res):
                    failed_target = True
                if not remote_res:
                    ui.println(f"  {ui.badge('HINWEIS')} {escape_terminal(repo, 60)}: " + L("no supported model files found in repo", "keine unterstützten Modelldateien im Repo gefunden"))
                for rr in remote_res:
                    results.append(rr)
                    sv = rr.get("schweregrad", rr.get("status", "OK"))
                    sev_counts[sv] += 1
                    ui.show_file_line(rr)
            except Exception as exc:
                ui.clear_live()
                failed_target = True
                err_res = {
                    "datei": repo, "pfad": repo, "format": "HF-Remote", "groesse": 0, "gelesene_bytes": 0,
                    "status": "FEHLER", "schweregrad": "FEHLER", "risiko_score": None,
                    "befunde": [], "hinweise": [escape_terminal(str(exc), 200)],
                    "regeln": [], "abdeckung": {"remote": "fehlerhaft"},
                }
                results.append(err_res)
                sev_counts["FEHLER"] += 1
                ui.show_file_line(err_res)

        # ---------------- PHASE 3/3: RUNNER & HOST CHECKS ----------------
        ui.println()
        ui.show_phase(3, 3, L("Checking runners, Ollama & host IOCs", "Runner, Ollama-Vorlagen & System prüfen"))
        host_checks: List[HostCheckResult] = []

        if ollama_tpls or ollama_findings:
            bad_ol = sum(1 for o in ollama_tpls if o.get("verdaechtig"))
            open_ol = sum(1 for o in ollama_tpls if o.get("unvollstaendig"))
            st_ol = "TREFFER" if (bad_ol or any(f.score >= 40 for f in ollama_findings)) else "UNKLAR" if open_ol else "FERTIG"
            if not ui.quiet or st_ol == "TREFFER":
                ui.println(f"  {ui.badge(st_ol)} {L('Ollama manifests & templates', 'Ollama-Manifeste & Vorlagen'):<34} {L(f'{len(ollama_tpls) - open_ol} layers checked, {bad_ol} suspicious, {open_ol} incomplete', f'{len(ollama_tpls) - open_ol} Layer geprüft, {bad_ol} auffällig, {open_ol} unvollständig')}")
            for f in ollama_findings:
                if f.schweregrad in ("AUFFÄLLIG", "KRITISCH"):
                    ui.show_finding_card({
                        "datei": f.region or "Ollama Layer", "format": "Ollama",
                        "groesse": 0, "schweregrad": f.schweregrad, "risiko_score": f.score,
                        "regeln": [f.to_dict()], "befunde": [f.beleg],
                    })
        elif not ui.quiet:
            ui.println(f"  {ui.badge('FERTIG')} {L('Ollama manifests & templates', 'Ollama-Manifeste & Vorlagen'):<34} {L('no Ollama templates to check', 'keine Ollama-Vorlagen zu prüfen')}")

        if not explicit_local and not hf_only and not stop_event.is_set():
            host_checks = run_host_checks(mode)
            for hc in host_checks:
                if not ui.quiet or hc.status == "TREFFER":
                    ui.println(f"  {ui.badge(hc.status)} {hc.titel:<34} {escape_terminal(hc.details, 60)}")
                if hc.status == "TREFFER" and hc.regeln:
                    ui.show_finding_card({
                        "datei": hc.pfad or hc.titel, "format": f"Host IOC ({hc.plattform})",
                        "groesse": 0, "schweregrad": hc.regeln[0].schweregrad, "risiko_score": hc.regeln[0].score,
                        "regeln": [r.to_dict() for r in hc.regeln], "befunde": [hc.details],
                    })
        elif not ui.quiet:
            ui.println(f"  {ui.badge('AUSGELASSEN')} {L('System & host IOC checks', 'System- und Host-Prüfungen'):<34} {L('active in Standard or Deep scan', 'nur bei Standard- oder Deep-Scan aktiv')}")

        has_file_alert = any(r.get("status") == "AUFFÄLLIG" or r.get("schweregrad") in ("AUFFÄLLIG", "KRITISCH") for r in results)
        has_ollama_alert = any(o.get("verdaechtig") for o in ollama_tpls) or any(f.schweregrad in ("AUFFÄLLIG", "KRITISCH") for f in ollama_findings)
        has_host_alert = any(h.status == "TREFFER" for h in host_checks)
        all_explicit_failed = failed_target or _scan_failed(results, ollama_tpls, bool(explicit_local or args.hf), args.strict, disc_stats, host_checks)

        if interrupted:
            exit_code = 130
        elif has_file_alert or has_ollama_alert or has_host_alert:
            exit_code = 1
        elif all_explicit_failed:
            exit_code = 2
        else:
            exit_code = 0

        elapsed = time.monotonic() - t0
        ui.show_summary(
            results=results,
            ollama_tpls=ollama_tpls,
            host_checks=host_checks,
            disc_stats=disc_stats,
            elapsed=elapsed,
            exit_code=exit_code,
            interrupted=interrupted,
        )

        report_data = build_json_report(
            mode=effective_mode_json,
            target_kind=target_kind,
            roots=[p for _, p in roots],
            results=results,
            ollama_tpls=ollama_tpls,
            host_checks=host_checks,
            disc_stats=disc_stats,
            elapsed=elapsed,
            exit_code=exit_code,
            interrupted=interrupted,
        )

        if args.json:
            json_text = _report_json(localize_json_report(report_data))
            if args.json == "-":
                sys.stdout.write(json_text + "\n")
                sys.stdout.flush()
            else:
                try:
                    _atomic_write_text(args.json, json_text + "\n", scanned_realpaths)
                    ui.println(L(f"\nJSON report saved: {escape_terminal(args.json, 0)}", f"\nJSON-Bericht gespeichert: {escape_terminal(args.json, 0)}"))
                except Exception as exc:
                    print(L(f"Error writing JSON report: {escape_terminal(str(exc), 0)}", f"Fehler beim Schreiben des JSON-Berichts: {escape_terminal(str(exc), 0)}"), file=sys.stderr)
                    return 2

        if args.html:
            try:
                html_text = render_html_report(report_data)
                _atomic_write_text(args.html, html_text, scanned_realpaths)
                ui.println(L(f"HTML report saved: {escape_terminal(args.html, 0)}", f"HTML-Bericht gespeichert: {escape_terminal(args.html, 0)}"))
            except Exception as exc:
                print(L(f"Error writing HTML report: {escape_terminal(str(exc), 0)}", f"Fehler beim Schreiben des HTML-Berichts: {escape_terminal(str(exc), 0)}"), file=sys.stderr)
                return 2

        return exit_code
    except ValueError as exc:
        ui.clear_live()
        print(L(f"Error: {escape_terminal(str(exc), 0)}", f"Fehler: {escape_terminal(str(exc), 0)}"), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        ui.clear_live()
        ui.println(L("\nScan cancelled via Ctrl+C.", "\nScan per Strg+C abgebrochen."))
        return 130
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        ui.close()


if __name__ == "__main__":
    try:
        try:
            code = main()
        finally:
            sys.stdout.flush()
    except OSError as exc:
        # A detached PTY may fail only at the final flush of a buffered frame.
        if exc.errno not in (errno.EPIPE, errno.EIO, errno.ENXIO):
            raise
        with open(os.devnull, "w") as sink:
            os.dup2(sink.fileno(), sys.stdout.fileno())
        code = 2 if exc.errno == errno.EPIPE else 129
    sys.exit(code)
