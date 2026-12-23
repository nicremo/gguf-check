# gguf-check

> **Experimental** static scanner for local model files on macOS, Linux and Windows. An OK result means the selected checks found no warning signs. It cannot certify a model as safe.

Built after the November 2026 Malspark report. [Watch the German video](https://youtu.be/SbnDxl5erLA).

## Quick start

Run `npx gguf-check` in a terminal for the English interface or `npx gguf-check -de` for German. Use the arrow keys or mouse to select a card. Press Enter to start, then review Findings, System and Export. For a global installation, run `npm install -g gguf-check`.

Python 3.8+ is required. The scanner is one [Python file](python/gguf_check.py) and uses only the standard library. Run it directly without npm or Node.js:

```sh
python3 python/gguf_check.py --only /path/to/models
python3 python/gguf_check.py --self-test
```

The optional npm launcher needs Node.js 16+ and Python on PATH. Windows also supports `py -3`. Set `GGUF_CHECK_PYTHON` to an interpreter path to override discovery. An invalid override stops the launcher.

## Choose a scan

| Mode | Automatic discovery | Inspection |
| --- | --- | --- |
| `--only` or `--quick` | Known runner folders, including Ollama, LM Studio, Hugging Face, MLX, llama.cpp and ComfyUI | Fast structural and template checks. No host checks. |
| `--standard` | Adds user model folders, Downloads and eligible external drives | Includes weight samples and host checks. Default CLI mode. |
| `--deep` | Searches eligible local drives and looks for renamed files by content | More extensive checks, including SHA-256 for local GGUF and Safetensors files. Can take a long time. |

**Pass paths to limit the scope.** Explicit paths replace automatic discovery and skip host checks. Without a mode flag they use standard checks and the JSON field `mode` is null. A deep scan of a single file is often more useful than scanning every drive.

```sh
gguf-check --only /path/to/models
gguf-check --deep /path/to/model.gguf
gguf-check --strict --json - /path/to/model.gguf
gguf-check -de --json report.json --html report.html /path/to/models
gguf-check --hf owner/repo
gguf-check --self-test
gguf-check --help
```

The offline CLI self-test runs 20 checks. The interactive self-test uses 15 sample files. For the development suite, run `python3 -B -m unittest discover` from the repository root. Some tests use Node.js, POSIX terminals or symbolic links.

## Interpret the result

| Exit | Meaning |
| --- | --- |
| 0 | No alert. May include information, partial checks or unclear results. |
| 1 | A suspicious or critical finding, including an Ollama or host alert. Alerts take precedence over incomplete scan results. |
| 2 | Usage, scan or export error. Also returned when an explicit target cannot be checked at all, including an empty target or a failed remote request. |
| 127 | The Node launcher could not find a usable interpreter. |
| 130 | Interrupted with Ctrl+C. |
| 128 + N | Ended by signal N, for example 143 for SIGTERM. |

Use **`--strict`** for automation. It also returns 2 for unclear results, file or host errors, incomplete Ollama layers and recorded cloud or permission skips. A planned sample can still pass. Check coverage and the summary before relying on a result. An unknown Pickle reference is informational. A call to an unknown target is unclear.

JSON keeps schema version 2. Use `severity` and `coverage` for each file (`schweregrad` and `abdeckung` in German). The legacy `status` can be OK for informational findings. Inspect Ollama layers and host checks separately. The summary includes sampled files and incomplete Ollama layers. Byte counts describe scanner reads and can include repeat reads. They do not measure physical disk traffic.

## What gets checked

- **GGUF v2/v3** checks metadata, tensor dimensions and offsets, padding, gaps, appended data, chat templates, selected tokenizer inconsistencies and unusual data in weight blocks whose scale is zero. The size table covers 40 tensor types including PTQ1_0 (143). PQ2_0 (142) is a separate fork layout and is flagged as such.
- **Safetensors** checks header bounds, metadata, data types, offsets and trailing data. A null metadata map is treated as absent. **ONNX** checks external references in supported graphs and sparse tensor attributes, including paths relative to Hugging Face snapshots. **Keras and HDF5** checks look for risky configuration or code markers. HDF5 checks sample the first 4 MiB and last 1 MiB. Stored HDF5 weights inside ZIP files receive a leading sample of up to 4 MiB.
- **Pickle, PyTorch, Joblib and NumPy** use static inspection, including consecutive Pickle streams, selected archive entries and object arrays. Numeric NumPy arrays receive a header check. Compressed ZIP entries require bounded decompression to verify their size. Inspected ZIP members can use stored data, DEFLATE or BZIP2. The scanner never reconstructs Python objects from Pickle data.
- **Templates and runner files** include Hugging Face cache snapshots, model configs, additional templates, Ollama manifests, template layers and Modelfiles. Local checks can inspect Python text referenced by `auto_map` and one level of sibling imports. They read at most 32 modules and 512 KiB per module. Text in comments can also match.
- **Host checks** look for known traces, startup entries, exposed Ollama bindings and selected MCP configurations. A match needs review. A runner setting alone does not prove infection.

## Limits and privacy

The scanner opens inputs read-only. It never loads a model, evaluates a template or runs files from an archive. Exports write reports to the selected destinations. Use fresh filenames. Only an earlier gguf-check report in the same format can be replaced. Any other existing file stops the run with exit code 2 before the scan starts. The self-tests create temporary files. Reports may contain hostnames, file paths and evidence excerpts. Review them before sharing.

Local scans make no direct network requests. Installing or running through npm may contact the registry. Operating systems can fetch files on mounted or synced storage. The scanner tries to skip known cloud placeholders and network mounts, but detection varies by platform. Choose local paths for an offline check.

Only `--hf` or the explicit Hugging Face action in the interface requests remote data. Remote checks use repository listings and selected content or byte ranges. They read GGUF and Safetensors headers, chat templates and configurations. Other weight files, such as `pytorch_model.bin` or ONNX, are listed as unclear until you download and scan them.

Template checks are heuristic. The scanner compares original text and a normalized copy for command patterns. It can simplify some literal expressions but does not model runtime variables, filters or control flow. An OK result cannot guarantee that a rendered prompt is safe. A vocabulary warning may indicate missing inputs or outputs of a merge rule.

ZIP and TAR checks select entries by name and share a limit of 4,096 entries and 256 MiB of member data. Larger ZIP directories within the 8 MiB directory limit receive a partial check of the first 4,096 entries. Compressed TAR files count all expanded bytes, including skipped entries, against the 256 MiB limit. Individual reads are capped at 64 MiB or a smaller format limit. Nested ZIP inspection stops after three levels. Unsupported model members, damaged entries and exhausted budgets can leave a partial result. The scanner continues with readable siblings when possible. A detected alert still returns 1. Use `--strict` to return 2 for incomplete checks without an alert. Ordinary archive contents outside the selected formats are out of scope.

Fast and standard scans normally budget 32 MiB and 64 MiB respectively per candidate reader. Large tokenizers are sampled in standard mode and read completely in deep mode. Deep mode still has format limits, including a default 256 MiB budget for zero-scale analysis. Deadlines are cooperative. Large, encrypted, damaged or unsupported inputs can remain unclear. Strata and 7z headers are recognized without parsing their contents. Core ML and TensorFlow Lite files identified by extension are unsupported. Sampling, static patterns and known hashes cannot exclude hidden behavior or subtle changes to model weights.

[Changes in 2.2.0](CHANGELOG.md) · [German guided scan prompt](PROMPT_KI_AGENT_DE.md) · [MIT license](LICENSE)
