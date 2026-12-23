# Changelog

## 2.2.0 (2026-12-23)

Experimental release. The standalone scanner continues to use only the Python standard library.

### Scan results and compatibility

- Fixed exit code 0 when an explicitly requested target could not be checked at all. Unreadable targets, empty targets and failed repository requests now return 2. An alert still takes precedence.
- Added optional `--strict` for partial or unclear results. Without it, a partial check with no alert can still return 0. Reports distinguish planned sampling from interrupted or incomplete checks.
- Kept the existing CLI switches and JSON schema version 2. Added `--quick`, `--language`, summary counts and additional English field names. The CLI self-test supports JSON output.
- Protected scanned files and unrelated existing files from report replacement. Choose a new filename or an earlier report in the same format. Empty placeholder files are protected too. Self-test JSON reports can be updated.
- The launcher now returns 127 for an unusable Python override or missing interpreter, 2 for a launch error, and 128 plus the signal number when the child is killed by a signal (for example 143 for SIGTERM).
- A detected broken output pipe returns 2 without a traceback. If the entire output reached the pipe before the reader closed, the original scan result still applies.
- Unreadable startup checks or invalid MCP configurations can produce host status `ERROR` (`FEHLER` in German). Strict mode counts these as incomplete checks.
- Invalid limits return 2. `--max-file-seconds` must be positive and finite. `--max-zero-scale-mb` must be a nonnegative integer.

### Inspection

- Checked GGUF tensor order, empty tensors, boolean arrays and metadata-only hashes. Bounded Safetensors shape arithmetic and checked ONNX functions and training graphs.
- Improved Pickle frame and memo checks, compressed streams, NumPy object arrays and size checks, archived templates and Keras configuration handling.
- Followed nested Ollama manifest lists within a shared limit. Flagged missing model coverage, invalid references and duplicate manifest keys. Escaped control characters and lone surrogates in reports.
- Tested on Windows 11, Linux arm64 and macOS machines with existing model collections. Automated tests also run on Linux x64.
- Large tokenizers from current models such as Qwen, Gemma and Llama no longer make a standard scan unclear. Merged GGUF files with a shard count of 0 no longer raise an alert.
- Hugging Face checks name weight files that they cannot inspect, retry a stalled or truncated download once, stop after the first denied request and download much less header data. Pull request revisions and `owner/repo@revision` work. Other hosts are rejected.
- Configurations with `Infinity` or `NaN` are checked completely. Code from another repository of the same publisher is unclear instead of suspicious.
- Recognized the older ARM types Q4_0_4_4, Q4_0_4_8 and Q4_0_8_8.
- Read PyTorch files saved before version 1.6, Python 2 NumPy headers and Ollama manifest lists with several runner variants.
- Preserved incomplete results across duplicate names, truncated metadata, skipped model entries, compressed stream tails and oversized tensor gaps. A damaged member no longer stops inspection of independent archive entries. Reports distinguish partial checks from planned samples and empty results.
- Checked Pickle preambles in PyTorch archives, nested ZIP members and ONNX sparse tensor references. Separated NumPy field names from object dtypes. Sampled HDF5 weight markers inside Keras archives.
- Checked original template line boundaries alongside bounded literal normalization. Added support for additional `.jinja2` templates and `.modelfile` filenames. Reduced false alarms on descriptive PowerShell labels and optional Safetensors metadata.
- Followed Ollama `manifests-v2` links when they point to a digest in the same store. Checked legacy PyTorch TAR members. Resolved literal format expressions in templates and treated a quoted mention of `os.system` as a note.
- Expanded GGUF layout, metadata, gap, overlay, tokenizer and zero-scale checks. Added PTQ1_0 and identified PQ2_0 as a fork type. Reduced false positives on flat Q4_K blocks and common multimodal templates.
- Improved static inspection of Pickle calls, consecutive streams, PyTorch archives, NumPy object arrays, Keras configurations, HDF5 markers, ONNX references and Safetensors data types. Unsupported Strata and 7z inputs are marked unclear.
- Added template and campaign indicators. Preserved snapshot filenames, checked additional template formats and included Ollama manifest findings across reports. Remote checks validate byte ranges and follow repository listing pages.

### Reliability

- On Windows, reports can be updated in place, absolute Hugging Face cache links are followed and `--json -` always writes UTF-8. Registry entries that cannot be read are reported.
- The mouse now works in Windows consoles.
- Automatic scans skip Dart `.dill` build files, unrelated 7z archives and `.bin` ZIP files without a Pickle member.
- PowerShell aliases that appear as plain vocabulary entries no longer raise an alarm.
- Linux startup checks follow unit aliases instead of reporting them as unreadable.
- Report targets are checked before the scan starts. `--max-file-seconds` now also applies to deep scans.
- If the interface cannot write an automatic report, it repeats the reason after closing and returns 2 instead of 0.
- Alerts lead the HTML summary and the interface message even when another file could not be checked.
- Bounded archive reads, directory allocation and decompression. Batched GGUF string-array reads and skipped uncompressed numeric NumPy array bodies. Compressed entries are checked against actual expansion limits. ZIP inspection supports stored, DEFLATE and BZIP2 members and checks the permitted prefix of large directories. Compressed TAR budgets include skipped entries.
- Improved cancellation, terminal restoration, signal forwarding, closed-pipe handling, language selection, control-character filtering and launcher errors.
- The findings screen now shows incomplete checks, sampling and system alerts. HTML counts include Ollama results. JSON escapes direction controls while preserving decoded paths.
- Added offline regression tests and 80 synthetic cases. No sample files are shipped in the npm package.
