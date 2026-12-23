# Changelog

## 2.2.0 (2026-12-23)

Experimental release. The standalone scanner continues to use only the Python standard library.

### Scan results and compatibility

- Fixed exit code 0 when an explicitly requested target could not be checked at all. Unreadable targets, empty targets and failed repository requests now return 2. An alert still takes precedence.
- Added optional `--strict` for partial or unclear results. Without it, a partial check with no alert can still return 0. Reports distinguish planned sampling from interrupted or incomplete checks.
- Kept the existing CLI switches and JSON schema version 2. Added `--quick`, `--language`, summary counts and additional English field names. The CLI self-test supports JSON output.
- Protected scanned files and unrelated existing files from report replacement. Choose a new filename or an earlier report.

### Inspection

- Expanded GGUF layout, metadata, gap, overlay, tokenizer and zero-scale checks. Added PTQ1_0 and identified PQ2_0 as a fork type. Reduced false positives on flat Q4_K blocks and common multimodal templates.
- Improved static inspection of Pickle calls, consecutive streams, PyTorch archives, NumPy object arrays, Keras configurations, HDF5 markers, ONNX references and Safetensors data types. Unsupported Strata and 7z inputs are marked unclear.
- Added template and campaign indicators. Preserved snapshot filenames, checked additional template formats and included Ollama manifest findings across reports. Remote checks validate byte ranges and follow repository listing pages.

### Reliability

- Bounded archive reads, directory allocation and decompression. Batched GGUF string-array reads and skipped numeric NumPy array bodies.
- Improved cancellation, terminal restoration, signal forwarding, closed-pipe handling, language selection, control-character filtering and launcher errors.
- Added offline regression tests and 80 synthetic cases. No sample files are shipped in the npm package.
