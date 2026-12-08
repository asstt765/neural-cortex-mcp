# Changelog

All notable changes to **Neural Cortex MCP** will be documented in this file.

## [1.0.2] - 2026-12-08

### Added
- Added `neural-cortex download-model` CLI subcommand to pre-cache the offline multilingual ONNX model cleanly outside MCP startup.
- Added automated documentation link & Markdown heading-anchor integrity tests in `tests/test_neural_cortex.py`.

### Fixed
- Fixed GitHub Table-of-Contents anchor links in `README.md`.
- Updated installation instructions in `README.md`, `README.ar.md`, and `examples/claude_code_setup.md` to install directly from the live GitHub repository before PyPI publication.
- Guarded `Create GitHub Release` step in `.github/workflows/release.yml` when running `workflow_dispatch` on non-tag refs.

## [1.0.1] - 2026-12-08

### Changed
- Added explicit `[tool.ruff.lint]` configuration (`E`, `F`, `W`, `I`, `UP`, `B`, `SIM`) in `pyproject.toml` and resolved all Ruff lint findings across `src/`, `tests/`, `benchmarks/`, and `examples/`.
- Added `workflow_dispatch` support to `.github/workflows/release.yml`.
- Refined repository hygiene tests to validate runtime/secret exclusion cleanly across all platforms.

## [1.0.0] - 2026-12-08

### Added
- Cross-platform local-first hybrid memory engine (`NeuralCortexEngine`) combining SQLite WAL + FTS5 BM25, 2-hop graph spreading activation with generic-hub damping, Hebbian edge strengthening, and optional 384-dim multilingual ONNX embeddings.
- Pre-storage secret sanitizer (`redact_secrets`) redacting Bearer tokens, provider API keys (`sk-ant-*`, `sk-*`, `AIza*`, `ghp_*`, `AKIA*`, `xox*`, etc.), Basic Auth URLs, and PEM private keys.
- Stdio JSON-RPC 2.0 MCP server (`neural-cortex-mcp`) with OS file-descriptor stdout isolation and 6 tools (`neural_recall`, `neural_remember`, `neural_connect`, `neural_forget`, `neural_index_path`, `neural_status`).
- Full CLI (`neural-cortex`) with `serve`, `remember`, `recall`, `connect`, `forget`, `index`, `status`, `export-3d`, and `doctor` subcommands.
- Generic incremental Markdown workspace indexer (`README.md`, `CLAUDE.md`, `AGENTS.md`, `GEMINI.md`, `ARCHITECTURE.md`, `CONTRIBUTING.md`).
- Self-contained interactive 3D HTML5 Canvas graph visualizer (`export_3d_html`).
- Comprehensive `unittest` suite, GitHub Actions CI matrix (Ubuntu, macOS, Windows x Python 3.10-3.12), and MCP client config examples.
