# CLAUDE.md — Project Guide for AI Agents & Contributors

This repository implements **Neural Cortex MCP** (`neural-cortex-mcp`), a local-first hybrid associative memory server for AI coding agents.

## Repository Map

- `src/neural_cortex/schema.py` — SQLite WAL + FTS5 schema and cross-platform path resolution (`NEURAL_CORTEX_HOME` -> `~/.neural-cortex`).
- `src/neural_cortex/sanitizer.py` — UTF-8 stdio guard and `redact_secrets()` credential scrubber.
- `src/neural_cortex/embedder.py` — Optional, lazy-loaded `fastembed` ONNX embedder (`numpy` + `fastembed` are NEVER required by core).
- `src/neural_cortex/engine.py` — `NeuralCortexEngine`: hybrid BM25 + vector + 2-hop spreading activation, Hebbian reinforcement, and bidirectional `knowledge_graph.jsonl` sync.
- `src/neural_cortex/indexer.py` — Incremental watermark-protected Markdown scanner (`README.md`, `CLAUDE.md`, `AGENTS.md`, `ARCHITECTURE.md`, etc.).
- `src/neural_cortex/visualizer.py` — Self-contained HTML5 Canvas 3D graph exporter (`export_3d_html`).
- `src/neural_cortex/mcp_server.py` — Stdio JSON-RPC 2.0 MCP server (6 tools + 2 resources: `neural://status`, `neural://graph`).
- `src/neural_cortex/cli.py` — `neural-cortex` CLI (`serve`, `remember`, `recall`, `connect`, `forget`, `index`, `status`, `export-3d`, `doctor`, `download-model`).
- `examples/generate_demo_brain.py` — Generates synthetic 3D brain demos for documentation and previews.
- `benchmarks/bench.py` — Reproducible local latency & throughput benchmark suite.
- `tests/test_neural_cortex.py` — Unit, MCP stdio, CLI, demo generator, and repository privacy-hygiene tests.

## Engineering Invariants

1. **Zero Required Dependencies for Core**: Never add top-level imports of `numpy`, `fastembed`, or other third-party libraries inside `src/neural_cortex/`. Always import optional vector dependencies lazily and preserve clean fallback to SQLite FTS5 + Graph mode.
2. **Stdout Isolation in MCP**: Never print logs to `stdout` inside `mcp_server.py`. All JSON-RPC frames go exclusively to the duplicated RPC descriptor.
3. **Never Bypass Secret Redaction**: All text persisted to SQLite or `knowledge_graph.jsonl` must pass through `redact_secrets()`.
4. **Test Isolation**: All tests and benchmarks must isolate `NEURAL_CORTEX_HOME` / `NEURAL_CORTEX_DB_PATH` inside `tempfile.TemporaryDirectory()`. Never read or write `~/.neural-cortex` during automated runs.

## Verification Commands

```bash
# Run full test suite (zero external dependencies required)
PYTHONPATH=src python -m unittest discover -s tests -v

# Run reproducible benchmarks
python benchmarks/bench.py

# Verify CLI diagnostics
PYTHONPATH=src python -m neural_cortex.cli doctor --json
```
