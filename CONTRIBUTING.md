# Contributing to Neural Cortex MCP

Thank you for your interest in contributing to **Neural Cortex MCP**!

## Development Setup

```bash
git clone https://github.com/asstt765/neural-cortex-mcp.git
cd neural-cortex-mcp
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

pip install -e ".[dev]"
```

To also test optional multilingual ONNX vector embeddings:
```bash
pip install -e ".[vectors,dev]"
```

## Running Tests

Core tests must always pass with **zero external dependencies**:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

Or with `pytest`:
```bash
pytest -v
```

## Guidelines

1. **Zero required dependencies for core**: Keep `src/neural_cortex/` runnable on Python 3.10+ stdlib + SQLite FTS5. Optional vector packages (`fastembed`, `numpy`) must always be lazily imported.
2. **Privacy first**: Never weaken `sanitizer.redact_secrets()` and never commit `.db`, `.jsonl`, or personal workspace data.
3. **Stdout isolation in MCP**: Never print diagnostics to `stdout` inside `mcp_server.py`; `stdout` is strictly reserved for JSON-RPC 2.0 frames.
4. **Tests required**: Add or update `tests/test_neural_cortex.py` for every bugfix or new capability.
