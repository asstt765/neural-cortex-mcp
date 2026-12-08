<div align="center">

# Neural Cortex MCP

**Local-first hybrid associative memory for AI coding agents.**  
SQLite FTS5 BM25 + 2-Hop Spreading Activation Graph + Automatic Secret Redaction + Optional Multilingual ONNX Vectors in a single lightweight MCP server.

[![License: MIT](https://img.shields.io/badge/License-MIT-00f2fe.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-4facfe.svg)](https://www.python.org/downloads/)
[![MCP 2024-11-05](https://img.shields.io/badge/MCP-2024--11--05-0ba360.svg)](https://modelcontextprotocol.io/)
[![Zero Required Deps](https://img.shields.io/badge/Core_Deps-Zero_(Stdlib)-b721ff.svg)](#why-neural-cortex)
[![CI](https://github.com/asstt765/neural-cortex-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/asstt765/neural-cortex-mcp/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/asstt765/neural-cortex-mcp?color=f6d365)](https://github.com/asstt765/neural-cortex-mcp/releases/latest)

**English** | [العربية](README.ar.md)

<br />

<img src="docs/assets/cortex-3d-preview.png" alt="Neural Cortex 3D Interactive Visualizer" width="900" />

</div>

---

## Table of Contents

- [Why Neural Cortex?](#why-neural-cortex)
- [Benchmarks](#benchmarks)
- [Architecture](#architecture)
- [30-Second Quickstart](#30-second-quickstart)
- [MCP Tools & Resources Reference](#mcp-tools--resources-reference)
- [CLI Cookbook](#cli-cookbook)
- [Interactive 3D Brain Visualizer](#interactive-3d-brain-visualizer)
- [Automatic Secret Redaction & Privacy](#automatic-secret-redaction--privacy)
- [Environment Variables](#environment-variables)
- [Roadmap & Contributing](#roadmap--contributing)

---

## Why Neural Cortex?

Most agent memory tools force a trade-off: plain JSONL files miss semantic & cross-project context, while cloud vector databases cost money and upload sensitive engineering notes to third-party servers.

| Capability | Plain JSONL Memory | Cloud Vector Memory | **Neural Cortex MCP** |
| :--- | :---: | :---: | :---: |
| **100% Local & `$0` API Cost** | Yes | No | **Yes** |
| **Zero-Dependency Core** | Yes | No | **Yes (`Python 3.10+` stdlib + SQLite FTS5)** |
| **Multilingual Semantic Search** | No | Paid | **Optional offline ONNX (`384-dim`, 50+ languages)** |
| **2-Hop Spreading Activation Graph** | No | Rarely | **Yes (with generic-hub damping & Hebbian links)** |
| **Pre-Storage Secret Redaction** | No | Varies | **Built-in regex sanitizer on every write** |
| **Bidirectional `knowledge_graph.jsonl`** | Read/Write | No | **Drop-in sync with `@modelcontextprotocol/server-memory`** |
| **MCP Tools + MCP Resources** | Partial | Partial | **6 Tools + `neural://status` & `neural://graph`** |
| **Interactive 3D Graph Export** | No | No | **Self-contained single-file HTML5 Canvas** |

---

## Benchmarks

Measured locally using [`benchmarks/bench.py`](benchmarks/bench.py) on Windows 10 (Python `3.11.9`, zero-dependency lexical + 2-hop graph mode over `500` synthetic memories):

| Operation | Measured Result | Notes |
| :--- | :--- | :--- |
| **MCP Stdio Cold Start (`initialize`)** | **`177.5 ms`** min / **`187.3 ms`** median | Fresh Python subprocess spawn + JSON-RPC handshake |
| **Batch Ingestion (`500` memories)** | **`278.0` memories/sec** (`1.80 s` total) | Deduplicated SHA-256 + FTS5 trigger indexing |
| **Hybrid `recall()` over `500` memories** | **`19.63 ms`** p50 / **`25.04 ms`** p95 | FTS5 BM25 + 2-hop graph activation + Hebbian update |
| **Secret Redaction (`redact_secrets`)** | **`19,480` ops/sec** | Scans Bearer, Anthropic, OpenAI, GitHub, AWS, PEM keys |

Reproduce on your machine:
```bash
python benchmarks/bench.py
```

---

## Architecture

```mermaid
flowchart LR
    Client["Claude Code / Claude Desktop / Cursor / Windsurf"] <-->|"Stdio JSON-RPC 2.0 (FD-1 Isolated)"| MCP["mcp_server.py (6 Tools + 2 Resources)"]
    MCP --> San["sanitizer.py (Pre-storage Secret Redaction)"]
    San --> Eng["engine.py (Hybrid Recall + Hebbian Reinforcement)"]
    Eng <-->|"WAL + FTS5 BM25 + Blobs"| DB[("SQLite neural_cortex.db")]
    Eng <-->|"Optional 384-dim ONNX"| Emb["embedder.py (fastembed)"]
    Eng <-->|"Atomic Sync"| KG["knowledge_graph.jsonl"]
    Eng --> Vis["visualizer.py (3D HTML5 Canvas Export)"]
    Idx["indexer.py (Markdown Scanner)"] --> Eng
```

- **Hybrid Scoring**: Combines dense cosine similarity (`0.50`), SQLite FTS5 BM25 (`0.22`), 2-hop spreading activation (`0.18`), and recency/importance (`0.10`) — with automatic `0.52 / 0.33 / 0.15` lexical+graph fallback when optional vector packages are absent.
- **Generic-Hub Damping**: Automatically damps `hop >= 1` propagation through `user` nodes (`0.18x`) so unrelated repositories never bleed together, while sibling services/websites propagate strongly.
- **Deep dive**: See [docs/architecture.md](docs/architecture.md).

---

## 30-Second Quickstart

### 1. Install

**Core mode (zero external dependencies — SQLite FTS5 + Spreading Activation Graph):**
```bash
pip install git+https://github.com/asstt765/neural-cortex-mcp.git
```

**Full semantic vector mode (adds offline multilingual ONNX embeddings via `fastembed` + `numpy`):**
```bash
pip install "neural-cortex-mcp[vectors] @ git+https://github.com/asstt765/neural-cortex-mcp.git"
neural-cortex download-model
```

**From source (clone & install):**
```bash
git clone https://github.com/asstt765/neural-cortex-mcp.git
cd neural-cortex-mcp
pip install .
```

### 2. Verify Your Environment

```bash
neural-cortex doctor
```

### 3. Connect to Your AI Client

<details>
<summary><b>Claude Code (1-line CLI)</b></summary>

```bash
claude mcp add neural-cortex -- neural-cortex-mcp
```
See [examples/claude_code_setup.md](examples/claude_code_setup.md) for recommended `CLAUDE.md` memory prompts.

</details>

<details>
<summary><b>Claude Desktop (<code>claude_desktop_config.json</code>)</b></summary>

```json
{
  "mcpServers": {
    "neural-cortex": {
      "command": "neural-cortex-mcp",
      "env": {
        "NEURAL_CORTEX_HOME": "~/.neural-cortex"
      }
    }
  }
}
```
Copy-ready file: [examples/claude_desktop_config.json](examples/claude_desktop_config.json).  
*Tip: Run `neural-cortex doctor` to print the exact absolute Python command path if Claude Desktop does not inherit your shell `PATH`.*

</details>

<details>
<summary><b>Cursor / Windsurf / Antigravity (<code>mcp.json</code>)</b></summary>

```json
{
  "mcpServers": {
    "neural-cortex": {
      "command": "python",
      "args": ["-m", "neural_cortex.mcp_server"]
    }
  }
}
```
Copy-ready file: [examples/cursor_mcp.json](examples/cursor_mcp.json).

</details>

---

## MCP Tools & Resources Reference

### Tools (`tools/list`)

| Tool | Read-Only | Purpose |
| :--- | :---: | :--- |
| `neural_recall` | Yes | Hybrid search across memories & graph hubs (`query`, `project`, `workspace_path`, `top_k`, `cross_project`) |
| `neural_remember` | No | Persist a fact, decision, bugfix, rule, architecture note, or TODO with automatic secret redaction |
| `neural_connect` | No | Create or Hebbian-strengthen a weighted edge (`source` --`relation`--> `target`) |
| `neural_forget` | No | Soft-archive stale memories by exact `memory_id` or `match_text` |
| `neural_index_path` | No | Incrementally index `README.md`, `CLAUDE.md`, `AGENTS.md`, and `ARCHITECTURE.md` in a directory |
| `neural_status` | Yes | Inspect DB health, vector readiness, node/edge/memory counts, and optional `reindex` |

### Resources (`resources/list`)

| URI | MIME Type | Description |
| :--- | :--- | :--- |
| `neural://status` | `application/json` | Live database health, vector readiness, and project memory counts |
| `neural://graph` | `application/json` | Full graph JSON containing project hubs, memory engrams, and synaptic edges |

---

## CLI Cookbook

```bash
# Store an architectural decision (importance >= 0.9 pins permanently without decay)
neural-cortex remember "Use Redis sliding-window rate limiter on /v1/auth" --project api-gateway --category decision --importance 0.9

# Link projects in the associative graph
neural-cortex connect api-gateway routes_to billing-engine --weight 1.3

# Search across all projects (or add --no-cross-project to isolate)
neural-cortex recall "authentication rate limiting"

# Index Markdown documentation in a local repository
neural-cortex index ./my-repo --project my-repo

# Check database health & vector readiness
neural-cortex status --json

# Pre-download & cache the offline multilingual ONNX model (requires [vectors] extra)
neural-cortex download-model

# Export and launch the interactive 3D brain visualizer
neural-cortex export-3d --output cortex_3d.html --open
```

---

## Interactive 3D Brain Visualizer

Generate a self-contained single-file HTML5 Canvas visualizer from your live memory graph — or test it immediately with synthetic engineering data:

```bash
python examples/generate_demo_brain.py --output demo_3d.html
```

- **Data-driven Fibonacci 3D layout** ranked by hub centrality and memory count
- **360° mouse-drag orbit**, scroll zoom, search highlighting, and click-to-inspect side drawer
- **Action-potential pulse waves** traveling along synaptic edges and semantic bridges
- **Multilingual support** (`dir="auto"`) rendering English, Arabic, and RTL/LTR snippets cleanly

---

## Automatic Secret Redaction & Privacy

Every write passes through [`redact_secrets()`](src/neural_cortex/sanitizer.py) before hitting SQLite or `knowledge_graph.jsonl`, scrubbing:
- Bearer tokens (`Bearer ...`)
- Provider keys (`sk-ant-*`, `sk-*`, `AIza*`, `ghp_*`, `github_pat_*`, `hf_*`, `r8_*`, `AKIA*`, `xoxb-*`, `sk_live_*`)
- PEM private key blocks (`-----BEGIN ... PRIVATE KEY-----`)
- Basic Auth URLs (`https://user:pass@host`)
- Key-value password/token pairs in JSON, `.env`, or shell commands

All storage stays strictly local on disk (`~/.neural-cortex` by default). Zero telemetry, zero external API calls.

---

## Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `NEURAL_CORTEX_HOME` | `~/.neural-cortex` | Base directory for SQLite DB, models, and lock file |
| `NEURAL_CORTEX_DB_PATH` | `$NEURAL_CORTEX_HOME/neural_cortex.db` | Custom SQLite database path |
| `NEURAL_CORTEX_KG_PATH` | `$NEURAL_CORTEX_HOME/knowledge_graph.jsonl` | Custom JSONL knowledge graph sync file |
| `NEURAL_CORTEX_MODELS_DIR` | `$NEURAL_CORTEX_HOME/models` | Cache directory for downloaded ONNX models |
| `NEURAL_CORTEX_MODEL` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | FastEmbed ONNX model ID |
| `NEURAL_CORTEX_WORKSPACES` | *(unset)* | Path-separated list of project roots for `status --reindex` |

---

## Roadmap & Contributing

- [x] Zero-dependency SQLite FTS5 + 2-hop Spreading Activation core (`v1.0.0`)
- [x] Optional offline multilingual ONNX embeddings (`[vectors]`)
- [x] MCP Tools (`6`) + MCP Resources (`neural://status`, `neural://graph`)
- [ ] Optional HTTP/SSE MCP transport alongside `stdio`
- [ ] PyPI automated trusted-publisher release workflow

Contributions are welcome! Read [CONTRIBUTING.md](CONTRIBUTING.md), [CLAUDE.md](CLAUDE.md), and [SECURITY.md](SECURITY.md) before submitting a PR.  
Released under the [MIT License](LICENSE).
