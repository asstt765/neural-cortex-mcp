# Neural Cortex Architecture

Neural Cortex MCP is designed around four engineering principles:
1. **Zero-dependency core**: Runs on Python 3.10+ standard library + SQLite FTS5 out of the box, with optional ONNX embeddings (`[vectors]`).
2. **Sub-200ms MCP readiness**: Cold-starts cleanly over stdio with zero upfront model-loading stalls.
3. **Graph-aware recall**: Combines lexical BM25, dense semantic similarity, and 2-hop spreading activation with generic-hub damping.
4. **Defense-in-depth privacy**: Redacts credentials before persistence and never transmits data off-machine.

---

## 1. Storage Schema & Multi-Process Concurrency

All persistent state lives in a single SQLite database (`neural_cortex.db`) configured for concurrent readers and writers (such as an active MCP server alongside CLI commands or background indexers):

- `PRAGMA journal_mode = WAL;`
- `PRAGMA busy_timeout = 8000;`
- `PRAGMA synchronous = NORMAL;`
- `PRAGMA foreign_keys = ON;`

Core tables:
- **`nodes`**: Graph hubs (`project`, `service`, `website`, `environment`, `tool`, `user`, `concept`) with normalized `workspace_path` and `base_importance`.
- **`edges`**: Directed weighted relationships (`source_id`, `target_id`, `relation`, `weight`, `activation_count`).
- **`memories`**: Deduplicated by SHA-256 `content_hash`, storing `importance`, `access_count`, soft-delete flag `archived`, and optional float32 ONNX `embedding` BLOBs.
- **`memories_fts`**: SQLite FTS5 virtual table (`tokenize='unicode61 remove_diacritics 2'`) kept synchronized via `INSERT`/`UPDATE`/`DELETE` triggers.
- **`sync_state`**: Stores `mtime_ns:size` watermarks for incremental Markdown and `knowledge_graph.jsonl` synchronization.

---

## 2. Hybrid Fusion Scoring

Every `recall()` query evaluates up to four signals per active memory:

1. **Dense Vector Cosine Similarity (`v_s`)**: Optional 384-dim L2-normalized ONNX embeddings (`paraphrase-multilingual-MiniLM-L12-v2` via `fastembed`), using windowed mean-pooling (`420` chars/window, `60`-char overlap, max `8` windows) for long entries. Noise-floored via $\max(0, \min(1, (\text{sim} - 0.15) / 0.70))$.
2. **Lexical FTS5 BM25 (`b_s`)**: Built by `build_safe_fts_query()`, which strips punctuation/operators (`OR`, `AND`, `NOT`, `*`, quotes, paths) and quotes each alphanumeric/Unicode token so malformed syntax can never raise `sqlite3.OperationalError`.
3. **2-Hop Graph Activation (`n_s`)**: Seeded from matching `workspace_path` prefixes, node names in the query, and top lexical/vector hits.
4. **Recency & Importance (`r_s`)**:
   - Memories with `importance >= 0.9` are permanently pinned (no temporal decay).
   - Otherwise: $r_s = 0.65 \cdot \text{importance} + 0.35 \cdot e^{-\text{age\_days} / 120}$.

Final fusion weights:
- **With Vectors**: $\text{score} = 0.50\,v_s + 0.22\,b_s + 0.18\,n_s + 0.10\,r_s$
- **Lexical + Graph Mode**: $\text{score} = 0.52\,b_s + 0.33\,n_s + 0.15\,r_s$

---

## 3. Spreading Activation & Generic-Hub Damping

In multi-project knowledge graphs, a single `user` entity often connects to every repository. Without damping, searching Project A would activate unrelated Project B in 2 hops through the `user` node.

Neural Cortex solves this in `_spread_activation()`:
- Hop 0 decay = `0.65`; Hop 1 decay = `0.48`.
- When traversing outward (`hop >= 1`) from any node with `entity_type == "user"`, propagation is multiplied by **`0.18`** (`type_damp`), keeping shared domain hubs (`service`, `website`, `project`) strong while preventing cross-talk through generic owner nodes.
- Repeated `connect()` calls apply **Hebbian strengthening** (`+0.05` weight up to `3.0`), and top `recall()` hits increment `access_count` and `last_accessed_at`.

---

## 4. MCP Stdio Isolation (`FD 1` Redirect)

Native C++/Rust runtimes (such as ONNX Runtime or HuggingFace tokenizers) occasionally emit warnings to stdout. Under the Model Context Protocol over `stdio`, any non-JSON line on stdout breaks the client transport.

At startup, `mcp_server.py`:
1. Duplicates OS file descriptor `1` (`rpc_fd = os.dup(sys.stdout.fileno())`).
2. Redirects OS file descriptor `1` to `stderr` (`os.dup2(sys.stderr.fileno(), sys.stdout.fileno())`).
3. Writes strict newline-delimited JSON-RPC 2.0 responses exclusively to `rpc_fd`.

This guarantees 100% clean JSON-RPC framing regardless of native library output.

---

## 5. Pre-Storage Secret Redaction

`sanitizer.redact_secrets()` runs synchronously before every database write, edge note, or JSONL sync, replacing:
- PEM private key blocks
- `Bearer <token>` headers
- Provider keys (`sk-ant-*`, `sk-*`, `AIza*`, `gh[pousr]_*`, `github_pat_*`, `hf_*`, `r8_*`, `m0-*`, `AKIA*`, `xox[baprs]-*`, `sk_live_*`/`rk_live_*`)
- HTTP Basic Auth credentials (`https://user:pass@host`)
- Key-value password/token assignments in `.env`, JSON, or shell snippets
