"""Incremental, lock-protected Markdown workspace indexer for Neural Cortex."""

from __future__ import annotations

import contextlib
import json
import os
import re
import sqlite3
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .engine import NeuralCortexEngine, normalize_path
from .sanitizer import redact_secrets
from .schema import get_lock_path, open_db, utc_now_iso

DEFAULT_DOC_NAMES: tuple[str, ...] = (
    "README.md",
    "CLAUDE.md",
    "AGENTS.md",
    "GEMINI.md",
    "ARCHITECTURE.md",
    "CONTRIBUTING.md",
)

IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "node_modules",
        "venv",
        ".venv",
        "__pycache__",
        "dist",
        "build",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
    }
)


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except OSError:
        return False


class SingleInstanceLock:
    """File-based advisory lock preventing concurrent incremental indexing runs."""

    def __init__(self, lock_path: Path | None = None, max_age_sec: int = 300) -> None:
        self.lock_path = lock_path or get_lock_path()
        self.max_age_sec = max_age_sec
        self.acquired = False

    def __enter__(self) -> bool:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        if self.lock_path.exists():
            try:
                data = json.loads(self.lock_path.read_text(encoding="utf-8"))
                old_pid = int(data.get("pid", 0))
                ts = float(data.get("ts", 0))
                if (time.time() - ts) < self.max_age_sec and _pid_alive(old_pid):
                    return False
            except Exception:
                pass
        try:
            self.lock_path.write_text(
                json.dumps({"pid": os.getpid(), "ts": time.time()}),
                encoding="utf-8",
            )
            self.acquired = True
            return True
        except Exception:
            return False

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        if self.acquired:
            with contextlib.suppress(Exception):
                self.lock_path.unlink(missing_ok=True)


def chunk_markdown_sections(text: str, doc_label: str, max_sections: int = 12) -> list[str]:
    """Split markdown by H1/H2/H3 sections into focused, secret-redacted chunks."""
    clean = redact_secrets(text)
    if not clean:
        return []
    parts = re.split(r"(?m)^(#{1,3}\s+.+)$", clean)
    chunks: list[str] = []
    cur_heading = "Overview"
    buf = ""

    def flush(h: str, b: str) -> None:
        body = re.sub(r"\n{3,}", "\n\n", b).strip()
        if len(body) < 35:
            return
        if len(body) > 1100:
            body = body[:1100] + " …"
        chunks.append(f"[{doc_label} > {h}] {body}")

    for part in parts:
        if re.match(r"^#{1,3}\s+", part.strip()):
            if buf.strip():
                flush(cur_heading, buf)
            cur_heading = re.sub(r"^#{1,3}\s+", "", part.strip())[:90]
            buf = ""
        else:
            buf += "\n" + part
        if len(chunks) >= max_sections:
            break

    if buf.strip() and len(chunks) < max_sections:
        flush(cur_heading, buf)
    return chunks


def _get_watermarks(conn: sqlite3.Connection) -> dict[str, str]:
    return {
        r["source_key"]: r["watermark"]
        for r in conn.execute("SELECT source_key, watermark FROM sync_state")
    }


def _set_watermarks(conn: sqlite3.Connection, updates: dict[str, str]) -> None:
    if not updates:
        return
    now = utc_now_iso()
    conn.execute("BEGIN IMMEDIATE")
    try:
        for k, v in updates.items():
            conn.execute(
                """
                INSERT INTO sync_state (source_key, watermark, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(source_key) DO UPDATE SET watermark = excluded.watermark, updated_at = excluded.updated_at
                """,
                (k, v, now),
            )
        conn.execute("COMMIT")
    except Exception:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise


def _iter_markdown_docs(
    root: Path,
    doc_names_lower: set[str],
    max_depth: int,
) -> list[Path]:
    found: list[Path] = []
    root_depth = len(root.parts)
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in sorted(dirnames) if d not in IGNORED_DIRS and not d.startswith(".")]
        cur_path = Path(dirpath)
        depth = len(cur_path.parts) - root_depth
        if depth > max_depth:
            dirnames[:] = []
            continue
        for fname in sorted(filenames):
            if fname.lower() in doc_names_lower:
                found.append(cur_path / fname)
        if depth == max_depth:
            dirnames[:] = []
    return found


def index_directory(
    engine: NeuralCortexEngine,
    root_dir: Path | str,
    project_name: str = "",
    doc_names: Sequence[str] = DEFAULT_DOC_NAMES,
    max_depth: int = 2,
    allow_model_download: bool = False,
) -> dict[str, Any]:
    """Incrementally index Markdown documentation files in a directory into Neural Cortex."""
    root = Path(normalize_path(str(root_dir))).expanduser()
    if not root.is_dir():
        return {"files_scanned": 0, "files_indexed": 0, "chunks_indexed": 0, "skipped_unchanged": 0}

    resolved_root = root.resolve()
    proj = project_name.strip() or f"Project: {resolved_root.name}"
    doc_names_lower = {d.lower() for d in doc_names}
    candidates = _iter_markdown_docs(resolved_root, doc_names_lower, max(0, int(max_depth)))

    conn = open_db(engine.db_path)
    try:
        watermarks = _get_watermarks(conn)
    finally:
        conn.close()

    items: list[dict[str, Any]] = []
    wm_updates: dict[str, str] = {}
    skipped_unchanged = 0
    files_indexed = 0

    for fpath in candidates:
        norm_f = str(fpath.resolve())
        st = fpath.stat()
        wm_key = f"doc:{norm_f.lower()}"
        wm_val = f"{st.st_mtime_ns}:{st.st_size}"
        if watermarks.get(wm_key) == wm_val:
            skipped_unchanged += 1
            continue

        try:
            txt = fpath.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue

        rel_label = str(fpath.resolve().relative_to(resolved_root))
        chunks = chunk_markdown_sections(txt, f"{proj} / {rel_label}", max_sections=12)
        for ch in chunks:
            items.append(
                {
                    "content": ch,
                    "project": proj,
                    "entity_name": proj,
                    "entity_type": "project",
                    "category": "rule" if fpath.name.upper() in {"AGENTS.MD", "CLAUDE.MD", "GEMINI.MD"} else "architecture",
                    "source_uri": f"file:{norm_f}",
                    "importance": 0.88,
                    "workspace_path": str(resolved_root),
                }
            )
        wm_updates[wm_key] = wm_val
        files_indexed += 1

    res = (
        engine.remember_batch(items, allow_model_download=allow_model_download)
        if items
        else {"inserted": 0, "updated": 0, "skipped": 0}
    )

    if wm_updates:
        conn = open_db(engine.db_path)
        try:
            _set_watermarks(conn, wm_updates)
        finally:
            conn.close()

    return {
        "project": proj,
        "root": str(resolved_root),
        "files_scanned": len(candidates),
        "files_indexed": files_indexed,
        "chunks_indexed": res["inserted"] + res["updated"],
        "skipped_unchanged": skipped_unchanged,
    }


def index_registered_workspaces(
    engine: NeuralCortexEngine | None = None,
    extra_paths: Sequence[str] | None = None,
    allow_model_download: bool = False,
) -> dict[str, Any]:
    """Sync knowledge_graph.jsonl and incrementally index all registered project workspaces."""
    eng = engine or NeuralCortexEngine()
    with SingleInstanceLock() as locked:
        if not locked:
            return {"skipped_locked": True}

        kg_stats = eng.sync_from_kg_jsonl(allow_model_download=allow_model_download)

        ws_entries: dict[str, str] = {}
        env_ws = os.environ.get("NEURAL_CORTEX_WORKSPACES", "").strip()
        if env_ws:
            for raw in env_ws.split(os.pathsep):
                norm = normalize_path(raw)
                if norm:
                    ws_entries[norm.lower()] = norm

        if extra_paths:
            for raw in extra_paths:
                norm = normalize_path(raw)
                if norm:
                    ws_entries[norm.lower()] = norm

        conn = open_db(eng.db_path)
        try:
            for r in conn.execute("SELECT name, workspace_path FROM nodes WHERE workspace_path != ''"):
                norm = normalize_path(r["workspace_path"])
                if norm and norm.lower() not in ws_entries:
                    ws_entries[norm.lower()] = norm
        finally:
            conn.close()

        total_files = 0
        total_chunks = 0
        indexed_roots: list[str] = []
        for ws_path in ws_entries.values():
            if Path(ws_path).is_dir():
                stats = index_directory(
                    eng,
                    ws_path,
                    allow_model_download=allow_model_download,
                )
                total_files += stats["files_indexed"]
                total_chunks += stats["chunks_indexed"]
                if stats["files_indexed"]:
                    indexed_roots.append(ws_path)

        return {
            "kg_synced": kg_stats,
            "workspaces_checked": len(ws_entries),
            "files_indexed": total_files,
            "chunks_indexed": total_chunks,
            "indexed_roots": indexed_roots,
        }
