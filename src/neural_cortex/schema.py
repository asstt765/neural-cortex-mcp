"""SQLite WAL schema and cross-platform path resolution for Neural Cortex."""

from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS nodes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE COLLATE NOCASE,
    entity_type TEXT NOT NULL DEFAULT 'concept',
    summary TEXT NOT NULL DEFAULT '',
    workspace_path TEXT NOT NULL DEFAULT '',
    activation_count INTEGER NOT NULL DEFAULT 0,
    base_importance REAL NOT NULL DEFAULT 0.7,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_nodes_type ON nodes(entity_type);
CREATE INDEX IF NOT EXISTS idx_nodes_workspace ON nodes(workspace_path);

CREATE TABLE IF NOT EXISTS edges (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id INTEGER NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
    target_id INTEGER NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
    relation TEXT NOT NULL COLLATE NOCASE,
    weight REAL NOT NULL DEFAULT 1.0,
    notes TEXT NOT NULL DEFAULT '',
    activation_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(source_id, relation, target_id)
);

CREATE INDEX IF NOT EXISTS idx_edges_source ON edges(source_id);
CREATE INDEX IF NOT EXISTS idx_edges_target ON edges(target_id);

CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    content_hash TEXT NOT NULL UNIQUE,
    content TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'fact',
    project TEXT NOT NULL DEFAULT '',
    node_id INTEGER REFERENCES nodes(id) ON DELETE SET NULL,
    source_uri TEXT NOT NULL DEFAULT '',
    tags TEXT NOT NULL DEFAULT '',
    importance REAL NOT NULL DEFAULT 0.7,
    access_count INTEGER NOT NULL DEFAULT 0,
    archived INTEGER NOT NULL DEFAULT 0,
    embedding BLOB,
    embedding_dim INTEGER NOT NULL DEFAULT 0,
    embedding_model TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    last_accessed_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_memories_project ON memories(project);
CREATE INDEX IF NOT EXISTS idx_memories_node ON memories(node_id);
CREATE INDEX IF NOT EXISTS idx_memories_archived ON memories(archived);
CREATE INDEX IF NOT EXISTS idx_memories_source ON memories(source_uri);

CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
    content,
    project,
    category,
    tags,
    content='memories',
    content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS trg_memories_ai AFTER INSERT ON memories BEGIN
    INSERT INTO memories_fts(rowid, content, project, category, tags)
    VALUES (new.id, new.content, new.project, new.category, new.tags);
END;

CREATE TRIGGER IF NOT EXISTS trg_memories_ad AFTER DELETE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, content, project, category, tags)
    VALUES ('delete', old.id, old.content, old.project, old.category, old.tags);
END;

CREATE TRIGGER IF NOT EXISTS trg_memories_au AFTER UPDATE OF content, project, category, tags ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, content, project, category, tags)
    VALUES ('delete', old.id, old.content, old.project, old.category, old.tags);
    INSERT INTO memories_fts(rowid, content, project, category, tags)
    VALUES (new.id, new.content, new.project, new.category, new.tags);
END;

CREATE TABLE IF NOT EXISTS sync_state (
    source_key TEXT PRIMARY KEY,
    watermark TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def get_memory_dir() -> Path:
    """Resolve the base directory for Neural Cortex state and caches."""
    custom = os.environ.get("NEURAL_CORTEX_HOME", "").strip()
    if custom:
        return Path(custom).expanduser()
    return Path.home() / ".neural-cortex"


def get_db_path() -> Path:
    """Resolve the SQLite database file path."""
    custom = os.environ.get("NEURAL_CORTEX_DB_PATH", "").strip()
    if custom:
        return Path(custom).expanduser()
    return get_memory_dir() / "neural_cortex.db"


def get_kg_jsonl_path() -> Path:
    """Resolve the bidirectional knowledge_graph.jsonl file path."""
    custom = os.environ.get("NEURAL_CORTEX_KG_PATH", "").strip()
    if custom:
        return Path(custom).expanduser()
    return get_memory_dir() / "knowledge_graph.jsonl"


def get_models_dir() -> Path:
    """Resolve the local ONNX embedding model cache directory."""
    custom = os.environ.get("NEURAL_CORTEX_MODELS_DIR", "").strip()
    if custom:
        return Path(custom).expanduser()
    return get_memory_dir() / "models"


def get_lock_path() -> Path:
    """Resolve the incremental indexer single-instance lock file path."""
    return get_memory_dir() / "indexer.lock"


def open_db(db_path: Path | str | None = None) -> sqlite3.Connection:
    """Open SQLite database configured for concurrent multi-process WAL safety."""
    target = Path(db_path).expanduser() if db_path else get_db_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), timeout=10.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 8000;")
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.executescript(SCHEMA_SQL)
    return conn
