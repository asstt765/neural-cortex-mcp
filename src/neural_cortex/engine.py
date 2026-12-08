"""Hybrid Neural Cortex Engine: Multilingual Vectors + SQLite FTS5 BM25 + Spreading Activation Graph."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .embedder import EMBEDDING_DIM, get_model_name, is_model_cached, vectors_available
from .sanitizer import redact_secrets
from .schema import get_kg_jsonl_path, open_db, utc_now_iso

_WORD_RE = re.compile(r"[\w\u0600-\u06FF]{2,}", re.UNICODE)
_PATH_RE = re.compile(r"([A-Za-z]:\\[^\n\r\"',؛<>|]+|/(?:home|Users|var|opt|srv|workspace|repos)/[^\s\"',<>|]+)")


def normalize_path(p: str | None) -> str:
    """Normalize local filesystem paths or file:// URIs across Windows and POSIX."""
    if not p:
        return ""
    s = p.strip().strip('"').strip("'")
    if not s:
        return ""
    if s.lower().startswith("file:///"):
        from urllib.parse import unquote

        rest = unquote(s[8:])
        s = rest if len(rest) >= 2 and rest[1] == ":" else "/" + rest.lstrip("/")
    norm = os.path.normpath(s)
    if len(norm) >= 2 and norm[1] == ":":
        norm = norm[0].upper() + norm[1:]
    return norm


def _is_same_or_subpath(child: str, parent: str) -> bool:
    if not child or not parent:
        return False
    c_low = child.replace("\\", "/").rstrip("/").lower()
    p_low = parent.replace("\\", "/").rstrip("/").lower()
    return c_low == p_low or c_low.startswith(p_low + "/")


def compute_content_hash(project: str, content: str) -> str:
    """Compute stable SHA-256 deduplication hash for a project-scoped memory."""
    norm = re.sub(r"\s+", " ", f"{(project or '').strip().lower()}|{content.strip()}")
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def build_safe_fts_query(query: str, max_terms: int = 16) -> str:
    """Build a syntax-error-proof SQLite FTS5 query from arbitrary multilingual text."""
    tokens: list[str] = []
    seen: set[str] = set()
    for tok in _WORD_RE.findall(query or ""):
        low = tok.lower()
        if low not in seen:
            seen.add(low)
            safe = tok.replace('"', "")
            if safe:
                tokens.append(f'"{safe}"')
        if len(tokens) >= max_terms:
            break
    return " OR ".join(tokens)


def _recency_score(iso_ts: str | None, importance: float) -> float:
    """Combine memory importance [0..1] with gentle exponential recency decay."""
    imp = max(0.0, min(1.0, float(importance or 0.7)))
    if imp >= 0.9:
        # Pinned / permanent architectural knowledge does not decay
        return imp
    if not iso_ts:
        return imp * 0.7
    try:
        dt = datetime.fromisoformat(iso_ts.replace("Z", "+00:00"))
        age_days = max(0.0, (datetime.now(timezone.utc) - dt).total_seconds() / 86400.0)
        decay = math.exp(-age_days / 120.0)
        return 0.65 * imp + 0.35 * decay
    except Exception:
        return imp * 0.75


class NeuralCortexEngine:
    """Hybrid local-first memory engine combining vectors, FTS5 BM25, and spreading activation."""

    def __init__(
        self,
        db_path: Path | str | None = None,
        kg_jsonl_path: Path | str | None = None,
    ) -> None:
        self.db_path = Path(db_path).expanduser() if db_path else None
        self.kg_jsonl_path = (
            Path(kg_jsonl_path).expanduser() if kg_jsonl_path else get_kg_jsonl_path()
        )

    def _conn(self) -> sqlite3.Connection:
        return open_db(self.db_path)

    # ------------------------------------------------------------------
    # Graph Nodes & Synaptic Edges
    # ------------------------------------------------------------------
    def upsert_node(
        self,
        conn: sqlite3.Connection,
        name: str,
        entity_type: str = "concept",
        summary: str = "",
        workspace_path: str = "",
        base_importance: float = 0.75,
    ) -> int:
        clean_name = redact_secrets(name).strip()
        if not clean_name:
            raise ValueError("Node name cannot be empty.")
        clean_summary = redact_secrets(summary) if summary else ""
        norm_ws = normalize_path(workspace_path)
        now = utc_now_iso()

        row = conn.execute(
            "SELECT id, entity_type, summary, workspace_path, base_importance FROM nodes WHERE name = ?",
            (clean_name,),
        ).fetchone()

        if row is None:
            cur = conn.execute(
                """
                INSERT INTO nodes (name, entity_type, summary, workspace_path, base_importance, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (clean_name, entity_type or "concept", clean_summary, norm_ws, base_importance, now, now),
            )
            return int(cur.lastrowid)

        node_id = int(row["id"])
        new_type = entity_type if (entity_type and entity_type != "concept") else row["entity_type"]
        new_summary = clean_summary if clean_summary else row["summary"]
        new_ws = norm_ws if norm_ws else row["workspace_path"]
        new_imp = max(float(row["base_importance"]), float(base_importance))
        conn.execute(
            """
            UPDATE nodes
            SET entity_type = ?, summary = ?, workspace_path = ?, base_importance = ?, updated_at = ?
            WHERE id = ?
            """,
            (new_type, new_summary, new_ws, new_imp, now, node_id),
        )
        return node_id

    def connect(
        self,
        source: str,
        relation: str,
        target: str,
        weight: float = 1.0,
        notes: str = "",
        source_type: str = "concept",
        target_type: str = "concept",
        sync_kg: bool = True,
    ) -> dict[str, Any]:
        """Create or Hebbian-strengthen a weighted edge between two entities."""
        rel = re.sub(r"\s+", "_", redact_secrets(relation).strip()) or "related_to"
        clean_notes = redact_secrets(notes) if notes else ""
        now = utc_now_iso()
        w = max(0.1, min(3.0, float(weight)))

        conn = self._conn()
        try:
            conn.execute("BEGIN IMMEDIATE")
            src_id = self.upsert_node(conn, source, entity_type=source_type)
            tgt_id = self.upsert_node(conn, target, entity_type=target_type)
            existing = conn.execute(
                "SELECT id, weight, activation_count, notes FROM edges WHERE source_id = ? AND relation = ? AND target_id = ?",
                (src_id, rel, tgt_id),
            ).fetchone()
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO edges (source_id, target_id, relation, weight, notes, activation_count, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, 1, ?, ?)
                    """,
                    (src_id, tgt_id, rel, w, clean_notes, now, now),
                )
                final_weight = w
            else:
                # Hebbian synaptic strengthening
                final_weight = min(3.0, max(float(existing["weight"]), w) + 0.05)
                merged_notes = clean_notes or existing["notes"]
                conn.execute(
                    """
                    UPDATE edges
                    SET weight = ?, notes = ?, activation_count = activation_count + 1, updated_at = ?
                    WHERE id = ?
                    """,
                    (final_weight, merged_notes, now, int(existing["id"])),
                )
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

        if sync_kg:
            self._append_relation_to_kg_jsonl(source.strip(), rel, target.strip())

        return {
            "source": source.strip(),
            "relation": rel,
            "target": target.strip(),
            "weight": round(final_weight, 3),
        }

    # ------------------------------------------------------------------
    # Memory Write / Forget
    # ------------------------------------------------------------------
    def remember(
        self,
        content: str,
        project: str = "",
        category: str = "fact",
        entity_name: str = "",
        entity_type: str = "project",
        source_uri: str = "manual",
        tags: list[str] | str = "",
        importance: float = 0.8,
        workspace_path: str = "",
        compute_embedding: bool = True,
        allow_model_download: bool = False,
        sync_kg: bool = True,
    ) -> dict[str, Any]:
        """Redact secrets, embed if available, and persist a memory into SQLite + optional KG JSONL."""
        clean_content = redact_secrets(content)
        if not clean_content:
            raise ValueError("Memory content cannot be empty.")

        clean_project = redact_secrets(project).strip() if project else ""
        clean_cat = (category or "fact").strip().lower()
        tag_str = " ".join(tags) if isinstance(tags, list) else str(tags or "")
        tag_str = redact_secrets(tag_str).strip()
        imp = max(0.1, min(1.0, float(importance)))
        chash = compute_content_hash(clean_project, clean_content)
        now = utc_now_iso()

        vec_blob = None
        vec_dim = 0
        vec_model = ""
        if compute_embedding:
            from .embedder import embed_text, pack_vector

            vec = embed_text(
                f"{clean_project}: {clean_content}" if clean_project else clean_content,
                allow_download=allow_model_download,
            )
            if vec is not None:
                vec_blob = pack_vector(vec)
                vec_dim = len(vec)
                vec_model = get_model_name()

        target_node_name = (entity_name or clean_project).strip()
        conn = self._conn()
        try:
            conn.execute("BEGIN IMMEDIATE")
            node_id = None
            if target_node_name:
                inferred_ws = workspace_path
                if not inferred_ws:
                    m = _PATH_RE.search(clean_content)
                    if m:
                        inferred_ws = m.group(1)
                node_id = self.upsert_node(
                    conn,
                    target_node_name,
                    entity_type=entity_type or ("project" if clean_project else "concept"),
                    workspace_path=inferred_ws,
                    base_importance=imp,
                )

            existing = conn.execute(
                "SELECT id, embedding FROM memories WHERE content_hash = ?",
                (chash,),
            ).fetchone()

            if existing is None:
                cur = conn.execute(
                    """
                    INSERT INTO memories (
                        content_hash, content, category, project, node_id, source_uri,
                        tags, importance, access_count, archived,
                        embedding, embedding_dim, embedding_model, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, 0, ?, ?, ?, ?, ?)
                    """,
                    (
                        chash,
                        clean_content,
                        clean_cat,
                        clean_project,
                        node_id,
                        source_uri,
                        tag_str,
                        imp,
                        vec_blob,
                        vec_dim,
                        vec_model,
                        now,
                        now,
                    ),
                )
                mem_id = int(cur.lastrowid)
                status = "created"
            else:
                mem_id = int(existing["id"])
                if vec_blob is not None:
                    conn.execute(
                        """
                        UPDATE memories
                        SET archived = 0, category = ?, node_id = COALESCE(?, node_id),
                            tags = CASE WHEN ? != '' THEN ? ELSE tags END,
                            importance = MAX(importance, ?),
                            embedding = ?, embedding_dim = ?, embedding_model = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (clean_cat, node_id, tag_str, tag_str, imp, vec_blob, vec_dim, vec_model, now, mem_id),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE memories
                        SET archived = 0, category = ?, node_id = COALESCE(?, node_id),
                            importance = MAX(importance, ?), updated_at = ?
                        WHERE id = ?
                        """,
                        (clean_cat, node_id, imp, now, mem_id),
                    )
                status = "updated"
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

        if sync_kg and target_node_name and source_uri == "manual":
            self._append_observation_to_kg_jsonl(
                target_node_name,
                entity_type or "project",
                clean_content,
            )

        return {
            "id": mem_id,
            "status": status,
            "project": clean_project,
            "entity": target_node_name,
            "embedded": vec_blob is not None,
        }

    def remember_batch(
        self,
        items: list[dict[str, Any]],
        allow_model_download: bool = False,
    ) -> dict[str, int]:
        """High-speed batch ingestion with deduplication before ONNX batch embedding."""
        if not items:
            return {"inserted": 0, "updated": 0, "skipped": 0}

        conn = self._conn()
        prepared: list[dict[str, Any]] = []
        skipped = 0
        try:
            existing_rows = {
                r["content_hash"]: (int(r["id"]), r["embedding"] is not None, int(r["archived"]))
                for r in conn.execute("SELECT id, content_hash, embedding, archived FROM memories")
            }

            for raw in items:
                clean_content = redact_secrets(str(raw.get("content") or ""))
                if not clean_content or len(clean_content) < 5:
                    skipped += 1
                    continue
                clean_project = redact_secrets(str(raw.get("project") or "")).strip()
                chash = compute_content_hash(clean_project, clean_content)
                prev = existing_rows.get(chash)
                if prev is not None and prev[1] and prev[2] == 0:
                    skipped += 1
                    continue
                prepared.append(
                    {
                        "chash": chash,
                        "content": clean_content,
                        "project": clean_project,
                        "category": str(raw.get("category") or "fact").strip().lower(),
                        "entity_name": str(raw.get("entity_name") or clean_project).strip(),
                        "entity_type": str(raw.get("entity_type") or "project").strip(),
                        "source_uri": str(raw.get("source_uri") or "auto"),
                        "tags": redact_secrets(str(raw.get("tags") or "")).strip(),
                        "importance": max(0.1, min(1.0, float(raw.get("importance", 0.7)))),
                        "workspace_path": str(raw.get("workspace_path") or ""),
                        "prev_id": prev[0] if prev is not None else None,
                    }
                )

            if not prepared:
                return {"inserted": 0, "updated": 0, "skipped": skipped}

            from .embedder import embed_batch, pack_vector

            texts_to_embed = [
                f"{p['project']}: {p['content']}" if p["project"] else p["content"]
                for p in prepared
            ]
            vectors = embed_batch(texts_to_embed, allow_download=allow_model_download)
            model_name = get_model_name()

            now = utc_now_iso()
            inserted = 0
            updated = 0
            conn.execute("BEGIN IMMEDIATE")
            for p, vec in zip(prepared, vectors, strict=True):
                node_id = None
                if p["entity_name"]:
                    ws = p["workspace_path"]
                    if not ws:
                        m = _PATH_RE.search(p["content"])
                        if m:
                            ws = m.group(1)
                    node_id = self.upsert_node(
                        conn,
                        p["entity_name"],
                        entity_type=p["entity_type"],
                        workspace_path=ws,
                        base_importance=p["importance"],
                    )
                blob = pack_vector(vec) if vec is not None else None
                dim = len(vec) if vec is not None else 0
                mdl = model_name if blob is not None else ""

                if p["prev_id"] is None:
                    dup = conn.execute(
                        "SELECT id FROM memories WHERE content_hash = ?", (p["chash"],)
                    ).fetchone()
                    if dup is None:
                        conn.execute(
                            """
                            INSERT INTO memories (
                                content_hash, content, category, project, node_id, source_uri,
                                tags, importance, access_count, archived,
                                embedding, embedding_dim, embedding_model, created_at, updated_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, 0, ?, ?, ?, ?, ?)
                            """,
                            (
                                p["chash"],
                                p["content"],
                                p["category"],
                                p["project"],
                                node_id,
                                p["source_uri"],
                                p["tags"],
                                p["importance"],
                                blob,
                                dim,
                                mdl,
                                now,
                                now,
                            ),
                        )
                        inserted += 1
                    else:
                        skipped += 1
                else:
                    conn.execute(
                        """
                        UPDATE memories
                        SET archived = 0, embedding = COALESCE(?, embedding),
                            embedding_dim = CASE WHEN ? IS NOT NULL THEN ? ELSE embedding_dim END,
                            embedding_model = CASE WHEN ? != '' THEN ? ELSE embedding_model END,
                            node_id = COALESCE(?, node_id), updated_at = ?
                        WHERE id = ?
                        """,
                        (blob, blob, dim, mdl, mdl, node_id, now, p["prev_id"]),
                    )
                    updated += 1
            conn.execute("COMMIT")
            return {"inserted": inserted, "updated": updated, "skipped": skipped}
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def forget(self, memory_id: int | None = None, match_text: str = "") -> dict[str, Any]:
        """Archive memories softly by exact ID or substring match."""
        conn = self._conn()
        now = utc_now_iso()
        try:
            conn.execute("BEGIN IMMEDIATE")
            if memory_id is not None:
                cur = conn.execute(
                    "UPDATE memories SET archived = 1, updated_at = ? WHERE id = ? AND archived = 0",
                    (now, int(memory_id)),
                )
                count = cur.rowcount
            elif match_text.strip():
                cur = conn.execute(
                    "UPDATE memories SET archived = 1, updated_at = ? WHERE content LIKE ? AND archived = 0",
                    (now, f"%{match_text.strip()}%"),
                )
                count = cur.rowcount
            else:
                count = 0
            conn.execute("COMMIT")
            return {"archived_count": count}
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Associative Graph Spreading Activation
    # ------------------------------------------------------------------
    def _spread_activation(
        self,
        conn: sqlite3.Connection,
        seed_activations: dict[int, float],
        hops: int = 2,
    ) -> tuple[dict[int, float], list[dict[str, Any]]]:
        if not seed_activations:
            return {}, []

        node_types = {
            int(r["id"]): (r["name"], r["entity_type"])
            for r in conn.execute("SELECT id, name, entity_type FROM nodes")
        }
        edges = conn.execute(
            "SELECT source_id, target_id, relation, weight FROM edges"
        ).fetchall()

        adj: dict[int, list[tuple[int, str, float, str]]] = {}
        for e in edges:
            u, v, rel, w = int(e["source_id"]), int(e["target_id"]), e["relation"], float(e["weight"])
            adj.setdefault(u, []).append((v, rel, w, "->"))
            adj.setdefault(v, []).append((u, rel, w, "<-"))

        act = dict(seed_activations)
        traced_links: list[dict[str, Any]] = []
        seen_links: set[tuple[int, str, int]] = set()

        frontier = dict(seed_activations)
        for hop in range(hops):
            decay = 0.65 if hop == 0 else 0.48
            next_frontier: dict[int, float] = {}
            for u, u_score in frontier.items():
                if u_score < 0.12:
                    continue
                _, u_type = node_types.get(u, ("", "concept"))
                # Damp generic user hub on hop >= 1 so unrelated projects do not bleed together
                type_damp = 0.18 if (u_type == "user" and hop >= 1) else 1.0
                for v, rel, w, direction in adj.get(u, []):
                    eff_w = min(1.25, max(0.2, w / 1.2))
                    propagated = u_score * eff_w * decay * type_damp
                    if propagated > act.get(v, 0.0) and propagated >= 0.12:
                        act[v] = min(1.0, propagated)
                        next_frontier[v] = act[v]
                    key = (u, rel, v) if direction == "->" else (v, rel, u)
                    if propagated >= 0.18 and key not in seen_links:
                        seen_links.add(key)
                        src_name = node_types.get(key[0], ("?", ""))[0]
                        tgt_name = node_types.get(key[2], ("?", ""))[0]
                        traced_links.append(
                            {
                                "from": src_name,
                                "relation": rel,
                                "to": tgt_name,
                                "strength": round(propagated, 3),
                            }
                        )
            frontier = next_frontier
            if not frontier:
                break

        traced_links.sort(key=lambda x: x["strength"], reverse=True)
        return act, traced_links[:12]

    # ------------------------------------------------------------------
    # Hybrid Recall (Dense Vector + BM25 FTS5 + Spreading Activation)
    # ------------------------------------------------------------------
    def recall(
        self,
        query: str,
        project: str = "",
        workspace_path: str = "",
        top_k: int = 8,
        cross_project: bool = True,
        use_vectors: bool = True,
        sync_kg_first: bool = True,
    ) -> dict[str, Any]:
        """Run hybrid search across vectors, FTS5 BM25, and 2-hop graph spreading activation."""
        if sync_kg_first and use_vectors:
            with contextlib.suppress(Exception):
                self.sync_from_kg_jsonl(allow_model_download=False)

        clean_query = (query or "").strip()
        top_k = max(1, min(25, int(top_k)))
        norm_ws = normalize_path(workspace_path)

        conn = self._conn()
        try:
            seed_nodes: dict[int, float] = {}
            active_project_name = project.strip()

            if norm_ws:
                for r in conn.execute(
                    "SELECT id, name, workspace_path FROM nodes WHERE workspace_path != ''"
                ):
                    nws = normalize_path(r["workspace_path"])
                    if _is_same_or_subpath(norm_ws, nws):
                        seed_nodes[int(r["id"])] = 0.75
                        if not active_project_name:
                            active_project_name = r["name"]

            q_low = clean_query.lower()
            for r in conn.execute("SELECT id, name, entity_type FROM nodes"):
                nname = r["name"]
                short_name = re.sub(r"^project:\s*", "", nname, flags=re.IGNORECASE).strip().lower()
                if short_name and len(short_name) >= 3 and short_name in q_low:
                    seed_nodes[int(r["id"])] = max(seed_nodes.get(int(r["id"]), 0.0), 0.95)
                elif active_project_name and active_project_name.lower() in nname.lower():
                    seed_nodes[int(r["id"])] = max(seed_nodes.get(int(r["id"]), 0.0), 0.8)

            # Lexical FTS5 BM25 search
            bm25_scores: dict[int, float] = {}
            fts_q = build_safe_fts_query(clean_query)
            if fts_q:
                fts_rows = conn.execute(
                    """
                    SELECT m.id, m.node_id, -bm25(memories_fts, 1.0, 1.4, 0.8, 1.2) AS raw_bm25
                    FROM memories_fts
                    JOIN memories m ON m.id = memories_fts.rowid
                    WHERE memories_fts MATCH ? AND m.archived = 0
                    ORDER BY raw_bm25 DESC
                    LIMIT 60
                    """,
                    (fts_q,),
                ).fetchall()
                if fts_rows:
                    max_b = max(float(r["raw_bm25"]) for r in fts_rows) or 1.0
                    for idx, r in enumerate(fts_rows):
                        mid = int(r["id"])
                        bm25_scores[mid] = max(0.05, min(1.0, float(r["raw_bm25"]) / max(max_b, 1e-6)))
                        if idx < 5 and r["node_id"] is not None:
                            nid = int(r["node_id"])
                            seed_nodes[nid] = max(seed_nodes.get(nid, 0.0), 0.7 * bm25_scores[mid])

            all_rows = conn.execute(
                """
                SELECT m.id, m.content, m.category, m.project, m.node_id, m.source_uri,
                       m.tags, m.importance, m.access_count, m.embedding, m.embedding_dim,
                       m.updated_at, n.name AS node_name
                FROM memories m
                LEFT JOIN nodes n ON n.id = m.node_id
                WHERE m.archived = 0
                """
            ).fetchall()

            # Dense Vector Similarity (only when optional vector deps + cached model exist)
            vec_scores: dict[int, float] = {}
            q_vec = None
            if use_vectors and clean_query and vectors_available():
                from .embedder import embed_text, unpack_vector

                q_vec = embed_text(clean_query, allow_download=False)

            if q_vec is not None and all_rows:
                import numpy as np

                from .embedder import unpack_vector

                valid_ids: list[int] = []
                valid_nodes: list[int | None] = []
                mat_list: list[Any] = []
                for r in all_rows:
                    v = unpack_vector(r["embedding"], int(r["embedding_dim"] or 0))
                    if v is not None and len(v) == len(q_vec):
                        valid_ids.append(int(r["id"]))
                        valid_nodes.append(int(r["node_id"]) if r["node_id"] is not None else None)
                        mat_list.append(v)
                if mat_list:
                    mat = np.stack(mat_list, axis=0)
                    sims = mat @ q_vec
                    top_vec_idx = np.argsort(-sims)
                    for rank, idx_pos in enumerate(top_vec_idx):
                        sim_val = float(sims[idx_pos])
                        norm_sim = max(0.0, min(1.0, (sim_val - 0.15) / 0.70))
                        mid = valid_ids[idx_pos]
                        vec_scores[mid] = norm_sim
                        if rank < 5 and sim_val >= 0.42 and valid_nodes[idx_pos] is not None:
                            nid = int(valid_nodes[idx_pos])
                            seed_nodes[nid] = max(seed_nodes.get(nid, 0.0), min(0.95, sim_val))

            node_activations, active_synapses = self._spread_activation(conn, seed_nodes, hops=2)

            scored_memories: list[dict[str, Any]] = []
            has_vec = q_vec is not None and bool(vec_scores)

            for r in all_rows:
                mid = int(r["id"])
                m_proj = r["project"] or r["node_name"] or ""
                if (
                    not cross_project
                    and active_project_name
                    and active_project_name.lower() not in m_proj.lower()
                ):
                    continue

                v_s = vec_scores.get(mid, 0.0)
                b_s = bm25_scores.get(mid, 0.0)
                n_s = node_activations.get(int(r["node_id"]), 0.0) if r["node_id"] is not None else 0.0
                r_s = _recency_score(r["updated_at"], float(r["importance"] or 0.7))

                if has_vec:
                    total = 0.50 * v_s + 0.22 * b_s + 0.18 * n_s + 0.10 * r_s
                else:
                    total = 0.52 * b_s + 0.33 * n_s + 0.15 * r_s

                if clean_query and v_s < 0.05 and b_s == 0.0 and n_s < 0.20:
                    continue

                scored_memories.append(
                    {
                        "id": mid,
                        "score": round(total, 4),
                        "semantic_sim": round(v_s, 3),
                        "bm25": round(b_s, 3),
                        "graph_activation": round(n_s, 3),
                        "project": m_proj,
                        "category": r["category"],
                        "content": r["content"],
                        "source_uri": r["source_uri"],
                        "updated_at": r["updated_at"],
                    }
                )

            scored_memories.sort(key=lambda x: x["score"], reverse=True)
            top_hits = scored_memories[:top_k]

            if top_hits:
                now = utc_now_iso()
                hit_ids = [h["id"] for h in top_hits[:5]]
                placeholders = ",".join("?" for _ in hit_ids)
                try:
                    conn.execute("BEGIN IMMEDIATE")
                    conn.execute(
                        f"UPDATE memories SET access_count = access_count + 1, last_accessed_at = ? WHERE id IN ({placeholders})",
                        [now, *hit_ids],
                    )
                    conn.execute("COMMIT")
                except Exception:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")

            return {
                "query": clean_query,
                "active_project": active_project_name,
                "neural_vectors_active": has_vec,
                "results": top_hits,
                "activated_synapses": active_synapses,
            }
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Ultra-fast (<80ms) Startup Context Helper
    # ------------------------------------------------------------------
    def build_session_context(
        self,
        workspace_path: str,
        user_prompt: str = "",
        exclude_conversation_id: str = "",
        max_chars: int = 1800,
    ) -> str:
        """Build a compact cross-project briefing using SQLite WAL + Graph + FTS5 (no ONNX load)."""
        recall_data = self.recall(
            query=user_prompt or Path(normalize_path(workspace_path)).name,
            workspace_path=workspace_path,
            top_k=10,
            cross_project=True,
            use_vectors=False,
            sync_kg_first=False,
        )
        raw_hits = recall_data.get("results") or []
        hits = [
            h
            for h in raw_hits
            if not (exclude_conversation_id and exclude_conversation_id in str(h.get("source_uri", "")))
        ][:6]
        synapses = recall_data.get("activated_synapses") or []
        active_proj = recall_data.get("active_project") or ""

        if not hits and not active_proj:
            return ""

        lines = ["<NEURAL_CORTEX_CONTEXT>"]
        if active_proj:
            lines.append(f"Active Project Node: {active_proj}")
        if synapses:
            rel_strs = [f"{s['from']} --[{s['relation']}]--> {s['to']}" for s in synapses[:5]]
            lines.append("Connected Project Graph: " + " | ".join(rel_strs))
        if hits:
            lines.append("Relevant Cross-Project Memories:")
            for h in hits:
                proj_tag = f"[{h['project']}] " if h.get("project") else ""
                snippet = re.sub(r"\s+", " ", h["content"]).strip()
                if len(snippet) > 280:
                    snippet = snippet[:277] + "..."
                lines.append(f"- {proj_tag}({h['category']}) {snippet}")
        lines.append(
            "Tip: Use `neural_cortex` MCP `neural_recall` for deep semantic search across all projects, and `neural_remember` to persist new decisions/fixes."
        )
        lines.append("</NEURAL_CORTEX_CONTEXT>")
        text = "\n".join(lines)
        return text[:max_chars]

    # ------------------------------------------------------------------
    # Bidirectional knowledge_graph.jsonl Sync
    # ------------------------------------------------------------------
    def sync_from_kg_jsonl(self, allow_model_download: bool = False) -> dict[str, int]:
        """Incrementally import entities, observations, and relations from knowledge_graph.jsonl."""
        if not self.kg_jsonl_path.exists():
            return {"entities": 0, "relations": 0, "memories": 0}

        st = self.kg_jsonl_path.stat()
        watermark = f"{st.st_mtime_ns}:{st.st_size}"

        conn = self._conn()
        try:
            row = conn.execute(
                "SELECT watermark FROM sync_state WHERE source_key = 'kg_jsonl'"
            ).fetchone()
            if row is not None and row["watermark"] == watermark:
                return {"entities": 0, "relations": 0, "memories": 0}
        finally:
            conn.close()

        entities: list[dict[str, Any]] = []
        relations: list[dict[str, Any]] = []
        for raw_line in self.kg_jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines():
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            try:
                obj = json.loads(raw_line)
            except json.JSONDecodeError:
                continue
            if obj.get("type") == "entity" and obj.get("name"):
                entities.append(obj)
            elif obj.get("type") == "relation" and obj.get("from") and obj.get("to"):
                relations.append(obj)

        batch_memories: list[dict[str, Any]] = []
        conn = self._conn()
        try:
            conn.execute("BEGIN IMMEDIATE")
            for ent in entities:
                ename = str(ent["name"]).strip()
                etype = str(ent.get("entityType") or "concept").strip()
                obs_list = ent.get("observations") or []
                ws = ""
                for ob in obs_list:
                    m = _PATH_RE.search(str(ob))
                    if m:
                        ws = m.group(1)
                        break
                self.upsert_node(
                    conn,
                    ename,
                    entity_type=etype,
                    summary=str(obs_list[0])[:300] if obs_list else "",
                    workspace_path=ws,
                    base_importance=0.9,
                )
                for ob in obs_list:
                    ob_str = str(ob).strip()
                    if ob_str:
                        batch_memories.append(
                            {
                                "content": ob_str,
                                "project": ename,
                                "entity_name": ename,
                                "entity_type": etype,
                                "category": "todo" if "TODO" in ob_str else "observation",
                                "source_uri": f"kg:{ename}",
                                "importance": 0.9,
                                "workspace_path": ws,
                            }
                        )
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

        for rel in relations:
            self.connect(
                str(rel["from"]),
                str(rel.get("relationType") or "related_to"),
                str(rel["to"]),
                weight=1.1,
                sync_kg=False,
            )

        mem_res = self.remember_batch(batch_memories, allow_model_download=allow_model_download)

        conn = self._conn()
        try:
            conn.execute(
                """
                INSERT INTO sync_state (source_key, watermark, updated_at)
                VALUES ('kg_jsonl', ?, ?)
                ON CONFLICT(source_key) DO UPDATE SET watermark = excluded.watermark, updated_at = excluded.updated_at
                """,
                (watermark, utc_now_iso()),
            )
        finally:
            conn.close()

        return {
            "entities": len(entities),
            "relations": len(relations),
            "memories": mem_res["inserted"] + mem_res["updated"],
        }

    def _append_observation_to_kg_jsonl(self, entity_name: str, entity_type: str, observation: str) -> None:
        try:
            self.kg_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            lines = (
                self.kg_jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines()
                if self.kg_jsonl_path.exists()
                else []
            )
            objs: list[dict[str, Any]] = []
            found = False
            for ln in lines:
                if not ln.strip():
                    continue
                try:
                    o = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                if o.get("type") == "entity" and str(o.get("name", "")).lower() == entity_name.lower():
                    obs = o.setdefault("observations", [])
                    if observation not in obs:
                        obs.append(observation)
                    found = True
                objs.append(o)
            if not found:
                objs.insert(
                    0,
                    {
                        "type": "entity",
                        "name": entity_name,
                        "entityType": entity_type,
                        "observations": [observation],
                    },
                )
            self._atomic_write_kg(objs)
        except Exception:
            pass

    def _append_relation_to_kg_jsonl(self, src: str, rel: str, tgt: str) -> None:
        try:
            self.kg_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            lines = (
                self.kg_jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines()
                if self.kg_jsonl_path.exists()
                else []
            )
            objs: list[dict[str, Any]] = []
            exists = False
            for ln in lines:
                if not ln.strip():
                    continue
                try:
                    o = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                if (
                    o.get("type") == "relation"
                    and str(o.get("from", "")).lower() == src.lower()
                    and str(o.get("relationType", "")).lower() == rel.lower()
                    and str(o.get("to", "")).lower() == tgt.lower()
                ):
                    exists = True
                objs.append(o)
            if not exists:
                objs.append({"type": "relation", "from": src, "to": tgt, "relationType": rel})
                self._atomic_write_kg(objs)
        except Exception:
            pass

    def _atomic_write_kg(self, objs: list[dict[str, Any]]) -> None:
        tmp = self.kg_jsonl_path.with_suffix(f".tmp.{os.getpid()}")
        payload = "\n".join(json.dumps(o, ensure_ascii=False) for o in objs) + "\n"
        tmp.write_text(payload, encoding="utf-8")
        os.replace(str(tmp), str(self.kg_jsonl_path))

    # ------------------------------------------------------------------
    # Status & Diagnostics
    # ------------------------------------------------------------------
    def status(self) -> dict[str, Any]:
        """Return database health, node/synapse/memory counts, and vector readiness."""
        conn = self._conn()
        try:
            nodes_cnt = conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
            edges_cnt = conn.execute("SELECT COUNT(*) FROM edges").fetchone()[0]
            active_mem = conn.execute("SELECT COUNT(*) FROM memories WHERE archived = 0").fetchone()[0]
            embedded_mem = conn.execute(
                "SELECT COUNT(*) FROM memories WHERE archived = 0 AND embedding IS NOT NULL"
            ).fetchone()[0]
            archived_mem = conn.execute("SELECT COUNT(*) FROM memories WHERE archived = 1").fetchone()[0]
            by_cat = {
                r["category"]: r["cnt"]
                for r in conn.execute(
                    "SELECT category, COUNT(*) AS cnt FROM memories WHERE archived = 0 GROUP BY category"
                )
            }
            top_projects = [
                {"project": r["project"], "memories": r["cnt"]}
                for r in conn.execute(
                    """
                    SELECT project, COUNT(*) AS cnt
                    FROM memories
                    WHERE archived = 0 AND project != ''
                    GROUP BY project
                    ORDER BY cnt DESC
                    LIMIT 12
                    """
                )
            ]
            db_file = self.db_path or Path(conn.execute("PRAGMA database_list").fetchone()[2])
            size_kb = round(db_file.stat().st_size / 1024, 1) if db_file.exists() else 0.0
            return {
                "healthy": True,
                "db_path": str(db_file),
                "db_size_kb": size_kb,
                "embedding_model": get_model_name(),
                "embedding_dim": EMBEDDING_DIM,
                "vectors_package_installed": vectors_available(),
                "model_cached_offline": is_model_cached(),
                "nodes": nodes_cnt,
                "synaptic_edges": edges_cnt,
                "active_memories": active_mem,
                "embedded_memories": embedded_mem,
                "archived_memories": archived_mem,
                "by_category": by_cat,
                "top_projects": top_projects,
            }
        finally:
            conn.close()
