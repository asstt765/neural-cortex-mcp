"""Generate a self-contained interactive 3D HTML visualizer for Neural Cortex."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from .embedder import EMBEDDING_DIM, unpack_vector
from .engine import NeuralCortexEngine
from .schema import open_db


def extract_brain_graph(engine: NeuralCortexEngine | None = None) -> dict[str, Any]:
    """Extract nodes, synaptic edges, memory engrams, and optional semantic bridges."""
    db_path = engine.db_path if engine else None
    conn = open_db(db_path)
    try:
        node_rows = conn.execute(
            "SELECT id, name, entity_type, summary, workspace_path, base_importance FROM nodes"
        ).fetchall()
        edge_rows = conn.execute(
            "SELECT source_id, target_id, relation, weight FROM edges"
        ).fetchall()
        mem_rows = conn.execute(
            """
            SELECT id, content, category, project, node_id, source_uri, importance,
                   access_count, embedding, embedding_dim, updated_at
            FROM memories
            WHERE archived = 0
            ORDER BY importance DESC, id DESC
            """
        ).fetchall()
    finally:
        conn.close()

    nodes_by_id: dict[int, dict[str, Any]] = {}
    name_to_id: dict[str, int] = {}
    degree_count: dict[int, int] = {}

    for e in edge_rows:
        u, v = int(e["source_id"]), int(e["target_id"])
        degree_count[u] = degree_count.get(u, 0) + 1
        degree_count[v] = degree_count.get(v, 0) + 1

    for r in node_rows:
        nid = int(r["id"])
        nodes_by_id[nid] = {
            "id": f"node_{nid}",
            "raw_id": nid,
            "name": r["name"],
            "kind": "hub",
            "entity_type": r["entity_type"],
            "summary": r["summary"] or "",
            "workspace_path": r["workspace_path"] or "",
            "importance": float(r["base_importance"] or 0.8),
            "memory_count": 0,
            "memories": [],
        }
        name_to_id[r["name"].lower()] = nid

    mem_nodes: list[dict[str, Any]] = []
    mem_vecs: list[tuple[int, Any, int | None]] = []

    for m in mem_rows:
        mid = int(m["id"])
        nid = int(m["node_id"]) if m["node_id"] is not None else None
        if nid is None and m["project"]:
            nid = name_to_id.get(str(m["project"]).lower())

        vec = unpack_vector(m["embedding"], int(m["embedding_dim"] or 0))
        if vec is not None:
            mem_vecs.append((mid, vec, nid))

        snippet = " ".join(str(m["content"]).split())
        if len(snippet) > 220:
            snippet = snippet[:217] + "..."

        if nid is not None and nid in nodes_by_id:
            nodes_by_id[nid]["memory_count"] += 1
            if len(nodes_by_id[nid]["memories"]) < 25:
                nodes_by_id[nid]["memories"].append(
                    {
                        "id": mid,
                        "category": m["category"],
                        "text": snippet,
                        "source": m["source_uri"],
                        "updated_at": (m["updated_at"] or "")[:10],
                    }
                )

        mem_nodes.append(
            {
                "id": f"mem_{mid}",
                "raw_id": mid,
                "name": snippet[:52] + ("…" if len(snippet) > 52 else ""),
                "full_text": snippet,
                "kind": "engram",
                "entity_type": m["category"],
                "project": m["project"] or "",
                "parent_node_id": f"node_{nid}" if nid in nodes_by_id else None,
                "importance": float(m["importance"] or 0.7),
                "source_uri": m["source_uri"] or "",
                "updated_at": (m["updated_at"] or "")[:10],
            }
        )

    # Data-driven 3D Fibonacci sphere layout ranked by (memory_count + graph degree)
    ranked_hubs = sorted(
        nodes_by_id.keys(),
        key=lambda nid: (nodes_by_id[nid]["memory_count"] + degree_count.get(nid, 0), nodes_by_id[nid]["importance"]),
        reverse=True,
    )
    hub_coords: dict[int, tuple[float, float, float]] = {}
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    outer_count = max(1, len(ranked_hubs) - 1)

    for rank, nid in enumerate(ranked_hubs):
        if rank == 0:
            hub_coords[nid] = (0.0, 0.0, 0.0)
        else:
            i = rank - 1
            y_norm = 1.0 - (2.0 * (i + 0.5) / outer_count)
            r_xy = math.sqrt(max(0.0, 1.0 - y_norm * y_norm))
            theta = golden_angle * i
            radius = 220.0 if nodes_by_id[nid]["entity_type"] == "project" else 275.0
            hub_coords[nid] = (
                round(radius * r_xy * math.cos(theta), 2),
                round(radius * y_norm * 0.85, 2),
                round(radius * r_xy * math.sin(theta), 2),
            )

    for nid, (hx, hy, hz) in hub_coords.items():
        nodes_by_id[nid]["x"] = hx
        nodes_by_id[nid]["y"] = hy
        nodes_by_id[nid]["z"] = hz

    # Position memory engrams around their parent hub
    vec_map = {mid: v for mid, v, _ in mem_vecs}
    for idx, mn in enumerate(mem_nodes):
        mid = mn["raw_id"]
        pid_str = mn["parent_node_id"]
        if pid_str and int(pid_str.split("_")[1]) in hub_coords:
            hx, hy, hz = hub_coords[int(pid_str.split("_")[1])]
            spread = 72.0
        else:
            hx, hy, hz = (0.0, 0.0, 0.0)
            spread = 300.0

        v = vec_map.get(mid)
        if v is not None and len(v) >= 12:
            dx = float(sum(float(x) for x in v[0:128:4]))
            dy = float(sum(float(x) for x in v[1:128:4]))
            dz = float(sum(float(x) for x in v[2:128:4]))
            norm = math.sqrt(dx * dx + dy * dy + dz * dz) or 1.0
            r_shell = spread * (0.45 + 0.55 * ((idx * 37 % 100) / 100.0))
            mn["x"] = round(hx + (dx / norm) * r_shell, 2)
            mn["y"] = round(hy + (dy / norm) * r_shell, 2)
            mn["z"] = round(hz + (dz / norm) * r_shell, 2)
        else:
            theta = idx * 2.39996
            phi = math.acos(1.0 - 2.0 * ((idx % 50) + 0.5) / 50.0)
            mn["x"] = round(hx + spread * math.sin(phi) * math.cos(theta), 2)
            mn["y"] = round(hy + spread * math.cos(phi), 2)
            mn["z"] = round(hz + spread * math.sin(phi) * math.sin(theta), 2)

    links: list[dict[str, Any]] = []
    for e in edge_rows:
        u, v = int(e["source_id"]), int(e["target_id"])
        if u in nodes_by_id and v in nodes_by_id:
            links.append(
                {
                    "source": f"node_{u}",
                    "target": f"node_{v}",
                    "relation": e["relation"],
                    "weight": float(e["weight"] or 1.0),
                    "kind": "synapse",
                }
            )

    for mn in mem_nodes:
        if mn["parent_node_id"]:
            links.append(
                {
                    "source": mn["parent_node_id"],
                    "target": mn["id"],
                    "relation": "engram",
                    "weight": 0.45,
                    "kind": "dendrite",
                }
            )

    # Cross-project semantic bridges when numpy + >= 6 embedded memories exist
    if len(mem_vecs) >= 6:
        try:
            import numpy as np

            ids = [x[0] for x in mem_vecs]
            nids = [x[2] for x in mem_vecs]
            dim0 = len(mem_vecs[0][1])
            if all(len(x[1]) == dim0 for x in mem_vecs):
                mat = np.stack([x[1] for x in mem_vecs], axis=0)
                sim_mat = mat @ mat.T
                n_mems = len(ids)
                bridges: list[tuple[float, int, int]] = []
                for i in range(n_mems):
                    for j in range(i + 1, n_mems):
                        if nids[i] != nids[j] and nids[i] is not None and nids[j] is not None:
                            s = float(sim_mat[i, j])
                            if s >= 0.65:
                                bridges.append((s, ids[i], ids[j]))
                bridges.sort(reverse=True)
                for s, id_a, id_b in bridges[:65]:
                    links.append(
                        {
                            "source": f"mem_{id_a}",
                            "target": f"mem_{id_b}",
                            "relation": f"semantic match ({int(s * 100)}%)",
                            "weight": round(s, 3),
                            "kind": "semantic_bridge",
                        }
                    )
        except Exception:
            pass

    by_cat: dict[str, int] = {}
    for mn in mem_nodes:
        c = mn["entity_type"]
        by_cat[c] = by_cat.get(c, 0) + 1

    return {
        "stats": {
            "total_hubs": len(nodes_by_id),
            "total_memories": len(mem_nodes),
            "explicit_synapses": len(edge_rows),
            "semantic_bridges": sum(1 for lk in links if lk["kind"] == "semantic_bridge"),
            "embedding_dim": EMBEDDING_DIM,
            "categories": by_cat,
        },
        "nodes": list(nodes_by_id.values()) + mem_nodes,
        "links": links,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en" dir="ltr">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Neural Cortex 3D — Associative Memory Graph</title>
<style>
  :root {
    --bg-deep: #05070f;
    --panel-bg: rgba(11, 16, 30, 0.86);
    --panel-border: rgba(99, 179, 237, 0.24);
    --cyan: #00f2fe;
    --blue: #4facfe;
    --purple: #b721ff;
    --gold: #f6d365;
    --emerald: #0ba360;
    --rose: #ff0844;
    --text-main: #f0f6fc;
    --text-dim: #8b949e;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    width: 100vw;
    height: 100vh;
    overflow: hidden;
    background: radial-gradient(circle at 50% 45%, #0c142c 0%, #05070f 75%);
    color: var(--text-main);
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    user-select: none;
  }
  #brainCanvas {
    position: fixed;
    inset: 0;
    width: 100vw;
    height: 100vh;
    cursor: grab;
    display: block;
  }
  #brainCanvas:active { cursor: grabbing; }
  .hud-header {
    position: fixed;
    inset-block-start: 14px;
    inset-inline-start: 16px;
    inset-inline-end: 16px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    pointer-events: none;
    z-index: 10;
    flex-wrap: nowrap;
  }
  .brand-card, .stats-bar, .controls-bar {
    pointer-events: auto;
    background: var(--panel-bg);
    backdrop-filter: blur(14px);
    border: 1px solid var(--panel-border);
    border-radius: 13px;
    padding: 8px 12px;
    box-shadow: 0 10px 32px rgba(0, 0, 0, 0.55), 0 0 20px rgba(0, 242, 254, 0.08);
    white-space: nowrap;
  }
  .brand-card { display: flex; align-items: center; gap: 10px; }
  .pulse-dot {
    width: 10px; height: 10px; border-radius: 50%; flex-shrink: 0;
    background: var(--cyan); box-shadow: 0 0 14px var(--cyan);
    animation: pulseGlow 2s infinite ease-in-out;
  }
  @keyframes pulseGlow {
    0%, 100% { transform: scale(1); opacity: 1; }
    50% { transform: scale(1.35); opacity: 0.65; }
  }
  .brand-title {
    font-size: 0.98rem; font-weight: 700;
    background: linear-gradient(90deg, #00f2fe, #b721ff);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  }
  .brand-sub { font-size: 0.72rem; color: var(--text-dim); }
  .stats-bar { display: flex; align-items: center; gap: 12px; }
  .stat-item { text-align: center; }
  .stat-val { font-size: 1.05rem; font-weight: 800; color: var(--cyan); display: inline-block; }
  .stat-lbl { display: block; font-size: 0.68rem; color: var(--text-dim); }
  .controls-bar { display: flex; align-items: center; gap: 6px; flex-wrap: nowrap; }
  .search-input {
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.16);
    color: #fff; border-radius: 8px; padding: 6px 10px;
    font-size: 0.8rem; width: 155px; outline: none;
  }
  .search-input:focus { border-color: var(--cyan); box-shadow: 0 0 10px rgba(0, 242, 254, 0.3); }
  .btn {
    background: linear-gradient(135deg, rgba(0, 242, 254, 0.18), rgba(183, 33, 255, 0.22));
    border: 1px solid rgba(0, 242, 254, 0.38); color: #fff;
    border-radius: 8px; padding: 6px 9px; font-size: 0.76rem; font-weight: 600;
    cursor: pointer; transition: all 0.2s;
  }
  .btn:hover { transform: translateY(-1px); background: linear-gradient(135deg, rgba(0, 242, 254, 0.35), rgba(183, 33, 255, 0.4)); }
  .btn.active { background: linear-gradient(135deg, #00f2fe, #4facfe); color: #040814; }
  .side-panel {
    position: fixed; inset-block-start: 82px; inset-block-end: 20px; inset-inline-start: 16px;
    width: 332px; max-width: calc(100vw - 32px);
    background: var(--panel-bg); backdrop-filter: blur(16px);
    border: 1px solid var(--panel-border); border-radius: 16px;
    padding: 16px; display: flex; flex-direction: column; gap: 12px;
    z-index: 10; box-shadow: 0 12px 40px rgba(0, 0, 0, 0.65); overflow: hidden;
  }
  @media (max-width: 1150px) {
    .hud-header { flex-wrap: wrap; }
    .side-panel { inset-block-start: 138px; }
  }
  .panel-title {
    font-size: 1rem; font-weight: 700; color: var(--cyan);
    border-block-end: 1px solid rgba(255, 255, 255, 0.1);
    padding-block-end: 8px; display: flex; justify-content: space-between; align-items: center; gap: 8px;
  }
  .badge {
    font-size: 0.72rem; padding: 2px 8px; border-radius: 99px;
    background: rgba(0, 242, 254, 0.16); border: 1px solid rgba(0, 242, 254, 0.4); color: var(--cyan);
  }
  .node-meta { font-size: 0.82rem; color: var(--text-dim); line-height: 1.5; }
  .memory-list { flex: 1; overflow-y: auto; display: flex; flex-direction: column; gap: 8px; padding-inline-end: 4px; }
  .memory-list::-webkit-scrollbar { width: 5px; }
  .memory-list::-webkit-scrollbar-thumb { background: rgba(0, 242, 254, 0.3); border-radius: 4px; }
  .mem-card {
    background: rgba(255, 255, 255, 0.04); border-inline-start: 3px solid var(--cyan);
    border-radius: 8px; padding: 9px 11px; font-size: 0.81rem; line-height: 1.55; cursor: pointer;
  }
  .mem-card:hover { background: rgba(0, 242, 254, 0.1); }
  .mem-cat {
    font-size: 0.68rem; color: var(--gold); font-weight: 700; text-transform: uppercase;
    margin-block-end: 3px; display: flex; justify-content: space-between;
  }
  .legend-box {
    position: fixed; inset-block-end: 20px; inset-inline-end: 16px;
    background: var(--panel-bg); backdrop-filter: blur(12px);
    border: 1px solid var(--panel-border); border-radius: 14px;
    padding: 12px 16px; z-index: 10; font-size: 0.78rem;
    display: flex; flex-direction: column; gap: 6px;
  }
  .legend-row { display: flex; align-items: center; gap: 8px; }
  .dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
</style>
</head>
<body>
<canvas id="brainCanvas"></canvas>

<header class="hud-header">
  <div class="brand-card">
    <span class="pulse-dot"></span>
    <div>
      <div class="brand-title">Neural Cortex 3D</div>
      <div class="brand-sub">Local Associative Memory &amp; Semantic Graph</div>
    </div>
  </div>
  <div class="stats-bar">
    <div class="stat-item"><span class="stat-val" id="stHubs">0</span><span class="stat-lbl">Graph Hubs</span></div>
    <div class="stat-item"><span class="stat-val" id="stMems">0</span><span class="stat-lbl">Memory Engrams</span></div>
    <div class="stat-item"><span class="stat-val" id="stSynapses">0</span><span class="stat-lbl">Synaptic Edges</span></div>
    <div class="stat-item"><span class="stat-val" id="stBridges">0</span><span class="stat-lbl">Semantic Bridges</span></div>
  </div>
  <div class="controls-bar">
    <input type="text" id="searchInput" class="search-input" placeholder="Search nodes &amp; memories..." />
    <button class="btn" id="btnPulse">Spreading Wave</button>
    <button class="btn active" id="btnRotate">Auto Orbit</button>
    <button class="btn active" id="btnToggleEngrams">Engrams</button>
    <button class="btn" id="btnReset">Reset View</button>
  </div>
</header>

<aside class="side-panel" id="inspectorPanel">
  <div class="panel-title">
    <span id="inspName" dir="auto">Neural Cortex</span>
    <span class="badge" id="inspType">graph</span>
  </div>
  <div class="node-meta" id="inspMeta" dir="auto">
    Click any hub or memory engram in 3D space to inspect connected memories and synaptic pathways, or type in the search bar to highlight matching concepts.
  </div>
  <div class="memory-list" id="inspMemories"></div>
</aside>

<div class="legend-box">
  <div style="font-weight:700;color:#fff;margin-bottom:2px;">Graph Legend</div>
  <div class="legend-row"><span class="dot" style="background:#f6d365"></span> Primary Entities (Services / Websites / Users)</div>
  <div class="legend-row"><span class="dot" style="background:#00f2fe"></span> Project Hubs</div>
  <div class="legend-row"><span class="dot" style="background:#b721ff"></span> Environments &amp; Tools</div>
  <div class="legend-row"><span class="dot" style="background:#0ba360"></span> Memory Engrams</div>
  <div class="legend-row"><span class="dot" style="background:#ff0844"></span> Cross-Project Semantic Bridges</div>
</div>

<script>
const BRAIN_DATA = __BRAIN_JSON_PAYLOAD__;
const canvas = document.getElementById('brainCanvas');
const ctx = canvas.getContext('2d');

let width = window.innerWidth;
let height = window.innerHeight;
function resize() {
  width = window.innerWidth;
  height = window.innerHeight;
  canvas.width = width * window.devicePixelRatio;
  canvas.height = height * window.devicePixelRatio;
  ctx.setTransform(window.devicePixelRatio, 0, 0, window.devicePixelRatio, 0, 0);
}
resize();
window.addEventListener('resize', resize);

document.getElementById('stHubs').textContent = BRAIN_DATA.stats.total_hubs;
document.getElementById('stMems').textContent = BRAIN_DATA.stats.total_memories;
document.getElementById('stSynapses').textContent = BRAIN_DATA.stats.explicit_synapses;
document.getElementById('stBridges').textContent = BRAIN_DATA.stats.semantic_bridges;

const nodeMap = new Map();
BRAIN_DATA.nodes.forEach(n => { n.activation = 0; nodeMap.set(n.id, n); });
const resolvedLinks = BRAIN_DATA.links
  .map(l => ({ ...l, s: nodeMap.get(l.source), t: nodeMap.get(l.target) }))
  .filter(l => l.s && l.t);

const pulses = [];
function spawnPulse(link, boost = 1) {
  pulses.push({
    link,
    t: Math.random(),
    speed: (0.006 + Math.random() * 0.01) * boost,
    color: link.kind === 'semantic_bridge' ? '#ff3366' : (link.kind === 'synapse' ? '#00f2fe' : '#38ef7d'),
    size: link.kind === 'synapse' ? 3.2 : 2.0,
  });
}
resolvedLinks.forEach(l => {
  if (l.kind === 'synapse' || l.kind === 'semantic_bridge') spawnPulse(l, 0.8);
});

let rotY = 0.4, rotX = 0.22, camDist = 660, targetCamDist = 660;
let panX = 120, panY = 10;
let autoRotate = true, showEngrams = true;
let selectedNode = null, hoveredNode = null, searchFilter = '';

function nodeColor(n) {
  if (n.kind === 'hub') {
    if (n.entity_type === 'website' || n.entity_type === 'user' || n.entity_type === 'service') return '#f6d365';
    if (n.entity_type === 'environment' || n.entity_type === 'tool') return '#b721ff';
    return '#00f2fe';
  }
  const cat = n.entity_type;
  if (cat === 'decision' || cat === 'architecture') return '#4facfe';
  if (cat === 'bugfix') return '#ff6b6b';
  if (cat === 'rule') return '#f6d365';
  return '#0ba360';
}

function escapeHtml(s) {
  return String(s || '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function inspectNode(n) {
  selectedNode = n;
  n.activation = 1.0;
  document.getElementById('inspName').textContent = n.name;
  document.getElementById('inspType').textContent = n.entity_type;
  const list = document.getElementById('inspMemories');
  list.innerHTML = '';

  if (n.kind === 'hub') {
    document.getElementById('inspMeta').innerHTML =
      `Memories: <b>${n.memory_count}</b>` +
      (n.workspace_path ? `<br/>Workspace: <code>${escapeHtml(n.workspace_path)}</code>` : '') +
      (n.summary ? `<br/>${escapeHtml(n.summary)}` : '');
    (n.memories || []).forEach(m => {
      const card = document.createElement('div');
      card.className = 'mem-card';
      card.innerHTML = `<div class="mem-cat"><span>${escapeHtml(m.category)}</span><span>${escapeHtml(m.updated_at)}</span></div><div dir="auto">${escapeHtml(m.text)}</div>`;
      list.appendChild(card);
    });
  } else {
    document.getElementById('inspMeta').innerHTML =
      `Project: <b>${escapeHtml(n.project || 'General')}</b><br/>Source: <code>${escapeHtml(n.source_uri)}</code>`;
    const card = document.createElement('div');
    card.className = 'mem-card';
    card.innerHTML = `<div class="mem-cat"><span>${escapeHtml(n.entity_type)}</span><span>${escapeHtml(n.updated_at)}</span></div><div dir="auto">${escapeHtml(n.full_text)}</div>`;
    list.appendChild(card);
  }
  resolvedLinks.forEach(l => {
    if (l.s === n || l.t === n) {
      l.s.activation = Math.max(l.s.activation, 0.85);
      l.t.activation = Math.max(l.t.activation, 0.85);
      spawnPulse(l, 1.5);
    }
  });
}

let dragging = false, moved = false, lastX = 0, lastY = 0;
canvas.addEventListener('mousedown', e => { dragging = true; moved = false; lastX = e.clientX; lastY = e.clientY; });
window.addEventListener('mouseup', e => {
  if (dragging && !moved && hoveredNode) inspectNode(hoveredNode);
  dragging = false;
});
window.addEventListener('mousemove', e => {
  if (dragging) {
    const dx = e.clientX - lastX, dy = e.clientY - lastY;
    if (Math.abs(dx) + Math.abs(dy) > 3) moved = true;
    rotY += dx * 0.0055;
    rotX = Math.max(-1.35, Math.min(1.35, rotX + dy * 0.0055));
    lastX = e.clientX; lastY = e.clientY;
    return;
  }
  let best = null, bestDist = 22;
  for (const n of BRAIN_DATA.nodes) {
    if (!showEngrams && n.kind === 'engram') continue;
    if (n._scrZ === undefined || n._scrZ <= 20) continue;
    const d = Math.hypot(e.clientX - n._scrX, e.clientY - n._scrY);
    if (d < bestDist + (n._scrR || 4)) { best = n; bestDist = d; }
  }
  hoveredNode = best;
  canvas.style.cursor = best ? 'pointer' : 'grab';
});
canvas.addEventListener('wheel', e => {
  e.preventDefault();
  targetCamDist = Math.max(220, Math.min(1400, targetCamDist + e.deltaY * 0.45));
}, { passive: false });

document.getElementById('btnRotate').addEventListener('click', e => {
  autoRotate = !autoRotate;
  e.target.classList.toggle('active', autoRotate);
});
document.getElementById('btnToggleEngrams').addEventListener('click', e => {
  showEngrams = !showEngrams;
  e.target.classList.toggle('active', showEngrams);
});
document.getElementById('btnReset').addEventListener('click', () => {
  rotY = 0.4; rotX = 0.22; targetCamDist = 660; selectedNode = null;
});
document.getElementById('btnPulse').addEventListener('click', () => {
  BRAIN_DATA.nodes.forEach(n => { if (n.kind === 'hub') n.activation = 1.0; });
  resolvedLinks.forEach(l => spawnPulse(l, 1.8));
});
document.getElementById('searchInput').addEventListener('input', e => {
  searchFilter = e.target.value.trim().toLowerCase();
});

const ambientDots = Array.from({ length: 70 }, (_, i) => ({
  rx: ((i * 73 + 19) % 100) / 100,
  ry: ((i * 41 + 31) % 100) / 100,
  r: 0.7 + (i % 3) * 0.45,
  a: 0.08 + (i % 4) * 0.05,
}));

function render() {
  ctx.clearRect(0, 0, width, height);
  for (const d of ambientDots) {
    ctx.globalAlpha = d.a;
    ctx.fillStyle = '#93c5fd';
    ctx.beginPath();
    ctx.arc(d.rx * width, d.ry * height, d.r, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.globalAlpha = 1.0;

  if (autoRotate && !dragging) rotY += 0.002;
  camDist += (targetCamDist - camDist) * 0.1;

  const cosY = Math.cos(rotY), sinY = Math.sin(rotY);
  const cosX = Math.cos(rotX), sinX = Math.sin(rotX);
  const fov = 560;
  const cx = width * 0.5 + panX;
  const cy = height * 0.5 + panY;

  for (const n of BRAIN_DATA.nodes) {
    const x1 = n.x * cosY - n.z * sinY;
    const z1 = n.z * cosY + n.x * sinY;
    const y2 = n.y * cosX - z1 * sinX;
    const z2 = z1 * cosX + n.y * sinX + camDist;
    n._scrZ = z2;
    if (z2 > 20) {
      const scale = fov / z2;
      n._scrX = cx + x1 * scale;
      n._scrY = cy + y2 * scale;
      const baseR = n.kind === 'hub' ? Math.min(18, 7.5 + Math.sqrt(n.memory_count || 1) * 1.4) : 3.2;
      n._scrR = Math.max(1.4, baseR * scale);
      n._alpha = Math.max(0.12, Math.min(1.0, (1150 - z2) / 850));
    }
    if (n.activation > 0.01) n.activation *= 0.965;
  }

  for (const l of resolvedLinks) {
    if (!showEngrams && (l.s.kind === 'engram' || l.t.kind === 'engram')) continue;
    if (l.s._scrZ <= 20 || l.t._scrZ <= 20) continue;
    ctx.beginPath();
    ctx.moveTo(l.s._scrX, l.s._scrY);
    ctx.lineTo(l.t._scrX, l.t._scrY);
    const activeBoost = Math.max(l.s.activation, l.t.activation);
    if (l.kind === 'synapse') {
      ctx.strokeStyle = activeBoost > 0.2 ? `rgba(0,242,254,${0.45 + activeBoost * 0.45})` : 'rgba(79,172,254,0.28)';
      ctx.lineWidth = 1.4 + activeBoost * 1.8;
    } else if (l.kind === 'semantic_bridge') {
      ctx.strokeStyle = `rgba(255,40,100,${0.22 + activeBoost * 0.5})`;
      ctx.lineWidth = 1.0 + activeBoost * 1.2;
    } else {
      ctx.strokeStyle = `rgba(56,239,125,${0.09 + activeBoost * 0.25})`;
      ctx.lineWidth = 0.65;
    }
    ctx.stroke();
  }

  for (let i = pulses.length - 1; i >= 0; i--) {
    const p = pulses[i];
    p.t += p.speed;
    if (p.t >= 1) {
      if (p.link.kind === 'synapse' || p.link.kind === 'semantic_bridge') p.t = 0;
      else { pulses.splice(i, 1); continue; }
    }
    const s = p.link.s, t = p.link.t;
    if (!showEngrams && (s.kind === 'engram' || t.kind === 'engram')) continue;
    if (s._scrZ <= 20 || t._scrZ <= 20) continue;
    ctx.beginPath();
    ctx.arc(s._scrX + (t._scrX - s._scrX) * p.t, s._scrY + (t._scrY - s._scrY) * p.t, p.size, 0, Math.PI * 2);
    ctx.fillStyle = p.color;
    ctx.shadowColor = p.color;
    ctx.shadowBlur = 10;
    ctx.fill();
    ctx.shadowBlur = 0;
  }

  const sortedNodes = [...BRAIN_DATA.nodes].sort((a, b) => b._scrZ - a._scrZ);
  for (const n of sortedNodes) {
    if (!showEngrams && n.kind === 'engram') continue;
    if (n._scrZ <= 20) continue;
    const col = nodeColor(n);
    const isSel = n === selectedNode || n === hoveredNode;
    const isMatched = searchFilter && (`${n.name} ${n.full_text || ''} ${n.project || ''}`.toLowerCase().includes(searchFilter));
    const r = n._scrR * (isSel ? 1.35 : (isMatched ? 1.45 : 1.0));
    if (n.kind === 'hub' || isSel || isMatched || n.activation > 0.25) {
      const haloR = r * 2.8;
      const grad = ctx.createRadialGradient(n._scrX, n._scrY, r * 0.2, n._scrX, n._scrY, haloR);
      grad.addColorStop(0, col);
      grad.addColorStop(1, 'rgba(0,0,0,0)');
      ctx.fillStyle = grad;
      ctx.globalAlpha = n.kind === 'hub' ? 0.42 : 0.65;
      ctx.beginPath();
      ctx.arc(n._scrX, n._scrY, haloR, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.globalAlpha = searchFilter && !isMatched ? 0.18 : n._alpha;
    ctx.beginPath();
    ctx.arc(n._scrX, n._scrY, r, 0, Math.PI * 2);
    ctx.fillStyle = col;
    ctx.fill();
    if (isSel || n.kind === 'hub') {
      ctx.lineWidth = isSel ? 2.2 : 1.1;
      ctx.strokeStyle = '#ffffff';
      ctx.stroke();
    }
    if (n.kind === 'hub' || isSel) {
      ctx.globalAlpha = searchFilter && !isMatched ? 0.25 : Math.min(1, n._alpha + 0.2);
      ctx.font = n.kind === 'hub' ? '600 12px "Segoe UI", sans-serif' : '11px "Segoe UI", sans-serif';
      ctx.textAlign = 'center';
      const label = n.name.replace(/^Project:\s*/i, '');
      ctx.fillStyle = 'rgba(5, 7, 15, 0.78)';
      const tw = ctx.measureText(label).width + 10;
      ctx.fillRect(n._scrX - tw / 2, n._scrY + r + 4, tw, 18);
      ctx.fillStyle = isSel ? '#00f2fe' : '#f0f6fc';
      ctx.fillText(label, n._scrX, n._scrY + r + 17);
    }
  }
  ctx.globalAlpha = 1.0;
  requestAnimationFrame(render);
}
const firstHub = BRAIN_DATA.nodes.find(n => n.kind === 'hub');
if (firstHub) inspectNode(firstHub);
render();
</script>
</body>
</html>
"""


def export_3d_html(
    engine: NeuralCortexEngine | None = None,
    output_path: Path | str = "neural_cortex_3d.html",
) -> dict[str, Any]:
    """Export an interactive standalone 3D HTML graph snapshot of Neural Cortex."""
    data = extract_brain_graph(engine=engine)
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    html = HTML_TEMPLATE.replace("__BRAIN_JSON_PAYLOAD__", payload)
    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return {
        "output_path": str(out),
        "size_kb": round(out.stat().st_size / 1024, 1),
        "stats": data["stats"],
    }
