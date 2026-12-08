"""Zero-overhead Stdio JSON-RPC 2.0 MCP Server for Neural Cortex."""

from __future__ import annotations

import json
import os
import sys
import threading
from pathlib import Path
from typing import Any

from . import __version__
from .sanitizer import ensure_utf8_io

ensure_utf8_io()

PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "neural-cortex"
SERVER_VERSION = __version__

TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "name": "neural_recall",
        "description": (
            "Search the cross-project Neural Cortex (optional multilingual ONNX vectors + "
            "SQLite FTS5 BM25 + 2-hop Spreading-Activation Graph). Use at the start of tasks "
            "or whenever past decisions, project architecture, bugfixes, or cross-project links may help."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural-language question or keywords in any supported language.",
                },
                "project": {
                    "type": "string",
                    "description": "Optional project/entity filter or boost (e.g. 'api-gateway', 'billing-service').",
                },
                "workspace_path": {
                    "type": "string",
                    "description": "Optional active workspace folder path for graph context boosting.",
                },
                "top_k": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 25,
                    "default": 8,
                    "description": "Maximum number of memories to return (default 8).",
                },
                "cross_project": {
                    "type": "boolean",
                    "default": True,
                    "description": "Search across all projects via associative graph links (default true).",
                },
            },
            "required": ["query"],
        },
        "annotations": {
            "readOnlyHint": True,
            "idempotentHint": True,
        },
    },
    {
        "name": "neural_remember",
        "description": (
            "Persist a fact, architectural decision, bug root-cause/fix, rule, or TODO into "
            "Neural Cortex with automatic secret redaction, optional vector embedding, and "
            "Knowledge Graph sync. Never pass raw secret values."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "content": {
                    "type": "string",
                    "description": "Clear, self-contained factual statement (include date YYYY-MM-DD and file paths where relevant).",
                },
                "project": {
                    "type": "string",
                    "description": "Project or entity name (e.g. 'api-gateway', 'docs').",
                },
                "category": {
                    "type": "string",
                    "enum": ["fact", "decision", "bugfix", "rule", "architecture", "report", "todo", "observation"],
                    "default": "decision",
                },
                "entity_type": {
                    "type": "string",
                    "default": "project",
                    "description": "Graph node type (project, service, website, environment, tool, user).",
                },
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional keywords/tags.",
                },
                "importance": {
                    "type": "number",
                    "minimum": 0.1,
                    "maximum": 1.0,
                    "default": 0.85,
                    "description": "Importance weight 0.1..1.0 (>=0.9 pins permanently without temporal decay).",
                },
                "workspace_path": {
                    "type": "string",
                    "description": "Optional absolute workspace path associated with this project.",
                },
                "sync_kg": {
                    "type": "boolean",
                    "default": True,
                    "description": "Mirror this memory to knowledge_graph.jsonl (default true).",
                },
            },
            "required": ["content"],
        },
    },
    {
        "name": "neural_connect",
        "description": (
            "Create or strengthen a weighted synaptic link between two projects, services, tools, or concepts "
            "in the Associative Graph (e.g. 'api-gateway' --routes_to--> 'billing-service')."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "source": {"type": "string", "description": "Source entity/project name."},
                "relation": {"type": "string", "description": "Relationship verb (e.g. depends_on, routes_to, uses, owns)."},
                "target": {"type": "string", "description": "Target entity/project name."},
                "weight": {"type": "number", "minimum": 0.1, "maximum": 3.0, "default": 1.0},
                "notes": {"type": "string", "description": "Optional context note on the relationship."},
                "sync_kg": {
                    "type": "boolean",
                    "default": True,
                    "description": "Mirror this edge to knowledge_graph.jsonl (default true).",
                },
            },
            "required": ["source", "relation", "target"],
        },
    },
    {
        "name": "neural_forget",
        "description": "Archive stale or superseded memories by exact ID or substring match.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "memory_id": {"type": "integer", "description": "Exact memory ID from neural_recall."},
                "match_text": {"type": "string", "description": "Substring to archive if memory_id is not provided."},
            },
        },
    },
    {
        "name": "neural_index_path",
        "description": "Incrementally index Markdown documentation (README.md, CLAUDE.md, AGENTS.md, ARCHITECTURE.md) in a local directory.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Local directory path to index."},
                "project": {"type": "string", "description": "Optional project name override."},
                "max_depth": {"type": "integer", "minimum": 0, "maximum": 5, "default": 2},
            },
            "required": ["path"],
        },
    },
    {
        "name": "neural_status",
        "description": "Inspect Neural Cortex health, node/synapse/vector counts, and optionally run incremental workspace indexing.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "reindex": {
                    "type": "boolean",
                    "default": False,
                    "description": "If true, incrementally sync knowledge_graph.jsonl and registered workspaces.",
                }
            },
        },
        "annotations": {
            "readOnlyHint": True,
        },
    },
]

RESOURCES_SPEC: list[dict[str, Any]] = [
    {
        "uri": "neural://status",
        "name": "Neural Cortex Status",
        "description": "Live database health, vector readiness, and project memory counts.",
        "mimeType": "application/json",
    },
    {
        "uri": "neural://graph",
        "name": "Neural Cortex Associative Graph",
        "description": "Full graph JSON containing project hubs, memory engrams, and synaptic edges.",
        "mimeType": "application/json",
    },
]

_ENGINE = None
_ENGINE_LOCK = threading.Lock()


def _get_engine():
    global _ENGINE
    if _ENGINE is None:
        with _ENGINE_LOCK:
            if _ENGINE is None:
                from .engine import NeuralCortexEngine

                _ENGINE = NeuralCortexEngine()
    return _ENGINE


def _background_warmup() -> None:
    try:
        from .embedder import get_embedder

        get_embedder(allow_download=False)
    except Exception:
        pass


def _tool_result(payload: Any, *, is_error: bool = False) -> dict[str, Any]:
    text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False, indent=2)
    return {
        "content": [{"type": "text", "text": text}],
        "isError": is_error,
    }


def _dispatch_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    eng = _get_engine()
    if name == "neural_recall":
        res = eng.recall(
            query=str(args.get("query") or ""),
            project=str(args.get("project") or ""),
            workspace_path=str(args.get("workspace_path") or ""),
            top_k=int(args.get("top_k", 8)),
            cross_project=bool(args.get("cross_project", True)),
            use_vectors=True,
        )
        return _tool_result(res)

    if name == "neural_remember":
        res = eng.remember(
            content=str(args.get("content") or ""),
            project=str(args.get("project") or ""),
            category=str(args.get("category") or "decision"),
            entity_name=str(args.get("project") or ""),
            entity_type=str(args.get("entity_type") or "project"),
            source_uri="manual",
            tags=args.get("tags") or [],
            importance=float(args.get("importance", 0.85)),
            workspace_path=str(args.get("workspace_path") or ""),
            compute_embedding=True,
            allow_model_download=False,
            sync_kg=bool(args.get("sync_kg", True)),
        )
        return _tool_result(res)

    if name == "neural_connect":
        res = eng.connect(
            source=str(args.get("source") or ""),
            relation=str(args.get("relation") or "related_to"),
            target=str(args.get("target") or ""),
            weight=float(args.get("weight", 1.0)),
            notes=str(args.get("notes") or ""),
            sync_kg=bool(args.get("sync_kg", True)),
        )
        return _tool_result(res)

    if name == "neural_forget":
        mid = args.get("memory_id")
        res = eng.forget(
            memory_id=int(mid) if mid is not None else None,
            match_text=str(args.get("match_text") or ""),
        )
        return _tool_result(res)

    if name == "neural_index_path":
        from .indexer import index_directory

        target = Path(str(args.get("path") or "")).expanduser()
        if not target.is_dir():
            return _tool_result(f"Directory does not exist: {target}", is_error=True)
        res = index_directory(
            eng,
            target,
            project_name=str(args.get("project") or ""),
            max_depth=int(args.get("max_depth", 2)),
            allow_model_download=False,
        )
        return _tool_result(res)

    if name == "neural_status":
        idx_res = None
        if args.get("reindex"):
            from .indexer import index_registered_workspaces

            idx_res = index_registered_workspaces(engine=eng)
        st = eng.status()
        if idx_res is not None:
            st["reindex_result"] = idx_res
        return _tool_result(st)

    return _tool_result(f"Unknown tool: {name}", is_error=True)


def handle_rpc_message(message: Any) -> dict[str, Any] | None:
    """Process a single JSON-RPC 2.0 request or notification."""
    if not isinstance(message, dict):
        return None

    method = message.get("method") or ""
    request_id = message.get("id")

    if method == "notifications/initialized":
        threading.Thread(target=_background_warmup, daemon=True).start()
        return None
    if method.startswith("notifications/"):
        return None

    if method == "initialize":
        requested = (message.get("params") or {}).get("protocolVersion")
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": {
                "protocolVersion": requested or PROTOCOL_VERSION,
                "capabilities": {
                    "tools": {"listChanged": False},
                    "resources": {"subscribe": False, "listChanged": False},
                },
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": request_id, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": request_id, "result": {"tools": TOOLS_SPEC}}

    if method == "resources/list":
        return {"jsonrpc": "2.0", "id": request_id, "result": {"resources": RESOURCES_SPEC}}

    if method == "resources/read":
        params = message.get("params") or {}
        uri = str(params.get("uri") or "")
        if uri == "neural://status":
            payload = json.dumps(_get_engine().status(), ensure_ascii=False, indent=2)
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {"contents": [{"uri": uri, "mimeType": "application/json", "text": payload}]},
            }
        if uri == "neural://graph":
            from .visualizer import extract_brain_graph

            payload = json.dumps(extract_brain_graph(_get_engine()), ensure_ascii=False, indent=2)
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {"contents": [{"uri": uri, "mimeType": "application/json", "text": payload}]},
            }
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": -32602, "message": f"Unknown resource URI: {uri}"},
        }

    if method == "tools/call":
        params = message.get("params") or {}
        tool_name = str(params.get("name") or "")
        tool_args = params.get("arguments") or {}
        if not isinstance(tool_args, dict):
            tool_args = {}
        try:
            res = _dispatch_tool(tool_name, tool_args)
        except Exception as exc:
            res = _tool_result(f"Tool execution error: {exc}", is_error=True)
        return {"jsonrpc": "2.0", "id": request_id, "result": res}

    if request_id is None:
        return None
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main() -> int:
    """Run the stdio JSON-RPC 2.0 MCP server loop."""
    # Isolate OS FD 1 -> stderr so native libraries can never corrupt JSON-RPC stdout
    try:
        rpc_fd = os.dup(sys.stdout.fileno())
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        sys.stdout = sys.stderr
        rpc_out = os.fdopen(rpc_fd, "w", encoding="utf-8", buffering=1)
    except Exception:
        rpc_out = sys.stdout

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
            resp = handle_rpc_message(msg)
        except json.JSONDecodeError:
            resp = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": "Parse error"},
            }
        except Exception as exc:
            resp = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32603, "message": f"Internal error: {exc}"},
            }
        if resp is not None:
            rpc_out.write(json.dumps(resp, ensure_ascii=False, separators=(",", ":")) + "\n")
            rpc_out.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
