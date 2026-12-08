"""Command-line interface for Neural Cortex MCP."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import webbrowser
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .embedder import get_embedder, get_model_name, is_model_cached, vectors_available
from .engine import NeuralCortexEngine
from .indexer import index_directory, index_registered_workspaces
from .sanitizer import ensure_utf8_io
from .schema import get_db_path, get_kg_jsonl_path, get_memory_dir, get_models_dir
from .visualizer import export_3d_html


def _print_json(data: object) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="neural-cortex",
        description="Local-first hybrid associative memory & MCP server for AI coding agents.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("serve", help="Run the stdio JSON-RPC 2.0 MCP server.")

    p_rem = sub.add_parser("remember", help="Store a memory with automatic secret redaction.")
    p_rem.add_argument("content", help="Fact, decision, rule, or bugfix to store.")
    p_rem.add_argument("--project", default="", help="Project or entity name.")
    p_rem.add_argument(
        "--category",
        default="decision",
        choices=["fact", "decision", "bugfix", "rule", "architecture", "report", "todo", "observation"],
    )
    p_rem.add_argument("--tags", nargs="*", default=[], help="Optional space-separated tags.")
    p_rem.add_argument("--importance", type=float, default=0.85, help="Importance 0.1..1.0.")
    p_rem.add_argument("--workspace", default="", help="Workspace directory path.")
    p_rem.add_argument("--no-vectors", action="store_true", help="Skip ONNX vector embedding.")

    p_rec = sub.add_parser("recall", help="Search memories using hybrid vector + BM25 + graph recall.")
    p_rec.add_argument("query", help="Search query in any language.")
    p_rec.add_argument("--project", default="", help="Project filter/boost.")
    p_rec.add_argument("--workspace", default="", help="Workspace path context boost.")
    p_rec.add_argument("--top-k", type=int, default=8, help="Max results to return.")
    p_rec.add_argument("--no-cross-project", action="store_true", help="Restrict to active project.")
    p_rec.add_argument("--no-vectors", action="store_true", help="Run fast lexical + graph mode only.")
    p_rec.add_argument("--json", action="store_true", help="Output raw JSON.")

    p_conn = sub.add_parser("connect", help="Create or strengthen a synaptic link between two entities.")
    p_conn.add_argument("source", help="Source entity/project name.")
    p_conn.add_argument("relation", help="Relationship verb (e.g. depends_on, uses, targets).")
    p_conn.add_argument("target", help="Target entity/project name.")
    p_conn.add_argument("--weight", type=float, default=1.0, help="Edge weight 0.1..3.0.")
    p_conn.add_argument("--notes", default="", help="Optional edge notes.")

    p_fgt = sub.add_parser("forget", help="Archive memories by ID or substring match.")
    p_fgt.add_argument("--id", type=int, dest="memory_id", help="Exact memory ID to archive.")
    p_fgt.add_argument("--match", default="", help="Substring match to archive.")

    p_idx = sub.add_parser("index", help="Index Markdown docs in a project directory.")
    p_idx.add_argument("path", help="Directory path to scan for Markdown documentation.")
    p_idx.add_argument("--project", default="", help="Project name override.")
    p_idx.add_argument("--max-depth", type=int, default=2, help="Max directory recursion depth.")
    p_idx.add_argument("--download-model", action="store_true", help="Download ONNX model if missing.")

    p_st = sub.add_parser("status", help="Show Neural Cortex database & vector readiness stats.")
    p_st.add_argument("--reindex", action="store_true", help="Sync KG and registered workspaces first.")
    p_st.add_argument("--json", action="store_true", help="Output raw JSON.")

    p_3d = sub.add_parser("export-3d", help="Export an interactive 3D HTML brain visualizer.")
    p_3d.add_argument("--output", default="neural_cortex_3d.html", help="Output HTML file path.")
    p_3d.add_argument("--open", action="store_true", help="Open the exported HTML in the default browser.")

    p_doc = sub.add_parser("doctor", help="Check environment health and print MCP client configs.")
    p_doc.add_argument("--json", action="store_true", help="Output diagnostics as JSON.")

    p_dl = sub.add_parser("download-model", help="Pre-download and cache the offline ONNX embedding model.")
    p_dl.add_argument("--json", action="store_true", help="Output result as JSON.")

    return parser


def _fts5_supported() -> bool:
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("CREATE VIRTUAL TABLE _t USING fts5(body)")
        return True
    except sqlite3.OperationalError:
        return False
    finally:
        conn.close()


def _run_doctor(as_json: bool) -> int:
    py_exe = sys.executable
    info = {
        "version": __version__,
        "python": sys.version.split()[0],
        "python_executable": py_exe,
        "sqlite_version": sqlite3.sqlite_version,
        "sqlite_fts5": _fts5_supported(),
        "vectors_installed": vectors_available(),
        "embedding_model": get_model_name(),
        "model_cached": is_model_cached(),
        "paths": {
            "home": str(get_memory_dir()),
            "db": str(get_db_path()),
            "kg_jsonl": str(get_kg_jsonl_path()),
            "models": str(get_models_dir()),
        },
        "mcp_configs": {
            "claude_code_cli": f"claude mcp add neural-cortex -- {py_exe} -m neural_cortex.mcp_server",
            "claude_desktop_json": {
                "mcpServers": {
                    "neural-cortex": {
                        "command": py_exe,
                        "args": ["-m", "neural_cortex.mcp_server"],
                    }
                }
            },
        },
    }
    if as_json:
        _print_json(info)
        return 0

    print(f"Neural Cortex MCP v{info['version']}")
    print(f"Python         : {info['python']} ({info['python_executable']})")
    print(f"SQLite / FTS5  : {info['sqlite_version']} / {'OK' if info['sqlite_fts5'] else 'MISSING'}")
    print(
        f"Vectors (ONNX) : {'installed' if info['vectors_installed'] else 'not installed (lexical+graph mode active)'}"
        f" | model cached: {'yes' if info['model_cached'] else 'no'}"
    )
    print(f"Data Home      : {info['paths']['home']}")
    print(f"SQLite DB      : {info['paths']['db']}")
    if info["vectors_installed"] and not info["model_cached"]:
        print("Hint           : Run 'neural-cortex download-model' once to pre-cache the offline ONNX model.")
    print("\nClaude Code quick command:")
    print(f"  {info['mcp_configs']['claude_code_cli']}")
    print("\nClaude Desktop / Cursor JSON:")
    _print_json(info["mcp_configs"]["claude_desktop_json"])
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for Neural Cortex MCP."""
    ensure_utf8_io()
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "serve":
        from .mcp_server import main as serve_main

        return serve_main()

    if args.command == "doctor":
        return _run_doctor(args.json)

    if args.command == "download-model":
        if not vectors_available():
            err = {
                "status": "missing_vectors_extra",
                "message": "Optional [vectors] dependencies (fastembed, numpy) are not installed.",
                "install_hint": 'pip install "neural-cortex-mcp[vectors] @ git+https://github.com/asstt765/neural-cortex-mcp.git"',
            }
            if args.json:
                _print_json(err)
            else:
                print(f"{err['message']}\nInstall with:\n  {err['install_hint']}")
            return 1
        mdl = get_embedder(allow_download=True)
        ok = mdl is not None and is_model_cached()
        out = {
            "status": "ready" if ok else "failed",
            "model": get_model_name(),
            "models_dir": str(get_models_dir()),
            "model_cached": is_model_cached(),
        }
        if args.json:
            _print_json(out)
        else:
            print(f"Model: {out['model']} | status={out['status']} | cache={out['models_dir']}")
        return 0 if ok else 1

    eng = NeuralCortexEngine()

    if args.command == "remember":
        res = eng.remember(
            content=args.content,
            project=args.project,
            category=args.category,
            tags=args.tags,
            importance=args.importance,
            workspace_path=args.workspace,
            compute_embedding=not args.no_vectors,
            allow_model_download=False,
            sync_kg=True,
        )
        _print_json(res)
        return 0

    if args.command == "recall":
        res = eng.recall(
            query=args.query,
            project=args.project,
            workspace_path=args.workspace,
            top_k=args.top_k,
            cross_project=not args.no_cross_project,
            use_vectors=not args.no_vectors,
        )
        if args.json:
            _print_json(res)
        else:
            hits = res.get("results") or []
            print(f"Query: {res['query']} | vectors={'on' if res['neural_vectors_active'] else 'off'} | hits={len(hits)}")
            for h in hits:
                proj = f"[{h['project']}] " if h.get("project") else ""
                print(f"- #{h['id']} ({h['score']:.3f}) {proj}({h['category']}) {h['content']}")
        return 0

    if args.command == "connect":
        res = eng.connect(
            source=args.source,
            relation=args.relation,
            target=args.target,
            weight=args.weight,
            notes=args.notes,
            sync_kg=True,
        )
        _print_json(res)
        return 0

    if args.command == "forget":
        if args.memory_id is None and not args.match:
            parser.error("Provide --id or --match")
        res = eng.forget(memory_id=args.memory_id, match_text=args.match)
        _print_json(res)
        return 0

    if args.command == "index":
        res = index_directory(
            eng,
            args.path,
            project_name=args.project,
            max_depth=args.max_depth,
            allow_model_download=args.download_model,
        )
        _print_json(res)
        return 0

    if args.command == "status":
        idx_res = index_registered_workspaces(eng) if args.reindex else None
        st = eng.status()
        if idx_res is not None:
            st["reindex_result"] = idx_res
        if args.json:
            _print_json(st)
        else:
            print(
                f"Neural Cortex | nodes={st['nodes']} | edges={st['synaptic_edges']} | "
                f"memories={st['active_memories']} (embedded={st['embedded_memories']}) | "
                f"db={st['db_size_kb']} KB"
            )
        return 0

    if args.command == "export-3d":
        res = export_3d_html(engine=eng, output_path=args.output)
        _print_json(res)
        if args.open:
            webbrowser.open(Path(res["output_path"]).as_uri())
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
