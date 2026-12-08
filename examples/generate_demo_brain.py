#!/usr/bin/env python3
"""Generate a clean, synthetic 3D Neural Cortex demo HTML snapshot."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from neural_cortex.engine import NeuralCortexEngine  # noqa: E402
from neural_cortex.visualizer import export_3d_html  # noqa: E402

DEMO_MEMORIES = [
    ("api-gateway", "project", "architecture", "Edge gateway validates JWTs via cached JWKS keys (15-min TTL) before routing.", 0.95),
    ("api-gateway", "project", "decision", "Use Redis sliding-window rate limiting on /v1/auth and /v1/checkout endpoints.", 0.92),
    ("api-gateway", "project", "bugfix", "Fixed HTTP 502 upstream timeout by raising keepalive_timeout to 65s.", 0.85),
    ("api-gateway", "project", "rule", "Arabic note: تفعيل ضغط Brotli وتمرير ترويسات التتبع X-Request-Id لجميع الطلبات.", 0.88),
    ("auth-service", "service", "architecture", "Issues short-lived 15m EdDSA access tokens with rotating refresh cookies.", 0.94),
    ("auth-service", "service", "bugfix", "Resolved race condition during parallel OAuth2 refresh using advisory row locks.", 0.86),
    ("auth-service", "service", "rule", "Never persist raw Bearer tokens or client secrets in diagnostic logs.", 0.96),
    ("billing-engine", "service", "decision", "Webhook handlers enforce strict idempotency keys stored in PostgreSQL.", 0.91),
    ("billing-engine", "service", "architecture", "Retries transient payment gateway failures with exponential backoff + jitter.", 0.87),
    ("billing-engine", "service", "fact", "Nota: Las facturas PDF se generan de forma asíncrona en la cola de trabajadores.", 0.82),
    ("postgres-cluster", "environment", "architecture", "Primary + read-replica setup using PgBouncer transaction pooling (max_client_conn=500).", 0.93),
    ("postgres-cluster", "environment", "decision", "Enable SQLite WAL + FTS5 local edge caches for read-heavy agent metadata.", 0.90),
    ("postgres-cluster", "environment", "bugfix", "Added covering index on (tenant_id, created_at DESC) to cut p99 latency from 420ms to 14ms.", 0.89),
    ("web-dashboard", "project", "architecture", "Strict zero-CLS responsive layout with dark theme and keyboard-first navigation.", 0.86),
    ("web-dashboard", "project", "decision", "Render telemetry charts on HTML5 Canvas with devicePixelRatio scaling.", 0.84),
    ("docs-portal", "website", "fact", "Publishes OpenAPI 3.1 specs and interactive MCP setup guides for developers.", 0.85),
    ("docs-portal", "website", "rule", "Keep bilingual technical terminology consistent across English and Arabic guides.", 0.88),
    ("dev-cli", "tool", "architecture", "Sub-60ms Python CLI bootstrapping stdio MCP servers with FD-1 stdout isolation.", 0.91),
]

DEMO_EDGES = [
    ("api-gateway", "authenticates_via", "auth-service", 1.4),
    ("api-gateway", "routes_to", "billing-engine", 1.3),
    ("api-gateway", "serves", "web-dashboard", 1.1),
    ("auth-service", "persists_to", "postgres-cluster", 1.5),
    ("billing-engine", "persists_to", "postgres-cluster", 1.5),
    ("web-dashboard", "consumes", "api-gateway", 1.2),
    ("docs-portal", "documents", "api-gateway", 1.0),
    ("docs-portal", "documents", "dev-cli", 1.1),
    ("dev-cli", "inspects", "postgres-cluster", 0.9),
]


def build_demo(output_path: Path | str, *, with_embeddings: bool = False) -> dict:
    with tempfile.TemporaryDirectory(prefix="nc_demo_") as tmp:
        base = Path(tmp)
        eng = NeuralCortexEngine(
            db_path=base / "demo.db",
            kg_jsonl_path=base / "demo_kg.jsonl",
        )
        for proj, etype, cat, content, imp in DEMO_MEMORIES:
            eng.remember(
                content=content,
                project=proj,
                category=cat,
                entity_name=proj,
                entity_type=etype,
                importance=imp,
                compute_embedding=with_embeddings,
                allow_model_download=False,
                sync_kg=False,
            )
        for src, rel, tgt, w in DEMO_EDGES:
            eng.connect(src, rel, tgt, weight=w, sync_kg=False)
        return export_3d_html(engine=eng, output_path=output_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a synthetic 3D Neural Cortex demo HTML.")
    parser.add_argument("--output", default="demo_cortex_3d.html", help="Output HTML file path.")
    parser.add_argument("--with-embeddings", action="store_true", help="Use local cached ONNX embeddings if available.")
    args = parser.parse_args()
    res = build_demo(args.output, with_embeddings=args.with_embeddings)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
