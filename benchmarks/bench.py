#!/usr/bin/env python3
"""Reproducible local performance benchmark for Neural Cortex MCP."""

from __future__ import annotations

import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from neural_cortex.engine import NeuralCortexEngine  # noqa: E402
from neural_cortex.sanitizer import ensure_utf8_io, redact_secrets  # noqa: E402

ensure_utf8_io()


def bench_mcp_cold_start(env: dict[str, str], runs: int = 5) -> dict[str, float]:
    latencies_ms: list[float] = []
    init_msg = json.dumps(
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}}
    ) + "\n"
    for _ in range(runs):
        t0 = time.perf_counter()
        proc = subprocess.Popen(
            [sys.executable, "-X", "utf8", "-m", "neural_cortex.mcp_server"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            env=env,
        )
        try:
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(init_msg)
            proc.stdin.flush()
            resp = json.loads(proc.stdout.readline())
            if resp.get("id") != 1:
                raise RuntimeError("Unexpected MCP initialize response")
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        finally:
            for s in (proc.stdin, proc.stdout, proc.stderr):
                if s is not None:
                    try:
                        s.close()
                    except Exception:
                        pass
            proc.terminate()
            proc.wait(timeout=5)
    return {
        "runs": runs,
        "min_ms": round(min(latencies_ms), 1),
        "median_ms": round(statistics.median(latencies_ms), 1),
        "max_ms": round(max(latencies_ms), 1),
    }


def bench_engine_and_sanitizer() -> dict:
    with tempfile.TemporaryDirectory(prefix="nc_bench_") as tmp:
        base = Path(tmp)
        env = dict(os.environ)
        env["PYTHONPATH"] = str(SRC_DIR)
        env["NEURAL_CORTEX_HOME"] = str(base / "home")
        env["NEURAL_CORTEX_DB_PATH"] = str(base / "home" / "bench.db")
        env["NEURAL_CORTEX_KG_PATH"] = str(base / "home" / "bench_kg.jsonl")

        mcp_stats = bench_mcp_cold_start(env, runs=5)

        eng = NeuralCortexEngine(
            db_path=base / "home" / "bench.db",
            kg_jsonl_path=base / "home" / "bench_kg.jsonl",
        )
        projects = ["api-gateway", "auth-service", "billing-engine", "postgres-cluster", "web-dashboard"]
        topics = [
            "Redis sliding-window rate limiter configuration",
            "PostgreSQL connection pooling and WAL checkpoint tuning",
            "EdDSA JWT token rotation and cookie security",
            "Webhook idempotency key deduplication strategy",
            "Canvas 3D devicePixelRatio rendering optimization",
        ]
        items = []
        for i in range(500):
            proj = projects[i % len(projects)]
            topic = topics[i % len(topics)]
            items.append(
                {
                    "content": f"Entry #{i}: {topic} for {proj} shard {i % 17} with p99 latency target 15ms.",
                    "project": proj,
                    "entity_name": proj,
                    "entity_type": "project",
                    "category": "decision" if i % 2 == 0 else "architecture",
                    "source_uri": f"bench:{i}",
                    "importance": 0.85,
                }
            )

        t_ing0 = time.perf_counter()
        ing_res = eng.remember_batch(items, allow_model_download=False)
        ing_sec = time.perf_counter() - t_ing0

        for i in range(len(projects) - 1):
            eng.connect(projects[i], "connects_to", projects[i + 1], sync_kg=False)

        queries = [
            "Redis sliding-window rate limiter",
            "PostgreSQL connection pooling WAL",
            "JWT token rotation cookie",
            "webhook idempotency deduplication",
            "Canvas 3D rendering optimization",
        ]
        recall_ms: list[float] = []
        for i in range(50):
            q = queries[i % len(queries)]
            t_r0 = time.perf_counter()
            res = eng.recall(q, top_k=8, use_vectors=False, sync_kg_first=False)
            recall_ms.append((time.perf_counter() - t_r0) * 1000.0)
            if not res["results"]:
                raise RuntimeError("Recall returned empty results during benchmark")
        recall_sorted = sorted(recall_ms)
        p95_idx = min(len(recall_sorted) - 1, int(0.95 * len(recall_sorted)))

        sample_secret = (
            "Service auth Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.samplepayload "
            "with sk-ant-api03-test0000000000000000000000 and https://admin:Pass123!@db.local/app"
        )
        t_s0 = time.perf_counter()
        for _ in range(2000):
            _ = redact_secrets(sample_secret)
        san_sec = time.perf_counter() - t_s0

        return {
            "environment": {
                "python": platform.python_version(),
                "os": f"{platform.system()} {platform.release()}",
                "mode": "zero-dependency lexical + 2-hop graph",
            },
            "mcp_cold_start": mcp_stats,
            "batch_ingest_500": {
                "inserted": ing_res["inserted"],
                "total_ms": round(ing_sec * 1000.0, 1),
                "memories_per_sec": round(ing_res["inserted"] / max(ing_sec, 1e-6), 1),
            },
            "hybrid_recall_over_500": {
                "queries": 50,
                "p50_ms": round(statistics.median(recall_sorted), 2),
                "p95_ms": round(recall_sorted[p95_idx], 2),
            },
            "secret_redaction": {
                "iterations": 2000,
                "ops_per_sec": round(2000.0 / max(san_sec, 1e-6), 1),
            },
        }


def main() -> int:
    results = bench_engine_and_sanitizer()
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
