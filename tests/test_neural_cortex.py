"""Comprehensive test suite for Neural Cortex MCP."""

from __future__ import annotations

import contextlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from neural_cortex.embedder import is_model_cached, vectors_available  # noqa: E402
from neural_cortex.engine import NeuralCortexEngine, build_safe_fts_query, normalize_path  # noqa: E402
from neural_cortex.indexer import index_directory  # noqa: E402
from neural_cortex.sanitizer import ensure_utf8_io, redact_secrets  # noqa: E402
from neural_cortex.visualizer import export_3d_html  # noqa: E402

ensure_utf8_io()


def _isolated_env(base: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC_DIR)
    env["NEURAL_CORTEX_HOME"] = str(base / "nc_home")
    env["NEURAL_CORTEX_DB_PATH"] = str(base / "nc_home" / "neural_cortex.db")
    env["NEURAL_CORTEX_KG_PATH"] = str(base / "nc_home" / "knowledge_graph.jsonl")
    env["NEURAL_CORTEX_MODELS_DIR"] = str(base / "nc_home" / "models")
    return env


class NeuralCortexTestSuite(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory(prefix="nc_oss_test_")
        self.base = Path(self.tmp_dir.name)
        self.nc_home = self.base / "nc_home"
        self.db_path = self.nc_home / "neural_cortex.db"
        self.kg_path = self.nc_home / "knowledge_graph.jsonl"
        self._prev_env = {
            k: os.environ.get(k)
            for k in (
                "NEURAL_CORTEX_HOME",
                "NEURAL_CORTEX_DB_PATH",
                "NEURAL_CORTEX_KG_PATH",
                "NEURAL_CORTEX_MODELS_DIR",
            )
        }
        os.environ["NEURAL_CORTEX_HOME"] = str(self.nc_home)
        os.environ["NEURAL_CORTEX_DB_PATH"] = str(self.db_path)
        os.environ["NEURAL_CORTEX_KG_PATH"] = str(self.kg_path)
        os.environ["NEURAL_CORTEX_MODELS_DIR"] = str(self.nc_home / "models")
        self.engine = NeuralCortexEngine(db_path=self.db_path, kg_jsonl_path=self.kg_path)

    def tearDown(self) -> None:
        for k, val in self._prev_env.items():
            if val is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = val
        self.tmp_dir.cleanup()

    def test_01_secret_redaction_and_multilingual_utf8(self) -> None:
        raw = (
            "Workspace /srv/api-gateway and C:\\dev\\billing-service\n"
            "Arabic note: توثيق بوابة الدفع المحلي\n"
            "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.testpayload12345\n"
            "anthropic_key = sk-ant-api03-test0000000000000000000000\n"
            "openai_key = sk-proj-test000000000000000000000000\n"
            "google_key = AIzaSyTest000000000000000000000000000\n"
            "github_token = ghp_Test000000000000000000000000\n"
            "aws_key = AKIAIOSFODNN7EXAMPLE\n"
            "slack_bot = xoxb-1234567890-1234567890-testtoken\n"
            "https://deploy:SuperSecretPass123!@registry.example.org/v2\n"
            "DB_PASSWORD=MyExamplePassword99\n"
            "-----BEGIN RSA PRIVATE KEY-----\nMIIBOgIBAAJBALeFakeKeyMaterial0000\n-----END RSA PRIVATE KEY-----"
        )
        cleaned = redact_secrets(raw)
        self.assertIn("توثيق بوابة الدفع المحلي", cleaned)
        self.assertIn("/srv/api-gateway", cleaned)
        for secret_fragment in (
            "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9",
            "sk-ant-api03-test0000000000000000000000",
            "sk-proj-test000000000000000000000000",
            "AIzaSyTest000000000000000000000000000",
            "ghp_Test000000000000000000000000",
            "AKIAIOSFODNN7EXAMPLE",
            "xoxb-1234567890-1234567890-testtoken",
            "SuperSecretPass123!",
            "MyExamplePassword99",
            "MIIBOgIBAAJBALeFakeKeyMaterial0000",
        ):
            self.assertNotIn(secret_fragment, cleaned)

    def test_02_adversarial_fts5_queries_never_crash(self) -> None:
        self.engine.remember(
            "Redis rate limiter 100/req/min in /srv/api-gateway/limiter.py",
            project="api-gateway",
            compute_embedding=False,
            sync_kg=False,
        )
        tricky_queries = [
            "/srv/api-gateway/limiter.py",
            r"C:\dev\api-gateway\limiter.py",
            "Redis 100/req/min (API)?!",
            'OR AND NOT * ^ " \' : / \\ () [] {}',
            "مشكلة بوابة الدفع: خطأ 404 & Redirect!",
            "",
        ]
        for q in tricky_queries:
            _ = build_safe_fts_query(q)
            res = self.engine.recall(q, use_vectors=False)
            self.assertIn("results", res)

    def test_03_spreading_activation_hub_damping_and_hebbian_edges(self) -> None:
        self.engine.remember(
            "API gateway enforces JWT verification and sliding-window rate limits",
            project="api-gateway",
            entity_type="project",
            workspace_path="/srv/api-gateway",
            compute_embedding=False,
            sync_kg=False,
        )
        self.engine.remember(
            "Billing service handles Stripe webhook idempotency keys",
            project="billing-service",
            entity_type="project",
            compute_embedding=False,
            sync_kg=False,
        )
        self.engine.remember(
            "CLI tool converts markdown notes to static HTML",
            project="notes-cli",
            entity_type="project",
            compute_embedding=False,
            sync_kg=False,
        )

        self.engine.connect("dev-user", "owns", "platform-core", source_type="user", target_type="service", sync_kg=False)
        self.engine.connect("dev-user", "works_on", "notes-cli", source_type="user", target_type="project", sync_kg=False)
        self.engine.connect("api-gateway", "routes_to", "platform-core", source_type="project", target_type="service", sync_kg=False)
        edge1 = self.engine.connect("billing-service", "integrates_with", "platform-core", source_type="project", target_type="service", weight=1.0, sync_kg=False)
        edge2 = self.engine.connect("billing-service", "integrates_with", "platform-core", source_type="project", target_type="service", weight=1.0, sync_kg=False)
        self.assertGreater(edge2["weight"], edge1["weight"])

        res = self.engine.recall(
            query="api-gateway",
            workspace_path="/srv/api-gateway",
            use_vectors=False,
        )
        hit_projects = {r["project"]: r["graph_activation"] for r in res["results"]}
        self.assertIn("billing-service", hit_projects)
        self.assertGreater(hit_projects["billing-service"], hit_projects.get("notes-cli", 0.0))

    def test_04_bidirectional_kg_jsonl_sync(self) -> None:
        seed_lines = [
            json.dumps(
                {
                    "type": "entity",
                    "name": "platform-core",
                    "entityType": "service",
                    "observations": ["Core authentication and routing layer"],
                },
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "type": "entity",
                    "name": "api-gateway",
                    "entityType": "project",
                    "observations": ["Workspace located at /srv/api-gateway"],
                },
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "type": "relation",
                    "from": "api-gateway",
                    "to": "platform-core",
                    "relationType": "routes_to",
                },
                ensure_ascii=False,
            ),
        ]
        self.kg_path.parent.mkdir(parents=True, exist_ok=True)
        self.kg_path.write_text("\n".join(seed_lines) + "\n", encoding="utf-8")

        stats = self.engine.sync_from_kg_jsonl(allow_model_download=False)
        self.assertEqual(stats["entities"], 2)
        self.assertEqual(stats["relations"], 1)
        self.assertEqual(stats["memories"], 2)

        self.engine.remember(
            "2026-12-08: Enabled HTTP/2 health checks on /healthz",
            project="platform-core",
            entity_type="service",
            compute_embedding=False,
            sync_kg=True,
        )
        updated_txt = self.kg_path.read_text(encoding="utf-8")
        self.assertIn("Enabled HTTP/2 health checks", updated_txt)

    def test_05_incremental_markdown_indexer_and_ignores(self) -> None:
        ws = self.base / "sample-repo"
        (ws / "docs").mkdir(parents=True)
        (ws / "node_modules" / "pkg").mkdir(parents=True)
        (ws / ".git").mkdir(parents=True)

        (ws / "README.md").write_text(
            "# Sample Repo\n\n## Architecture\n"
            "Uses event-driven workers with idempotent retries and PostgreSQL advisory locks.\n",
            encoding="utf-8",
        )
        (ws / "docs" / "ARCHITECTURE.md").write_text(
            "# Worker Topology\n\n## Dead Letter Queue\n"
            "Failed jobs are moved to the dead-letter queue after 5 exponential backoff attempts.\n",
            encoding="utf-8",
        )
        (ws / "node_modules" / "pkg" / "README.md").write_text(
            "# Third-Party Package\n\nShould never be indexed by Neural Cortex.\n",
            encoding="utf-8",
        )
        (ws / ".git" / "README.md").write_text(
            "# Git Internal\n\nShould also be skipped.\n",
            encoding="utf-8",
        )

        first = index_directory(self.engine, ws, project_name="sample-repo", max_depth=2)
        self.assertEqual(first["files_scanned"], 2)
        self.assertEqual(first["files_indexed"], 2)
        self.assertGreaterEqual(first["chunks_indexed"], 2)

        second = index_directory(self.engine, ws, project_name="sample-repo", max_depth=2)
        self.assertEqual(second["files_indexed"], 0)
        self.assertEqual(second["skipped_unchanged"], 2)

        rec = self.engine.recall("dead-letter queue exponential backoff", use_vectors=False)
        self.assertGreaterEqual(len(rec["results"]), 1)
        self.assertEqual(rec["results"][0]["project"], "sample-repo")

    def test_06_vector_fallback_or_multilingual_semantic_recall(self) -> None:
        self.engine.remember(
            "PostgreSQL connection pooling prevents exhausted database sockets under burst traffic.",
            project="db-layer",
            category="decision",
            compute_embedding=True,
            sync_kg=False,
        )
        res = self.engine.recall("PostgreSQL connection pooling", use_vectors=True)
        self.assertGreaterEqual(len(res["results"]), 1)
        self.assertEqual(res["results"][0]["project"], "db-layer")

        if vectors_available() and is_model_cached():
            ar_res = self.engine.recall("تنظيم اتصالات قاعدة البيانات ومنع الضغط", use_vectors=True)
            self.assertTrue(ar_res["neural_vectors_active"])
            self.assertGreaterEqual(len(ar_res["results"]), 1)

    def test_07_visualizer_3d_html_export(self) -> None:
        self.engine.remember(
            "Gateway caches JWKS keys for 15 minutes",
            project="api-gateway",
            category="architecture",
            compute_embedding=False,
            sync_kg=False,
        )
        self.engine.remember(
            "Billing retries failed webhooks 4 times",
            project="billing-service",
            category="rule",
            compute_embedding=False,
            sync_kg=False,
        )
        self.engine.connect("api-gateway", "routes_to", "billing-service", sync_kg=False)

        out_html = self.base / "cortex_3d.html"
        info = export_3d_html(engine=self.engine, output_path=out_html)
        self.assertTrue(out_html.is_file())
        self.assertGreater(info["size_kb"], 5.0)
        html_txt = out_html.read_text(encoding="utf-8")
        self.assertIn("Neural Cortex 3D", html_txt)
        self.assertIn("api-gateway", html_txt)
        self.assertIn("billing-service", html_txt)

    def test_08_mcp_stdio_server_latency_and_all_tools(self) -> None:
        env = _isolated_env(self.base)
        repo_docs = self.base / "docs-proj"
        repo_docs.mkdir()
        (repo_docs / "README.md").write_text(
            "# Docs Project\n\n## Caching\nUses ETag validation and immutable asset hashing.\n",
            encoding="utf-8",
        )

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

            def rpc(msg: dict) -> dict:
                proc.stdin.write(json.dumps(msg) + "\n")
                proc.stdin.flush()
                return json.loads(proc.stdout.readline())

            init_resp = rpc(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": "2024-11-05"},
                }
            )
            init_ms = (time.perf_counter() - t0) * 1000.0
            self.assertEqual(init_resp["id"], 1)
            self.assertLess(init_ms, 800.0, f"MCP cold startup too slow: {init_ms:.1f}ms")

            ping_resp = rpc({"jsonrpc": "2.0", "id": 2, "method": "ping"})
            self.assertEqual(ping_resp["result"], {})

            tools_resp = rpc({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
            tool_names = {t["name"] for t in tools_resp["result"]["tools"]}
            self.assertEqual(
                tool_names,
                {
                    "neural_recall",
                    "neural_remember",
                    "neural_connect",
                    "neural_forget",
                    "neural_index_path",
                    "neural_status",
                },
            )

            rem = rpc(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {
                        "name": "neural_remember",
                        "arguments": {
                            "content": "CDN edge cache reduced TTFB to 45ms",
                            "project": "web-edge",
                            "category": "decision",
                        },
                    },
                }
            )
            self.assertFalse(rem["result"]["isError"])
            rem_data = json.loads(rem["result"]["content"][0]["text"])

            conn_resp = rpc(
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {
                        "name": "neural_connect",
                        "arguments": {"source": "web-edge", "relation": "serves", "target": "docs-proj"},
                    },
                }
            )
            self.assertFalse(conn_resp["result"]["isError"])

            idx_resp = rpc(
                {
                    "jsonrpc": "2.0",
                    "id": 6,
                    "method": "tools/call",
                    "params": {
                        "name": "neural_index_path",
                        "arguments": {"path": str(repo_docs), "project": "docs-proj"},
                    },
                }
            )
            self.assertFalse(idx_resp["result"]["isError"])
            idx_data = json.loads(idx_resp["result"]["content"][0]["text"])
            self.assertEqual(idx_data["files_indexed"], 1)

            rec = rpc(
                {
                    "jsonrpc": "2.0",
                    "id": 7,
                    "method": "tools/call",
                    "params": {
                        "name": "neural_recall",
                        "arguments": {"query": "TTFB edge cache"},
                    },
                }
            )
            rec_data = json.loads(rec["result"]["content"][0]["text"])
            self.assertGreaterEqual(len(rec_data["results"]), 1)
            self.assertIn("TTFB", rec_data["results"][0]["content"])

            fgt = rpc(
                {
                    "jsonrpc": "2.0",
                    "id": 8,
                    "method": "tools/call",
                    "params": {
                        "name": "neural_forget",
                        "arguments": {"memory_id": rem_data["id"]},
                    },
                }
            )
            fgt_data = json.loads(fgt["result"]["content"][0]["text"])
            self.assertEqual(fgt_data["archived_count"], 1)

            st = rpc(
                {
                    "jsonrpc": "2.0",
                    "id": 9,
                    "method": "tools/call",
                    "params": {"name": "neural_status", "arguments": {"reindex": False}},
                }
            )
            st_data = json.loads(st["result"]["content"][0]["text"])
            self.assertTrue(st_data["healthy"])
            self.assertEqual(st_data["archived_memories"], 1)

            res_list = rpc({"jsonrpc": "2.0", "id": 10, "method": "resources/list"})
            res_uris = {r["uri"] for r in res_list["result"]["resources"]}
            self.assertEqual(res_uris, {"neural://status", "neural://graph"})

            res_status = rpc(
                {
                    "jsonrpc": "2.0",
                    "id": 11,
                    "method": "resources/read",
                    "params": {"uri": "neural://status"},
                }
            )
            self.assertTrue(json.loads(res_status["result"]["contents"][0]["text"])["healthy"])

            res_graph = rpc(
                {
                    "jsonrpc": "2.0",
                    "id": 12,
                    "method": "resources/read",
                    "params": {"uri": "neural://graph"},
                }
            )
            graph_json = json.loads(res_graph["result"]["contents"][0]["text"])
            self.assertGreaterEqual(graph_json["stats"]["total_hubs"], 1)

            res_err = rpc(
                {
                    "jsonrpc": "2.0",
                    "id": 13,
                    "method": "resources/read",
                    "params": {"uri": "neural://unknown"},
                }
            )
            self.assertEqual(res_err["error"]["code"], -32602)
        finally:
            for s in (proc.stdin, proc.stdout, proc.stderr):
                if s is not None:
                    with contextlib.suppress(Exception):
                        s.close()
            proc.terminate()
            proc.wait(timeout=5)

    def test_09_cli_smoke_tests_and_path_normalization(self) -> None:
        self.assertEqual(normalize_path("file:///srv/repos/app"), os.path.normpath("/srv/repos/app"))
        self.assertEqual(normalize_path("file:///C:/dev/app"), os.path.normpath("C:/dev/app"))

        env = _isolated_env(self.base)

        def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                [sys.executable, "-X", "utf8", "-m", "neural_cortex.cli", *args],
                capture_output=True,
                text=True,
                encoding="utf-8",
                env=env,
                check=True,
            )

        doc = json.loads(run_cli("doctor", "--json").stdout)
        self.assertTrue(doc["sqlite_fts5"])

        rem = json.loads(
            run_cli(
                "remember",
                "Use WAL mode and busy_timeout=8000 for concurrent readers",
                "--project",
                "storage-engine",
                "--no-vectors",
            ).stdout
        )
        self.assertEqual(rem["status"], "created")

        rec = json.loads(run_cli("recall", "busy_timeout WAL mode", "--no-vectors", "--json").stdout)
        self.assertEqual(rec["results"][0]["project"], "storage-engine")

        st = json.loads(run_cli("status", "--json").stdout)
        self.assertEqual(st["active_memories"], 1)

        out_3d = self.base / "cli_3d.html"
        exp = json.loads(run_cli("export-3d", "--output", str(out_3d)).stdout)
        self.assertTrue(Path(exp["output_path"]).is_file())

    def test_10_repository_privacy_and_hygiene_gate(self) -> None:
        skip_dirs = {".git", "__pycache__", ".pytest_cache", ".ruff_cache", "build", "dist"}
        forbidden_suffixes = {".db", ".db-wal", ".db-shm", ".jsonl", ".secret", ".pyc"}
        secret_markers = ("sk-ant-api", "AIzaSy", "ghp_", "AKIAIOSFODNN")
        scan_dirs = ("src", "docs", "examples", "benchmarks", ".github")

        for dirpath, dirnames, filenames in os.walk(REPO_ROOT):
            dirnames[:] = [d for d in dirnames if d not in skip_dirs and not d.endswith(".egg-info")]
            for fname in filenames:
                fpath = Path(dirpath) / fname
                if fpath.suffix.lower() in forbidden_suffixes or fname.startswith(".env"):
                    self.fail(f"Forbidden runtime/secret artifact inside repository: {fpath}")

        for rel_dir in scan_dirs:
            target = REPO_ROOT / rel_dir
            if not target.exists():
                continue
            for fpath in target.rglob("*"):
                if (
                    not fpath.is_file()
                    or any(part in skip_dirs or part.endswith(".egg-info") for part in fpath.parts)
                    or fpath.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".ico", ".pyc"}
                ):
                    continue
                txt = fpath.read_text(encoding="utf-8", errors="ignore")
                low = txt.lower()
                self.assertNotIn("c:\\users\\", low, f"Hardcoded Windows user path in {fpath}")
                if rel_dir != "benchmarks":
                    for marker in secret_markers:
                        self.assertNotIn(marker, txt, f"Potential secret marker {marker!r} in {fpath}")

    def test_11_demo_generator_runs_cleanly(self) -> None:
        out_html = self.base / "demo_preview.html"
        subprocess.run(
            [
                sys.executable,
                "-X",
                "utf8",
                str(REPO_ROOT / "examples" / "generate_demo_brain.py"),
                "--output",
                str(out_html),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=_isolated_env(self.base),
            check=True,
        )
        self.assertTrue(out_html.is_file())
        html_txt = out_html.read_text(encoding="utf-8")
        self.assertIn("api-gateway", html_txt)
        self.assertIn("postgres-cluster", html_txt)

    def test_12_documentation_links_and_anchors_valid(self) -> None:
        readme_path = REPO_ROOT / "README.md"
        readme_txt = readme_path.read_text(encoding="utf-8")

        # Compute GitHub-style heading anchors from README.md
        valid_anchors: set[str] = set()
        for m in re.finditer(r"(?m)^#{1,6}\s+(.+)$", readme_txt):
            heading = m.group(1).strip().lower()
            slug = re.sub(r"[^\w\s-]", "", heading)
            slug = slug.replace(" ", "-")
            valid_anchors.add(slug)

        for m in re.finditer(r"\]\(#([^)]+)\)", readme_txt):
            anchor = m.group(1)
            self.assertIn(anchor, valid_anchors, f"Broken README.md anchor link: #{anchor}")

        doc_files = [
            REPO_ROOT / "README.md",
            REPO_ROOT / "README.ar.md",
            REPO_ROOT / "CONTRIBUTING.md",
            REPO_ROOT / "CLAUDE.md",
            REPO_ROOT / "docs" / "architecture.md",
            REPO_ROOT / "examples" / "claude_code_setup.md",
        ]
        for doc in doc_files:
            txt = doc.read_text(encoding="utf-8")
            for m in re.finditer(r"(?:\]\(|src=\")([^)#\"\s]+)(?:\)|\")", txt):
                target = m.group(1)
                if target.startswith(("http://", "https://", "mailto:", "neural://")):
                    continue
                resolved = (doc.parent / target).resolve()
                self.assertTrue(resolved.exists(), f"Broken relative link {target!r} in {doc}")

        for install_doc in (
            REPO_ROOT / "README.md",
            REPO_ROOT / "README.ar.md",
            REPO_ROOT / "examples" / "claude_code_setup.md",
        ):
            txt = install_doc.read_text(encoding="utf-8")
            self.assertIn("git+https://github.com/asstt765/neural-cortex-mcp.git", txt)

        dl_help = subprocess.run(
            [sys.executable, "-X", "utf8", "-m", "neural_cortex.cli", "download-model", "--help"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=_isolated_env(self.base),
            check=True,
        )
        self.assertIn("download-model", dl_help.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
