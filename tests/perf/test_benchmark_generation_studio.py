from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "benchmark-generation-studio.py"


def _load_benchmark_module():
    spec = importlib.util.spec_from_file_location("generation_studio_performance_benchmark", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_fake_benchmark_covers_required_fixture_and_thresholds() -> None:
    module = _load_benchmark_module()
    receipt = module.run_fake_benchmark()

    assert receipt["status"] == "IMPLEMENTED"
    assert receipt["result"] == "PASS"
    assert receipt["verification_scope"].endswith("not real VERIFIED")
    assert receipt["fixture"]["assets"] == 1000
    assert receipt["fixture"]["queued_jobs"] == 100
    assert receipt["fixture"]["pipeline_stages"] == [
        "composition",
        "character_replacement",
        "repair",
    ]
    assert all(check["status"] == "PASS" for check in receipt["checks"])

    results = receipt["results"]
    assert results["gallery"]["dom_nodes_peak"] <= 120
    assert results["gallery"]["full_resolution_bulk_load"] is False
    assert results["queue"]["accepted_jobs"] == 100
    assert results["queue"]["duplicate_effects"] == 0
    assert results["pipeline"]["intermediate_assets"] == 300
    assert results["pipeline"]["invalid_lineages"] == 0
    assert results["retrieval"]["returned_rows"] == 1000
    assert results["retrieval"]["lost_rows"] == 0
    assert results["sse_replay"]["missing_events"] == 0
    assert results["sse_replay"]["duplicate_events"] == 0
    assert results["ingest"]["checksum_mime_failures"] == 0


def test_real_mode_is_guarded_and_does_not_emit_environment_values(monkeypatch) -> None:
    module = _load_benchmark_module()
    env = {
        "GENERATION_STUDIO_PERF_REAL": "1",
        "GENERATION_STUDIO_DATABASE_URL": "postgresql://user:password@127.0.0.1/db",
        "GENERATION_STUDIO_API_BASE_URL": "http://127.0.0.1:8188",
    }
    receipt = module.run_real_preflight(env)
    serialized = json.dumps(receipt, ensure_ascii=False)

    assert receipt["status"] == "BLOCKED"
    assert receipt["result"] == "BLOCKED"
    assert "password" not in serialized
    assert "postgresql://" not in serialized
    assert "127.0.0.1" not in serialized
    monkeypatch.delenv("GENERATION_STUDIO_PERF_REAL", raising=False)


def test_missing_real_environment_is_blocked_without_fake_fallback() -> None:
    module = _load_benchmark_module()
    receipt = module.run_real_preflight({})

    assert receipt["mode"] == "real_preflight"
    assert receipt["status"] == "BLOCKED"
    assert receipt["result"] == "BLOCKED"
    assert "GENERATION_STUDIO_PERF_REAL=1" in receipt["required_environment_missing"]
    assert "GENERATION_STUDIO_DATABASE_URL" in receipt["required_environment_missing"]
    assert "GENERATION_STUDIO_API_BASE_URL" in receipt["required_environment_missing"]


def test_receipt_shape_and_security_fields() -> None:
    module = _load_benchmark_module()
    receipt = module.run_fake_benchmark(asset_count=40, job_count=10, retrieval_rows=40)
    serialized = json.dumps(receipt, ensure_ascii=False)

    assert receipt["schema_version"] == "1.0"
    assert receipt["area"] == "performance"
    assert set(receipt["results"]) == {"gallery", "queue", "pipeline", "retrieval", "sse_replay", "ingest"}
    for operation in receipt["results"].values():
        assert operation["elapsed_ms"] >= 0
        assert operation["memory_peak_bytes"] >= 0
    assert receipt["security"] == {
        "secrets": "not recorded",
        "absolute_paths": "not recorded",
        "database_urls": "not recorded",
        "raw_graphs": "not recorded",
    }
    # Receipts must remain portable and sanitized.  This intentionally checks
    # the serialized receipt rather than implementation internals.
    assert re.search(r"(?:[A-Za-z]:\\|/Users/|/home/|postgres(?:ql)?://)", serialized) is None
