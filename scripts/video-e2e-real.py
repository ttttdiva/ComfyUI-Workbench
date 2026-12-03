"""Run the finite Production Complete v1 local H3 Video E2E.

This operator script exercises the real API/worker/ComfyUI/PostgreSQL path:
manual prompt -> preview/apply -> queue -> progress -> cancel, then a second
run -> Comfy output -> CAS/poster -> Gallery -> fresh-session reload ->
provenance.  It is intentionally manual (not fake and not an LLM planner
smoke) so the official H3 workflow is the only paid/compute boundary used by
the acceptance.

Prerequisite: run ``video-provision-h3.py`` and start API/worker/ComfyUI with
the operator-approved model mapping.  A missing model/runtime is reported as
``BLOCKED``; no success is inferred from a fake adapter or a stale receipt.
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from typing import Any
from urllib.parse import quote
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "runtime" / "generation-studio" / "config.json"
DEFAULT_RECEIPT = REPO_ROOT / "artifacts" / "receipts" / "video" / "g5-video-e2e-20260903.json"

H3_SELECTOR_ID = "wsl_oTtBPtgXr7pXyhQn9roKI16B"
H3_WORKFLOW_VERSION_ID = "wfv_UOE1g6LClmRsC90J7baedSZ_"
H3_WORKFLOW_DEFINITION_ID = "wfd_e8pXbq_eiY3ZjGxWtdRrbcTZ"
H3_RENDER_PROFILE_ID = "rpf_7MEAKAG0QIF3aCs1SuPyukWj"
H3_VIDEO_PROFILE_ID = "vpf_h3_formal_20260903"
H3_MODEL_ID = "gmd_h3_formal_20260903"
H3_ADAPTER_ID = "wad_h3_native_20260903"
H3_COMPILED_GRAPH_HASH = "f94b4cf6ea5f9663cda0a74e5b3407b5d524028863571c881fb5c67cdf888499"

PROMPT = "[Shot 1] Live-action cinematic camera push toward a quiet sunlit room with gentle ambient sound."
POLL_SECONDS = 2.0
MAX_RUNTIME_SECONDS = 1_200.0


def _load_config(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise RuntimeError("runtime config is not an object")
    return value


def _database_url(config: dict[str, Any]) -> str:
    from urllib.parse import quote

    database = config.get("database")
    if not isinstance(database, dict):
        raise RuntimeError("runtime database config is unavailable")
    return (
        f"postgresql+asyncpg://{database['user']}:{quote(str(database['password']), safe='')}@"
        f"{database['host']}:{database['port']}/{database['name']}"
    )


class StudioHttp:
    def __init__(self, base_url: str, access_token: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.access_token = access_token

    def request(self, method: str, path: str, body: dict[str, Any] | None = None) -> tuple[int, Any, bytes]:
        headers = {"Accept": "application/json"}
        if self.access_token:
            headers["Authorization"] = f"Bearer {self.access_token}"
        data = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        request = Request(f"{self.base_url}{path}", data=data, headers=headers, method=method)
        try:
            with urlopen(request, timeout=60) as response:
                raw = response.read()
                try:
                    parsed: Any = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    parsed = None
                return int(response.status), parsed, raw
        except HTTPError as exc:
            # Never reflect the API body: it may contain a provider/runtime
            # detail that is not part of the redacted receipt contract.
            try:
                raw = exc.read()
            except OSError:
                raw = b""
            return int(exc.code), None, raw
        except (OSError, URLError, TimeoutError) as exc:
            raise RuntimeError(f"HTTP {method} {path} unavailable: {type(exc).__name__}") from exc

    def json(self, method: str, path: str, body: dict[str, Any] | None = None, *, expected: set[int] = {200}) -> Any:
        status, payload, _ = self.request(method, path, body)
        if status not in expected:
            raise RuntimeError(f"HTTP {method} {path} returned {status}")
        return payload


def _issue_session(config: dict[str, Any], base_url: str) -> StudioHttp:
    # Bootstrap material is read only into the request body and never printed
    # or persisted.  The returned access token remains process-local.
    request = Request(
        f"{base_url.rstrip('/')}/api/v1/auth/session",
        data=json.dumps({"schema_version": "1.0", "grant_type": "bootstrap_token", "bootstrap_token": config["bootstrap_token"]}).encode("utf-8"),
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=60) as response:
            payload = json.loads(response.read().decode("utf-8"))
            if int(response.status) != 201 or not isinstance(payload, dict) or not isinstance(payload.get("access_token"), str):
                raise RuntimeError("bootstrap authentication did not issue a session")
            return StudioHttp(base_url, payload["access_token"])
    except HTTPError as exc:
        raise RuntimeError(f"bootstrap authentication returned {exc.code}") from exc
    except (OSError, URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"bootstrap authentication unavailable: {type(exc).__name__}") from exc


def _selection(seed: int) -> dict[str, Any]:
    return {
        "workflow_selector_id": H3_SELECTOR_ID,
        "workflow_version_id": H3_WORKFLOW_VERSION_ID,
        "render_profile_id": H3_RENDER_PROFILE_ID,
        "generation_model_id": H3_MODEL_ID,
        "adapter_id": H3_ADAPTER_ID,
        "pipeline_preset_id": None,
        "stage_settings": [],
        "named_parameters": [
            {"name": "seed", "value": seed},
            {"name": "width", "value": 640},
            {"name": "height", "value": 360},
        ],
        "verified": True,
    }


def _plan_body(config: dict[str, Any], key: str, *, seed: int) -> dict[str, Any]:
    return {
        "workspace_id": config["workspace_id"],
        "project_id": config["project_id"],
        "purpose": "video_prompt",
        "mode": "manual",
        "prompt": PROMPT,
        "workflow_selection": _selection(seed),
        "asset_bindings": [],
        "media_settings": {
            "duration_ms": 1500,
            "fps": 24,
            "width": 640,
            "height": 360,
            "codec": "h264",
            "audio": {"enabled": True, "codec": "aac", "sample_rate_hz": 32000, "channels": 2},
            "poster": {"enabled": True, "mode": "first_frame"},
        },
        "idempotency_key": key,
    }


def _short_job(job: Any) -> dict[str, Any]:
    if not isinstance(job, dict):
        return {"status": "invalid"}
    output = job.get("outputs") or []
    return {
        "video_job_id": job.get("video_job_id"),
        "run_id": job.get("run_id"),
        "status": job.get("status"),
        "progress": job.get("progress"),
        "attempt": job.get("attempt"),
        "cancel_requested": job.get("cancel_requested"),
        "output_count": len(output) if isinstance(output, list) else 0,
        "updated_at": job.get("updated_at"),
    }


def _wait_job(client: StudioHttp, job_id: str, *, deadline: float) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    samples: list[dict[str, Any]] = []
    terminal = {"succeeded", "failed", "cancelled", "quarantined"}
    last: dict[str, Any] | None = None
    while time.monotonic() < deadline:
        value = client.json("GET", f"/api/v1/video/jobs/{job_id}")
        if not isinstance(value, dict):
            raise RuntimeError("video job response is invalid")
        current = _short_job(value)
        if last is None or (current.get("status"), current.get("progress"), current.get("output_count")) != (last.get("status"), last.get("progress"), last.get("output_count")):
            samples.append(current)
            last = current
        if current.get("status") in terminal:
            return value, samples
        time.sleep(POLL_SECONDS)
    raise RuntimeError("video job polling deadline exceeded")


def _find_gallery_for_run(client: StudioHttp, run_id: str) -> dict[str, Any] | None:
    """Walk the bounded keyset Gallery pages until the target Run is found."""

    cursor: str | None = None
    seen: set[str] = set()
    for _page_number in range(20):
        path = "/api/v1/gallery?limit=200"
        if cursor:
            path += "&cursor=" + quote(cursor, safe="")
        page = client.json("GET", path)
        if not isinstance(page, dict):
            return None
        items = page.get("items") or []
        for item in items:
            if isinstance(item, dict) and item.get("run_id") == run_id:
                return item
        next_cursor = page.get("next_cursor")
        if not isinstance(next_cursor, str) or not next_cursor or next_cursor in seen:
            return None
        seen.add(next_cursor)
        cursor = next_cursor
    return None


async def _database_evidence(config: dict[str, Any], *, run_id: str, job_id: str) -> dict[str, Any]:
    engine = create_async_engine(_database_url(config))
    factory = async_sessionmaker(engine, expire_on_commit=False)
    result: dict[str, Any] = {"run_events": [], "run": {}, "manifest": {}, "output_version": {}, "asset": {}, "gallery": {}}
    try:
        async with factory() as session:
            events = (await session.execute(text("select sequence,event_type,status,payload_json from run_events where run_id=:run_id order by sequence"), {"run_id": run_id})).mappings().all()
            result["run_events"] = [{"sequence": row["sequence"], "event_type": row["event_type"], "status": row["status"], "payload_keys": sorted((row["payload_json"] or {}).keys()) if isinstance(row["payload_json"], dict) else []} for row in events]
            row = (await session.execute(text("select id,status,attempt,prompt_id,manifest_id,output_version_id,output_pending,quarantine_reason from runs where id=:run_id"), {"run_id": run_id})).mappings().first()
            if row is not None:
                result["run"] = {"id": row["id"], "status": row["status"], "attempt": row["attempt"], "prompt_id_present": bool(row["prompt_id"]), "manifest_id": row["manifest_id"], "output_version_id": row["output_version_id"], "output_pending": row["output_pending"], "quarantine_reason": row["quarantine_reason"]}
            row = (await session.execute(text("select workflow_definition_id,workflow_version_id,compiled_graph_hash,compiler_version,immutable from execution_manifests where run_id=:run_id"), {"run_id": run_id})).mappings().first()
            if row is not None:
                result["manifest"] = dict(row)
            row = (await session.execute(text("select id,asset_id,run_id,manifest_id,checksum,provenance_json from output_versions where run_id=:run_id"), {"run_id": run_id})).mappings().first()
            if row is not None:
                result["output_version"] = {"id": row["id"], "asset_id": row["asset_id"], "run_id": row["run_id"], "manifest_id": row["manifest_id"], "checksum": row["checksum"], "provenance_keys": sorted((row["provenance_json"] or {}).keys()) if isinstance(row["provenance_json"], dict) else []}
                row = (await session.execute(text("select id,mime_type,byte_size,width,height,duration_ms,checksum,state,metadata_json,provenance_json from assets where id=:asset_id"), {"asset_id": result["output_version"]["asset_id"]})).mappings().first()
                if row is not None:
                    result["asset"] = {"id": row["id"], "mime_type": row["mime_type"], "byte_size": row["byte_size"], "width": row["width"], "height": row["height"], "duration_ms": row["duration_ms"], "checksum": row["checksum"], "state": row["state"], "metadata_keys": sorted((row["metadata_json"] or {}).keys()) if isinstance(row["metadata_json"], dict) else [], "provenance_keys": sorted((row["provenance_json"] or {}).keys()) if isinstance(row["provenance_json"], dict) else []}
            row = (await session.execute(text("select id,asset_id,output_version_id,run_id,checksum from gallery_items where run_id=:run_id"), {"run_id": run_id})).mappings().first()
            if row is not None:
                result["gallery"] = dict(row)
            row = (await session.execute(text("select id,status,error_code,progress from video_jobs where id=:job_id"), {"job_id": job_id})).mappings().first()
            if row is not None:
                result["video_job_row"] = dict(row)
    finally:
        await engine.dispose()
    return result


def _sanitized_output(value: dict[str, Any]) -> dict[str, Any]:
    output = dict(value)
    output.pop("created_at", None)
    output.pop("updated_at", None)
    output.pop("content_url", None)
    output["prompt_sha256"] = hashlib.sha256(PROMPT.encode("utf-8")).hexdigest()
    poster = output.get("poster")
    if isinstance(poster, dict):
        output["poster"] = {key: poster.get(key) for key in ("enabled", "mode", "asset_id", "source_checksum")}
    return output


def _write_receipt(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)


def run(config_path: Path, receipt_path: Path, *, api_base: str) -> dict[str, Any]:
    config = _load_config(config_path)
    observed_at = datetime.now(timezone.utc).isoformat()
    result: dict[str, Any] = {
        "schema_version": "1.0",
        "kind": "generation-studio-video-h3-formal-e2e",
        "observed_at": observed_at,
        "status": "BLOCKED",
        "scope": {"workspace_id": config.get("workspace_id"), "project_id": config.get("project_id")},
        "selection": {
            "video_profile_id": H3_VIDEO_PROFILE_ID,
            "workflow_selector_id": H3_SELECTOR_ID,
            "workflow_version_id": H3_WORKFLOW_VERSION_ID,
            "workflow_definition_id": H3_WORKFLOW_DEFINITION_ID,
            "render_profile_id": H3_RENDER_PROFILE_ID,
            "generation_model_id": H3_MODEL_ID,
            "adapter_id": H3_ADAPTER_ID,
        },
        "sanitization": {"credentials_tokens_database_url_raw_prompt_absolute_paths": "not recorded"},
    }
    client: StudioHttp | None = None
    try:
        client = _issue_session(config, api_base)
        profile_page = client.json("GET", "/api/v1/video/profiles")
        capability_page = client.json("GET", "/api/v1/video/capabilities")
        profiles = profile_page.get("items", []) if isinstance(profile_page, dict) else []
        capabilities = capability_page.get("capabilities", []) if isinstance(capability_page, dict) else []
        selected = next((item for item in profiles if isinstance(item, dict) and item.get("video_profile_id") == H3_VIDEO_PROFILE_ID), None)
        if selected is None or selected.get("verification") != "verified" or selected.get("enabled") is not True:
            raise RuntimeError("verified H3 Video profile is not advertised")
        result["preflight"] = {"api_base": api_base, "profiles": len(profiles), "capabilities": len(capabilities), "profile_verification": selected.get("verification")}

        stamp = datetime.now(timezone.utc).strftime("%H%M%S")
        # Keep retries/replays on one immutable plan while avoiding a global
        # VideoOutput checksum collision with an earlier accepted smoke that
        # used the same deterministic seed and prompt.
        seed = 20260903 + int(time.time()) % 1_000_000
        plan = client.json("POST", "/api/v1/video/plans/manual", _plan_body(config, f"video-g5-{stamp}-plan", seed=seed), expected={201})
        plan_id = str(plan["video_plan_id"])
        preview = client.json("POST", f"/api/v1/video/plans/{plan_id}/preview", {"idempotency_key": f"video-g5-{stamp}-preview", "expected_plan_checksum": plan["plan_checksum"]})
        application = client.json("POST", f"/api/v1/video/previews/{preview['video_preview_id']}/apply", {"idempotency_key": f"video-g5-{stamp}-apply", "expected_preview_checksum": preview["preview_checksum"], "confirmed": True}, expected={202})
        application_id = str(application["video_application_id"])
        proposal_checksum = str(application["proposal_checksum"])

        cancel_job = client.json("POST", f"/api/v1/video/applications/{application_id}/run", {"idempotency_key": f"video-g5-{stamp}-cancel-run", "proposal_checksum": proposal_checksum}, expected={202})
        cancel_job_id = str(cancel_job["video_job_id"])
        cancel_run_id = str(cancel_job["run_id"])
        cancel_response = client.json("POST", f"/api/v1/video/jobs/{cancel_job_id}/cancel", {"idempotency_key": f"video-g5-{stamp}-cancel"}, expected={202})
        cancel_final, cancel_samples = _wait_job(client, cancel_job_id, deadline=time.monotonic() + 120)
        if cancel_final.get("status") != "cancelled":
            raise RuntimeError("video cancellation did not reach cancelled")
        result["lifecycle_cancel"] = {"plan_id": plan_id, "application_id": application_id, "seed": seed, "job": _short_job(cancel_final), "cancel_response": _short_job(cancel_response), "samples": cancel_samples}

        success_job = client.json("POST", f"/api/v1/video/applications/{application_id}/run", {"idempotency_key": f"video-g5-{stamp}-success-run", "proposal_checksum": proposal_checksum}, expected={202})
        success_job_id = str(success_job["video_job_id"])
        success_run_id = str(success_job["run_id"])
        success_final, success_samples = _wait_job(client, success_job_id, deadline=time.monotonic() + MAX_RUNTIME_SECONDS)
        if success_final.get("status") != "succeeded":
            raise RuntimeError(f"real H3 Video run ended {success_final.get('status')}")
        outputs = success_final.get("outputs") or []
        if not isinstance(outputs, list) or len(outputs) != 1 or not isinstance(outputs[0], dict):
            raise RuntimeError("successful VideoJob did not publish exactly one typed output")
        output = outputs[0]
        asset_id = str(output.get("asset_id") or "")
        output_version_id = str(output.get("output_version_id") or "")
        poster = output.get("poster") if isinstance(output.get("poster"), dict) else {}
        if output.get("mime_type") != "video/mp4" or not output.get("checksum") or poster.get("enabled") is not True or not poster.get("asset_id"):
            raise RuntimeError("video output is missing MP4/checksum/poster evidence")
        content_status, _content_json, content_bytes = client.request("GET", f"/api/v1/assets/{asset_id}/content")
        if content_status != 200 or not content_bytes.startswith(b"\x00\x00\x00") or len(content_bytes) < 16:
            raise RuntimeError("CAS video content could not be downloaded")
        content_checksum = hashlib.sha256(content_bytes).hexdigest()
        if content_checksum != output.get("checksum"):
            raise RuntimeError("CAS content checksum does not match VideoOutput")
        poster_id = str(poster["asset_id"])
        poster_status, _poster_json, poster_bytes = client.request("GET", f"/api/v1/assets/{poster_id}/content")
        if poster_status != 200 or not poster_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
            raise RuntimeError("poster CAS content is unavailable or not PNG")
        gallery = _find_gallery_for_run(client, success_run_id)
        if gallery is None:
            raise RuntimeError("successful Video output is not present in Gallery")
        result["lifecycle_success"] = {"seed": seed, "job": _short_job(success_final), "samples": success_samples, "output": _sanitized_output(output), "cas": {"asset_id": asset_id, "http": content_status, "byte_size": len(content_bytes), "sha256": content_checksum, "mime_type": output.get("mime_type")}, "poster": {"asset_id": poster_id, "http": poster_status, "byte_size": len(poster_bytes), "sha256": hashlib.sha256(poster_bytes).hexdigest()}, "gallery": {"gallery_id": gallery.get("gallery_id"), "run_id": gallery.get("run_id"), "asset_id": gallery.get("asset_id"), "output_version_id": gallery.get("output_version_id"), "checksum": gallery.get("checksum")}}

        # Reload gate: issue a fresh bootstrap session and hydrate only the
        # durable VideoJob/CAS/Gallery projections; no in-process state is
        # reused for these reads.
        reloaded = _issue_session(config, api_base)
        reload_job = reloaded.json("GET", f"/api/v1/video/jobs/{success_job_id}")
        reload_content_status, _reload_json, reload_bytes = reloaded.request("GET", f"/api/v1/assets/{asset_id}/content")
        reload_gallery = _find_gallery_for_run(reloaded, success_run_id)
        if not isinstance(reload_job, dict) or reload_job.get("status") != "succeeded" or reload_content_status != 200 or hashlib.sha256(reload_bytes).hexdigest() != content_checksum or not isinstance(reload_gallery, dict):
            raise RuntimeError("fresh-session reload did not reproduce durable video output")
        result["reload"] = {"job_status": reload_job.get("status"), "job_id": reload_job.get("video_job_id"), "run_id": reload_job.get("run_id"), "asset_id": asset_id, "output_version_id": output_version_id, "content_http": reload_content_status, "checksum_match": True, "gallery_id": reload_gallery.get("gallery_id")}

        result["database"] = asyncio.run(_database_evidence(config, run_id=success_run_id, job_id=success_job_id))
        db = result["database"]
        manifest = db.get("manifest") or {}
        if manifest.get("workflow_version_id") != H3_WORKFLOW_VERSION_ID or manifest.get("compiled_graph_hash") != H3_COMPILED_GRAPH_HASH or manifest.get("immutable") is not True:
            raise RuntimeError("execution manifest provenance does not match the verified H3 workflow")
        asset = db.get("asset") or {}
        if asset.get("state") != "ready" or asset.get("checksum") != content_checksum or asset.get("mime_type") != "video/mp4":
            raise RuntimeError("database CAS asset provenance is not ready/exact")
        result["provenance"] = {"run_id": success_run_id, "manifest_id": output.get("manifest_id"), "output_version_id": output_version_id, "asset_id": asset_id, "workflow_version_id": manifest.get("workflow_version_id"), "compiled_graph_hash": manifest.get("compiled_graph_hash"), "run_event_statuses": [item.get("status") for item in db.get("run_events", [])]}
        result["status"] = "PASS"
    except Exception as exc:
        result["status"] = "BLOCKED"
        result["blocking"] = {"code": type(exc).__name__, "message": str(exc), "unlock": "Restore the server-owned H3 model/runtime mapping and rerun with a new idempotency key."}
    _write_receipt(receipt_path, result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT)
    parser.add_argument("--api-base", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    result = run(args.config.resolve(), args.receipt.resolve(), api_base=args.api_base)
    print(json.dumps({"status": result["status"], "receipt": str(args.receipt.resolve())}, ensure_ascii=False))
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
