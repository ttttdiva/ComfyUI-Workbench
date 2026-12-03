"""Pika Relay T2VA の登録・技術proof・限定昇格operator。"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.util
import json
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path

from generation_studio.comfy import comfy_unet_model_id
from generation_studio.h3_pika_relay import candidate_workflow_definition
from generation_studio.workflow import WorkflowRegistry, validate_api_graph


def build_registration(method="pika_h3_flex", hires=True, *, upscaler="animesr"):
    if method != "pika_h3_flex" or hires is not True or upscaler != "animesr":
        raise ValueError("unsupported C profile")
    definition = candidate_workflow_definition()
    graph = validate_api_graph(definition.graph_template, allow_empty=False)
    record = WorkflowRegistry().register(definition)
    if record.compiled_graph != graph:
        raise ValueError("compiled graph mismatch")
    return {
        "status": "unverified",
        "enabled": False,
        "definition_hash": record.definition_hash,
        "compiled_graph_hash": record.compiled_graph_hash,
        "registration_payload": {**definition.model_dump(mode="json"), "api_graph": graph},
        "profile": {
            "generation_model_ids": [comfy_unet_model_id(graph["1"]["inputs"]["unet_name"])]
        },
    }


async def register_candidate(
    registry, scope, *, method: str, hires: bool, upscaler: str = "animesr"
) -> dict:
    """既存Registry APIのみを呼び、未検証profile案を返す。昇格は行わない。"""
    plan = build_registration(method, hires, upscaler=upscaler)
    key = f"h3-relay-{method}-{int(hires)}-{plan['compiled_graph_hash'][:16]}"
    version = await registry.create_definition(
        scope, plan["registration_payload"], idempotency_key=key
    )
    if (
        version.get("compiled_graph_hash") != plan["compiled_graph_hash"]
        or version.get("definition_hash") != plan["definition_hash"]
    ):
        raise ValueError("Registryが返した定義またはgraph hashが候補と一致しません")
    return {"version": version, "profile": plan["profile"]}


async def stage_candidate(
    session, scope, *, method: str, hires: bool, version_id: str, read_only: bool = False
) -> dict:
    """同一scopeの固定versionに無効profileだけを追加。transactionは呼出元が所有。"""

    from generation_studio.core import _workflow_selector_id
    from generation_studio.models import RenderProfileRecord, VideoProfileRecord, WorkflowVersion
    from generation_studio.workflow import _assert_immutable_hashes
    from sqlalchemy import select

    plan = build_registration(method, hires)
    if not scope.can_admin() or not isinstance(version_id, str) or not version_id:
        raise ValueError("管理者scopeまたは固定versionが不一致です")
    workflow = await session.scalar(
        select(WorkflowVersion)
        .where(
            WorkflowVersion.id == version_id,
            WorkflowVersion.workspace_id == scope.workspace_id,
            WorkflowVersion.project_id == scope.project_id,
        )
        .with_for_update()
    )
    if workflow is None or workflow.immutable is not True:
        raise ValueError("固定workflowがありません")
    _assert_immutable_hashes(workflow)
    semantic = workflow.studio_definition_json or {}
    expected = {
        key: value for key, value in plan["registration_payload"].items() if key != "api_graph"
    }
    if (
        workflow.definition_hash != plan["definition_hash"]
        or workflow.compiled_graph_hash != plan["compiled_graph_hash"]
        or workflow.compiled_graph_json != plan["registration_payload"]["api_graph"]
        or json.dumps(semantic, sort_keys=True, allow_nan=False)
        != json.dumps(expected, sort_keys=True, allow_nan=False)
    ):
        raise ValueError("登録versionが固定候補と一致しません")
    token = hashlib.sha256(version_id.encode()).hexdigest()[:20]
    render_id, video_id = "rpf_pikarelay_" + token, "vpf_pikarelay_" + token
    selector_id = _workflow_selector_id(version_id, render_id)
    existing_render = await session.scalar(
        select(RenderProfileRecord).where(RenderProfileRecord.id == render_id).with_for_update()
    )
    existing_video = await session.scalar(
        select(VideoProfileRecord).where(VideoProfileRecord.id == video_id).with_for_update()
    )
    if existing_render is not None or existing_video is not None:
        if (
            existing_render is None
            or existing_video is None
            or existing_render.workspace_id != scope.workspace_id
            or existing_video.workspace_id != scope.workspace_id
            or existing_render.project_id != scope.project_id
            or existing_video.project_id != scope.project_id
            or existing_render.workflow_version_id != version_id
            or existing_video.workflow_version_id != version_id
            or existing_video.workflow_selector_id != selector_id
            or existing_video.render_profile_id != render_id
            or existing_render.enabled is not False
            or existing_video.enabled is not False
            or existing_render.verification != "unverified"
            or existing_video.verification != "unverified"
            or existing_render.required_models_json
            != plan["registration_payload"]["required_models"]
            or existing_render.required_custom_nodes_json
            != plan["registration_payload"]["required_custom_nodes"]
            or existing_render.capability_ids_json != []
            or existing_video.pipeline_preset_ids_json != []
            or existing_video.purpose != "video_prompt"
            or existing_video.supported_codecs_json != ["h264"]
            or existing_video.supports_audio is not True
            or existing_video.supports_poster is not True
            or existing_video.generation_model_ids_json != plan["profile"]["generation_model_ids"]
            or existing_video.adapter_ids_json != ["wad_h3_native_20260906"]
            or existing_video.supported_binding_roles_json != []
            or existing_render.evidence_json
            != {
                "source": "h3_pika_relay_operator_candidate",
                "compiled_graph_hash": plan["compiled_graph_hash"],
                "selector_id": selector_id,
            }
        ):
            raise ValueError("既存profileが同じ未検証候補ではありません")
        status = "ALREADY_STAGED_DISABLED"
    else:
        if read_only:
            raise ValueError("staged candidate is missing")
        session.add(
            RenderProfileRecord(
                id=render_id,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                label="Pika Relay T2VA candidate",
                workflow_version_id=version_id,
                required_models_json=plan["registration_payload"]["required_models"],
                required_custom_nodes_json=plan["registration_payload"]["required_custom_nodes"],
                capability_ids_json=[],
                enabled=False,
                verification="unverified",
                evidence_json={
                    "source": "h3_pika_relay_operator_candidate",
                    "compiled_graph_hash": plan["compiled_graph_hash"],
                    "selector_id": selector_id,
                },
            )
        )
        session.add(
            VideoProfileRecord(
                id=video_id,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                label="Pika Relay T2VA candidate",
                purpose="video_prompt",
                workflow_selector_id=selector_id,
                workflow_version_id=version_id,
                render_profile_id=render_id,
                generation_model_ids_json=plan["profile"]["generation_model_ids"],
                adapter_ids_json=["wad_h3_native_20260906"],
                pipeline_preset_ids_json=[],
                supported_binding_roles_json=[],
                supported_codecs_json=["h264"],
                supports_audio=True,
                supports_poster=True,
                verification="unverified",
                enabled=False,
            )
        )
        status = "STAGED_DISABLED_UNVERIFIED"
    return {
        "status": status,
        "workflow_version_id": version_id,
        "render_profile_id": render_id,
        "video_profile_id": video_id,
        "selector_id": selector_id,
    }


def promotion_digest(*, method: str, hires: bool, version_id: str, proof_key: str) -> str:
    from generation_studio.domain import body_digest

    plan = build_registration(method, hires)
    return body_digest(
        {
            "version_id": version_id,
            "method": method,
            "hires": hires,
            "proof_key": proof_key,
            "source_hash": plan["compiled_graph_hash"],
        }
    )


async def promote_candidate(
    session,
    scope,
    *,
    method: str,
    hires: bool,
    version_id: str,
    adapter,
    intent: dict,
    proof_key: str,
    config: dict,
    idempotency_key: str,
) -> dict:
    """Enable only the exact staged candidate after rechecking the Registry smoke."""
    import re
    from collections.abc import Mapping

    from generation_studio.core import _workflow_selector_id
    from generation_studio.h3_pika_relay_runtime import check_dependencies, collect_technical_proof
    from generation_studio.models import (
        RenderProfileRecord,
        VideoCapabilityRecord,
        VideoProfileRecord,
        WorkflowCapability,
        WorkflowDefinition,
        WorkflowVersion,
    )
    from generation_studio.workflow import PostgresWorkflowRegistry
    from sqlalchemy import select

    if not scope.can_admin() or not isinstance(version_id, str) or not version_id:
        raise ValueError("invalid scope or version")
    if not isinstance(idempotency_key, str) or not re.fullmatch(
        r"[A-Za-z0-9_.:-]{8,128}", idempotency_key
    ):
        raise ValueError("invalid idempotency key")
    plan = build_registration(method, hires)
    digest = promotion_digest(
        method=method, hires=hires, version_id=version_id, proof_key=proof_key
    )
    registry = PostgresWorkflowRegistry(None)
    replay = await registry._replay(
        session, scope, idempotency_key, "h3_pika_relay_promotion", digest
    )
    if replay is not None:
        return replay
    await registry._load_version(session, scope, version_id, lock=True)
    staged = await stage_candidate(
        session, scope, method=method, hires=hires, version_id=version_id, read_only=True
    )

    async def scoped(cls, identifier):
        return await session.scalar(
            select(cls)
            .where(
                cls.id == identifier,
                cls.workspace_id == scope.workspace_id,
                cls.project_id == scope.project_id,
            )
            .with_for_update()
        )

    workflow = await scoped(WorkflowVersion, version_id)
    definition = await scoped(WorkflowDefinition, workflow.definition_id)
    render = await scoped(RenderProfileRecord, staged["render_profile_id"])
    video = await scoped(VideoProfileRecord, staged["video_profile_id"])
    smoke = await session.scalar(
        select(WorkflowCapability)
        .where(
            WorkflowCapability.workflow_version_id == version_id,
            WorkflowCapability.capability == "runtime_smoke",
        )
        .with_for_update()
    )
    if (
        definition is None
        or definition.active_version_id != version_id
        or smoke is None
        or smoke.available is not True
        or not isinstance(smoke.evidence_json, Mapping)
        or smoke.evidence_json.get("status") != "verified"
    ):
        raise ValueError("verified active Registry smoke is required")
    checked = await collect_technical_proof(
        adapter=adapter,
        intent=intent,
        version_id=version_id,
        source_hash=plan["compiled_graph_hash"],
        proof_key=proof_key,
    )
    if any(smoke.evidence_json.get(k) != checked[k] for k in checked):
        raise ValueError("Registry smoke differs from live proof")
    hashes = await check_dependencies(config)
    selector_id = _workflow_selector_id(version_id, staged["render_profile_id"])
    names = ["text_to_video", "poster_generation", "cancel", "retry"]
    capabilities = list(
        (
            await session.scalars(
                select(VideoCapabilityRecord)
                .where(
                    VideoCapabilityRecord.workspace_id == scope.workspace_id,
                    VideoCapabilityRecord.project_id == scope.project_id,
                    VideoCapabilityRecord.name.in_(names),
                )
                .with_for_update()
            )
        ).all()
    )
    if (
        len(capabilities) != len(names)
        or {row.name for row in capabilities} != set(names)
        or any(row.enabled is not True or row.verification != "verified" for row in capabilities)
    ):
        raise ValueError("verified video capabilities are incomplete")
    for row in capabilities:
        for field, addition in (
            ("workflow_selector_ids_json", selector_id),
            ("workflow_version_ids_json", version_id),
            ("render_profile_ids_json", render.id),
            ("generation_model_ids_json", plan["profile"]["generation_model_ids"][0]),
            ("adapter_ids_json", "wad_h3_native_20260906"),
        ):
            setattr(row, field, list(dict.fromkeys([*(getattr(row, field) or []), addition])))
    render.capability_ids_json = [row.id for row in capabilities]
    render.evidence_json = {
        **render.evidence_json,
        "source": "h3_pika_relay_operator_runtime",
        "relay_runtime_proof": checked,
        "dependency_sha256": hashes,
    }
    render.enabled = video.enabled = True
    render.verification = video.verification = "verified"
    result = {
        "status": "PROMOTED",
        "selector_id": selector_id,
        "workflow_version_id": version_id,
        "video_profile_id": video.id,
        "render_profile_id": render.id,
        "prompt_id": checked["prompt_id"],
        "output_sha256": checked["output_sha256"],
    }
    session.add(
        registry._idempotency_row(scope, idempotency_key, digest, "h3_pika_relay_promotion", result)
    )
    await session.flush()
    return result


def _scope_helper():
    path = Path(__file__).resolve().parent / "video-provision-fl2va.py"
    spec = importlib.util.spec_from_file_location("pika_relay_scope", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("scope helper unavailable")
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    return helper


def receipt_path(proof_key: str) -> Path:
    if not isinstance(proof_key, str) or not re.fullmatch(r"[A-Za-z0-9_-]{8,64}", proof_key):
        raise ValueError("invalid proof key")
    return (
        Path(__file__).resolve().parents[1]
        / ".runtime"
        / "qa"
        / "h3-pika-relay-C"
        / "technical-proof"
        / (proof_key + ".json")
    )


async def run_action(args) -> dict:
    from generation_studio.comfy import HttpComfyAdapter
    from generation_studio.database import create_engine, create_session_factory
    from generation_studio.h3_pika_relay_runtime import (
        check_capabilities,
        check_dependencies,
        collect_technical_proof,
        submit_technical_proof,
        update_intent,
    )
    from generation_studio.video import PostgresVideoWorkflowRegistry
    from generation_studio.workflow import PostgresWorkflowRegistry

    helper = _scope_helper()
    config, scope = helper._server_issued_scope(args.config, require_write=True)
    if not scope.can_admin():
        raise ValueError("administrator scope required")
    engine = create_engine(helper._database_url(config))
    factory = create_session_factory(engine)
    registry = PostgresWorkflowRegistry(factory)
    method, hires = "pika_h3_flex", True
    old_root = os.environ.get("GENERATION_STUDIO_COMFY_ROOT")
    try:
        if args.action == "register":
            return await register_candidate(registry, scope, method=method, hires=hires)
        if not args.workflow_version_id:
            raise ValueError("workflow version is required")
        version_id = args.workflow_version_id
        if args.action == "stage":
            async with factory() as session, session.begin():
                return await stage_candidate(
                    session, scope, method=method, hires=hires, version_id=version_id
                )
        if not args.proof_key:
            raise ValueError("proof key is required")
        path = receipt_path(args.proof_key)
        if args.action == "promote":
            if not isinstance(args.idempotency_key, str) or not re.fullmatch(
                r"[A-Za-z0-9_.:-]{8,100}", args.idempotency_key
            ):
                raise ValueError("invalid idempotency key")
            digest = promotion_digest(
                method=method, hires=hires, version_id=version_id, proof_key=args.proof_key
            )
            async with factory() as session:
                replay = await registry._replay(
                    session, scope, args.idempotency_key, "h3_pika_relay_promotion", digest
                )
            if replay is not None:
                return replay
        config_root = config.get("comfy_root")
        host, port = config.get("comfy_host") or "127.0.0.1", int(config.get("comfy_port") or 8188)
        if (
            not isinstance(config_root, str)
            or not config_root
            or host not in ("127.0.0.1", "localhost")
            or port != 8188
        ):
            raise ValueError("known local Comfy root and endpoint required")
        os.environ["GENERATION_STUDIO_COMFY_ROOT"] = config_root
        adapter = HttpComfyAdapter(f"http://{host}:{port}")
        plan = build_registration()
        version = await registry.get_version(scope, version_id)
        expected = {k: v for k, v in plan["registration_payload"].items() if k != "api_graph"}
        if (
            version.get("immutable") is not True
            or version.get("definition_hash") != plan["definition_hash"]
            or version.get("compiled_graph_hash") != plan["compiled_graph_hash"]
            or version.get("compiled_graph") != plan["registration_payload"]["api_graph"]
            or version.get("studio_definition") != expected
        ):
            raise ValueError("immutable version mismatch")
        async with factory() as session, session.begin():
            await stage_candidate(
                session, scope, method=method, hires=hires, version_id=version_id, read_only=True
            )
        check_capabilities(await adapter.capabilities())
        dependency_hashes = await check_dependencies(config)
        source_hash = plan["compiled_graph_hash"]
        if args.action == "run-proof":
            if not path.exists():
                queue = await adapter.queue()
                if (
                    not isinstance(queue, dict)
                    or queue.get("queue_running") != []
                    or queue.get("queue_pending") != []
                ):
                    raise ValueError("Comfy queue busy or unavailable")
            intent = await submit_technical_proof(
                adapter=adapter,
                path=path,
                version_id=version_id,
                source_hash=source_hash,
                proof_key=args.proof_key,
            )
            deadline = asyncio.get_running_loop().time() + 1800
            while True:
                history = await adapter.history(intent["prompt_id"])
                status = history.get("status") if isinstance(history, dict) else None
                if isinstance(status, dict) and status.get("completed") is True:
                    break
                if isinstance(status, dict) and status.get("status_str") in ("error", "failed"):
                    raise ValueError("proof failed; intent retained")
                if asyncio.get_running_loop().time() >= deadline:
                    return {"status": "PENDING", "prompt_id": intent["prompt_id"]}
                await asyncio.sleep(5)
            media = {}
            evidence = await collect_technical_proof(
                adapter=adapter,
                intent=intent,
                version_id=version_id,
                source_hash=source_hash,
                proof_key=args.proof_key,
                details=media,
            )
            intent.update(
                state="completed",
                evidence=evidence,
                media=media,
                dependency_sha256=dependency_hashes,
            )
            update_intent(path, intent)
            return {"status": "PROOF_RECHECKED", **evidence}
        if args.action != "promote" or not args.idempotency_key:
            raise ValueError("promotion requires idempotency key")
        intent = json.loads(path.read_text(encoding="utf-8"))
        if intent.get("state") != "completed":
            raise ValueError("completed proof required")
        media = {}
        evidence = await collect_technical_proof(
            adapter=adapter,
            intent=intent,
            version_id=version_id,
            source_hash=source_hash,
            proof_key=args.proof_key,
            details=media,
        )
        if (
            intent.get("evidence") != evidence
            or intent.get("media") != media
            or intent.get("dependency_sha256") != dependency_hashes
        ):
            raise ValueError("proof receipt differs from live evidence")
        validation = await registry.validate(scope, version_id, adapter=adapter)
        if validation.get("preflight") != "ready":
            raise ValueError("workflow preflight blocked")
        await registry.verify(
            scope,
            version_id,
            evidence,
            adapter=adapter,
            idempotency_key=args.idempotency_key + ":verify",
        )
        async with factory() as session, session.begin():
            result = await promote_candidate(
                session,
                scope,
                method=method,
                hires=hires,
                version_id=version_id,
                adapter=adapter,
                intent=intent,
                proof_key=args.proof_key,
                config=config,
                idempotency_key=args.idempotency_key,
            )

            @asynccontextmanager
            async def same_session():
                yield session

            allowed = {
                x.strip()
                for x in os.environ.get("GENERATION_STUDIO_VERIFIED_VIDEO_SELECTOR_IDS", "").split(
                    ","
                )
                if x.strip()
            }
            selectors = PostgresVideoWorkflowRegistry(same_session, allowed_selector_ids=allowed)
            selected = await selectors.resolve_video_selector(
                scope,
                result["selector_id"],
                workflow_version_id=version_id,
                model_id=plan["profile"]["generation_model_ids"][0],
                adapter_id="wad_h3_native_20260906",
            )
            candidate = selected.evidence.get("h3_candidate") or {}
            if (
                selected.evidence.get("profile_id") != result["video_profile_id"]
                or selected.evidence.get("h3_mode") != "T2VA"
                or selected.evidence.get("supported_binding_roles")
                or candidate.get("generation_method") != method
                or candidate.get("relay_hires") is not True
                or candidate.get("variant_group") != "h3_t2va_960x544_124f"
                or candidate.get("verified_canvas")
                != {
                    "width": 960,
                    "height": 544,
                    "frame_count": 124,
                    "fps": 24,
                    "final_width": 1920,
                    "final_height": 1088,
                }
                or selected.evidence.get("video_vae_id", "official") != "official"
            ):
                raise ValueError("post-promotion readback mismatch")
            return result
    finally:
        await engine.dispose()
        if old_root is None:
            os.environ.pop("GENERATION_STUDIO_COMFY_ROOT", None)
        else:
            os.environ["GENERATION_STUDIO_COMFY_ROOT"] = old_root


def main():
    parser = argparse.ArgumentParser(description="Pika Relay T2VA 固定候補operator")
    parser.add_argument("action", choices=("plan", "register", "stage", "run-proof", "promote"))
    parser.add_argument("--workflow-version-id")
    parser.add_argument("--proof-key")
    parser.add_argument("--idempotency-key")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "runtime"
        / "generation-studio"
        / "config.json",
    )
    args = parser.parse_args()
    result = build_registration() if args.action == "plan" else asyncio.run(run_action(args))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
