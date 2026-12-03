"""Qwen Image 2.1 workflow の状態確認と正式 runtime verify。既定は読み取り専用。"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import re
import sys
import time
from pathlib import Path

import httpx
from generation_studio.comfy import HttpComfyAdapter
from generation_studio.qwen_image21_comfy_profiles import (
    QWEN_IMAGE21_COMFY_LORA_LICENSE_NOTE,
    QWEN_IMAGE21_COMFY_PROFILES,
)
from generation_studio.qwen_image21_comfy_workflows import (
    bind_qwen_image21_comfy_graph,
    qwen_image21_comfy_workflow_definition,
)
from generation_studio.workflow import canonical_json, definition_semantic_payload
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OLD_LORA_LICENSE_NOTE = (
    "LoRA license is undeclared on Hugging Face and Civitai metadata is "
    "unreachable (403); the license is unconfirmed and is not guessed."
)


def digest(value):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


async def provision(
    api, comfy, adapter, *, apply=False, reference_prompt_id=None, history_ids=None,
    reference_input_name=None,
):
    """明示 apply のみ登録・Comfy smoke・verify を行う。"""
    if reference_input_name is not None and (
        not re.fullmatch(r"[A-Za-z0-9_.-]+", reference_input_name)
        or ".." in reference_input_name
    ):
        raise ValueError("invalid reference input name")
    definitions = (await api.get("/api/v1/workflow-definitions")).raise_for_status().json()
    scope = (await api.get("/api/v1/auth/session")).raise_for_status().json()
    reference = None
    if apply and reference_prompt_id and not reference_input_name:
        history = (await comfy.get("/history/" + reference_prompt_id)).raise_for_status().json()
        image = history[reference_prompt_id]["outputs"]["8"]["images"][0]
        reference = (await comfy.get("/view", params=image)).raise_for_status().content
    failures = 0
    for profile in QWEN_IMAGE21_COMFY_PROFILES.values():
        for operation in ("t2i", "image_edit"):
            definition = qwen_image21_comfy_workflow_definition(profile, operation)
            expected = digest(definition_semantic_payload(definition))
            matches = [d for d in definitions if d.get("name") == definition.name]
            versions = [
                v
                for d in matches
                for v in d.get("versions", [])
                if v.get("definition_hash") == expected
            ]
            if len(matches) > 1 or len(versions) > 1:
                print(f"{profile.key}:{operation} ambiguous or mismatched definition", flush=True)
                failures += 1
                continue
            if matches and not versions:
                # 既知の旧 LoRA 注記だけを置換した版に限定する。
                if not apply or not profile.has_lora:
                    print(f"{profile.key}:{operation} ambiguous or mismatched definition", flush=True)
                    failures += 1
                    continue
                old_definition = definition.model_copy(update={
                    "description": definition.description.replace(
                        QWEN_IMAGE21_COMFY_LORA_LICENSE_NOTE, OLD_LORA_LICENSE_NOTE
                    )
                })
                old_hash = digest(definition_semantic_payload(old_definition))
                old_versions = [v for v in matches[0].get("versions", []) if v.get("definition_hash") == old_hash]
                if len(old_versions) != 1 or old_hash == expected:
                    print(f"{profile.key}:{operation} ambiguous or mismatched definition", flush=True)
                    failures += 1
                    continue
                old_row = (await api.get("/api/v1/workflow-versions/" + old_versions[0]["workflow_version_id"])).raise_for_status().json()
                if old_row.get("compiled_graph_hash") != digest(definition.graph_template):
                    print(f"{profile.key}:{operation} mismatched graph", flush=True)
                    failures += 1
                    continue
                payload = {"workspace_id": scope["workspace_id"], "project_id": scope["project_id"], "studio_definition": definition.model_dump(mode="json")}
                response = await api.post(
                    "/api/v1/workflow-definitions/" + matches[0]["workflow_definition_id"] + "/versions",
                    json=payload,
                    headers={"Idempotency-Key": f"qwen21-version-{profile.key}-{operation}-{expected}"},
                )
                response.raise_for_status()
                created = response.json()
                if created.get("definition_hash") != expected or created.get("compiled_graph_hash") != digest(definition.graph_template):
                    raise ValueError("registered workflow hash mismatch")
                versions = [created]
            if not versions:
                if not apply:
                    print(f"{profile.key}:{operation} missing", flush=True)
                    continue
                payload = {"workspace_id": scope["workspace_id"], "project_id": scope["project_id"], "studio_definition": definition.model_dump(mode="json")}
                response = await api.post(
                    "/api/v1/workflow-definitions",
                    json=payload,
                    headers={"Idempotency-Key": f"qwen21-provision-{profile.key}-{operation}"},
                )
                response.raise_for_status()
                versions = [response.json()]
            version = versions[0]
            print(
                f"{profile.key}:{operation} {version['workflow_version_id']} {version['verification']} active={version['active']}",
                flush=True,
            )
            if not apply or (version["verification"] == "verified" and version["active"]):
                continue
            try:
                preflight = (
                    (
                        await api.post(
                            "/api/v1/workflow-versions/"
                            + version["workflow_version_id"]
                            + "/validate"
                        )
                    )
                    .raise_for_status()
                    .json()
                )
                if preflight.get("preflight") != "ready":
                    print(
                        f"blocked {profile.key}:{operation}: "
                        f"{preflight.get('missing_capabilities', [])}",
                        file=sys.stderr,
                        flush=True,
                    )
                    failures += 1
                    continue
                row = (
                    (await api.get("/api/v1/workflow-versions/" + version["workflow_version_id"]))
                    .raise_for_status()
                    .json()
                )
                prior_id = (history_ids or {}).get(f"{profile.key}:{operation}")
                if prior_id:
                    history = (await comfy.get("/history/" + prior_id)).raise_for_status().json()[prior_id]
                    if history.get("status", {}).get("status_str") != "success":
                        raise RuntimeError("Comfy history is not successful")
                    image = dict(history["outputs"]["8"]["images"][0])
                    output = (await comfy.get("/view", params=image)).raise_for_status().content
                    image["subfolder"] = image.get("subfolder", "").replace("\\", "/")
                    evidence = {"prompt_id": prior_id, "source_hash": row["compiled_graph_hash"],
                                "compiled_graph_hash": row["compiled_graph_hash"],
                                "output_reference": {"node_id": "8", **image},
                                "output_sha256": hashlib.sha256(output).hexdigest()}
                    result = await api.post("/api/v1/workflow-versions/" + version["workflow_version_id"] + "/verify",
                                            json=evidence, headers={"Idempotency-Key": "qwen21-provision-verify-" + prior_id})
                    result.raise_for_status()
                    print(f"verified {profile.key}:{operation} prompt_id={prior_id}", flush=True)
                    continue
                caps = await adapter.capabilities()
                names = []
                if operation == "image_edit" and reference_input_name:
                    names = [reference_input_name]
                elif operation == "image_edit":
                    if reference is None:
                        buf = io.BytesIO()
                        Image.new("RGB", (512, 512), "skyblue").save(buf, format="PNG")
                        reference = buf.getvalue()
                    upload = await comfy.post(
                        "/upload/image",
                        files={"image": ("qwen21-provision-reference.png", reference, "image/png")},
                        data={"type": "input", "overwrite": "false"},
                    )
                    upload.raise_for_status()
                    uploaded = upload.json()
                    names = ["/".join(filter(None, (uploaded.get("subfolder"), uploaded["name"])))]
                selection = {
                    "engine_id": profile.engine_id,
                    "family_id": profile.family_id,
                    "model_id": profile.model_id,
                    "selection_id": profile.image_model_selection_id,
                    "operation": operation,
                }
                settings = {
                    "prompt": "A woman reading a book in a sunlit cafe",
                    "steps": 4,
                    "cfg": 3,
                    "sampler_name": "euler",
                    "scheduler": "simple",
                }
                if operation == "t2i":
                    settings.update(width=512, height=512)
                if profile.has_lora:
                    settings["lora_strength"] = 0.8
                graph = bind_qwen_image21_comfy_graph(
                    row["compiled_graph"],
                    selection=selection,
                    settings=settings,
                    capabilities=caps,
                    runtime_bindings=row["studio_definition"]["runtime_bindings"],
                    reference_image_names=names,
                    reference_dimensions={"width": 512, "height": 512} if names else None,
                )
                submitted = (
                    (await comfy.post("/prompt", json={"prompt": graph})).raise_for_status().json()
                )
                prompt_id = submitted["prompt_id"]
                deadline = time.monotonic() + 900
                while time.monotonic() < deadline:
                    history = (
                        (await comfy.get("/history/" + prompt_id))
                        .raise_for_status()
                        .json()
                        .get(prompt_id)
                    )
                    if history and history.get("status", {}).get("completed"):
                        break
                    await asyncio.sleep(2)
                else:
                    raise RuntimeError("Comfy timeout")
                if history["status"].get("status_str") != "success":
                    raise RuntimeError("Comfy execution failed")
                image = history["outputs"]["8"]["images"][0]
                output = (await comfy.get("/view", params=image)).raise_for_status().content
                if operation == "t2i":
                    reference = output
                normalized_image = dict(image)
                normalized_image["subfolder"] = normalized_image.get("subfolder", "").replace(
                    "\\", "/"
                )
                evidence = {
                    "prompt_id": prompt_id,
                    "source_hash": row["compiled_graph_hash"],
                    "compiled_graph_hash": row["compiled_graph_hash"],
                    "output_reference": {"node_id": "8", **normalized_image},
                    "output_sha256": hashlib.sha256(output).hexdigest(),
                }
                result = await api.post(
                    "/api/v1/workflow-versions/" + version["workflow_version_id"] + "/verify",
                    json=evidence,
                    headers={"Idempotency-Key": "qwen21-provision-verify-" + prompt_id},
                )
                result.raise_for_status()
                print(f"verified {profile.key}:{operation} prompt_id={prompt_id}", flush=True)
            except (httpx.HTTPError, RuntimeError, KeyError, ValueError) as exc:
                print(
                    f"failed {profile.key}:{operation}: {type(exc).__name__}",
                    file=sys.stderr,
                    flush=True,
                )
                failures += 1
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--apply", action="store_true")
    parser.add_argument("--reference-prompt-id", help="image-edit smoke に使用する Comfy 成功履歴")
    parser.add_argument("--reference-input-name", help="既存の 512x512 Comfy input 名（upload しない）")
    parser.add_argument("--history-receipt", type=Path, help="成功済み smoke の receipt")
    args = parser.parse_args()

    async def run():
        config = json.loads(
            (ROOT / "runtime/generation-studio/config.json").read_text(encoding="utf-8-sig")
        )
        async with (
            httpx.AsyncClient(
                base_url="http://127.0.0.1:8000", timeout=120, trust_env=False
            ) as api,
            httpx.AsyncClient(
                base_url="http://127.0.0.1:8188", timeout=120, trust_env=False
            ) as comfy,
        ):
            auth = (
                (
                    await api.post(
                        "/api/v1/auth/session",
                        json={
                            "schema_version": "1.0",
                            "grant_type": "bootstrap_token",
                            "bootstrap_token": config["bootstrap_token"],
                        },
                    )
                )
                .raise_for_status()
                .json()
            )
            api.headers["Authorization"] = "Bearer " + auth["access_token"]
            return await provision(
                api,
                comfy,
                HttpComfyAdapter("http://127.0.0.1:8188"),
                apply=args.apply,
                reference_prompt_id=args.reference_prompt_id,
                reference_input_name=args.reference_input_name,
                history_ids={w["profile_operation"]: w["smoke_prompt_id"] for w in json.loads(args.history_receipt.read_text(encoding="utf8"))["workflow_versions"]} if args.history_receipt else None,
            )

    try:
        return int(asyncio.run(run()) > 0)
    except (httpx.HTTPError, OSError, ValueError, KeyError):
        print("状態確認または認証に失敗しました。", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
