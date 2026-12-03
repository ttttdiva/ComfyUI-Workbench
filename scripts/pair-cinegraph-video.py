"""既存の限定CineGraph接続へ、検証済み動画pinを明示追加する。"""

import argparse
import asyncio
import ctypes
import hashlib
import hmac
import json
import sys
from pathlib import Path
from urllib.parse import quote

from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages"))
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.models import CompanionConnection
from generation_studio.video import PostgresVideoWorkflowRegistry

PIN_KEYS = (
    "workflow_selector_id",
    "workflow_version_id",
    "render_profile_id",
    "generation_model_id",
    "adapter_id",
    "workflow_hash",
    "compiled_graph_hash",
)


def entropy(config):
    values = [
        config[key]
        for key in (
            "url",
            "connection_id",
            "workspace_id",
            "project_id",
            "preset_id",
            "preset_revision_id",
            "image_contract_sha",
            "session_contract",
        )
    ]
    if config.get("video_pin"):
        values.extend(config["video_pin"][key] for key in PIN_KEYS)
    for model, pin in sorted(config.get("feihou_video_pins", {}).items()):
        values.append(model)
        values.extend(pin[key] for key in PIN_KEYS)
    return hashlib.sha256("\n".join(values).encode()).digest()


def dpapi(data, binding, *, protect=False):
    class Blob(ctypes.Structure):
        _fields_ = [("size", ctypes.c_uint32), ("data", ctypes.POINTER(ctypes.c_ubyte))]

    source, salt = ctypes.create_string_buffer(data), ctypes.create_string_buffer(binding)
    incoming = Blob(len(data), ctypes.cast(source, ctypes.POINTER(ctypes.c_ubyte)))
    ent = Blob(len(binding), ctypes.cast(salt, ctypes.POINTER(ctypes.c_ubyte)))
    outgoing = Blob()
    crypt, kernel = (
        ctypes.WinDLL("crypt32", use_last_error=True),
        ctypes.WinDLL("kernel32", use_last_error=True),
    )
    kernel.LocalFree.argtypes = [ctypes.c_void_p]
    function = crypt.CryptProtectData if protect else crypt.CryptUnprotectData
    if not function(
        ctypes.byref(incoming), None, ctypes.byref(ent), None, None, 1, ctypes.byref(outgoing)
    ):
        raise RuntimeError("DPAPI connection binding is unavailable")
    try:
        return ctypes.string_at(outgoing.data, outgoing.size)
    finally:
        ctypes.memset(outgoing.data, 0, outgoing.size)
        kernel.LocalFree(outgoing.data)


async def inline_refmod_available(config):
    """UI表示用の参考情報。実行時は別途live確認する。"""
    from generation_studio.comfy import HttpComfyAdapter, _decode_comfy_mapping
    from generation_studio.feihou_video_execution import verify_inline_refmod_revision

    host, port = config.get("comfy_host") or "127.0.0.1", int(config.get("comfy_port") or 8188)
    if host not in {"localhost", "127.0.0.1"} or port != 8188:
        return False
    try:
        adapter = HttpComfyAdapter(f"http://{host}:{port}")
        info = _decode_comfy_mapping(await adapter._request("GET", "/object_info"), "/object_info")
        setup = info["FeiHouEasyH3Setup"]["input"].get("optional", {})
        extractor = info["MiniMaxH3RefModExtract"]["input"]
        inputs = {**extractor.get("required", {}), **extractor.get("optional", {})}
        grow = inputs.get("refs_image")
        if "refmods" not in setup or not isinstance(grow, list) or len(grow) < 2:
            return False
        template = grow[1].get("template", {}) if isinstance(grow[1], dict) else {}
        if grow[0] != "COMFY_AUTOGROW_V3" or template.get("prefix") != "ref_image_" or template.get("max", 0) < 1:
            return False
        await asyncio.to_thread(verify_inline_refmod_revision)
        return True
    except Exception:
        return False


async def main(args):
    runtime = args.cinegraph_root.resolve() / ".runtime"
    public_path, credential_path = (
        runtime / "workbench-connection.json",
        runtime / "workbench-credential.dpapi",
    )
    public_bytes, cipher = public_path.read_bytes(), credential_path.read_bytes()
    public = json.loads(public_bytes)
    config = json.loads(
        (ROOT / "runtime/generation-studio/config.json").read_text(encoding="utf-8-sig")
    )
    if public["url"] != "http://127.0.0.1:8000" or (
        public["workspace_id"],
        public["project_id"],
    ) != (config["workspace_id"], config["project_id"]):
        raise RuntimeError("fixed connection recipient/scope differs")
    proof = dpapi(cipher, entropy(public)).decode()
    d = config["database"]
    engine = create_async_engine(
        f"postgresql+asyncpg://{d['user']}:{quote(d['password'], safe='')}@{d['host']}:{d['port']}/{d['name']}"
    )
    factory = async_sessionmaker(engine)
    try:
        async with factory() as db:
            row = await db.scalar(
                select(CompanionConnection)
                .where(CompanionConnection.id == public["connection_id"])
                .with_for_update()
            )
            expected = hmac.new(
                config["token_pepper"].encode(),
                ("cinegraph-connection-proof:" + proof).encode(),
                hashlib.sha256,
            ).hexdigest()
            if (
                row is None
                or row.revoked_at
                or not hmac.compare_digest(row.proof_hash, expected)
                or (row.workspace_id, row.project_id)
                != (public["workspace_id"], public["project_id"])
            ):
                raise RuntimeError("existing paired connection cannot be verified")
            scope = ScopeContext(
                principal_id=row.principal_id,
                session_id="ses_pair_video_operator",
                workspace_id=row.workspace_id,
                project_id=row.project_id,
                role=MembershipRole.WORKER,
            )
            selector = await PostgresVideoWorkflowRegistry(factory).resolve_video_selector(
                scope,
                args.selector_id,
                workflow_version_id=args.workflow_version_id,
                model_id=args.model_id,
                adapter_id=args.adapter_id,
            )
            is_feihou = selector.evidence.get("feihou") is True and selector.evidence.get("feihou_model") in {
                "v0.6-int8-convrot-v2", "v0.6-bf16"
            }
            if selector.evidence.get("h3_mode") != "I2VA" and not is_feihou:
                raise RuntimeError("selected workflow is not a verified native I2VA or FeiHou profile")
            pin = {
                "workflow_selector_id": selector.selector_id,
                "workflow_version_id": selector.workflow_version_id,
                "render_profile_id": selector.render_profile_id,
                "generation_model_id": selector.model_id,
                "adapter_id": selector.adapter_id,
                "workflow_hash": selector.evidence["workflow_hash"],
                "compiled_graph_hash": selector.evidence["compiled_graph_hash"],
            }
            if not all(isinstance(pin[key], str) and pin[key] for key in PIN_KEYS):
                raise RuntimeError("video pin is incomplete")
            changed = (
                row.contract_version != "cinegraph-workbench-session/3"
                or (row.video_pins or {}).get(selector.selector_id) != pin
            )
            row.video_pins = {**(row.video_pins or {}), selector.selector_id: pin}
            row.contract_version = "cinegraph-workbench-session/3"
            if changed:
                row.credential_version += 1
            public["session_contract"] = row.contract_version
            if is_feihou:
                previous = public.get("feihou_video_pin")
                if isinstance(previous, dict) and previous.get("model") in {
                    "v0.6-int8-convrot-v2", "v0.6-bf16"
                } and isinstance(previous.get("pin"), dict):
                    public["feihou_video_pins"] = {
                        **public.get("feihou_video_pins", {}), previous["model"]: previous["pin"]
                    }
                    public.pop("feihou_video_pin")
                public["feihou_video_pins"] = {
                    **public.get("feihou_video_pins", {}), selector.evidence["feihou_model"]: pin
                }
                int8 = "v0.6-int8-convrot-v2"
                if selector.evidence["feihou_model"] == int8:
                    public["feihou_inline_refmod_models"] = [int8] if await inline_refmod_available(config) else []
            else:
                public["video_pin"] = pin
            protected = dpapi(proof.encode(), entropy(public), protect=True)
            # 同じDB transaction中で再binding。commit失敗なら既存の公開設定と暗号文へ戻す。
            try:
                public_path.write_text(json.dumps(public, indent=2) + "\n", encoding="utf-8")
                credential_path.write_bytes(protected)
                await db.commit()
            except Exception:
                public_path.write_bytes(public_bytes)
                credential_path.write_bytes(cipher)
                raise
        print(
            json.dumps(
                {
                    "status": "paired",
                    "connection_id": public["connection_id"],
                    "session_contract": public["session_contract"],
                    "video_pin": pin,
                    "generation_submissions": 0,
                    "credential_output": False,
                },
                indent=2,
            )
        )
    finally:
        await engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cinegraph-root", type=Path, required=True)
    parser.add_argument("--selector-id", required=True)
    parser.add_argument("--workflow-version-id", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--adapter-id", required=True)
    try:
        asyncio.run(main(parser.parse_args()))
    except Exception:  # noqa: BLE001 -- 秘密を含む例外本文を公開しない
        print(
            "限定動画接続の設定に失敗しました。既存scopeとDPAPI bindingを確認してください。",
            file=sys.stderr,
        )
        raise SystemExit(1) from None
