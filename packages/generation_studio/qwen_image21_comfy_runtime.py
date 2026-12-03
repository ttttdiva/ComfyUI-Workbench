"""Qwen-Image-2.1 ComfyUI の実 loader 解決・固定モデル検証。絶対パスは process 外へ返さない。

API/worker は同じ Comfy instance の server-owned root resolver を渡せる。
profile は固定 QWEN_IMAGE21_COMFY_PROFILES のキー、または内容まで一致する
canonical instance だけを受け付ける。UNET・共通 CLIP/VAE・LoRA の pin は既存
profiles 定数から取り、新しい pin 表は作らない。任意 client path / client
checksum / client root は受け取らない。本検証は提出直前の証拠であり、Comfy
が後で開くファイルをロックするものではない。
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from . import ph3_image_runtime as _ph3
from . import qwen_image21_comfy_profiles as _profiles

_CATEGORIES = {"unet": "diffusion_models", "clip": "text_encoders", "vae": "vae", "lora": "loras"}
_NODES = {
    "unet": ("UNETLoader", "unet_name"),
    "clip": ("CLIPLoader", "clip_name"),
    "vae": ("VAELoader", "vae_name"),
    "lora": ("LoraLoaderModelOnly", "lora_name"),
}
_ROOT_CATEGORIES = ("diffusion_models", "text_encoders", "vae", "loras")
RootResolver = Callable[[str], Sequence[Path]]


def _canonical_json(value: Any) -> str:
    """型付き canonical JSON。bool/int、int/float のすり替えを区別する。"""

    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _positive_nonbool_int(value: Any) -> bool:
    """正の non-bool int だけを真とする。0・負値・bool は拒否する。"""

    return type(value) is int and value > 0


def _resolve_profile(profile: Any) -> _profiles.QwenImage21ComfyProfile | None:
    """固定キー、または内容まで一致する canonical instance だけを受け付ける。

    dataclass instance・mapping は canonical_json の型付き比較で照合し、
    受理する場合は caller の値ではなく固定 map の canonical instance を返す。
    bool/int・int/float のすり替え、未知 key、内容相違は拒否する。
    """
    profiles = _profiles.QWEN_IMAGE21_COMFY_PROFILES
    if isinstance(profile, str):
        return profiles.get(profile)
    if isinstance(profile, _profiles.QwenImage21ComfyProfile):
        payload: Any = asdict(profile)
    elif isinstance(profile, Mapping):
        payload = dict(profile)
    else:
        return None
    try:
        candidate = _canonical_json(payload)
    except (TypeError, ValueError):
        return None
    for canonical in profiles.values():
        if candidate == _canonical_json(asdict(canonical)):
            return canonical
    return None


def _components(
    profile: _profiles.QwenImage21ComfyProfile,
) -> list[tuple[str, str, str, int]]:
    """(component, filename, sha256, size) を profiles module からだけ取る。

    新しい pin 表は作らない。UNET と LoRA の pin は profile instance、共通
    CLIP/VAE の pin は profiles module の定数から取る。LoRA は LoRA profile
    のときだけ含め、他 profile に全 6 file を要求しない。
    """
    items = [
        ("unet", profile.unet_filename, profile.unet_sha256, profile.unet_size),
        (
            "clip",
            profile.clip_filename,
            _profiles.QWEN_IMAGE21_COMFY_CLIP_SHA256,
            _profiles.QWEN_IMAGE21_COMFY_CLIP_SIZE,
        ),
        (
            "vae",
            profile.vae_filename,
            _profiles.QWEN_IMAGE21_COMFY_VAE_SHA256,
            _profiles.QWEN_IMAGE21_COMFY_VAE_SIZE,
        ),
    ]
    if (
        profile.has_lora
        and profile.lora_filename is not None
        and profile.lora_sha256 is not None
        and profile.lora_size is not None
    ):
        items.append(("lora", profile.lora_filename, profile.lora_sha256, profile.lora_size))
    return items


def _validate_live_name(name: Any) -> str:
    """live enum 値の colon/絶対 path/空 component/dot/dotdot/control 文字を拒否する。"""
    if not isinstance(name, str) or not name:
        raise _ph3._Unverified("unknown")
    if ":" in name or any(ord(char) < 32 or ord(char) == 127 for char in name):
        raise _ph3._Unverified("unknown")
    if any(part in ("", ".", "..") for part in name.replace("\\", "/").split("/")):
        raise _ph3._Unverified("unknown")
    if Path(name).is_absolute():
        raise _ph3._Unverified("unknown")
    return name


def _live_enum_values(capabilities: Any, node: str, field: str) -> tuple[Any, ...]:
    enums = (
        capabilities.get("node_input_enums", {})
        if isinstance(capabilities, Mapping)
        else getattr(capabilities, "node_input_enums", {})
    )
    if not isinstance(enums, Mapping):
        return ()
    fields = enums.get(node, {})
    if not isinstance(fields, Mapping):
        return ()
    values = fields.get(field, ())
    if not isinstance(values, (list, tuple, set, frozenset)):
        return ()
    return tuple(values)


def _resolution_reason(capabilities: Any, node: str, field: str, filename: str) -> str:
    """live enum 解決が None だった理由を missing/ambiguous/unknown に分ける。

    公開 helper が解決しなかった場合だけ呼ぶ。basename が一致する安全な
    enum 値を数え、0 件なら missing、2 件以上なら ambiguous とする。
    """
    matches = 0
    for value in _live_enum_values(capabilities, node, field):
        if not isinstance(value, str):
            continue
        if value.replace("\\", "/").rsplit("/", 1)[-1] != filename:
            continue
        try:
            _validate_live_name(value)
        except _ph3._Unverified:
            return "unknown"
        matches += 1
    if matches == 0:
        return "missing"
    if matches > 1:
        return "ambiguous"
    return "unknown"


def verify_qwen_image21_comfy_runtime(
    capabilities: Any,
    *,
    profile: Any,
    root_resolver: RootResolver,
    hash_cache: _ph3.Ph3ImageHashCache | None = None,
) -> dict[str, Any]:
    """各 component の実 winner・size・SHA と探索集合を検証する safe receipt。

    ``root_resolver`` は server 内部の依存注入専用。HTTP request から渡さ
    ない。巨大モデル初回 hash は asyncio.to_thread などで呼び出す。
    ready=False は enqueue/submit を拒否する。ready=True も GPU 実生成証明
    ではない。receipt には絶対 path・exception 本文・prompt・秘密を含めない。
    """
    resolved = _resolve_profile(profile)
    cache = hash_cache if hash_cache is not None else _ph3._HASH_CACHE
    if resolved is None:
        return {
            "ready": False,
            "profile": None,
            "reason": "unknown_profile",
            "revision": None,
            "components": {},
        }
    rows: dict[str, dict[str, Any]] = {}
    snapshots = {}
    available = (
        capabilities.get("available", False)
        if isinstance(capabilities, Mapping)
        else getattr(capabilities, "available", False)
    )
    for component, filename, expected_sha, expected_size in _components(resolved):
        node, field = _NODES[component]
        row: dict[str, Any] = {"status": "unverified", "reason": "unknown"}
        rows[component] = row
        try:
            if available is not True:
                raise _ph3._Unverified("unknown")
            live = _profiles.qwen_image21_comfy_live_model_name(
                capabilities, resolved, node=node, field=field
            )
            if live is None:
                raise _ph3._Unverified(_resolution_reason(capabilities, node, field, filename))
            _validate_live_name(live)
            if live.replace("\\", "/").rsplit("/", 1)[-1] != filename:
                raise _ph3._Unverified("unknown")
            name = live
            row["filename"] = name
            category = _CATEGORIES[component]
            roots = _ph3._roots(root_resolver, category)
            candidates = _ph3._candidates(roots, name)
            if not candidates:
                raise _ph3._Unverified("missing")
            row["winner_root_index"] = candidates[0][0]
            if len(candidates) != 1:
                raise _ph3._Unverified("ambiguous")
            _, path, identity = candidates[0]
            if identity[2] != expected_size:
                raise _ph3._Unverified("size_mismatch")
            digest = cache.sha256(path)
            if (
                _ph3._roots(root_resolver, category) != roots
                or _ph3._candidates(roots, name) != candidates
            ):
                raise _ph3._Unverified("changed")
            if digest != expected_sha:
                raise _ph3._Unverified("sha256_mismatch")
            row.update(
                status="verified",
                reason=None,
                filename=name,
                size_bytes=expected_size,
                sha256=digest,
                winner_path_sha256=_ph3._path_id(path),
                search_roots_sha256=hashlib.sha256(
                    json.dumps(
                        [str(root) for root in roots], ensure_ascii=False, separators=(",", ":")
                    ).encode()
                ).hexdigest(),
            )
            snapshots[component] = (category, name, roots, candidates)
        except _ph3._Unverified as exc:
            row["reason"] = exc.reason
        except FileNotFoundError:
            row["reason"] = "changed"
        except (OSError, RuntimeError, ValueError, TypeError):
            # path/config/exception text は返さない。
            row["reason"] = "unknown"
    # 後続 component の大容量 hash 中に先行 component が変化しても成功させない。
    for component, (category, name, roots, candidates) in snapshots.items():
        try:
            node, field = _NODES[component]
            live = _profiles.qwen_image21_comfy_live_model_name(
                capabilities, resolved, node=node, field=field
            )
            stable = (
                live == name
                and _ph3._roots(root_resolver, category) == roots
                and _ph3._candidates(roots, name) == candidates
            )
        except (OSError, RuntimeError, ValueError, TypeError):
            stable = False
        if not stable:
            rows[component] = {"status": "unverified", "reason": "changed", "filename": name}
    return {
        "ready": all(row["status"] == "verified" for row in rows.values()),
        "profile": resolved.key,
        "revision": resolved.unet_revision,
        "components": rows,
    }


async def verify_qwen_image21_comfy_adapter_runtime(
    adapter: Any,
    capabilities: Any,
    *,
    profile: Any,
    hash_cache: _ph3.Ph3ImageHashCache | None = None,
) -> dict[str, Any]:
    """実 adapter に対応した server-owned resolver だけで検証する async facade。

    注入 resolver は実 instance の全 folder_paths を観測する server 能力であり、
    browser payload を受けない。argv 再構築だけでは custom node の root 追加を
    証明できないため診断に留め、runtime_roots_unattested として enqueue を拒否。
    """
    import asyncio
    import secrets
    import time

    def unknown(reason: str = "unknown") -> dict[str, Any]:
        value = verify_qwen_image21_comfy_runtime(
            {"available": False}, profile=profile, root_resolver=lambda _: ()
        )
        value.update(root_source="unverified", root_reason=reason, runtime_roots_attested=False)
        return value

    try:
        injected = getattr(adapter, "qwen_image21_comfy_root_resolver", None)
        if injected is not None:
            if not callable(injected):
                return unknown()
            result = await asyncio.to_thread(
                verify_qwen_image21_comfy_runtime,
                capabilities,
                profile=profile,
                root_resolver=injected,
                hash_cache=hash_cache,
            )
            # Callable が存在するだけでは root 取得の成功を証明しない。
            # 全 component の実検証が成功したときだけ証明表示を立てる。
            result.update(
                root_source="server_injected", runtime_roots_attested=result.get("ready") is True
            )
            if result.get("ready") is not True:
                result["root_reason"] = "injected_runtime_verification_failed"
            return result
        # Direct adapter and listener identity are checked by the existing Turbo observer.
        import httpx

        from .h3_turbo_runtime import _endpoint, observe_windows_comfy

        _endpoint(adapter)

        async def snapshot():
            before = await asyncio.to_thread(observe_windows_comfy, adapter)
            nonce = secrets.token_hex(32)
            started = time.monotonic()
            async with httpx.AsyncClient(
                base_url=adapter.base_url, timeout=10.0, trust_env=False, follow_redirects=False
            ) as client:
                response = await client.post(
                    "/73-internal/qwen-image21-roots",
                    json={"nonce": nonce},
                    headers={"X-73-H3-Probe": "1"},
                )
                if response.status_code != 200 or len(response.content) > 1048576:
                    raise ValueError("probe failed")
                body = response.json()
            after = await asyncio.to_thread(observe_windows_comfy, adapter)
            now = int(time.time())
            if (
                not isinstance(before, dict)
                or not isinstance(after, dict)
                or not isinstance(before.get("process"), dict)
                or before["process"] != after.get("process")
                or type(before.get("observed_at")) is not int
                or type(after.get("observed_at")) is not int
                or not 0 <= now - before["observed_at"] <= 15
                or not 0 <= now - after["observed_at"] <= 5
                or time.monotonic() - started > 10
            ):
                raise ValueError("process changed")
            process = after["process"]
            if (
                not isinstance(body, dict)
                or set(body) != {"nonce", "pid", "issued_at", "roots"}
                or body["nonce"] != nonce
                or not _positive_nonbool_int(body["pid"])
                or not _positive_nonbool_int(process.get("pid"))
                or body["pid"] != process["pid"]
                or type(body["issued_at"]) is not int
                or not _positive_nonbool_int(process.get("started_at"))
                or not 0 <= now - body["issued_at"] <= 10
                or body["issued_at"] < process["started_at"]
            ):
                raise ValueError("probe identity mismatch")
            roots = body["roots"]
            if not isinstance(roots, dict) or set(roots) != set(_ROOT_CATEGORIES):
                raise ValueError("invalid roots")
            for category in _ROOT_CATEGORIES:
                paths = roots[category]
                if (
                    not isinstance(paths, list)
                    or not paths
                    or any(
                        not isinstance(x, str) or not x or "\x00" in x or not Path(x).is_absolute()
                        for x in paths
                    )
                ):
                    raise ValueError("invalid roots")
            return roots, process

        before_roots, before_process = await snapshot()
        resolver = lambda category: tuple(Path(p) for p in before_roots[category])
        result = await asyncio.to_thread(
            verify_qwen_image21_comfy_runtime,
            capabilities,
            profile=profile,
            root_resolver=resolver,
            hash_cache=hash_cache,
        )
        after_roots, after_process = await snapshot()
        if before_roots != after_roots or before_process != after_process:
            return unknown("changed")
        result.update(
            root_source="live_comfy_probe", runtime_roots_attested=result.get("ready") is True
        )
        if result.get("ready") is not True:
            result["root_reason"] = "runtime_verification_failed"
        return result
    except Exception:  # noqa: BLE001 - any probe failure must fail closed.
        # Never include absolute roots, transport errors or server response in receipts.
        return unknown()
