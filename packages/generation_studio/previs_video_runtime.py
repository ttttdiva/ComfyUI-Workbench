"""プレビズ制作の本番依存と、承認済み素材だけを使う見積接続。"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import os
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

from .comfy_seedance_provider import ComfySeedanceProvider, ComfySeedanceRequest
from .fal_previs_provider import FalPrevisProvider, FalPrevisRequest, ProviderEstimate
from .previs_video import PrevisVideoError, PrevisVideoService, digest, stage_provider
from .video_depth import DepthRunnerConfig, depth_capability


async def _await(value):
    return await value if inspect.isawaitable(value) else value


def _get(value, key, default=None):
    return (
        value.get(key, default)
        if isinstance(value, dict)
        else getattr(value, key, default)
    )


class PrevisVideoRuntime:
    """既存Run/CASとroot.envへ接続。鍵・署名URLは返却しない。"""

    def __init__(self, run_store, storage, repo_root: Path):
        self.run_store, self.storage = run_store, storage
        self.repo_root = Path(repo_root).resolve()
        self.depth_config = DepthRunnerConfig.from_environment(self.repo_root)
        self.fal = FalPrevisProvider(lambda: os.environ.get("FAL_KEY"))
        self.comfy = ComfySeedanceProvider(lambda: os.environ.get("COMFY_API_KEY"))
        self.providers = {
            (self.fal.provider_id, self.fal.model_id): self.fal,
            (self.comfy.provider_id, self.comfy.model_id): self.comfy,
        }
        self.work_root = (
            self.repo_root / "runtime" / "generation-studio" / "previs-video"
        )

    async def capabilities(self, scope):
        depth = await asyncio.to_thread(depth_capability, self.depth_config)
        return {
            "previs": {
                "available": self.fal.configured,
                "reason": "configured_generation_unverified"
                if self.fal.configured
                else "credential_unavailable",
                "provider_id": self.fal.provider_id,
                "model_id": self.fal.model_id,
                "limits": {
                    "duration_min": 0.92,
                    "duration_max": 15,
                    "resolutions": ["480P", "768P", "1080P"],
                    "aspect_ratios": ["21:9", "16:9", "4:3", "1:1", "3:4", "9:16"],
                },
            },
            "depth": {
                **depth,
                "limits": {
                    "input_size_min": 196,
                    "input_size_max": 1036,
                    "input_size_multiple": 14,
                    "reference_fit": ["seedance_reference", "native"],
                    "timing_policy": "native_cfr_reject_vfr",
                },
            },
            "final": {
                "available": self.comfy.configured,
                "reason": "configured_queue_access_unverified"
                if self.comfy.configured
                else "credential_unavailable",
                "provider_id": self.comfy.provider_id,
                "model_id": self.comfy.model_id,
                "limits": {
                    "duration_min": 4,
                    "duration_max": 15,
                    "resolutions": ["480p", "720p"],
                    "required_roles": ["depth_map", "reference_picture"],
                    "aspect_ratios": [
                        "16:9",
                        "9:16",
                        "1:1",
                        "4:3",
                        "3:4",
                        "21:9",
                        "adaptive",
                    ],
                    "output_fps": 24,
                    "reference_is_strict_motion_control": False,
                },
            },
        }

    async def _metadata(self, scope, pin):
        resolver = getattr(self.run_store, "resolve_h3_media_metadata", None)
        if resolver is None:
            raise PrevisVideoError("previs_asset_resolver_unavailable", 503)
        metadata = await _await(
            resolver(
                scope,
                source_type=pin["source_type"],
                source_id=pin["source_id"],
                expected_checksum=pin["checksum"],
            )
        )
        state = _get(metadata, "state")
        state = getattr(state, "value", state)
        if (
            state != "ready"
            or _get(metadata, "workspace_id") != scope.workspace_id
            or _get(metadata, "project_id") != scope.project_id
            or _get(metadata, "checksum") != pin["checksum"]
            or pin.get("asset_id") is not None
            and pin["asset_id"] != _get(metadata, "asset_id")
        ):
            raise PrevisVideoError("previs_source_changed", 409)
        return metadata

    async def resolve_asset(self, scope, pin, expected_media="video"):
        if hasattr(pin, "model_dump"):
            pin = pin.model_dump(mode="json")
        metadata = await self._metadata(scope, pin)
        mime = str(_get(metadata, "mime_type", "")).split(";", 1)[0].lower()
        if not mime.startswith(expected_media + "/"):
            raise PrevisVideoError("previs_source_media_invalid", 422)
        return {
            "source_type": pin["source_type"],
            "source_id": pin["source_id"],
            "asset_id": _get(metadata, "asset_id"),
            "checksum": pin["checksum"],
            "mime_type": mime,
            "width": _get(metadata, "width"),
            "height": _get(metadata, "height"),
            "duration_ms": _get(metadata, "duration_ms"),
        }

    async def _upload_approved(self, scope, pin):
        metadata = await self._metadata(scope, pin)
        mime = str(_get(metadata, "mime_type", "")).split(";", 1)[0].lower()
        cap = 50 * 1024 * 1024 if mime == "video/mp4" else 20 * 1024 * 1024

        def read():
            with self.storage.open(_get(metadata, "storage_key")) as handle:
                return handle.read(cap + 1)

        payload = await asyncio.to_thread(read)
        if len(payload) > cap or hashlib.sha256(payload).hexdigest() != pin["checksum"]:
            raise PrevisVideoError("previs_source_checksum_changed", 409)
        suffix = {
            "video/mp4": ".mp4",
            "image/png": ".png",
            "image/jpeg": ".jpg",
            "image/webp": ".webp",
        }.get(mime)
        if suffix is None:
            raise PrevisVideoError("previs_reference_format_unsupported", 422)
        return await self.comfy.upload(
            payload,
            file_name=pin["checksum"] + suffix,
            mime_type=mime,
            checksum=pin["checksum"],
            asset_id=_get(metadata, "asset_id"),
            width=_get(metadata, "width"),
            height=_get(metadata, "height"),
            duration=(_get(metadata, "duration_ms") / 1000)
            if _get(metadata, "duration_ms")
            else None,
        )

    async def quote(self, scope, stage, snapshot, *, egress_approval=None):
        provider, model = stage_provider(stage)
        if stage == "previs":
            settings = snapshot["previs_settings"]
            request = FalPrevisRequest(
                prompt=snapshot.get("actual_prompt", snapshot["direction_prompt"]),
                **{
                    key: settings[key]
                    for key in (
                        "duration",
                        "resolution",
                        "aspect_ratio",
                        "seed",
                        "prompt_expansion_mode",
                    )
                },
            )
            estimate = (
                self.fal.estimate(request)
                if self.fal.configured
                else ProviderEstimate("unknown", reason="credential_unavailable")
            )
        elif stage == "final":
            expected_ids = [
                snapshot["depth"]["asset_id"],
                snapshot["character"]["asset_id"],
            ]
            if (
                not isinstance(egress_approval, dict)
                or egress_approval.get("external_egress_approved") is not True
                or egress_approval.get("billing_approved") is not False
                or egress_approval.get("request_digest") != digest(snapshot)
                or egress_approval.get("provider_id") != provider
                or egress_approval.get("model_id") != model
                or egress_approval.get("external_asset_ids") != expected_ids
                or egress_approval.get("approval_digest")
                != digest(
                    {
                        key: value
                        for key, value in egress_approval.items()
                        if key != "approval_digest"
                    }
                )
            ):
                raise PrevisVideoError("previs_egress_approval_required", 409)
            if not self.comfy.configured:
                raise PrevisVideoError("credential_unavailable", 503)
            # 通常Run作成前の非課金見積。素材送信の承認だけは既に永続化済み。
            depth = await self._upload_approved(scope, snapshot["depth"])
            character = await self._upload_approved(scope, snapshot["character"])
            settings = snapshot["final_settings"]
            request = ComfySeedanceRequest(
                prompt=snapshot["actual_prompt"],
                depth_reference=depth,
                character_references=(character,),
                duration=settings["duration"],
                resolution=settings["resolution"],
                aspect_ratio=settings["aspect_ratio"],
                seed=settings.get("seed"),
                generate_audio=settings.get("audio_policy") == "generated",
            )
            estimate = await self.comfy.estimate(request)
        else:
            raise PrevisVideoError("previs_stage_invalid", 422)
        now = datetime.now(UTC)
        return {
            "quote_id": "pvq_" + uuid.uuid4().hex,
            "provider_id": provider,
            "model_id": model,
            "currency": estimate.currency,
            "estimated_cost_micros": estimate.min_cost_micros,
            "maximum_cost_micros": estimate.max_cost_micros,
            "actual_cost_micros": None,
            "source": estimate.source + ":" + (estimate.reason or "provider_estimate"),
            "quoted_at": now.isoformat(),
            "expires_at": (now + timedelta(minutes=5)).isoformat(),
        }


def build_previs_video_service(
    run_store, storage, repo_root, *, session_factory=None, explicit_fake=False
):
    from .previs_video import InMemoryPrevisVideoStore
    from .previs_video_postgres import PostgresPrevisVideoStore

    runtime = PrevisVideoRuntime(run_store, storage, Path(repo_root))
    if session_factory is not None:
        store = PostgresPrevisVideoStore(session_factory)
    elif explicit_fake:
        store = InMemoryPrevisVideoStore(run_store)
    else:
        return None, runtime
    service = PrevisVideoService(
        store,
        run_store,
        asset_resolver=runtime.resolve_asset,
        capability_resolver=runtime.capabilities,
        quote_resolver=runtime.quote,
    )
    return service, runtime
