"""プレビズ各工程を既存Runのlease/CAS境界へ接続する。独自queueは持たない。"""
from __future__ import annotations

import asyncio
import copy
import hashlib
import inspect
import json
import logging
import math
import os
import shutil
import tempfile
import threading
import time
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .comfy_seedance_provider import ComfySeedanceRequest
from .domain import ExecutionManifest, FencingError
from .fal_previs_provider import (
    FalPrevisRequest,
    PrevisProviderError,
    ProviderQueueHandle,
    ProviderResult,
    ProviderStatus,
    ProviderSubmission,
)
from .remote_video import RemoteVideoDownloadPolicy
from .video_media import VideoMetadataError, probe_video_metadata

_LOG = logging.getLogger(__name__)


class PrevisExecutionError(ValueError):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


class _Cancelled(Exception):
    pass


def _get(value: Any, name: str, default: Any = None) -> Any:
    return value.get(name, default) if isinstance(value, Mapping) else getattr(value, name, default)


async def _await(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


def private_previs_output(run: Any) -> bool:
    """CAS metadataではなくimmutable Runがprojection/backupのauthority。"""
    request = _get(run, "request_json", {}) or {}
    # 不正なvideo_previsも公開へ倒さず、完成工程の確定契約だけ許す。
    if _get(run, "purpose") != "video_previs" and request.get("purpose") != "video_previs":
        return False
    envelope = request.get("previs_video", {})
    return not (isinstance(envelope, Mapping) and envelope.get("stage") == "final"
                and envelope.get("output_policy") == "generated_output")


def previs_manifest(run: Any, scope: Any, manifest_id: str) -> ExecutionManifest:
    request = _get(run, "request_json", {}) or {}
    envelope = request.get("previs_video")
    if not isinstance(envelope, Mapping) or envelope.get("stage") not in {"previs", "depth", "final"}:
        raise PrevisExecutionError("previs_manifest_invalid")
    return ExecutionManifest(
        manifest_id=manifest_id, run_id=run.run_id, scope=scope, created_at=run.created_at,
        purpose="video_previs", executor_kind=run.executor_kind,
        provider_id=run.provider_id, model_id=run.model_id,
        prompt=request.get("prompt", ""), input_asset_ids=tuple(run.input_asset_ids),
        provenance={"previs_video": copy.deepcopy(dict(envelope))},
    )


class _Execution:
    def __init__(self, worker: Any, lease: Any, run: Any, manifest: Any):
        self.worker, self.lease, self.run, self.manifest = worker, lease, run, manifest
        self.envelope = copy.deepcopy(run.request_json.get("previs_video", {}))
        self.snapshot = self.envelope.get("request_snapshot", {})
        self.stage = self.envelope.get("stage")
        self.provider = None
        self.handle = None
        self.phase = "prepare"
        self.stop = threading.Event()

    async def active(self) -> Any:
        self.lease = await self.worker._heartbeat(self.lease)
        current = await self.worker._get(self.run.run_id)
        if current.cancel_requested:
            await self.cancel()
            raise _Cancelled()
        return current

    async def cancel(self) -> None:
        self.stop.set()
        if self.handle is not None and self.provider is not None:
            try:
                result = await asyncio.wait_for(self.provider.cancel(self.handle), timeout=5)
                if getattr(result, "remote_stopped", False):
                    await self.worker._record_provider_observation(
                        self.lease, "cancelled", provider_generation_id=self.handle.request_id)
            except (Exception, asyncio.CancelledError):  # noqa: BLE001 - cleanup is best effort
                # Studio取消は確定するが、外部停止や無課金とは断定しない。
                _LOG.info("プレビズ外部停止は未確認のままStudio取消を確定します。")
        await self.worker._cancel(self.lease)

    async def call(self, operation: Any, *, local: bool = False) -> Any:
        """送信・取得・decode・隔離推論中も同じleaseを更新する。"""
        await self.active()
        task = asyncio.create_task(operation())
        try:
            while True:
                done, _ = await asyncio.wait({task}, timeout=self.worker._remote_heartbeat_interval())
                await self.active()
                if done:
                    return task.result()
        finally:
            if not task.done():
                self.stop.set()
                if not local:
                    task.cancel()
                try:
                    await asyncio.wait_for(asyncio.shield(task), timeout=10 if local else 2)
                except (Exception, asyncio.CancelledError):  # noqa: BLE001 - bounded cleanup preserves outcome
                    if not task.done():
                        task.add_done_callback(self._drain)
            else:
                self._drain(task)

    @staticmethod
    def _drain(task: asyncio.Task) -> None:
        try:
            task.result()
        except BaseException:  # noqa: BLE001, S110 - drain only; provider exception details are private
            pass

    async def validate(self) -> dict[str, Any]:
        await self.active()
        service = self.worker.previs_video_service
        if service is None:
            raise PrevisExecutionError("previs_service_unavailable")
        current = await self.worker._get(self.run.run_id)
        checked = await self.call(lambda: _await(service.validate_execution(self.worker.scope, current)))
        if checked != self.envelope:
            raise PrevisExecutionError("previs_run_snapshot_changed")
        return checked

    async def read_pin(self, pin: Mapping[str, Any], kind: str) -> tuple[bytes, Any]:
        asset_id = pin.get("asset_id")
        if asset_id not in self.run.input_asset_ids:
            raise PrevisExecutionError("previs_input_not_pinned")
        store = self.worker.store
        resolver = getattr(store, "resolve_h3_media_metadata", None)
        if callable(resolver):
            metadata = await _await(resolver(self.worker.scope, source_type="asset", source_id=asset_id))
        else:
            resolver = getattr(store, "resolve_asset_metadata", None)
            if callable(resolver):
                metadata = await _await(resolver(self.worker.scope, asset_id))
            else:
                metadata = next((value for value in getattr(store, "_assets", {}).values()
                                 if _get(value, "asset_id") == asset_id), None)
        scope = self.worker.scope
        if metadata is None or (_get(metadata, "workspace_id"), _get(metadata, "project_id")) != (scope.workspace_id, scope.project_id):
            raise PrevisExecutionError("previs_input_scope_invalid")
        state = _get(metadata, "state", "ready")
        mime = str(_get(metadata, "mime_type", "")).split(";", 1)[0].lower()
        if getattr(state, "value", state) != "ready" or not mime.startswith(kind + "/"):
            raise PrevisExecutionError("previs_input_not_ready")
        if _get(metadata, "checksum") != pin.get("checksum"):
            raise PrevisExecutionError("previs_input_checksum_changed")
        cap = min(self.worker.config.max_output_bytes, 256 * 1024 * 1024)
        def read():
            with self.worker.storage.open(_get(metadata, "storage_key")) as stream:
                return stream.read(cap + 1)
        data = await asyncio.to_thread(read)
        if not data or len(data) > cap or hashlib.sha256(data).hexdigest() != pin.get("checksum"):
            raise PrevisExecutionError("previs_input_checksum_changed")
        return data, metadata

    def work_directory(self):
        configured = self.worker.previs_work_root
        if configured is None:
            raise PrevisExecutionError("previs_work_root_unavailable")
        root = Path(configured).resolve()
        if ".runtime" not in root.parts:
            raise PrevisExecutionError("previs_work_root_invalid")
        root.mkdir(parents=True, exist_ok=True)
        return tempfile.TemporaryDirectory(prefix="previs-", dir=root)

    async def subprocess(self, command: list[str], directory: Path, *, timeout: float = 120) -> bytes:
        """ローカルFFmpegだけを所有し、timeout/取消で確実に終了する。"""
        process = await asyncio.create_subprocess_exec(
            *command, cwd=directory, stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            out, _ = await asyncio.wait_for(process.communicate(), timeout=timeout)
            if process.returncode or len(out) > 4 * 1024 * 1024:
                raise PrevisExecutionError("previs_media_validation_failed")
            return out
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()

    async def media(self, path: Path) -> dict[str, Any]:
        ffprobe = os.environ.get("GENERATION_STUDIO_FFPROBE") or shutil.which("ffprobe")
        ffmpeg = os.environ.get("GENERATION_STUDIO_FFMPEG") or shutil.which("ffmpeg")
        if not ffprobe or not ffmpeg:
            raise PrevisExecutionError("previs_ffmpeg_unavailable")
        raw = await self.subprocess([ffprobe, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)], path.parent)
        try:
            parsed = json.loads(raw)
            videos = [s for s in parsed["streams"] if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")]
            audios = [s for s in parsed["streams"] if s.get("codec_type") == "audio"]
            if len(videos) != 1 or len(audios) > 1:
                raise ValueError()
            video = videos[0]
            fraction = video.get("avg_frame_rate") or video.get("r_frame_rate")
            n, d = str(fraction).split("/")
            fps = float(n) / float(d)
            duration = float(video.get("duration") or parsed["format"]["duration"])
            width, height = video["width"], video["height"]
            if not (math.isfinite(fps) and 0 < fps <= 120 and math.isfinite(duration) and 0 < duration <= 120
                    and type(width) is int and type(height) is int and 0 < width <= 8192 and 0 < height <= 8192):
                raise ValueError()
            # 回転・非正方形pixelの暗黙的変換を禁止する。
            rotation = video.get("tags", {}).get("rotate", 0)
            for side in video.get("side_data_list", []):
                rotation = side.get("rotation", rotation)
            if float(rotation) % 360 or video.get("sample_aspect_ratio", "1:1") not in {None, "N/A", "1:1", "0:1"}:
                raise ValueError()
            result = {"mime_type": "video/mp4", "width": width, "height": height,
                      "duration_ms": round(duration * 1000), "frame_rate": fps,
                      "video_codec": video["codec_name"], "has_audio": bool(audios)}
            if audios:
                a = audios[0]
                result["audio"] = {"codec": a.get("codec_name"), "channels": a.get("channels"),
                    "sample_rate_hz": int(a["sample_rate"]), "duration_ms": round(float(a.get("duration") or duration) * 1000)}
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            raise PrevisExecutionError("previs_media_validation_failed") from None
        await self.subprocess([ffmpeg, "-hide_banner", "-v", "error", "-xerror", "-i", str(path), "-map", "0:v:0", "-map", "0:a?", "-f", "null", "-"], path.parent)
        return result

    async def finalize_media(self, data: bytes, *, requested_duration: float | None, audio_policy: str) -> tuple[bytes, Any, dict[str, Any]]:
        with self.work_directory() as temp:
            directory = Path(temp)
            original = directory / "provider.mp4"
            original.write_bytes(data)
            media = await self.media(original)
            tolerance_ms = max(250, math.ceil(2000 / media["frame_rate"]))
            if requested_duration is not None and abs(media["duration_ms"] - requested_duration * 1000) > tolerance_ms:
                raise PrevisExecutionError("previs_output_duration_mismatch")
            policy = {"audio_policy": audio_policy, "duration_tolerance_ms": tolerance_ms,
                      "timing_correction": "none", "full_decode_validated": True}
            ffmpeg = os.environ.get("GENERATION_STUDIO_FFMPEG") or shutil.which("ffmpeg")
            output = original
            if audio_policy == "generated":
                if not media["has_audio"]:
                    raise PrevisExecutionError("previs_generated_audio_missing")
            elif audio_policy == "source":
                source_bytes, _ = await self.read_pin(self.snapshot["source"], "video")
                source = directory / "source.mp4"
                source.write_bytes(source_bytes)
                source_media = await self.media(source)
                if not source_media["has_audio"]:
                    raise PrevisExecutionError("previs_source_audio_missing")
                if abs(source_media["duration_ms"] - media["duration_ms"]) > tolerance_ms:
                    raise PrevisExecutionError("previs_source_audio_duration_mismatch")
                output = directory / "output.mp4"
                await self.subprocess([ffmpeg, "-v", "error", "-xerror", "-y", "-i", str(original), "-i", str(source),
                    "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-t", str(media["duration_ms"] / 1000),
                    "-map_metadata", "-1", "-movflags", "+faststart", str(output)], directory)
                policy["source_audio_checksum"] = self.snapshot["source"]["checksum"]
            elif audio_policy == "mute":
                if media["has_audio"]:
                    output = directory / "output.mp4"
                    await self.subprocess([ffmpeg, "-v", "error", "-xerror", "-y", "-i", str(original),
                        "-map", "0:v:0", "-c:v", "copy", "-an", "-map_metadata", "-1", "-movflags", "+faststart", str(output)], directory)
            else:
                raise PrevisExecutionError("previs_audio_policy_invalid")
            if output != original:
                media = await self.media(output)
                data = output.read_bytes()
            if media["has_audio"] != (audio_policy != "mute"):
                raise PrevisExecutionError("previs_audio_policy_mismatch")
            declared = {**media, "checksum": hashlib.sha256(data).hexdigest(), "byte_size": len(data)}
            metadata = probe_video_metadata(data, declared, policy=self.worker.config.video_probe_policy, probe_source="ffprobe")
            return data, metadata, policy

    async def ingest(self, data: bytes, metadata: Any, provenance: dict[str, Any]) -> None:
        if not data or len(data) > self.worker.config.max_output_bytes:
            raise PrevisExecutionError("previs_output_size_invalid")
        await self.active()
        current = await self.worker._get(self.run.run_id)
        if getattr(current.status, "value", current.status) != "output_pending":
            await self.worker._mark_output_pending(self.lease)
        self.phase = "ingest"
        result_metadata = ({"run_id": self.run.run_id,
            "expanded_prompt": provenance.get("expanded_prompt"),
            "actual_cost_micros": provenance.get("provider_result", {}).get("actual_cost_micros"),
            "currency": self.envelope["approval"]["currency"]} if self.stage != "depth" else None)
        output_provenance = {"previs_video": {"run_id": self.run.run_id, **provenance}}
        if result_metadata is not None:
            output_provenance["previs_video_result"] = result_metadata
        cas = await self.call(lambda: asyncio.to_thread(self.worker.storage.ingest, data,
            mime_type=metadata.mime_type, width=metadata.width, height=metadata.height,
            duration_ms=metadata.duration_ms,
            metadata={"media_kind": "video", "video_probe": metadata.to_storage_metadata(),
                      "private_intermediate": self.stage != "final", **output_provenance},
            provenance={"source": "video_previs", "stage": self.stage,
                        "request_digest": self.envelope["request_digest"]}))
        await self.active()
        asset = {name: _get(cas, name) for name in ("asset_id", "checksum", "mime_type", "byte_size", "width", "height", "duration_ms", "storage_key", "metadata", "provenance")}
        asset.update(workspace_id=self.worker.scope.workspace_id, project_id=self.worker.scope.project_id,
                     state=getattr(cas.state, "value", cas.state), source="video_previs",
                     output_provenance=output_provenance)
        completed = await self.worker._ingest_output(self.lease, self.manifest, asset)
        # projectionはcanonical completion後の回復可能な副作用。失敗で生成をやり直さない。
        try:
            await _await(self.worker.previs_video_service.record_stage_output(self.worker.scope, completed))
        except Exception:  # noqa: BLE001 - canonical output is durable; projection is recoverable
            _LOG.warning("プレビズ工程の完了表示は次回読込時に再照合します。")
        await self.worker._record_gallery_item_for_output(self.run, cas, completed)

    async def depth(self) -> None:
        from .video_depth import (
            VDA_COMMIT,
            VDA_WEIGHTS_REVISION,
            VDA_WEIGHTS_SHA256,
            DepthSettings,
            cleanup_depth_result,
            run_video_depth,
        )
        await self.validate()
        config = self.worker.previs_depth_config
        if config is None:
            raise PrevisExecutionError("previs_depth_unavailable")
        settings = self.snapshot["depth_settings"]
        expected = {"source_revision": VDA_COMMIT, "weights_revision": VDA_WEIGHTS_REVISION,
                    "weights_sha256": VDA_WEIGHTS_SHA256, "runner_contract_version": 1}
        if any(settings.get(key) != value for key, value in expected.items()):
            raise PrevisExecutionError("previs_depth_version_changed")
        if settings.get("start_ms", 0) != 0 or settings.get("end_ms") is not None:
            raise PrevisExecutionError("previs_depth_interval_unsupported")
        typed = DepthSettings.from_mapping({key: settings[key] for key in
            ("input_size", "fp32", "invert", "normalization", "timing_policy", "reference_fit") if key in settings})
        data, _ = await self.read_pin(self.snapshot["source"], "video")
        runner = self.worker.previs_depth_runner or run_video_depth
        with self.work_directory() as temp:
            source = Path(temp) / "source.mp4"
            source.write_bytes(data)
            result = await self.call(lambda: asyncio.to_thread(runner, source,
                config=config, settings=typed, cancel_check=self.stop.is_set,
                expected_source_checksum=self.snapshot["source"]["checksum"],
                expected_execution_identity=settings.get("execution_identity")), local=True)
            try:
                data = result.output_path.read_bytes()
                if len(data) > self.worker.config.max_output_bytes or hashlib.sha256(data).hexdigest() != result.checksum:
                    raise PrevisExecutionError("previs_depth_checksum_invalid")
                # 隔離runnerは全decode済み。ここでもbytesとmedia契約を再照合する。
                metadata = probe_video_metadata(data, result.media_metadata, policy=self.worker.config.video_probe_policy, probe_source="ffprobe")
                if metadata.has_audio:
                    raise PrevisExecutionError("previs_depth_audio_invalid")
                await self.ingest(data, metadata, {"depth": result.provenance})
            finally:
                cleanup_depth_result(result, config)

    async def request(self) -> Any:
        await self.validate()
        if self.stage == "previs":
            settings = self.snapshot["previs_settings"]
            return FalPrevisRequest(prompt=self.snapshot["actual_prompt"], **{key: settings[key] for key in
                ("duration", "resolution", "aspect_ratio", "seed", "prompt_expansion_mode") if key in settings})
        settings = self.snapshot["final_settings"]
        if settings["audio_policy"] == "source":
            data, _ = await self.read_pin(self.snapshot["source"], "video")
            with self.work_directory() as temp:
                source = Path(temp) / "source.mp4"
                source.write_bytes(data)
                media = await self.call(lambda: self.media(source))
            if not media["has_audio"]:
                raise PrevisExecutionError("previs_source_audio_missing")
            if abs(media["duration_ms"] - settings["duration"] * 1000) > max(250, math.ceil(2000 / media["frame_rate"])):
                raise PrevisExecutionError("previs_source_audio_duration_mismatch")
        references = []
        for role, kind in (("depth", "video"), ("character", "image")):
            pin = self.snapshot[role]
            data, metadata = await self.read_pin(pin, kind)
            # 同じstage承認の素材だけをuploadする。source audioは外部送信しない。
            checked = await self.validate()
            approval = checked.get("approval", {})
            approved = approval.get("external_asset_ids")
            if not isinstance(approved, list) or pin["asset_id"] not in approved:
                raise PrevisExecutionError("previs_upload_not_approved")
            mime = _get(metadata, "mime_type")
            suffix = {"video/mp4": "mp4", "image/png": "png", "image/jpeg": "jpg", "image/webp": "webp"}.get(mime)
            if suffix is None:
                raise PrevisExecutionError("previs_upload_mime_unsupported")
            reference = await self.call(partial(self.provider.upload, data, file_name=f"reference.{suffix}",
                mime_type=mime, checksum=pin["checksum"], asset_id=pin["asset_id"],
                width=_get(metadata, "width"), height=_get(metadata, "height"),
                duration=_get(metadata, "duration_ms") / 1000 if _get(metadata, "duration_ms") else None))
            if reference.asset_id != pin["asset_id"] or reference.checksum != pin["checksum"]:
                raise PrevisExecutionError("previs_upload_identity_changed")
            references.append(reference)
        return ComfySeedanceRequest(prompt=self.snapshot["actual_prompt"], depth_reference=references[0],
            character_references=(references[1],), generate_audio=settings["audio_policy"] == "generated",
            **{key: settings[key] for key in ("duration", "resolution", "aspect_ratio", "seed") if key in settings})

    async def defer(self, delay: float = 5) -> None:
        await self.worker._defer_provider_reconcile(self.lease, datetime.now(UTC) + timedelta(seconds=delay),
            provider_generation_id=self.handle.request_id)

    async def remote(self) -> None:
        key = (self.run.provider_id, self.run.model_id)
        registry = self.worker.previs_video_provider_registry or {}
        self.provider = registry.get(key) if isinstance(registry, Mapping) else await _await(registry.resolve(*key))
        if self.provider is None or (self.provider.provider_id, self.provider.model_id) != key:
            raise PrevisExecutionError("previs_provider_unavailable")
        current = await self.active()
        task_id = current.provider_generation_id
        if task_id is not None:
            self.handle = ProviderQueueHandle(**(current.provider_execution_receipt or {}))
            if self.handle.request_id != task_id or (self.handle.provider_id, self.handle.model_id) != key:
                raise PrevisExecutionError("previs_provider_receipt_invalid")
        else:
            if current.provider_generation_state in {"submitting", "submit_uncertain"}:
                await self.worker._mark_provider_submit_uncertain(self.lease)
                return
            request = await self.request()
            checked = await self.validate()
            # 同じアップロード済み参照URLを使った最新見積を予算と照合する。
            estimate = await self.call(lambda: _await(self.provider.estimate(request)))
            approval = checked["approval"]
            if (estimate.source == "unknown" or type(estimate.max_cost_micros) is not int
                    or estimate.max_cost_micros < 0 or estimate.currency != approval["currency"]
                    or estimate.max_cost_micros > approval["max_cost_micros"]):
                raise PrevisExecutionError("previs_budget_exceeded")
            await self.validate()  # 見積後、課金POSTの直前にも承認を再検査。
            await self.worker._mark_provider_submitting(self.lease, next_reconcile_at=datetime.now(UTC))
            self.phase = "submit"
            kwargs = {"idempotency_key": self.run.run_id, "expected_request_checksum": request.request_checksum} if self.stage == "final" else {}
            submitted = await self.call(lambda: self.provider.submit(request, **kwargs))
            if not isinstance(submitted, ProviderSubmission):
                raise PrevisExecutionError("previs_submit_receipt_invalid")
            self.handle = submitted.handle
            if (self.handle.provider_id, self.handle.model_id) != key or submitted.request_checksum != request.request_checksum:
                raise PrevisExecutionError("previs_submit_receipt_invalid")
            await self.worker._provider_lifecycle_call("bind_provider_generation", self.lease,
                self.handle.request_id, provider_generation_state="submitted",
                next_reconcile_at=datetime.now(UTC), provider_execution_receipt=self.handle.durable_projection())
        self.phase = "poll"
        started = time.monotonic()
        for _ in range(self.worker.config.max_poll_attempts):
            if time.monotonic() - started >= self.worker.config.max_poll_seconds:
                await self.defer()
                return
            current = await self.active()
            if current.provider_generation_state != "succeeded":
                status = await self.call(lambda: self.provider.query(self.handle))
                if not isinstance(status, ProviderStatus) or status.handle != self.handle:
                    raise PrevisExecutionError("previs_provider_status_invalid")
                if status.state in {"queued", "running"}:
                    state = "processing" if status.state == "running" else "queued"
                    # 遅いstatus endpointが過去のqueuedへ戻しても永続stateは後退させない。
                    if current.provider_generation_state == "processing" and state == "queued":
                        state = "processing"
                    await self.worker._record_provider_observation(self.lease, state,
                        provider_generation_id=self.handle.request_id,
                        next_reconcile_at=datetime.now(UTC) + timedelta(seconds=5))
                    await self.call(lambda: asyncio.sleep(max(0.05, min(self.worker.config.poll_seconds, 5))))
                    continue
                if status.state in {"failed", "cancelled"}:
                    await self.worker._record_provider_observation(self.lease, status.state, provider_generation_id=self.handle.request_id)
                    if status.state == "cancelled":
                        await self.worker._cancel(self.lease)
                        return
                    raise PrevisExecutionError("previs_provider_failed")
            if current.provider_generation_state == "succeeded":
                self.phase = "download"
            result = await self.call(lambda: self.provider.result(self.handle))
            if not isinstance(result, ProviderResult) or result.handle != self.handle:
                raise PrevisExecutionError("previs_provider_result_invalid")
            if result.state == "pending":
                await self.defer()
                return
            if result.state != "succeeded":
                await self.worker._record_provider_observation(self.lease, result.state, provider_generation_id=self.handle.request_id)
                if result.state == "cancelled":
                    await self.worker._cancel(self.lease)
                    return
                raise PrevisExecutionError("previs_provider_failed")
            await self.worker._record_provider_observation(self.lease, "succeeded", provider_generation_id=self.handle.request_id)
            current = await self.active()
            if getattr(current.status, "value", current.status) != "output_pending":
                await self.worker._mark_output_pending(self.lease)
            self.phase = "download"
            policy = (self.worker.previs_video_download_policies or {}).get(key)
            if policy is None:
                # URLは認証済みproviderのtyped結果だけから得る。任意のユーザーURL不可。
                # exact hostへpinし、既存downloaderのDNS/IP/HTTPS/redirect制限を維持する。
                host = urlsplit(result.video_url or "").hostname
                if not host:
                    raise PrevisExecutionError("previs_download_policy_unavailable")
                policy = RemoteVideoDownloadPolicy(allowed_hosts=frozenset({host}),
                    max_bytes=self.worker.config.max_output_bytes)
            downloaded = await self.call(partial(self.provider.download, result, policy=policy))
            data = downloaded.data
            if not isinstance(data, bytes) or len(data) > self.worker.config.max_output_bytes:
                raise PrevisExecutionError("previs_output_size_invalid")
            self.phase = "validate_output"
            settings = self.snapshot["previs_settings" if self.stage == "previs" else "final_settings"]
            audio = "mute" if self.stage == "previs" else settings["audio_policy"]
            data, metadata, media_policy = await self.call(partial(self.finalize_media, data,
                requested_duration=settings["duration"], audio_policy=audio))
            await self.ingest(data, metadata, {"provider_id": key[0], "model_id": key[1],
                "provider_generation_id": self.handle.request_id, "provider_result": result.durable_projection(),
                "actual_prompt": self.snapshot["actual_prompt"], "expanded_prompt": result.expanded_prompt,
                "media_policy": media_policy})
            return
        await self.defer()

    async def execute(self) -> str:
        try:
            if self.manifest.purpose != "video_previs" or self.manifest.provenance.get("previs_video") != self.envelope or (
                self.manifest.executor_kind, self.manifest.provider_id, self.manifest.model_id,
                tuple(self.manifest.input_asset_ids), self.manifest.prompt,
            ) != (self.run.executor_kind, self.run.provider_id, self.run.model_id,
                  tuple(self.run.input_asset_ids), self.run.request_json.get("prompt", "")):
                raise PrevisExecutionError("previs_manifest_mismatch")
            if self.stage == "depth":
                await self.depth()
            elif self.stage in {"previs", "final"}:
                await self.remote()
            else:
                raise PrevisExecutionError("previs_stage_invalid")
        except (FencingError, _Cancelled):
            pass
        except asyncio.CancelledError:
            self.stop.set()
            # lease回復がsubmitting→submit_uncertainを行う。再送可能状態へ戻さない。
            raise
        except Exception as exc:  # noqa: BLE001 - map all executor failures to durable redacted state
            try:
                current = await self.worker._get(self.run.run_id)
                if getattr(current.status, "value", current.status) in {"succeeded", "cancelled", "failed", "quarantined"}:
                    return self.run.run_id
                if current.provider_generation_id is None and current.provider_generation_state in {"submitting", "submit_uncertain"}:
                    await self.worker._mark_provider_submit_uncertain(self.lease)
                elif self.phase in {"download", "ingest"} and current.provider_generation_state == "succeeded":
                    await self.worker._fail(self.lease, "previs_result_download_failed" if self.phase == "download" else "previs_result_ingest_failed")
                elif self.phase == "poll" and isinstance(exc, PrevisProviderError) and (exc.status_code in {429, 500, 502, 503, 504} or exc.code == "provider_transport_failed"):
                    await self.defer(min(max(exc.retry_after_seconds or 5, 1), 300))
                else:
                    code = getattr(exc, "code", "previs_execution_failed")
                    if not isinstance(code, str) or not code.replace("_", "").isalnum() or len(code) > 100:
                        code = "previs_execution_failed"
                    await self.worker._fail(self.lease, code, quarantine=isinstance(exc, (ValueError, TypeError, VideoMetadataError)))
            except FencingError:
                pass
        return self.run.run_id


async def run_previs_video_task(worker: Any, lease: Any, run: Any, manifest: Any) -> str:
    return await _Execution(worker, lease, run, manifest).execute()
