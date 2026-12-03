"""外部Context Loopのversioned adapter。node実装・checkpoint形式を持ち込まない。"""
from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
import os
import re
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from collections import OrderedDict
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, model_serializer, model_validator

from .h3_production import Contract, ProductionError, canonical, digest
from .h3_reference_roles import render_subject_definitions

DEFAULT_PRODUCTION_CONFIG = Path(__file__).resolve().parents[2] / "runtime" / "generation-studio" / "h3-production.json"


def _hidden_subprocess_kwargs():
    """Keep non-interactive Windows helpers out of the visible console."""

    return {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}


class _RuntimeArtifactHashes:
    """process内だけのmetadata LRU。同じ実ファイルの同時hashを一度に集約する。"""
    def __init__(self, max_entries: int = 128):
        self.max_entries = max_entries
        self.entries: OrderedDict[tuple, str] = OrderedDict()
        self.failures: OrderedDict[tuple, None] = OrderedDict()
        self.pending: set[tuple] = set()
        self.changed = threading.Condition()

    @staticmethod
    def _key(path: Path, stat) -> tuple:
        return (os.path.normcase(str(path)), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns,
                stat.st_dev, stat.st_ino)

    def sha256(self, path: Path) -> str:
        path = path.resolve(strict=True)
        deadline = time.monotonic() + _ARTIFACT_HASH_WAIT_SECONDS
        while True:
            key = self._key(path, path.stat())
            with self.changed:
                cached = self.entries.get(key)
                if cached is not None:
                    self.entries.move_to_end(key)
                    break
                if key in self.failures:
                    raise ValueError("artifact could not be verified")
                if key in self.pending:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("artifact hash is still pending")
                    self.changed.wait(timeout=remaining)
                    # 待機中の差替え・更新も再statで新しいkeyへ切り替える。
                    continue
                self.pending.add(key)
                break
        if cached is not None:
            if self._key(path, path.stat()) != key:
                raise ValueError("artifact changed during cached verification")
            return cached
        try:
            with path.open("rb") as stream:
                opened = self._key(path, os.fstat(stream.fileno()))
                # WindowsではPath.statのctimeが作成日時、fstatのctimeが
                # metadata変更日時となるPythonがある。異なるAPI間では
                # file identity/size/mtimeだけを照合し、ctimeは同じAPIの前後で確認する。
                if opened[:3] + opened[4:] != key[:3] + key[4:]:
                    raise ValueError("artifact replaced before hashing")
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
                if (self._key(path, os.fstat(stream.fileno())) != opened
                        or self._key(path, path.stat()) != key):
                    raise ValueError("artifact changed while hashing")
            with self.changed:
                self.entries[key] = actual
                self.entries.move_to_end(key)
                while len(self.entries) > self.max_entries:
                    self.entries.popitem(last=False)
            return actual
        finally:
            with self.changed:
                self.pending.discard(key)
                self.changed.notify_all()

    def request_sha256(self, path: Path) -> str | None:
        """Return a digest only when this exact file identity is already verified.

        A cold identity is hashed by the process-local executor and reported as
        pending. Callers that need an immediate readiness answer must not wait
        for a large artifact to finish hashing.
        """
        path = path.resolve(strict=True)
        key = self._key(path, path.stat())
        schedule = False
        failed = False
        with self.changed:
            # Keep only the current identity for this path in the metadata LRU.
            for prior in [entry for entry in self.entries if entry[0] == key[0] and entry != key]:
                self.entries.pop(prior, None)
            for prior in [entry for entry in self.failures if entry[0] == key[0] and entry != key]:
                self.failures.pop(prior, None)
            cached = self.entries.get(key)
            if cached is not None:
                self.entries.move_to_end(key)
            elif key in self.failures:
                self.failures.move_to_end(key)
                failed = True
            elif key not in self.pending:
                if _ARTIFACT_HASH_SLOTS.acquire(blocking=False):
                    self.pending.add(key)
                    schedule = True
        if cached is not None:
            if self._key(path, path.stat()) != key:
                with self.changed:
                    self.entries.pop(key, None)
                raise ValueError("artifact changed during cached verification")
            return cached
        if failed:
            raise ValueError("artifact could not be verified")
        if schedule:
            try:
                _ARTIFACT_HASH_EXECUTOR.submit(self._hash_to_cache, path, key)
            except Exception:
                with self.changed:
                    self.pending.discard(key)
                    self.changed.notify_all()
                _ARTIFACT_HASH_SLOTS.release()
                raise
        return None

    def _hash_to_cache(self, path: Path, key: tuple) -> None:
        started = time.perf_counter()
        outcome = "invalidated"
        failed = False
        try:
            with path.open("rb") as stream:
                opened = self._key(path, os.fstat(stream.fileno()))
                # Path.stat and fstat ctime may differ on Windows; compare the
                # fields shared by the existing synchronous verification path.
                if opened[:3] + opened[4:] != key[:3] + key[4:]:
                    raise ValueError("artifact replaced before hashing")
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
                if (self._key(path, os.fstat(stream.fileno())) != opened
                        or self._key(path, path.stat()) != key):
                    raise ValueError("artifact changed while hashing")
            with self.changed:
                self.entries[key] = actual
                self.entries.move_to_end(key)
                while len(self.entries) > self.max_entries:
                    self.entries.popitem(last=False)
            outcome = "verified"
        except OSError:
            # A stat-able identity that cannot be opened/read is a terminal
            # failure until its file identity changes.
            outcome = "failed"
            failed = True
        except ValueError:
            # An unstable or unreadable identity is never cached as verified.
            outcome = "invalidated"
        except Exception:
            outcome = "error"
            failed = True
        finally:
            with self.changed:
                self.pending.discard(key)
                if failed:
                    self.failures[key] = None
                    self.failures.move_to_end(key)
                    while len(self.failures) > self.max_entries:
                        self.failures.popitem(last=False)
                else:
                    self.failures.pop(key, None)
                self.changed.notify_all()
            _ARTIFACT_HASH_SLOTS.release()
            _log_runtime_stage("artifact_hash", outcome, started)


_ARTIFACT_HASHES = _RuntimeArtifactHashes()
_ARTIFACT_HASH_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="h3-artifact-sha256")
_ARTIFACT_HASH_SLOTS = threading.BoundedSemaphore(4)
_ARTIFACT_HASH_WAIT_SECONDS = 2.0
_LOGGER = logging.getLogger(__name__)


def _log_runtime_stage(stage: str, outcome: str, started: float) -> None:
    """Emit stage timing without runtime identity, paths, or content."""
    elapsed_ms = (time.perf_counter() - started) * 1000
    _LOGGER.info("h3_runtime_readiness stage=%s outcome=%s duration_ms=%.1f", stage, outcome, elapsed_ms)


class InputTarget(Contract):
    node: str = Field(min_length=1, max_length=100)
    input: str = Field(min_length=1, max_length=100)


class RefModChoice(Contract):
    file_name: str = Field(pattern=r"^[A-Za-z0-9_.-]+\.safetensors$")
    artifact_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,100}$")


class ReferenceSlot(Contract):
    media: Literal["image", "video", "audio", "refmod"]
    source: InputTarget
    strength: InputTarget | None = None
    # RefMod loader selection is a server-owned enum, keyed by the source CAS
    # checksum. The UI never receives model paths or tensors.
    refmod_choices: dict[str, RefModChoice] = Field(default_factory=dict)


class WorkflowPin(Contract):
    version_id: str = Field(pattern=r"^wfv_[A-Za-z0-9_-]+$")
    compiled_graph_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    output_node: str = Field(min_length=1, max_length=100)
    run_name: list[InputTarget] = Field(default_factory=list, max_length=16)
    plan_node: str | None = None
    loop_node: str | None = None
    references: list[ReferenceSlot] = Field(default_factory=list, max_length=16)
    prompt_role: Literal["source-motion-v1"] | None = None

    @model_serializer(mode="wrap")
    def preserve_legacy_pin(self, handler):
        data = handler(self)
        if self.prompt_role is None:
            data.pop("prompt_role", None)
        return data


SOURCE_MOTION_ROLES = render_subject_definitions([
    {"label": "<Video 1>", "description": "Source motion and camera reference."},
    {"label": "<Picture 1>", "description": "Subject identity and appearance reference."},
])


def _validate_source_motion_roles(graph: dict, pin: WorkflowPin) -> None:
    def node_inputs(node, kind):
        value = graph.get(node, {})
        if not isinstance(value, dict) or value.get("class_type") != kind:
            raise ProductionError("prompt_role_binding_invalid", "Source motionの参照bindingが一致しません。")
        return value.get("inputs", {})

    conditioning = node_inputs("conditioning", "MiniMaxH3ReferenceToVideo")
    interval = node_inputs("source_motion_interval", "MiniMaxH3ContexLoopSourceVideoInterval")
    node_inputs("appearance_reference", "LoadImage")
    components = node_inputs("source_video_components", "GetVideoComponents")
    node_inputs("source_video", "LoadVideo")
    current = node_inputs("current", "MiniMaxH3ChainCurrent")
    start = node_inputs(pin.loop_node, "MiniMaxH3ChainLoopStart")
    mask_components = node_inputs("mask_video_components", "GetVideoComponents")
    node_inputs("mask_video", "LoadVideo")
    mask = node_inputs("mask", "ImageToMask")
    mask_slice = node_inputs("mask_slice", "MiniMaxH3ContexLoopMaskSlice")
    target = node_inputs("source_target", "MiniMaxH3ContexLoopSourceAVTarget")
    if (conditioning.get("prompt") != ["current", 4]
            or conditioning.get("ref_images.ref_image_0") != ["appearance_reference", 0]
            or conditioning.get("ref_videos.ref_video_0") != ["source_motion_interval", 0]
            or interval.get("state") != ["current", 0]
            or interval.get("width") != ["current", 8]
            or interval.get("height") != ["current", 9]
            or interval.get("source_frames") != ["source_video_components", 0]
            or interval.get("source_fps") != ["source_video_components", 2]
            or components.get("video") != ["source_video", 0]
            or current.get("state") != [pin.loop_node, 1]
            or start.get("plan") != [pin.plan_node, 0]
            or mask_components.get("video") != ["mask_video", 0]
            or mask.get("image") != ["mask_video_components", 0]
            or mask_slice.get("mask") != ["mask", 0]
            or mask_slice.get("state") != ["current", 0]
            or mask_slice.get("source_fps") != ["mask_video_components", 2]
            or target.get("state") != ["current", 0]
            or target.get("source_frames") != ["source_video_components", 0]
            or target.get("source_audio") != ["source_video_components", 1]
            or target.get("source_fps") != ["source_video_components", 2]
            or target.get("crop", "center") not in ("disabled", "center")
            or target.get("crop", "center") != interval.get("crop", "center")
            or {key for key in conditioning if key.startswith("ref_videos.ref_video_")} != {"ref_videos.ref_video_0"}):
        raise ProductionError("prompt_role_binding_invalid", "Source motionの参照bindingが一致しません。")
    # Slot順はworkerの入力asset順と対応する。graph上の各画像参照も
    # 確認し、同じvideo MIMEのsourceとmaskを入れ替えられないようにする。
    images = [slot for slot in pin.references if slot.media == "image"]
    expected = []
    for index in range(len(images)):
        name = "appearance_reference" if index == 0 else f"appearance_reference_{index + 1}"
        node_inputs(name, "LoadImage")
        if conditioning.get(f"ref_images.ref_image_{index}") != [name, 0]:
            raise ProductionError("prompt_role_binding_invalid", "Source motionの参照bindingが一致しません。")
        expected.append(ReferenceSlot(media="image", source=InputTarget(node=name, input="image")))
    image_inputs = {key for key in conditioning if key.startswith("ref_images.ref_image_")}
    expected_inputs = {f"ref_images.ref_image_{index}" for index in range(len(images))}
    optional_frame = conditioning.get("ref_images.ref_image_1")
    if len(images) == 1 and optional_frame in (["source_input_frame0", 0], ["source_input_frame0_masked", 0]):
        expected_inputs.add("ref_images.ref_image_1")
        frame = node_inputs("source_input_frame0", "ImageFromBatch")
        if (frame.get("image") != ["source_video_components", 0]
                or frame.get("batch_index") != 0 or frame.get("length") != 1):
            raise ProductionError("prompt_role_binding_invalid", "Source motionの参照bindingが一致しません。")
        if optional_frame[0] == "source_input_frame0_masked":
            composite = node_inputs("source_input_frame0_masked", "ImageCompositeMasked")
            mask_frame = node_inputs("source_input_mask_frame0", "ImageFromBatch")
            input_mask = node_inputs("source_input_mask", "ImageToMask")
            node_inputs("source_input_mask_fill", "EmptyImage")
            if (composite.get("destination") != ["source_input_frame0", 0]
                    or composite.get("source") != ["source_input_mask_fill", 0]
                    or composite.get("mask") != ["source_input_mask", 0]
                    or input_mask.get("image") != ["source_input_mask_frame0", 0]
                    or mask_frame.get("image") != ["mask_video_components", 0]
                    or mask_frame.get("batch_index") != 0 or mask_frame.get("length") != 1):
                raise ProductionError("prompt_role_binding_invalid", "Source motionの参照bindingが一致しません。")
    if image_inputs != expected_inputs:
        raise ProductionError("prompt_role_binding_invalid", "Source motionの参照bindingが一致しません。")
    expected.extend([
        ReferenceSlot(media="video", source=InputTarget(node="source_video", input="file")),
        ReferenceSlot(media="video", source=InputTarget(node="mask_video", input="file")),
    ])
    if not images or pin.references != expected:
        raise ProductionError("prompt_role_binding_invalid", "Source motionの参照bindingが一致しません。")


class Profile(Contract):
    profile_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,80}$")
    title: str = Field(min_length=1, max_length=160)
    # Scoped registry identity must never become a cross-Project bypass.
    workspace_id: str
    project_id: str
    adapter_revision: Literal["context-loop/0.6", "context-loop/0.7"] = "context-loop/0.6"
    purpose: Literal["validation", "production"] = "production"
    repositories: dict[str, str]
    # Symbolic artifact identity -> SHA-256. Includes model, CLIP, both VAEs,
    # every LoRA and every reusable RefMod referenced by a slot.
    artifacts: dict[str, str] = Field(min_length=1)
    lora_artifact_ids: list[str] = Field(default_factory=list)
    object_info_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    schema_nodes: list[str] = Field(default_factory=list, max_length=256)
    generation: WorkflowPin
    assembly: WorkflowPin | None = None
    refmod_creation: WorkflowPin | None = None
    fps: Literal[24] = 24
    max_frames: int = Field(default=3592, ge=1, le=3592)
    # Exact valid lengths are captured from the approved workflow, not guessed.
    frame_lengths: list[int] = Field(min_length=1, max_length=4096)
    review_wait_seconds: int = Field(default=86400, ge=60, le=604800)
    evidence_id: str = Field(min_length=8, max_length=160)

    @model_serializer(mode="wrap")
    def preserve_legacy_snapshot(self, handler):
        # 既存0.6 Runのprofile_checksumへ追加既定値を混入させない。
        data = handler(self)
        if self.adapter_revision == "context-loop/0.6":
            for key, default in (("purpose", "production"), ("schema_nodes", []), ("refmod_creation", None)):
                if data.get(key) == default:
                    data.pop(key, None)
        return data

    @model_validator(mode="after")
    def pins_are_complete(self):
        if not {"comfyui", "context_loop", "refmod", "motion_context"} <= self.repositories.keys():
            raise ValueError("ComfyUI/Context Loop/RefModのcommit pinが必要です。")
        if any(not re.fullmatch(r"[a-f0-9]{40}", v) for v in self.repositories.values()):
            raise ValueError("repository pinは40桁commit SHAです。")
        if not {"h3_model", "text_encoder", "video_vae", "audio_vae"} <= self.artifacts.keys():
            raise ValueError("H3 model/encoder/両VAEのartifact pinが必要です。")
        if any(not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", k) for k in (*self.repositories, *self.artifacts)):
            raise ValueError("inventory名はsymbolic IDです。")
        for pin in (self.generation, self.assembly, self.refmod_creation):
            if pin:
                for slot in pin.references:
                    for checksum, choice in slot.refmod_choices.items():
                        if not re.fullmatch(r"[a-f0-9]{64}", checksum) or choice.artifact_id not in self.artifacts:
                            raise ValueError("RefMod cacheの元Assetとartifact pinが必要です。")
                        if ".." in choice.file_name:
                            raise ValueError("RefMod loader名が不正です。")
        if any(not re.fullmatch(r"[a-f0-9]{64}", v) for v in self.artifacts.values()):
            raise ValueError("artifact pinはSHA-256です。")
        if not set(self.lora_artifact_ids) <= self.artifacts.keys():
            raise ValueError("すべてのLoRAをartifact pinへ含めてください。")
        if not self.generation.plan_node or not self.generation.loop_node:
            raise ValueError("generationのPlan/Loop Start bindingが必要です。")
        if not self.generation.run_name or (self.assembly and not self.assembly.run_name):
            raise ValueError("generation/assemblyのrun_name bindingが必要です。")
        if self.adapter_revision == "context-loop/0.7":
            if not self.schema_nodes or len(set(self.schema_nodes)) != len(self.schema_nodes):
                raise ValueError("0.7には重複のない使用node schema一覧が必要です。")
            if self.assembly and (not self.assembly.plan_node or self.assembly.loop_node):
                raise ValueError("0.7 AssemblyにはPlan bindingが必要です。")
        if self.refmod_creation and (self.refmod_creation.plan_node or self.refmod_creation.loop_node):
            raise ValueError("RefMod抽出にはPlan/Loop bindingを設定できません。")
        if any(x < 5 or x > self.max_frames or x % 17 != 5 for x in self.frame_lengths):
            raise ValueError("frame_lengthsが範囲外です。")
        return self

    def public(self):
        return {"profile_id": self.profile_id, "title": self.title, "fps": self.fps,
                "adapter_revision": self.adapter_revision, "purpose": self.purpose,
                "refmod_creation": self.refmod_creation is not None,
                "frame_lengths": sorted(set(self.frame_lengths)), "max_frames": self.max_frames,
                "reference_slots": [s.media for s in self.generation.references],
                "assembly": self.assembly is not None, "repositories": self.repositories,
                "artifacts": self.artifacts, "lora_artifact_ids": self.lora_artifact_ids,
                "generation_workflow_hash": self.generation.compiled_graph_hash,
                "assembly_workflow_hash": self.assembly.compiled_graph_hash if self.assembly else None,
                "evidence_id": self.evidence_id, "checksum": digest(self)}


class RuntimeProfiles:
    """Operator設定だけを読む。runtimeのclone/update/installは一切しない。

    APIとworkerに同じ設定を渡す。mountされた外部runtimeのGitとmodel bytesを
    read-onlyで検証できない環境は、未知のversionとして生成を拒否する。
    """
    def __init__(self, config: dict | None = None):
        self._provided = config

    def configuration(self) -> dict:
        if self._provided is not None:
            return deepcopy(self._provided)
        filename = os.environ.get("GENERATION_STUDIO_H3_PRODUCTION_CONFIG")
        if not filename:
            if not DEFAULT_PRODUCTION_CONFIG.is_file():
                return {"profiles": []}
            filename = DEFAULT_PRODUCTION_CONFIG
        try:
            path = Path(filename)
            if path.stat().st_size > 2 * 1024 * 1024:
                raise ValueError("oversized")
            value = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(value, dict):
                raise TypeError("invalid")
            return value
        except (OSError, ValueError, TypeError) as exc:
            raise ProductionError("runtime_config_invalid", "H3 Productionのserver設定を読めません。", 503) from exc

    def profiles(self, scope) -> list[Profile]:
        try:
            rows = [Profile.model_validate(x) for x in self.configuration().get("profiles", [])]
            if len({x.profile_id for x in rows}) != len(rows):
                raise ValueError("duplicate profile")
            return [x for x in rows if (x.workspace_id, x.project_id) == (scope.workspace_id, scope.project_id)]
        except ValueError as exc:
            raise ProductionError("runtime_config_invalid", "H3 Productionのpin設定が不正です。", 503) from exc

    def get(self, scope, profile_id) -> Profile:
        result = next((p for p in self.profiles(scope) if p.profile_id == profile_id), None)
        if result is None:
            raise ProductionError("profile_unavailable", "このProjectに承認済みRuntime Profileがありません。", 503)
        return result

    def _verify_repositories(self, profile: Profile, config: dict | None = None):
        config = self.configuration() if config is None else config
        roots = config.get("repository_roots", {})
        for name, expected in profile.repositories.items():
            root = roots.get(name)
            if not root:
                raise ProductionError("runtime_inventory_missing", f"{name}のread-only runtime inventoryがありません。", 503)
            try:
                head = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=10, **_hidden_subprocess_kwargs()).stdout.strip()
                dirty = subprocess.run(["git", "-C", root, "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, check=True, timeout=10, **_hidden_subprocess_kwargs()).stdout.strip()
            except (OSError, subprocess.SubprocessError) as exc:
                raise ProductionError("runtime_inventory_unreadable", f"{name}のrevisionを確認できません。", 503) from exc
            if head != expected or dirty:
                raise ProductionError("runtime_revision_drift", f"{name}が承認済みcommitと一致しないか、未commit変更があります。")

    def _verify_files(self, profile: Profile):
        config = self.configuration()
        self._verify_repositories(profile, config)
        files = config.get("artifact_files", {})
        for artifact_id, expected in profile.artifacts.items():
            try:
                path = Path(files[artifact_id]).resolve(strict=True)
                actual = _ARTIFACT_HASHES.sha256(path)
                if actual != expected:
                    raise ValueError("digest mismatch")
            except (KeyError, OSError, TypeError, ValueError) as exc:
                raise ProductionError("runtime_artifact_drift", f"artifact {artifact_id} のchecksumを確認できません。") from exc

    async def verify(self, profile, adapter):
        await asyncio.to_thread(self._verify_files, profile)
        capabilities = await adapter.capabilities()
        actual = capabilities.object_info_hash
        if profile.adapter_revision == "context-loop/0.7":
            response = await adapter._request("GET", "/object_info")
            actual = schema_hash(response.json(), profile.schema_nodes)
        if actual != profile.object_info_hash:
            raise ProductionError("runtime_schema_drift", "ComfyUI node schemaが承認時と異なります。")
        return capabilities

    async def verify_readiness(self, profile, adapter):
        """Check readiness without making an HTTP request wait for a cold hash."""
        total_started = time.perf_counter()
        stage_started = time.perf_counter()
        config = self.configuration()
        try:
            await asyncio.to_thread(self._verify_repositories, profile, config)
            _log_runtime_stage("repository_pins", "verified", stage_started)
        except Exception:
            _log_runtime_stage("repository_pins", "failed", stage_started)
            raise

        stage_started = time.perf_counter()
        files = config.get("artifact_files", {})
        pending = False
        for artifact_id, expected in profile.artifacts.items():
            try:
                actual = _ARTIFACT_HASHES.request_sha256(Path(files[artifact_id]))
            except (KeyError, OSError, TypeError, ValueError) as exc:
                _log_runtime_stage("artifact_hash", "failed", stage_started)
                raise ProductionError("runtime_artifact_drift", f"artifact {artifact_id} のchecksumを確認できません。") from exc
            if actual is None:
                pending = True
            elif actual != expected:
                _log_runtime_stage("artifact_hash", "mismatch", stage_started)
                raise ProductionError("runtime_artifact_drift", f"artifact {artifact_id} のchecksumを確認できません。")
        _log_runtime_stage("artifact_hash", "pending" if pending else "verified", stage_started)
        if pending:
            _log_runtime_stage("total", "pending", total_started)
            raise ProductionError("runtime_artifact_verification_pending", "Runtime artifactのSHA-256確認を処理中です。", 503)

        stage_started = time.perf_counter()
        try:
            capabilities = await adapter.capabilities()
            _log_runtime_stage("capabilities", "verified", stage_started)
        except Exception:
            _log_runtime_stage("capabilities", "failed", stage_started)
            raise
        actual = capabilities.object_info_hash
        if profile.adapter_revision == "context-loop/0.7":
            stage_started = time.perf_counter()
            try:
                response = await adapter._request("GET", "/object_info")
                actual = schema_hash(response.json(), profile.schema_nodes)
                _log_runtime_stage("object_info_schema", "verified", stage_started)
            except Exception:
                _log_runtime_stage("object_info_schema", "failed", stage_started)
                raise
        if actual != profile.object_info_hash:
            _log_runtime_stage("total", "schema_mismatch", total_started)
            raise ProductionError("runtime_schema_drift", "ComfyUI node schemaが承認時と異なります。")
        _log_runtime_stage("total", "verified", total_started)
        return capabilities

    def resolve_refmod(self, logical_name: str, expected_checksum: str | None = None) -> dict:
        """server-owned相対名だけを解決する。戻り値のpathはAPIへ公開しない。"""
        if (not isinstance(logical_name, str) or len(logical_name) > 240
                or not re.fullmatch(r"[A-Za-z0-9_-]+(?:/[A-Za-z0-9_.-]+)*", logical_name)
                or any(part in {".", ".."} or part.endswith((".", " ")) for part in logical_name.split("/"))
                or logical_name.endswith(".safetensors")):
            raise ProductionError("refmod_name_invalid", "RefModの論理名が不正です。", 422)
        try:
            root = Path(self.configuration()["refmod_root"]).resolve(strict=True)
            path = (root / (logical_name + ".safetensors")).resolve()
            if not root.is_dir() or not path.is_relative_to(root):
                raise ValueError("outside root")
            if not path.exists():
                raise ProductionError("runtime_artifact_missing", "RefModファイルはまだ作成されていません。", 404)
            if not path.is_file():
                raise ValueError("not a file")
            before = path.stat()
            with path.open("rb") as handle:
                checksum = hashlib.file_digest(handle, "sha256").hexdigest()
            after = path.stat()
            if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                    after.st_size, after.st_mtime_ns, after.st_ctime_ns):
                raise ValueError("changed while hashing")
            if expected_checksum is not None and checksum != expected_checksum:
                raise ValueError("checksum mismatch")
        except ProductionError:
            raise
        except (KeyError, OSError, TypeError, ValueError) as exc:
            raise ProductionError("refmod_artifact_drift", "RefModファイルの存在とchecksumを確認できません。") from exc
        return {"path": path, "logical_name": logical_name,
                "runtime_file_name": logical_name + ".safetensors", "sha256": checksum,
                "byte_size": before.st_size}


def schema_hash(object_info: dict, node_classes: list[str]) -> str:
    """0.7の使用nodeを固定。RefMod/入力画像の列挙値以外はschema差分とする。"""
    if not isinstance(object_info, dict) or not node_classes:
        raise ProductionError("runtime_schema_drift", "使用node schemaを確認できません。")
    selected = {}
    for name in sorted(set(node_classes)):
        if not isinstance(object_info.get(name), dict):
            raise ProductionError("runtime_schema_drift", f"必要なnode {name} がありません。")
        node = deepcopy(object_info[name])
        if name in {"MiniMaxH3RefModsLoader", "LoadImage", "LoadVideo"}:
            for section in ("required", "optional"):
                for key, spec in node.get("input", {}).get(section, {}).items():
                    dynamic = (
                        (name == "MiniMaxH3RefModsLoader" and re.fullmatch(r"mod_[1-8]", key))
                        or (name == "LoadImage" and key == "image")
                        or (name == "LoadVideo" and key == "file")
                    )
                    if dynamic and isinstance(spec, list) and spec:
                        if isinstance(spec[0], list):
                            spec[0] = ["<runtime-asset-library>"]
                        elif spec[0] == "COMBO" and len(spec) > 1 and isinstance(spec[1], dict):
                            spec[1]["options"] = ["<runtime-asset-library>"]
                            if name == "LoadVideo" and key == "file" and "default" in spec[1]:
                                spec[1]["default"] = "<runtime-asset-library>"
        selected[name] = node
    return hashlib.sha256(canonical(selected).encode()).hexdigest()


def value(record: Any, name: str, default=None):
    return record.get(name, default) if isinstance(record, dict) else getattr(record, name, default)


async def workflow_record(registry, scope, pin: WorkflowPin):
    if registry is None:
        raise ProductionError("workflow_unavailable", "Workflow Registryを利用できません。", 503)
    getter = getattr(registry, "get", None) if not hasattr(registry, "get_version") else None
    if getter is not None:
        params = inspect.signature(getter).parameters
        result = getter(pin.version_id, scope=scope) if "scope" in params else getter(pin.version_id)
    else:
        result = registry.get_version(scope, pin.version_id)
    record = await result if inspect.isawaitable(result) else result
    if isinstance(record, dict):
        record = dict(record)
        for short, long in (("definition_id", "workflow_definition_id"), ("version_id", "workflow_version_id")):
            if short not in record:
                record[short] = record.get(long)
    if value(record, "verification") != "verified":
        raise ProductionError("workflow_unverified", "Workflow Registryに実測済みのversionを登録してください。")
    if value(record, "workspace_id") != scope.workspace_id or value(record, "project_id") != scope.project_id:
        raise ProductionError("workflow_scope", "WorkflowはこのProjectのversionではありません。", 404)
    if value(record, "version_id") != pin.version_id or not value(record, "compiler_version"):
        raise ProductionError("workflow_identity", "Workflowの固定version情報が不足しています。")
    graph = value(record, "compiled_graph")
    if not isinstance(graph, dict) or not graph:
        raise ProductionError("workflow_invalid", "API-format workflowがありません。")
    actual = hashlib.sha256(canonical(graph).encode()).hexdigest()
    if value(record, "compiled_graph_hash") != pin.compiled_graph_hash or actual != pin.compiled_graph_hash:
        raise ProductionError("workflow_drift", "Workflow JSONのchecksumがpinと一致しません。")
    if pin.output_node not in graph:
        raise ProductionError("workflow_invalid", "指定されたoutput nodeがありません。")
    return record


def set_input(graph: dict, target: InputTarget, value: Any):
    node = graph.get(target.node)
    if not isinstance(node, dict) or target.input not in node.get("inputs", {}):
        raise ProductionError("binding_missing", "Workflowのinput bindingが一致しません。")
    node["inputs"][target.input] = value


def _same_uint64_seed(expected: Any, actual: Any) -> bool:
    """native archiveのseed文字列だけをuint64整数と厳密に同値比較する。"""
    def parse(seed):
        if type(seed) is int:
            return seed if 0 <= seed <= 18446744073709551615 else None
        if isinstance(seed, str) and re.fullmatch(r"(?:0|[1-9][0-9]{0,19})", seed):
            number = int(seed)
            return number if number <= 18446744073709551615 else None
        return None
    expected_number, actual_number = parse(expected), parse(actual)
    return expected_number is not None and actual_number is not None and expected_number == actual_number


def build_graph(graph: dict, pin: WorkflowPin, snapshot: dict) -> dict:
    """承認済みgraphへsemantic入力だけを代入する。新nodeは生成しない。"""
    revision = snapshot.get("profile", {}).get("adapter_revision", "context-loop/0.6")
    if revision not in {"context-loop/0.6", "context-loop/0.7"}:
        raise ProductionError("unsupported_adapter", "未対応のContext Loop adapterです。")
    modern = revision == "context-loop/0.7"
    graph = deepcopy(graph)
    for target in pin.run_name:
        set_input(graph, target, snapshot["native_run_name"])
    if snapshot["action"] == "assemble":
        allowed = {"MiniMaxH3ChainManifestLoad", "MiniMaxH3ChainAssemble"}
        if modern:
            allowed.add("MiniMaxH3ChainPlan")
        if (pin.loop_node or (not modern and pin.plan_node) or any(
            not isinstance(node, dict) or node.get("class_type") not in allowed for node in graph.values()
        )):
            raise ProductionError("assembly_graph_invalid", "Assemblyにはsamplingのない独立workflowが必要です。")
        if not modern:
            return graph
        if not snapshot.get("saved_plan_inputs"):
            raise ProductionError("saved_plan_unavailable", "Assemblyには保存済みPlanが必要です。")
        if len(graph) != 3 or sorted(n["class_type"] for n in graph.values()) != sorted(allowed):
            raise ProductionError("assembly_graph_invalid", "0.7 AssemblyはPlan、Manifest Load、Assembleの固定graphです。")
        load_id = next(k for k, n in graph.items() if n["class_type"] == "MiniMaxH3ChainManifestLoad")
        if (graph[load_id]["inputs"].get("plan") != [pin.plan_node, 0]
                or graph[pin.output_node]["class_type"] != "MiniMaxH3ChainAssemble"
                or graph[pin.output_node]["inputs"].get("manifest") != [load_id, 0]):
            raise ProductionError("assembly_graph_invalid", "AssemblyのPlan/Manifest bindingが一致しません。")
    plan = graph.get(pin.plan_node, {})
    start = graph.get(pin.loop_node, {})
    if (plan.get("class_type") not in {"MiniMaxH3ChainPlan", "MiniMaxH3ChainPlanModern"}
            or (snapshot["action"] != "assemble" and start.get("class_type") != "MiniMaxH3ChainLoopStart")):
        raise ProductionError("binding_missing", "Context LoopのPlan/Loop Startが一致しません。")
    if plan.get("inputs", {}).get("plan_json_input"):
        raise ProductionError("plan_authority_conflict", "別のplan_json_inputが接続されています。")
    if "project_assets" in plan.get("inputs", {}):
        # Carousel can silently override run_name. Its explicit run_name
        # binding is required; arbitrary upstream STRING providers are refused.
        source = plan["inputs"]["project_assets"]
        target = str(source[0]) if isinstance(source, list) and len(source) == 2 else ""
        if not any(t.node == target and t.input == "run_name" for t in pin.run_name):
            raise ProductionError("plan_authority_conflict", "Project Assetsのrun_name bindingが必要です。")
    for node in graph.values():
        if isinstance(node, dict) and "candidate_count" in node.get("inputs", {}):
            review_inputs = node.get("inputs", {})
            if review_inputs.get("candidate_count", 1) != 1:
                raise ProductionError("candidate_batch_unsupported", "このadapterはReview candidate_count=1の固定workflowを使用します。")
    native_plan = {"prompt_prefix": snapshot["brief"], "shots": [
        {"id": s["scene_id"], "prompt": s["prompt"], "length": s["frame_count"], "seed": int(s["seed"]),
         **({"context_length": s["context_length"]} if s.get("context_length") is not None else {})}
        for s in snapshot["scenes"]]}
    source_motion = "source_motion_interval" in graph or any(
        isinstance(node, dict) and node.get("class_type") == "MiniMaxH3ContexLoopSourceVideoInterval"
        for node in graph.values()
    )
    if source_motion and pin.prompt_role != "source-motion-v1":
        raise ProductionError("prompt_role_binding_invalid", "Source motionには固定役割contractが必要です。")
    if pin.prompt_role:
        _validate_source_motion_roles(graph, pin)
        native_plan["prompt_prefix"] = SOURCE_MOTION_ROLES + "\n\n" + snapshot["brief"]
    if modern:
        native_plan["chapters"] = [{"id": "delivery_" + str(i), "title": s.get("title", f"Scene {i}"),
            "start_scene_id": s["scene_id"], "text": ""} for i, s in enumerate(snapshot["scenes"], 1)]
    # On resume the execution plane's saved Plan/settings remain authoritative.
    saved_inputs = snapshot.get("saved_plan_inputs")
    if saved_inputs:
        if pin.prompt_role and saved_inputs.get("generation_fingerprint") != plan["inputs"].get("generation_fingerprint"):
            raise ProductionError("resume_settings_drift", "Runtimeの保存設定が固定workflowと異なります。")
        # Restore only authoring semantics from the native checkpoint record.
        # Loader/policy/dimensions stay pinned; unknown scalar settings may
        # never silently replace the approved graph on resume.
        for name, val in saved_inputs.items():
            if name in {"plan_json", "run_name"}:
                continue
            if modern and name == "base_seed" and name in plan["inputs"]:
                if not _same_uint64_seed(plan["inputs"][name], val):
                    raise ProductionError("resume_settings_drift", "Runtimeの保存設定が固定workflowと異なります。")
                continue
            if name in plan["inputs"] and not isinstance(plan["inputs"][name], list) and plan["inputs"][name] != val:
                raise ProductionError("resume_settings_drift", "Runtimeの保存設定が固定workflowと異なります。")
        native_plan = json.loads(saved_inputs["plan_json"])
        if not isinstance(native_plan, dict) or not isinstance(native_plan.get("shots"), list):
            raise ProductionError("resume_plan_invalid", "保存済みScene Planが不正です。")
        if [shot.get("id") for shot in native_plan["shots"]] != [shot["scene_id"] for shot in snapshot["scenes"]]:
            raise ProductionError("resume_plan_drift", "保存済みSceneの構成がこの制作計画と異なります。")
        if saved_inputs.get("run_name", snapshot["native_run_name"]) != snapshot["native_run_name"]:
            raise ProductionError("resume_identity_drift", "保存済みPlanが別の制作を参照しています。")
        if modern and [chapter.get("start_scene_id") for chapter in native_plan.get("chapters", [])] != [
                scene["scene_id"] for scene in snapshot["scenes"]]:
            raise ProductionError("resume_delivery_drift", "保存済みPlanのScene別delivery構成が一致しません。")
    set_input(graph, InputTarget(node=pin.plan_node, input="plan_json"), canonical(native_plan))
    if snapshot["action"] == "assemble":
        return graph
    if modern:
        # Review承認後の当該Sceneだけをnative chapter deliveryから取得する。
        # 任意の並行SaveVideo出力ではRetry前のtakeを拾う可能性がある。
        output = graph.get(pin.output_node, {})
        def upstream(node, input_name, class_type):
            link = node.get("inputs", {}).get(input_name)
            result = graph.get(str(link[0]), {}) if isinstance(link, list) and len(link) == 2 and link[1] == 0 else {}
            if result.get("class_type") != class_type:
                raise ProductionError("delivery_graph_invalid", "Scene出力はReview後のnative Chapter Deliveryへ接続してください。")
            return result
        if output.get("class_type") != "MiniMaxH3ChainAssemble":
            raise ProductionError("delivery_graph_invalid", "Scene出力はnative Assembleが必要です。")
        delivery = upstream(output, "manifest", "MiniMaxH3ChainChapterDelivery")
        end = upstream(delivery, "manifest", "MiniMaxH3ChainLoopEnd")
        review = upstream(end, "segment", "MiniMaxH3ChainReview")
        if delivery["inputs"].get("enabled") is not True or end["inputs"].get("flow") != [pin.loop_node, 0]:
            raise ProductionError("delivery_graph_invalid", "Scene別delivery/Loop bindingが一致しません。")
        if review["inputs"].get("enabled") is not True or review["inputs"].get("pending_review"):
            raise ProductionError("delivery_graph_invalid", "このProfileには有効なlive Reviewが必要です。")
        for node in graph.values():
            if node.get("class_type") == "MiniMaxH3ChainLoopEnd" and node["inputs"].get("execution_mode", "recursive") != "recursive":
                raise ProductionError("execution_mode_invalid", "StudioのScene単位実行はrecursive固定です。")
    # One top-level prompt per scene: no browser extension or recursive
    # frontend requeue is required, and Studio does not implement the loop.
    index = snapshot["scene_index"]
    set_input(graph, InputTarget(node=pin.loop_node, input="start_clip"), index)
    set_input(graph, InputTarget(node=pin.loop_node, input="scene_range"), str(index))
    return graph


class ContextLoopClient:
    """URL/method allowlist固定。browser由来のhost/pathをproxyしない。"""
    PREFIX = "/minimax_h3_context_loop/"

    def __init__(self, adapter):
        self.adapter = adapter

    async def call(self, method: str, endpoint: str, **kwargs):
        allowed = {("GET", "reviews"), ("GET", "checkpoints"), ("GET", "run"), ("POST", "review"), ("POST", "editorial")}
        if (method, endpoint) not in allowed:
            raise ProductionError("unsupported_runtime_action", "未対応のruntime操作です。", 422)
        request = getattr(self.adapter, "_request", None)
        if not callable(request):
            raise ProductionError("runtime_unavailable", "外部ComfyUI runtimeへ接続できません。", 503)
        try:
            response = await request(method, self.PREFIX + endpoint, **kwargs)
            if len(response.content) > 8 * 1024 * 1024:
                raise ValueError("oversized")
            body = response.json()
            if not isinstance(body, dict) or response.status_code >= 400 or body.get("error"):
                raise ValueError("rejected")
            return body
        except Exception as exc:
            raise ProductionError("runtime_request_uncertain" if method == "POST" else "runtime_unavailable",
                                  "Runtimeの応答を確認できません。状態を更新して確認してください。再送はしていません。", 503) from exc

    async def reviews(self, run_name):
        body = await self.call("GET", "reviews")
        return [r for r in body.get("reviews", []) if isinstance(r, dict) and r.get("run_name") == run_name]

    async def checkpoints(self, run_name):
        return await self.call("GET", "checkpoints", params={"run_name": run_name})

    async def saved_run(self, run_name):
        return await self.call("GET", "run", params={"run_name": run_name, "include_assets": "false"})


def public_review(native: dict, run_name: str) -> dict:
    # The native token/file path never becomes a browser-controlled authority.
    return {"review_id": digest([run_name, native.get("token")]),
            "scene_index": native.get("clip_index"), "scene_id": native.get("shot_id"),
            "prompt": native.get("scene_prompt", ""), "seed": str(native.get("seed", "0")),
            "actionable": native.get("actionable", True) and not native.get("candidate_batch_active", False) and int(native.get("candidate_count", 1)) <= 1,
            "candidate_batch": bool(native.get("candidate_batch_active")),
            "has_preview": bool(native.get("video")), "durable": bool(native.get("durable"))}


async def fetch_review_preview(adapter, native: dict, run_name: str, *, max_bytes=128 * 1024 * 1024):
    """Paused Reviewは/history未確定なので、scoped native Review自身へ束縛する。

    browserはreviewのopaque IDだけを渡し、filename/query/hostを選べない。
    既存Comfy adapterが検証した接続だけを使用し、streamで上限を守る。
    """
    import httpx

    from .comfy import OutputReference

    item = native.get("video")
    if native.get("run_name") != run_name or not isinstance(item, dict):
        raise ProductionError("preview_unavailable", "この制作のPreviewではありません。", 404)
    reference = OutputReference("h3-review", "review", item.get("filename", ""), item.get("subfolder", ""), item.get("type", "output"))
    reference.relative_query()
    if reference.file_type != "output" or not reference.subfolder.replace("\\", "/").startswith(f"h3_chains/{run_name}/"):
        raise ProductionError("preview_scope", "Previewはこの制作の出力ではありません。", 404)
    mime = {".mp4": "video/mp4", ".webm": "video/webm"}.get(Path(reference.filename).suffix.lower())
    if mime is None:
        raise ProductionError("preview_format", "未対応のPreview形式です。", 422)
    client = getattr(adapter, "_client", None)
    owned = client is None
    if owned:
        # base_url was allowlisted by HttpComfyAdapter construction; a raw
        # caller URL is never accepted by this boundary.
        client = httpx.AsyncClient(base_url=adapter.base_url, timeout=adapter.timeout, follow_redirects=False, trust_env=False)
    try:
        async with client.stream("GET", "/view", params=reference.query_params(), follow_redirects=False) as response:
            if response.is_redirect or response.status_code != 200:
                raise ProductionError("preview_unavailable", "Runtime Previewを取得できません。", 503)
            payload = bytearray()
            async for chunk in response.aiter_bytes(1024 * 1024):
                if len(payload) + len(chunk) > max_bytes:
                    raise ProductionError("preview_size", "Previewが容量上限を超えました。", 413)
                payload.extend(chunk)
            return bytes(payload), mime
    finally:
        if owned:
            await client.aclose()
