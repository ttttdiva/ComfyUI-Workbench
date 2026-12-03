"""Production pipeline stage executor.

The pipeline service owns the durable stage/run state machine; this module
owns the provider boundary for one claimed stage.  It deliberately accepts
only a verified workflow registry and typed stage contracts.  A caller cannot
submit a raw Comfy graph, a host path, or a provider filename outside the
history-bound output reference checks performed by :mod:`generation_studio.comfy`.

``InMemoryPipelineStore`` keeps its deterministic fake executor for contract
tests.  ``PostgresPipelineStore`` injects this executor and therefore follows
the same named-contract lifecycle with real Comfy/CAS I/O.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import inspect
import json
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def _canonical_graph_hash(graph: Mapping[str, Any]) -> str:
    """Hash the exact provider graph submitted for a stage.

    ``compiled_graph_hash`` identifies the immutable Registry template.  This
    second digest records the server-owned bindings (including staged media)
    that were actually sent to Comfy, so provider history can attest to the
    concrete graph without persisting the graph itself in manifest metadata.
    """

    encoded = json.dumps(
        graph,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()

try:
    # The editable project exposes both import spellings.  Keep this module
    # on the source-tree namespace during local execution so injected CAS,
    # adapter, and workflow classes retain identity with contract tests.
    if (Path(__file__).resolve().parents[2] / "packages" / "generation_studio").is_dir():
        raise ModuleNotFoundError("prefer source-tree generation_studio imports")
    from generation_studio.comfy import (
        ComfyAdapter,
        ComfyAdapterError,
        ComfyCapabilities,
        OutputReference,
    )
    from generation_studio.domain import (
        ExecutionManifest,
        ImageExecutionBinding,
        ScopeContext,
        opaque_id,
    )
    from generation_studio.pipeline import (
        CasAssetRef,
        PipelineExecutionReceipt,
        PipelineOutputRef,
        PipelineRun,
        PipelineStageRun,
        PIPELINE_GRAPH_TRANSFORM_VERSION,
        _pipeline_graph_binding_hash,
        _validate_crop,
    )
    from generation_studio.security import reject_secret_or_path
    from generation_studio.storage import CasStorage
    from generation_studio.video_media import (
        VideoOutputReference,
        VideoProbePolicy,
        ingest_video_output,
        probe_video_metadata,
        video_metadata_declaration,
        video_poster_entry,
    )
    from generation_studio.workflow import WorkflowVersionRecord, build_manifest
except ModuleNotFoundError:
    from generation_studio.comfy import (
        ComfyAdapter,
        ComfyAdapterError,
        ComfyCapabilities,
        OutputReference,
    )
    from generation_studio.domain import (
        ExecutionManifest,
        ImageExecutionBinding,
        ScopeContext,
        opaque_id,
    )
    from generation_studio.pipeline import (
        CasAssetRef,
        PipelineExecutionReceipt,
        PipelineOutputRef,
        PipelineRun,
        PipelineStageRun,
        PIPELINE_GRAPH_TRANSFORM_VERSION,
        _pipeline_graph_binding_hash,
        _validate_crop,
    )
    from generation_studio.security import reject_secret_or_path
    from generation_studio.storage import CasStorage
    from generation_studio.video_media import (
        VideoOutputReference,
        VideoProbePolicy,
        ingest_video_output,
        probe_video_metadata,
        video_metadata_declaration,
        video_poster_entry,
    )
    from generation_studio.workflow import WorkflowVersionRecord, build_manifest


class PipelineExecutionError(RuntimeError):
    """A provider or contract failure while executing one claimed stage."""


class PipelineExecutionCancelled(PipelineExecutionError):
    """The stage was cancelled before its output became durable."""


class WorkflowVerificationError(PipelineExecutionError):
    """The stage did not resolve to a verified, immutable workflow version."""


class PostgresWorkflowRegistry:
    """Read-only workflow registry adapter for production workers.

    ``WorkflowRegistry`` remains the explicit in-process/fake implementation
    used by contract tests.  Production workers resolve the immutable
    ``workflow_versions`` row from PostgreSQL and compile only its verified
    semantic definition; no local deterministic graph is fabricated.
    """

    def __init__(self, session_factory: Any):
        self.session_factory = session_factory

    async def get(self, version_id: str, *, scope: ScopeContext | None = None) -> WorkflowVersionRecord:
        from sqlalchemy import select

        from .models import WorkflowCapability, WorkflowDefinition, WorkflowVersion
        from .workflow import _assert_persisted_version_safe

        async with self.session_factory() as session:
            query = select(WorkflowVersion).where(WorkflowVersion.id == version_id)
            if scope is not None:
                query = query.where(
                    WorkflowVersion.workspace_id == scope.workspace_id,
                    WorkflowVersion.project_id == scope.project_id,
                )
            row = await session.scalar(query)
            if row is not None:
                definition_row = await session.scalar(
                    select(WorkflowDefinition).where(
                        WorkflowDefinition.id == row.definition_id,
                        WorkflowDefinition.workspace_id == row.workspace_id,
                        WorkflowDefinition.project_id == row.project_id,
                    )
                )
                smoke_rows = (
                    await session.scalars(
                        select(WorkflowCapability).where(
                            WorkflowCapability.workflow_version_id == row.id,
                            WorkflowCapability.capability == "runtime_smoke",
                            WorkflowCapability.available.is_(True),
                        )
                    )
                ).all()
            else:
                definition_row = None
                smoke_rows = []
        if row is None or definition_row is None or not bool(getattr(row, "immutable", False)):
            raise WorkflowVerificationError("workflow version is not verified")
        if getattr(definition_row, "active_version_id", None) != row.id or not any((getattr(item, "evidence_json", {}) or {}).get("status") == "verified" for item in smoke_rows):
            raise WorkflowVerificationError("workflow version is not active or runtime verified")
        try:
            definition = _assert_persisted_version_safe(row)
        except Exception as exc:
            raise WorkflowVerificationError("workflow immutable source is invalid") from exc
        hashes = (str(getattr(row, "definition_hash", "")), str(getattr(row, "compiled_graph_hash", "")))
        if not all(re.fullmatch(r"[0-9a-f]{64}", item) for item in hashes):
            raise WorkflowVerificationError("workflow database hashes are invalid")
        return WorkflowVersionRecord(
            definition_id=str(row.definition_id),
            version_id=str(row.id),
            version=int(row.version),
            definition_hash=hashes[0],
            compiled_graph_hash=hashes[1],
            compiler_version=str(row.compiler_version),
            definition=definition,
            compiled_graph=dict(getattr(row, "compiled_graph_json", {}) or {}),
        )

    async def get_version(self, scope: ScopeContext, version_id: str) -> dict[str, Any]:
        """H3 Production向けに、API Registryと同じ語彙のverified recordを返す。

        ``get`` がProject scope・immutable・active・runtime_smoke verified・hash形式を
        すべて確認した後だけ ``verification="verified"`` を付ける。未検証versionは
        ``WorkflowVerificationError`` で停止し、ここで判定を緩めない。
        """
        if scope is None or scope.project_id is None:
            raise WorkflowVerificationError("workflow registry requires project scope")
        record = await self.get(version_id, scope=scope)
        return {
            "workflow_definition_id": record.definition_id,
            "definition_id": record.definition_id,
            "workflow_version_id": record.version_id,
            "version_id": record.version_id,
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
            "version": record.version,
            "definition_hash": record.definition_hash,
            "compiled_graph_hash": record.compiled_graph_hash,
            "compiler_version": record.compiler_version,
            "definition": record.definition,
            "compiled_graph": dict(record.compiled_graph),
            "immutable": True,
            "active": True,
            "verification": "verified",
        }

    async def get_initial_runtime_proof(self, scope: ScopeContext, version_id: str, proof_id: str, **binding: Any) -> dict[str, Any]:
        return await self._resolve_initial_runtime_proof(scope, version_id, proof_id, recovery=False, **binding)

    async def get_initial_runtime_proof_for_recovery(self, scope: ScopeContext, version_id: str, proof_id: str, **binding: Any) -> dict[str, Any]:
        return await self._resolve_initial_runtime_proof(scope, version_id, proof_id, recovery=True, **binding)

    async def _resolve_initial_runtime_proof(
        self,
        scope: ScopeContext,
        version_id: str,
        proof_id: str,
        *,
        run_key: str,
        run_id: str,
        production_id: str,
        production_revision: int,
        scene_id: str,
        snapshot_sha256: str,
        expected_compiled_graph_hash: str,
        reference_pins: Sequence[Mapping[str, Any]],
        recovery: bool,
    ) -> dict[str, Any]:
        """Resolve one unverified immutable graph for its reserved first-proof Run.

        This is deliberately separate from ``get``/``get_version``.  It only
        admits the version when a scoped ``runtime_initial_proof`` capability
        contains the exact binding persisted in the authenticated Run request.
        The capability remains unavailable to all ordinary Registry gates.
        """
        from sqlalchemy import select

        from .models import WorkflowCapability, WorkflowDefinition, WorkflowVersion
        from .workflow import _assert_persisted_version_safe

        if (
            scope is None
            or scope.project_id is None
            or not all(isinstance(value, str) and value for value in
                       (version_id, proof_id, run_key, run_id, production_id, scene_id))
            or type(production_revision) is not int
            or production_revision < 1
            or not isinstance(snapshot_sha256, str)
            or not _HEX64.fullmatch(snapshot_sha256)
            or not isinstance(expected_compiled_graph_hash, str)
            or not _HEX64.fullmatch(expected_compiled_graph_hash)
            or not isinstance(reference_pins, Sequence)
            or isinstance(reference_pins, (str, bytes))
        ):
            raise WorkflowVerificationError("initial workflow proof binding is invalid")

        async with self.session_factory() as session:
            version = await session.scalar(
                select(WorkflowVersion).where(
                    WorkflowVersion.id == version_id,
                    WorkflowVersion.workspace_id == scope.workspace_id,
                    WorkflowVersion.project_id == scope.project_id,
                )
            )
            if version is None:
                raise WorkflowVerificationError("initial workflow proof reservation does not match")
            definition = await session.scalar(
                select(WorkflowDefinition).where(
                    WorkflowDefinition.id == version.definition_id,
                    WorkflowDefinition.workspace_id == scope.workspace_id,
                    WorkflowDefinition.project_id == scope.project_id,
                )
            )
            capability_rows = (
                await session.scalars(
                    select(WorkflowCapability).where(
                        WorkflowCapability.workflow_version_id == version.id,
                        WorkflowCapability.capability == "runtime_initial_proof",
                    )
                )
            ).all()

        if (
            definition is None
            or not bool(getattr(version, "immutable", False))
            or getattr(version, "workspace_id", None) != scope.workspace_id
            or getattr(version, "project_id", None) != scope.project_id
            or str(getattr(version, "compiled_graph_hash", "")) != expected_compiled_graph_hash
        ):
            raise WorkflowVerificationError("initial workflow proof reservation does not match")

        expected_pins: list[dict[str, Any]] = []
        for pin in reference_pins:
            if not isinstance(pin, Mapping) or any(
                key not in pin for key in ("reference_id", "revision", "asset_id", "checksum")
            ):
                raise WorkflowVerificationError("initial workflow proof reference binding is invalid")
            pin_revision = pin["revision"]
            if (
                isinstance(pin_revision, bool)
                or not isinstance(pin_revision, int)
                or pin_revision < 1
                or any(not isinstance(pin[key], str) or not pin[key] for key in ("reference_id", "asset_id"))
                or not isinstance(pin["checksum"], str)
                or not _HEX64.fullmatch(pin["checksum"])
            ):
                raise WorkflowVerificationError("initial workflow proof reference binding is invalid")
            expected_pins.append({
                "reference_id": pin["reference_id"],
                "revision": pin_revision,
                "asset_id": pin["asset_id"],
                "checksum": pin["checksum"],
            })
        expected_binding = {
            "production_id": production_id,
            "production_revision": production_revision,
            "scene_id": scene_id,
            "run_key": run_key,
            "snapshot_sha256": snapshot_sha256,
            "reference_pins": expected_pins,
        }
        matching = []
        for capability in capability_rows:
            evidence = getattr(capability, "evidence_json", None)
            if not isinstance(evidence, Mapping) or evidence.get("proof_id") != proof_id:
                continue
            matching.append((capability, evidence))
        if len(matching) != 1:
            raise WorkflowVerificationError("initial workflow proof reservation does not match")
        capability, receipt = matching[0]
        binding = receipt.get("binding")
        state = receipt.get("state")
        if (
            bool(getattr(capability, "available", True))
            or not isinstance(binding, Mapping)
            or dict(binding) != expected_binding
            or state not in ({"submitted", "verified"} if recovery else {"reserved", "submitting", "submitted", "uncertain"})
            or receipt.get("run_id") not in (None, run_id)
        ):
            raise WorkflowVerificationError("initial workflow proof reservation does not match")
        if recovery and (receipt.get("run_id") != run_id or not isinstance(receipt.get("prompt_id"), str)
                         or not receipt["prompt_id"] or not isinstance(receipt.get("graph_hash"), str)
                         or not _HEX64.fullmatch(receipt["graph_hash"])):
            raise WorkflowVerificationError("initial workflow proof recovery transport is invalid")
        if recovery and state == "verified":
            # 正式verifiedの既存経路も、同じ予約とactive/runtime proofを要求する。
            await self.get(version_id, scope=scope)
        stored_graph_hash = str(getattr(version, "compiled_graph_hash", ""))
        stored_definition_hash = str(getattr(version, "definition_hash", ""))
        if not _HEX64.fullmatch(stored_graph_hash) or not _HEX64.fullmatch(stored_definition_hash):
            raise WorkflowVerificationError("workflow database hashes are invalid")
        try:
            semantic = _assert_persisted_version_safe(version)
        except Exception as exc:
            raise WorkflowVerificationError("workflow immutable source is invalid") from exc
        compiled_graph = getattr(version, "compiled_graph_json", None)
        if not isinstance(compiled_graph, Mapping) or not compiled_graph:
            raise WorkflowVerificationError("initial workflow proof graph is unavailable")
        graph = dict(compiled_graph)
        if _canonical_graph_hash(graph) != expected_compiled_graph_hash:
            raise WorkflowVerificationError("initial workflow proof graph hash does not match")

        return {
            "definition_id": str(version.definition_id),
            "workflow_definition_id": str(version.definition_id),
            "version_id": str(version.id),
            "workflow_version_id": str(version.id),
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
            "version": int(version.version),
            "definition_hash": stored_definition_hash,
            "compiled_graph_hash": stored_graph_hash,
            "compiler_version": str(version.compiler_version),
            "definition": semantic,
            "compiled_graph": graph,
            "immutable": True,
            "active": bool(recovery and state == "verified"),
            "verification": "verified" if recovery and state == "verified" else "unverified",
            "initial_runtime_proof": dict(receipt),
        }

    async def get_initial_proof(self, scope: ScopeContext, version_id: str, proof_id: str, **run_binding: Any) -> dict[str, Any]:
        """Compatibility name for callers that share the Registry proof term."""
        return await self.get_initial_runtime_proof(scope, version_id, proof_id, **run_binding)

    async def record_initial_proof_transport(
        self,
        scope: ScopeContext,
        version_id: str,
        proof_id: str,
        *,
        run_key: str,
        run_id: str,
        graph_hash: str,
        state: str,
        prompt_id: str | None = None,
    ) -> dict[str, Any]:
        """Persist proof transport state through the owner Registry contract."""
        from .workflow import PostgresWorkflowRegistry as WorkflowRegistry

        registry = WorkflowRegistry(self.session_factory)
        return await registry.record_initial_proof_transport(
            scope,
            version_id,
            proof_id,
            run_key=run_key,
            run_id=run_id,
            graph_hash=graph_hash,
            state=state,
            prompt_id=prompt_id,
        )

    async def compile_for(
        self,
        version_id: str,
        *,
        capabilities: ComfyCapabilities,
        server_values: Mapping[str, Any],
        scope: ScopeContext | None = None,
    ) -> dict[str, Any]:
        record = await self.get(version_id, scope=scope)
        if not capabilities.available:
            raise WorkflowVerificationError("workflow capability inventory is unverified")
        from .workflow import WorkflowRegistry, _missing_capabilities

        missing = _missing_capabilities(record.definition, capabilities)
        if missing:
            raise WorkflowVerificationError(f"workflow capability preflight failed: {','.join(missing)}")
        return WorkflowRegistry._compile(record.definition, server_values=server_values)


@dataclass(frozen=True)
class PipelineExecutionConfig:
    """Bounded provider execution settings."""

    max_poll_seconds: float = 30.0
    max_poll_attempts: int = 120
    poll_seconds: float = 0.25
    max_output_bytes: int = 2 * 1024 * 1024 * 1024
    video_probe_policy: VideoProbePolicy = VideoProbePolicy()

    def __post_init__(self) -> None:
        if self.max_poll_seconds <= 0 or self.max_poll_attempts < 1 or self.poll_seconds < 0:
            raise ValueError("pipeline execution polling bounds must be positive")
        if self.max_output_bytes <= 0:
            raise ValueError("pipeline execution output cap must be positive")


def _awaitable(value: Any) -> Awaitable[Any] | None:
    return value if inspect.isawaitable(value) else None


async def _resolve(value: Any) -> Any:
    pending = _awaitable(value)
    return await pending if pending is not None else value


def _safe_json(value: Any, label: str) -> Any:
    """Validate a semantic payload without exposing a mutable graph/path."""

    reject_secret_or_path(value, label)
    try:
        return json.loads(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str))
    except (TypeError, ValueError) as exc:
        raise PipelineExecutionError(f"{label} is not JSON-safe") from exc


def _sha256_json(value: Any) -> str:
    body = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _mime_for_filename(filename: str, declared: Any = None, *, default: str = "image/png") -> str:
    value = declared if isinstance(declared, str) else ""
    if "/" in value:
        return value.split(";", 1)[0].strip().lower()
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    return {
        "png": "image/png",
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "webp": "image/webp",
        "gif": "image/gif",
        "mp4": "video/mp4",
        "m4v": "video/mp4",
        "mov": "video/quicktime",
        "webm": "video/webm",
        "mkv": "video/x-matroska",
    }.get(ext, default)


def _validate_image_signature(payload: bytes, mime: str) -> None:
    """Reject a provider MIME claim that does not match the received bytes."""

    signatures = {
        "image/png": payload.startswith(b"\x89PNG\r\n\x1a\n"),
        "image/jpeg": payload.startswith(b"\xff\xd8\xff"),
        "image/webp": payload.startswith(b"RIFF") and payload[8:12] == b"WEBP",
        "image/gif": payload.startswith((b"GIF87a", b"GIF89a")),
    }
    if mime in signatures and not signatures[mime]:
        raise PipelineExecutionError("image MIME does not match output signature")


def _detect_image_mime(payload: bytes) -> str:
    """Detect the bounded image MIME set used for staged CAS inputs."""

    if payload.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if payload.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if payload.startswith(b"RIFF") and payload[8:12] == b"WEBP":
        return "image/webp"
    if payload.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    raise PipelineExecutionError("staged CAS input is not a supported image")


def _validate_video_signature(payload: bytes, mime: str) -> None:
    """Check cheap container magic before a trusted metadata probe."""

    if mime in {"video/mp4", "video/quicktime"}:
        if len(payload) < 12 or payload[4:8] != b"ftyp":
            raise PipelineExecutionError("video MIME does not match MP4/QuickTime signature")
    elif mime == "video/webm" and not payload.startswith(b"\x1a\x45\xdf\xa3"):
        raise PipelineExecutionError("video MIME does not match WebM signature")


def _input_descriptor(ref: Any) -> dict[str, Any]:
    if isinstance(ref, PipelineOutputRef):
        return {
            "kind": "output",
            "output_id": ref.output_id,
            "asset_id": ref.asset_id,
            "checksum": ref.checksum,
            "stage_run_id": ref.stage_run_id,
        }
    return {
        "kind": getattr(ref, "ref_type", "source"),
        "ref_id": getattr(ref, "ref_id", ""),
        "checksum": getattr(ref, "checksum", ""),
        "role": getattr(ref, "role", None),
    }


_CROP_NAMED_INPUTS = frozenset(
    {
        "crop_x",
        "crop_y",
        "crop_width",
        "crop_height",
        "crop_aspect",
        "crop_aspect_ratio",
        "crop_coordinate_provenance",
        "coordinate_provenance",
    }
)
_CROP_RECTANGLE_INPUTS = frozenset({"crop_x", "crop_y", "crop_width", "crop_height"})

# Only these scalar controls are allowed to cross from a Pipeline run into
# the standard image binder.  In particular, the immutable binding object,
# registry refs, and arbitrary stage metadata stay outside the provider
# settings map so an API caller cannot smuggle a graph/path through this
# boundary.
_IMAGE_BINDER_SETTING_KEYS = frozenset(
    {
        "checkpoint",
        "positive_prompt",
        "negative_prompt",
        "prompt",
        "positive",
        "negative",
        "width",
        "height",
        "seed",
        "steps",
        "cfg",
        "sampler_name",
        "scheduler",
        "denoise",
        "size_preset_id",
    }
)


def _looks_like_api_graph(value: Any) -> bool:
    """Return whether ``value`` is a complete Comfy API-format graph."""

    return isinstance(value, Mapping) and bool(value) and all(
        isinstance(node, Mapping)
        and isinstance(node.get("class_type"), str)
        and isinstance(node.get("inputs"), Mapping)
        for node in value.values()
    )


_STANDARD_IMAGE_GRAPH_CLASSES = frozenset(
    {
        "CheckpointLoaderSimple",
        "CLIPTextEncode",
        "EmptyLatentImage",
        "KSampler",
        "VAEDecode",
        "SaveImage",
    }
)

_IDENTITY_CONDITIONING_CLASSES = frozenset(
    {
        "IPAdapter",
        "IPAdapterAdvanced",
        "IPAdapterFaceID",
        "IPAdapterTiled",
        "IPAdapterStyleComposition",
        "IPAdapterRegionalConditioning",
        "InstantIDApply",
        "ControlNetApply",
        "ControlNetApplyAdvanced",
        "CLIPVisionEncode",
    }
)

# The standard SDXL identity topology is code-owned and immutable.  These
# filenames are checked against the live Comfy ``/object_info`` enum before a
# provider submission; callers can select only an opaque catalog model, never
# these provider strings.
PIPELINE_IDENTITY_CONDITIONER_NODE = "IPAdapterAdvanced"
PIPELINE_IDENTITY_ADAPTER_FILE = "ip-adapter_sdxl_vit-h.safetensors"
PIPELINE_IDENTITY_VISION_FILE = "CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors"

_IMAGE_OUTPUT_SINK_CLASSES = frozenset(
    {
        "SaveImage",
        "PreviewImage",
        "SaveImageWebsocket",
        "SaveAnimatedWEBP",
        "SaveAnimatedPNG",
    }
)


def _looks_like_standard_image_graph(value: Mapping[str, Any]) -> bool:
    """Identify the seven-node graph handled by the standard image binder."""

    if len(value) != 7:
        return False
    classes = {
        str(node.get("class_type"))
        for node in value.values()
        if isinstance(node, Mapping)
    }
    return classes == _STANDARD_IMAGE_GRAPH_CLASSES


def _declared_image_output_sink_ids(
    graph: Mapping[str, Any],
    record: WorkflowVersionRecord,
    *,
    require_declared: bool,
) -> set[str]:
    """Resolve immutable Registry-declared image output nodes.

    Comfy history may expose image entries for arbitrary node classes.  A
    fixed class allowlist alone cannot prove which node is the formal output
    of a custom graph, so identity replacement requires the Registry to name
    its output sink IDs explicitly.  Standard graphs may use the built-in
    ``SaveImage``/``PreviewImage`` allowlist when no custom declaration is
    needed.
    """

    bindings = getattr(record.definition, "runtime_bindings", {}) or {}
    raw = bindings.get("image_output_sinks") if isinstance(bindings, Mapping) else None
    if raw is None and isinstance(bindings, Mapping):
        raw = bindings.get("output_sinks")
    if raw is None:
        if require_declared:
            raise WorkflowVerificationError(
                "identity replacement requires declared image output sinks"
            )
        return {
            str(node_id)
            for node_id, node in graph.items()
            if isinstance(node, Mapping)
            and node.get("class_type") in _IMAGE_OUTPUT_SINK_CLASSES
        }
    values: list[Any]
    if isinstance(raw, Mapping):
        values = [raw]
    elif isinstance(raw, (list, tuple)):
        values = list(raw)
    else:
        raise WorkflowVerificationError("declared image output sinks are invalid")
    result: set[str] = set()
    for value in values:
        node_id: Any = value
        if isinstance(value, Mapping):
            node_id = value.get("node_id")
        if not isinstance(node_id, str) or not node_id or node_id not in graph:
            raise WorkflowVerificationError("declared image output sink is not present in graph")
        result.add(node_id)
    if not result:
        raise WorkflowVerificationError("declared image output sinks are empty")
    return result


def _declared_named_inputs(stage: PipelineStageRun, record: WorkflowVersionRecord) -> set[str]:
    """Return semantic input names declared by the immutable workflow.

    Stage bindings are a typed contract, but they are not a permission to add
    arbitrary provider inputs.  The workflow version must declare the slot as
    well.  This keeps a caller from smuggling a crop into a workflow that was
    never compiled to consume one.
    """

    definition = getattr(record, "definition", None)
    slots = getattr(definition, "input_slots", ()) if definition is not None else ()
    declared = {str(value) for value in slots if isinstance(value, str)}
    bindings = getattr(stage.contract, "bindings", {})
    if isinstance(bindings, Mapping) and "named_inputs" in bindings:
        named = bindings.get("named_inputs", {})
    else:
        named = bindings
    if isinstance(named, Mapping) and named:
        # A stage contract can narrow the registry declaration.  It cannot
        # widen it, so intersection happens at the call site below.
        declared &= {str(key) for key in named if isinstance(key, str)}
    return declared


def _crop_named_inputs(
    crop: Any,
    *,
    stage: PipelineStageRun,
    record: WorkflowVersionRecord,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Project a typed crop into verified workflow named inputs.

    Crop is deliberately not passed as an opaque nested provider object.  A
    workflow must explicitly declare all rectangle coordinates in its
    immutable input slots; otherwise execution fails closed.  The normalized
    rectangle and its derived values are returned separately so the exact
    values can be pinned in parameters, manifest provenance, and output
    lineage.
    """

    if crop is None:
        return {}, {}
    raw = crop.model_dump(mode="json") if hasattr(crop, "model_dump") else crop
    try:
        normalized = _validate_crop(raw)
    except (TypeError, ValueError) as exc:
        raise PipelineExecutionError("pipeline crop is invalid") from exc

    declared = _declared_named_inputs(stage, record)
    crop_slots = declared & _CROP_NAMED_INPUTS
    if not crop_slots:
        raise WorkflowVerificationError("pipeline crop is unsupported by the verified workflow")
    if not _CROP_RECTANGLE_INPUTS.issubset(crop_slots):
        raise WorkflowVerificationError("verified crop workflow must declare all rectangle coordinates")

    values: dict[str, Any] = {
        "crop_x": normalized["x"],
        "crop_y": normalized["y"],
        "crop_width": normalized["width"],
        "crop_height": normalized["height"],
        "crop_aspect": normalized["width"] / normalized["height"],
        "crop_aspect_ratio": normalized["width"] / normalized["height"],
        "crop_coordinate_provenance": "normalized_unit_square_top_left",
        "coordinate_provenance": "normalized_unit_square_top_left",
    }
    return {key: values[key] for key in crop_slots}, normalized


class PipelineExecutor:
    """Execute one PipelineStageRun through verified workflow + Comfy + CAS."""

    def __init__(
        self,
        adapter: ComfyAdapter,
        storage: CasStorage,
        workflow_registry: Any,
        *,
        pipeline_store: Any | None = None,
        config: PipelineExecutionConfig | None = None,
        capabilities: ComfyCapabilities | None = None,
        video_probe: Callable[[bytes, Mapping[str, Any], VideoOutputReference], Any] | None = None,
    ) -> None:
        if not hasattr(adapter, "submit") or not hasattr(adapter, "history"):
            raise TypeError("pipeline executor requires a Comfy adapter")
        if not isinstance(storage, CasStorage):
            raise TypeError("pipeline executor requires CasStorage")
        if workflow_registry is None:
            raise TypeError("pipeline executor requires a verified workflow registry")
        self.adapter = adapter
        self.storage = storage
        self.workflow_registry = workflow_registry
        self.pipeline_store = pipeline_store
        self.config = config or PipelineExecutionConfig()
        self._capabilities = capabilities
        self.video_probe = video_probe

    async def _capability_inventory(self) -> ComfyCapabilities:
        if self._capabilities is not None:
            return self._capabilities
        probe = getattr(self.adapter, "capabilities", None)
        if not callable(probe):
            raise WorkflowVerificationError("Comfy capability inventory is unavailable")
        value = await _resolve(probe())
        if not isinstance(value, ComfyCapabilities) or not value.available:
            raise WorkflowVerificationError("Comfy capability inventory is unverified")
        return value

    async def _workflow(self, version_id: str, *, scope: ScopeContext | None = None) -> WorkflowVersionRecord:
        getter = getattr(self.workflow_registry, "get", None)
        if not callable(getter):
            raise WorkflowVerificationError("workflow registry does not expose get")
        try:
            try:
                value = getter(version_id, scope=scope) if scope is not None else getter(version_id)
            except TypeError:
                value = getter(version_id)
            record = await _resolve(value)
        except Exception as exc:
            raise WorkflowVerificationError("workflow version is not registered") from exc
        # ``WorkflowVersionRecord`` is the in-process typed registry shape.  A
        # PostgreSQL adapter may return an equivalent object, but it must carry
        # immutable hashes/compiler metadata and a server-owned definition.
        for name in ("definition_id", "version_id", "definition_hash", "compiled_graph_hash", "compiler_version"):
            value = getattr(record, name, None)
            if not isinstance(value, str) or not value:
                raise WorkflowVerificationError(f"workflow record is missing {name}")
        if not str(record.definition_id).startswith("wfd_") or not str(record.version_id).startswith("wfv_"):
            raise WorkflowVerificationError("workflow identifiers are malformed")
        if not re.fullmatch(r"[0-9a-f]{64}", str(record.definition_hash)) or not re.fullmatch(r"[0-9a-f]{64}", str(record.compiled_graph_hash)):
            raise WorkflowVerificationError("workflow hashes are not verified")
        return record

    async def _compile(
        self,
        stage: PipelineStageRun,
        run: PipelineRun,
        record: WorkflowVersionRecord,
        *,
        scope: ScopeContext,
        parameters: Mapping[str, Any] | None,
        output_kind: str,
        crop: Any | None = None,
        crop_inputs: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        compile_for = getattr(self.workflow_registry, "compile_for", None)
        if not callable(compile_for):
            raise WorkflowVerificationError("workflow registry does not expose compile_for")
        named_inputs = stage.contract.bindings.get("named_inputs", stage.contract.bindings)
        if not isinstance(named_inputs, Mapping):
            raise PipelineExecutionError("stage named bindings must be an object")
        if crop is not None and crop_inputs is None:
            crop_inputs, crop = _crop_named_inputs(crop, stage=stage, record=record)
        effective_named_inputs = dict(named_inputs)
        if crop_inputs:
            # Crop values are server-owned projections of the immutable typed
            # rectangle.  They replace, rather than merge with, any caller
            # supplied value for the same semantic slot.
            effective_named_inputs.update(dict(crop_inputs))
        server_values = {
            "stage_id": stage.contract.stage_id,
            "stage_index": stage.stage_index,
            "stage_type": stage.stage_type,
            "named_inputs": _safe_json(effective_named_inputs, "stage.named_inputs"),
            "input_refs": [_input_descriptor(ref) for ref in stage.input_refs],
            "parameters": _safe_json(dict(parameters or {}), "stage.parameters"),
            "output_kind": output_kind,
            "seed": run.seed,
        }
        if crop is not None:
            server_values["crop"] = _safe_json(crop, "stage.crop")
            server_values["crop_inputs"] = _safe_json(dict(crop_inputs or {}), "stage.crop_inputs")
        capabilities = await self._capability_inventory()
        try:
            try:
                value = compile_for(
                    record.version_id,
                    capabilities=capabilities,
                    server_values=server_values,
                    scope=scope,
                )
            except TypeError:
                value = compile_for(record.version_id, capabilities=capabilities, server_values=server_values)
            graph = await _resolve(value)
        except WorkflowVerificationError:
            raise
        except Exception as exc:
            raise WorkflowVerificationError("verified workflow compilation failed") from exc
        if not isinstance(graph, Mapping):
            raise WorkflowVerificationError("workflow compiler did not return a graph contract")
        # Re-run the same security guard at the adapter boundary.  This is a
        # semantic graph generated by the registry, never caller-owned JSON.
        return dict(_safe_json(dict(graph), "compiled workflow"))

    @staticmethod
    def _prompt(run: PipelineRun, stage: PipelineStageRun, parameters: Mapping[str, Any] | None) -> str:
        values: list[Any] = [
            (parameters or {}).get("prompt") if isinstance(parameters, Mapping) else None,
            stage.contract.bindings.get("prompt"),
            run.settings.get("prompt"),
        ]
        for value in values:
            if isinstance(value, str):
                return value
        return ""

    @staticmethod
    def _output_kind(run: PipelineRun, stage: PipelineStageRun, parameters: Mapping[str, Any] | None) -> str:
        values: list[Any] = [
            (parameters or {}).get("output_kind") if isinstance(parameters, Mapping) else None,
            stage.contract.bindings.get("output_kind"),
            run.settings.get("output_kind"),
        ]
        for value in values:
            if isinstance(value, str) and value.lower() in {"image", "video"}:
                return value.lower()
        return "image"

    async def _stage_cancelled(self, scope: ScopeContext, stage: PipelineStageRun, run: PipelineRun) -> bool:
        current_stage = stage
        current_run = run
        if self.pipeline_store is not None:
            get_stage = getattr(self.pipeline_store, "get_stage", None)
            get_run = getattr(self.pipeline_store, "get_run", None)
            if callable(get_stage):
                try:
                    current_stage = await _resolve(get_stage(scope, stage.stage_run_id))
                except Exception:
                    pass
            if callable(get_run):
                try:
                    current_run = await _resolve(get_run(scope, stage.pipeline_run_id))
                except Exception:
                    pass
        return bool(getattr(current_stage, "cancel_requested", False) or getattr(current_run, "cancel_requested", False))

    async def _cancel_stage(self, scope: ScopeContext, stage: PipelineStageRun) -> None:
        if self.pipeline_store is None:
            return
        # Worker/provider cancellation is a trusted internal transition.  A
        # store may expose only the historical user-facing ``cancel_stage``
        # callback, so retain that fallback for small test doubles.
        cancel = getattr(self.pipeline_store, "cancel_stage_worker", None)
        if not callable(cancel):
            cancel = getattr(self.pipeline_store, "cancel_stage", None)
        if not callable(cancel):
            return
        try:
            await _resolve(
                cancel(
                    scope,
                    stage.stage_run_id,
                    worker_id=getattr(stage, "lease_owner", None),
                    fencing_token=getattr(stage, "fencing_token", None),
                )
            )
        except Exception:
            # The durable run cancellation remains authoritative; do not hide
            # the provider cancellation result behind a stale local snapshot.
            return

    async def _heartbeat(self, scope: ScopeContext, stage: PipelineStageRun) -> None:
        """Use an optional durable stage heartbeat without requiring a fake API."""

        if self.pipeline_store is None:
            return
        for name in ("heartbeat_stage", "heartbeat"):
            callback = getattr(self.pipeline_store, name, None)
            if not callable(callback):
                continue
            try:
                await _resolve(
                    callback(
                        scope,
                        stage.stage_run_id,
                        getattr(stage, "lease_owner", None),
                        getattr(stage, "fencing_token", None),
                    )
                )
            except TypeError:
                try:
                    await _resolve(callback(scope, stage.stage_run_id))
                except Exception:
                    pass
            except Exception:
                pass
            return

    async def _poll(self, scope: ScopeContext, run: PipelineRun, stage: PipelineStageRun, prompt_id: str) -> None:
        started = asyncio.get_running_loop().time()
        for _ in range(self.config.max_poll_attempts):
            if await self._stage_cancelled(scope, stage, run):
                try:
                    await _resolve(self.adapter.cancel(prompt_id))
                finally:
                    await self._cancel_stage(scope, stage)
                raise PipelineExecutionCancelled("pipeline stage cancellation requested")
            progress = await _resolve(self.adapter.progress(prompt_id))
            state = str(getattr(progress, "state", "")).lower()
            if state in {"succeeded", "completed", "done", "success"}:
                return
            if state in {"cancelled", "canceled", "cancel_requested"}:
                await _resolve(self.adapter.cancel(prompt_id))
                await self._cancel_stage(scope, stage)
                raise PipelineExecutionCancelled("provider cancelled pipeline stage")
            if state in {"failed", "error", "failure"}:
                raise PipelineExecutionError(str(getattr(progress, "message", None) or "pipeline provider failed"))
            if asyncio.get_running_loop().time() - started >= self.config.max_poll_seconds:
                raise PipelineExecutionError("pipeline provider polling timed out")
            await self._heartbeat(scope, stage)
            await asyncio.sleep(self.config.poll_seconds)
        raise PipelineExecutionError("pipeline provider polling attempt limit reached")

    @staticmethod
    def _first_image_output(
        prompt_id: str,
        history: Mapping[str, Any],
        *,
        allowed_node_ids: set[str] | None = None,
    ) -> tuple[OutputReference, Mapping[str, Any]]:
        outputs = history.get("outputs", {}) if isinstance(history, Mapping) else {}
        if not isinstance(outputs, Mapping):
            raise PipelineExecutionError("pipeline history outputs are invalid")
        if allowed_node_ids is None:
            output_items = outputs.items()
        else:
            # The Registry-owned sink set is the authority for formal
            # identity replacement.  Comfy history may contain preview/debug
            # images from arbitrary nodes, and its object order is not a
            # semantic output-selection contract.  Iterate declared sinks in
            # a stable order so an unknown node cannot shadow a valid result.
            output_items = (
                (node_id, outputs[node_id])
                for node_id in sorted(allowed_node_ids, key=str)
                if node_id in outputs
            )
        for node_id, node in output_items:
            if not isinstance(node, Mapping):
                continue
            values = node.get("images", [])
            if isinstance(values, Mapping):
                values = [values]
            if not isinstance(values, Sequence) or isinstance(values, (str, bytes, bytearray)):
                continue
            for entry in values:
                if not isinstance(entry, Mapping):
                    continue
                filename = entry.get("filename")
                if not isinstance(filename, str) or not filename:
                    continue
                reference = OutputReference(
                    prompt_id=prompt_id,
                    node_id=str(node_id),
                    filename=filename,
                    subfolder=str(entry.get("subfolder") or ""),
                    file_type=str(entry.get("type") or "output"),
                )
                reference.relative_query()
                return reference, entry
        raise PipelineExecutionError("pipeline history did not contain an image output")

    async def _collect(self, value: Any) -> bytes:
        stream = value
        output = bytearray()
        if hasattr(stream, "__aiter__"):
            async for chunk in stream:
                if not isinstance(chunk, (bytes, bytearray, memoryview)):
                    raise ComfyAdapterError("pipeline output stream yielded invalid bytes")
                output.extend(bytes(chunk))
                if len(output) > self.config.max_output_bytes:
                    raise ComfyAdapterError("pipeline output exceeded configured response cap")
            return bytes(output)
        stream = await _resolve(stream)
        if not isinstance(stream, (bytes, bytearray, memoryview)):
            raise ComfyAdapterError("pipeline output is not bytes")
        if len(stream) > self.config.max_output_bytes:
            raise ComfyAdapterError("pipeline output exceeded configured response cap")
        return bytes(stream)

    async def _video_bytes(self, reference: VideoOutputReference) -> bytes:
        streamer = getattr(self.adapter, "stream_video_output", None)
        if callable(streamer):
            return await self._collect(streamer(reference, max_bytes=self.config.max_output_bytes))
        fetcher = getattr(self.adapter, "fetch_video_output", None)
        if callable(fetcher):
            return await self._collect(fetcher(reference, max_bytes=self.config.max_output_bytes))
        generic = OutputReference(reference.prompt_id, reference.node_id, reference.filename, reference.subfolder, reference.file_type)
        return await self._collect(self.adapter.fetch_output(generic))

    async def _poster_bytes(self, reference: VideoOutputReference, history: Mapping[str, Any]) -> bytes | None:
        entry = video_poster_entry(reference.prompt_id, history, reference)
        if entry is None:
            return None
        filename = entry.get("filename")
        if not isinstance(filename, str) or not filename:
            raise PipelineExecutionError("video poster reference is invalid")
        generic = OutputReference(
            reference.prompt_id,
            reference.node_id,
            filename,
            str(entry.get("subfolder") or ""),
            str(entry.get("type") or "output"),
        )
        streamer = getattr(self.adapter, "stream_output", None)
        if callable(streamer):
            return await self._collect(streamer(generic, max_bytes=self.config.max_output_bytes))
        return await self._collect(self.adapter.fetch_output(generic))

    def _lineage(
        self,
        scope: ScopeContext,
        run: PipelineRun,
        stage: PipelineStageRun,
        manifest: ExecutionManifest,
        prompt_id: str,
        *,
        media_kind: str,
        parameters: Mapping[str, Any] | None = None,
        crop: Mapping[str, Any] | None = None,
        crop_inputs: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        source_asset_ids = tuple(
            ref.asset_id if isinstance(ref, PipelineOutputRef) else ref.ref_id
            for ref in stage.input_refs
            if isinstance(ref, PipelineOutputRef) or getattr(ref, "ref_type", None) == "asset"
        )
        parent_output = next((ref for ref in stage.input_refs if isinstance(ref, PipelineOutputRef)), None)
        return {
            "media_kind": media_kind,
            "run_id": run.run_id,
            "manifest_id": manifest.manifest_id,
            "prompt_id": prompt_id,
            "source_asset_ids": tuple(source_asset_ids),
            "parent_asset_ids": (parent_output.asset_id,) if parent_output is not None else (),
            "workflow_definition_id": manifest.workflow_definition_id,
            "workflow_version_id": manifest.workflow_version_id,
            "attempt": getattr(stage, "attempt", None),
            "parameters": _safe_json(dict(parameters or {}), "stage.parameters"),
            "crop": _safe_json(dict(crop), "stage.crop") if crop is not None else None,
            "crop_inputs": _safe_json(dict(crop_inputs or {}), "stage.crop_inputs"),
        }

    def _pipeline_output(
        self,
        scope: ScopeContext,
        run: PipelineRun,
        stage: PipelineStageRun,
        cas_object: Any,
        *,
        manifest_id: str,
        metadata: Mapping[str, Any],
        source_output_id: str | None,
    ) -> PipelineOutputRef:
        merged = {
            **dict(cas_object.metadata or {}),
            **dict(metadata),
            # CasObject keeps byte/MIME/dimension facts as typed fields.  Copy
            # the safe scalar subset into the immutable pipeline projection so
            # the PostgreSQL shared OutputVersion bridge can create an
            # accurate Asset row without reopening CAS bytes.
            "mime_type": getattr(cas_object, "mime_type", None),
            "byte_size": getattr(cas_object, "byte_size", None),
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
            "stage_run_id": stage.stage_run_id,
            "manifest_id": manifest_id,
        }
        ref = CasAssetRef(
            asset_id=cas_object.asset_id,
            checksum=cas_object.checksum,
            storage_key=cas_object.storage_key,
            kind="final" if stage.stage_index == 3 else "intermediate",
            stage_run_id=stage.stage_run_id,
            pinned=stage.pinned_intermediate,
            metadata=merged,
        )
        return PipelineOutputRef(
            output_id=opaque_id("out"),
            asset_id=cas_object.asset_id,
            checksum=cas_object.checksum,
            stage_run_id=stage.stage_run_id,
            manifest_id=manifest_id,
            kind="final" if stage.stage_index == 3 else "intermediate",
            source_output_id=source_output_id,
            pinned=stage.pinned_intermediate,
            cas_ref=ref,
        )

    @staticmethod
    def _image_execution_binding(
        run: PipelineRun,
        stage: PipelineStageRun,
    ) -> ImageExecutionBinding | None:
        """Resolve the server-owned image binding carried by a Pipeline run.

        The browser is not an authority for this object.  Production API
        code resolves the Render Profile crosswalk before enqueueing a run and
        stores the immutable snapshot in the run settings.  A completed
        stage's manifest provenance is accepted as a restart-safe fallback.
        Present-but-malformed or conflicting snapshots fail closed instead of
        allowing the registry's dynamic model placeholder to reach Comfy.
        """

        candidates: list[Any] = []
        settings = getattr(run, "settings", {})
        if isinstance(settings, Mapping):
            for key in (
                "image_execution_binding",
                "execution_binding",
                "render_profile_image_binding",
            ):
                if key in settings and settings.get(key) is not None:
                    candidates.append(settings.get(key))

        manifest = getattr(stage, "manifest", None)
        execution_manifest = getattr(manifest, "execution_manifest", None)
        provenance = getattr(execution_manifest, "provenance", None)
        if isinstance(provenance, Mapping):
            for key in (
                "image_execution_binding",
                "execution_binding",
                "render_profile_image_binding",
            ):
                if key in provenance and provenance.get(key) is not None:
                    candidates.append(provenance.get(key))

        if not candidates:
            return None
        bindings: list[ImageExecutionBinding] = []
        for raw in candidates:
            try:
                bindings.append(
                    raw
                    if isinstance(raw, ImageExecutionBinding)
                    else ImageExecutionBinding.model_validate(raw)
                )
            except (TypeError, ValueError) as exc:
                raise WorkflowVerificationError(
                    "pipeline image execution binding is invalid"
                ) from exc
        canonical = bindings[0].model_dump(mode="json")
        if any(item.model_dump(mode="json") != canonical for item in bindings[1:]):
            raise WorkflowVerificationError(
                "pipeline image execution binding snapshots conflict"
            )
        return bindings[0]

    @staticmethod
    def _validate_image_execution_binding(
        binding: ImageExecutionBinding,
        record: WorkflowVersionRecord,
    ) -> None:
        """Ensure a binding is pinned to this exact immutable workflow."""

        if binding.executor_kind != "comfy":
            raise WorkflowVerificationError(
                "pipeline image execution binding is not Comfy-compatible"
            )
        expected = {
            "workflow_definition_id": str(record.definition_id),
            "workflow_version_id": str(record.version_id),
            "workflow_definition_hash": str(record.definition_hash),
            "compiled_graph_hash": str(record.compiled_graph_hash),
            "compiler_version": str(record.compiler_version),
        }
        observed = {key: getattr(binding, key) for key in expected}
        if observed != expected:
            raise WorkflowVerificationError(
                "pipeline image execution binding workflow pin does not match registry"
            )

    @staticmethod
    def _validate_pipeline_graph_binding(stage: PipelineStageRun) -> Mapping[str, str]:
        """Validate the immutable worker topology pin on a Stage snapshot."""

        raw = stage.contract.bindings.get("graph_binding")
        if not isinstance(raw, Mapping):
            raise WorkflowVerificationError("pipeline graph binding is missing")
        transform_version = raw.get("transform_version")
        expected = raw.get("expected_template_hash")
        if transform_version != PIPELINE_GRAPH_TRANSFORM_VERSION:
            raise WorkflowVerificationError("pipeline graph transform version is unsupported")
        if not isinstance(expected, str) or not _HEX64.fullmatch(expected):
            raise WorkflowVerificationError("pipeline graph template hash is invalid")
        if expected != _pipeline_graph_binding_hash(stage.contract):
            raise WorkflowVerificationError("pipeline graph template hash does not match Stage contract")
        return {"transform_version": transform_version, "expected_template_hash": expected}

    @staticmethod
    def _image_binder_settings(
        run: PipelineRun,
        stage: PipelineStageRun,
        parameters: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        """Project only typed scalar controls into the image binder."""

        result: dict[str, Any] = {}
        if isinstance(parameters, Mapping):
            result.update(
                {
                    str(key): value
                    for key, value in parameters.items()
                    if str(key) in _IMAGE_BINDER_SETTING_KEYS
                }
            )
        prompt = PipelineExecutor._prompt(run, stage, parameters)
        if prompt and not any(key in result for key in ("prompt", "positive_prompt", "positive")):
            result["positive_prompt"] = prompt
        if run.seed is not None:
            # The Run seed is authoritative for rerun/retry; it wins over any
            # stale nested selection control captured at plan time.
            result["seed"] = run.seed
        return result

    async def _bind_image_graph(
        self,
        graph: Mapping[str, Any],
        *,
        run: PipelineRun,
        stage: PipelineStageRun,
        record: WorkflowVersionRecord,
        binding: ImageExecutionBinding,
        parameters: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        """Replace a server-owned image placeholder before Comfy submit."""

        try:
            # Import lazily so source-tree pipeline tests do not introduce a
            # workflow↔catalog import cycle during module initialisation.
            try:
                from generation_studio.image_workflows import bind_image_execution_graph
            except ModuleNotFoundError:
                from generation_studio.image_workflows import bind_image_execution_graph
            capabilities = await self._capability_inventory()
            selection = binding.image_selection.model_dump(mode="json")
            selection.update(
                {
                    "executor_kind": binding.executor_kind,
                    "provider_model_id": binding.provider_model_id,
                }
            )
            runtime_bindings = dict(getattr(record.definition, "runtime_bindings", {}) or {}) or None
            if _looks_like_standard_image_graph(graph):
                result = bind_image_execution_graph(
                    graph,
                    selection=selection,
                    settings=self._image_binder_settings(run, stage, parameters),
                    capabilities=capabilities,
                    runtime_bindings=runtime_bindings,
                )
            else:
                result = self._bind_generic_image_graph(
                    graph,
                    selection=selection,
                    capabilities=capabilities,
                    runtime_bindings=runtime_bindings,
                    parameters=parameters,
                    run=run,
                    stage=stage,
                )
            if not isinstance(result, Mapping):
                raise WorkflowVerificationError(
                    "image workflow binder returned an invalid graph"
                )
            return dict(_safe_json(dict(result), "bound image workflow"))
        except WorkflowVerificationError:
            raise
        except Exception as exc:
            code = getattr(exc, "code", None)
            if isinstance(code, str) and code:
                raise WorkflowVerificationError(
                    f"image workflow binding failed: {code}"
                ) from exc
            raise WorkflowVerificationError("image workflow binding failed") from exc

    @staticmethod
    def _bind_generic_image_graph(
        graph: Mapping[str, Any],
        *,
        selection: Mapping[str, Any],
        capabilities: ComfyCapabilities,
        runtime_bindings: Mapping[str, Any] | None,
        parameters: Mapping[str, Any] | None,
        run: PipelineRun,
        stage: PipelineStageRun,
    ) -> dict[str, Any]:
        """Bind known scalar slots on a registry-owned non-standard graph.

        Formal Stage-2/3 workflows may contain ``LoadImage``/img2img/inpaint
        nodes in addition to the seven-node text-to-image graph.  The generic
        path never accepts a caller graph: it mutates only existing node/input
        targets declared by the immutable workflow's ``runtime_bindings`` and
        only replaces the server-owned checkpoint placeholder.  Unsupported
        dynamic slots fail closed rather than being guessed by node order.
        """

        try:
            from generation_studio.comfy import comfy_checkpoint_name_for_model
        except ModuleNotFoundError:
            from generation_studio.comfy import comfy_checkpoint_name_for_model
        model_id = str(selection.get("model_id") or "")
        checkpoint_name = comfy_checkpoint_name_for_model(model_id, capabilities)
        if checkpoint_name is None:
            raise WorkflowVerificationError(
                "selected checkpoint is missing from the live inventory"
            )
        result = copy.deepcopy(dict(graph))
        bindings = runtime_bindings or {}

        def target(raw: Any) -> tuple[str, str] | None:
            if isinstance(raw, Mapping):
                node_id, input_name = raw.get("node_id"), raw.get("input", raw.get("input_name"))
            elif isinstance(raw, (tuple, list)) and len(raw) == 2:
                node_id, input_name = raw
            else:
                return None
            if not isinstance(node_id, str) or not isinstance(input_name, str):
                return None
            return node_id, input_name

        checkpoint_target = target(bindings.get("checkpoint"))
        checkpoint_seen = False
        for node_id, raw_node in result.items():
            if not isinstance(raw_node, Mapping) or not isinstance(raw_node.get("inputs"), Mapping):
                raise WorkflowVerificationError("workflow graph node inputs are invalid")
            node_inputs = raw_node["inputs"]
            class_name = str(raw_node.get("class_type") or "")
            if class_name == "CheckpointLoaderSimple" and node_inputs.get("ckpt_name") == "__studio_checkpoint__":
                node_inputs["ckpt_name"] = checkpoint_name
                checkpoint_seen = True
            if checkpoint_target == (str(node_id), "ckpt_name") and node_inputs.get("ckpt_name") not in {None, "__studio_checkpoint__", checkpoint_name}:
                raise WorkflowVerificationError("workflow checkpoint slot does not match image binding")
            if checkpoint_target == (str(node_id), "ckpt_name") and node_inputs.get("ckpt_name") == "__studio_checkpoint__":
                node_inputs["ckpt_name"] = checkpoint_name
                checkpoint_seen = True

        if checkpoint_target is not None:
            node_id, input_name = checkpoint_target
            node = result.get(node_id)
            if node is None or not isinstance(node, Mapping) or not isinstance(node.get("inputs"), Mapping) or input_name != "ckpt_name":
                raise WorkflowVerificationError("workflow checkpoint binding target is invalid")
        if not checkpoint_seen and any(
            isinstance(node, Mapping)
            and isinstance(node.get("inputs"), Mapping)
            and node.get("inputs", {}).get("ckpt_name") == "__studio_checkpoint__"
            for node in result.values()
        ):
            raise WorkflowVerificationError("workflow checkpoint placeholder could not be bound")

        # Apply only explicitly declared scalar runtime slots.  Unknown
        # controls (including the binding object itself) never cross into the
        # provider graph.
        values = PipelineExecutor._image_binder_settings(run, stage, parameters)
        denoise_target: tuple[str, str] | None = None
        if stage.stage_index >= 2:
            denoise_target = target(bindings.get("denoise"))
            if denoise_target is None:
                raise WorkflowVerificationError(
                    "verified graph is missing declared denoise slot"
                )
        for name, value in values.items():
            binding_target = target(bindings.get(name))
            if binding_target is None:
                continue
            node_id, input_name = binding_target
            node = result.get(node_id)
            if not isinstance(node, Mapping) or not isinstance(node.get("inputs"), Mapping) or input_name not in node["inputs"]:
                raise WorkflowVerificationError("workflow runtime binding target is invalid")
            node["inputs"][input_name] = value
        if denoise_target is not None:
            node_id, input_name = denoise_target
            node = result.get(node_id)
            observed = node["inputs"].get(input_name) if isinstance(node, Mapping) and isinstance(node.get("inputs"), Mapping) else None
            expected_denoise = values.get("denoise")
            if isinstance(observed, bool) or not isinstance(observed, (int, float)) or observed != expected_denoise:
                raise WorkflowVerificationError("verified graph denoise binding did not apply")
        return dict(_safe_json(result, "bound image workflow"))

    async def _stage_pipeline_image_inputs(
        self,
        graph: Mapping[str, Any],
        *,
        run: PipelineRun,
        stage: PipelineStageRun,
        record: WorkflowVersionRecord,
    ) -> tuple[dict[str, Any], tuple[dict[str, str], ...]]:
        """Stage upstream CAS outputs and bind them to server-owned image nodes.

        The registry's seven-node SDXL template is intentionally a text-to-
        image graph for Stage 1.  For Stage 2/3 the worker extends that
        verified template with LoadImage→VAEEncode (and, for identity
        replacement, a server-owned IPAdapterAdvanced conditioning chain)
        only after reading checksum-pinned CAS bytes.  Custom verified graphs
        may declare their own LoadImage slots;
        those are bound in place and never inferred from caller JSON.
        """

        upstream = tuple(
            ref
            for ref in stage.input_refs
            if isinstance(ref, PipelineOutputRef)
            or (
                getattr(ref, "ref_type", None) == "asset"
                and not str(getattr(ref, "role", "") or "").startswith("identity_")
            )
        )
        identity_assets = (
            tuple(getattr(run.identity_binding, "backing_assets", ()) or ())
            if stage.stage_index == 2 and run.identity_binding is not None
            else ()
        )
        if not upstream and not identity_assets:
            return dict(graph), ()
        if identity_assets and not upstream:
            raise WorkflowVerificationError(
                "identity replacement requires a checksum-pinned composition input"
            )
        capabilities = await self._capability_inventory()
        result = copy.deepcopy(dict(graph))
        nodes = [
            (str(node_id), node)
            for node_id, node in result.items()
            if isinstance(node, Mapping)
            and node.get("class_type") == "LoadImage"
            and isinstance(node.get("inputs"), Mapping)
            and "image" in node.get("inputs", {})
        ]
        if not nodes and _looks_like_standard_image_graph(graph):
            required_nodes = {"LoadImage", "VAEEncode"}
            missing_nodes = sorted(required_nodes - set(capabilities.node_classes))
            if missing_nodes:
                raise WorkflowVerificationError(
                    f"Comfy input staging node is unavailable: {missing_nodes[0]}"
                )
            numeric_ids = [int(str(node_id)) for node_id in result if str(node_id).isdigit()]
            next_id = max(numeric_ids, default=0) + 1
            load_id, encode_id = str(next_id), str(next_id + 1)
            result[load_id] = {
                "class_type": "LoadImage",
                "inputs": {"image": "__studio_pipeline_input__"},
            }
            result[encode_id] = {
                "class_type": "VAEEncode",
                "inputs": {"pixels": [load_id, 0], "vae": ["1", 2]},
            }
            sampler_ids = [
                str(node_id)
                for node_id, node in result.items()
                if isinstance(node, Mapping) and node.get("class_type") == "KSampler"
            ]
            if len(sampler_ids) != 1:
                raise WorkflowVerificationError(
                    "standard image graph must contain one KSampler"
                )
            result[sampler_ids[0]]["inputs"]["latent_image"] = [encode_id, 0]
            nodes = [(load_id, result[load_id])]
        elif upstream and not _looks_like_standard_image_graph(graph):
            bindings = getattr(record.definition, "runtime_bindings", {}) or {}
            raw = bindings.get("upstream_image") if isinstance(bindings, Mapping) else None
            if raw is None and isinstance(bindings, Mapping):
                raw = bindings.get("pipeline_input")
            if isinstance(raw, Mapping) or (isinstance(raw, (tuple, list)) and len(raw) == 2 and all(isinstance(x, str) for x in raw)):
                values = [raw]
            elif isinstance(raw, (tuple, list)):
                values = list(raw)
            else:
                values = []
            declared: list[tuple[str, Mapping[str, Any]]] = []
            for value in values:
                if isinstance(value, Mapping):
                    node_id, input_name = value.get("node_id"), value.get("input", value.get("input_name"))
                elif isinstance(value, (tuple, list)) and len(value) == 2:
                    node_id, input_name = value
                else:
                    continue
                node = result.get(node_id) if isinstance(node_id, str) else None
                if not isinstance(node, Mapping) or node.get("class_type") != "LoadImage" or input_name != "image":
                    raise WorkflowVerificationError("verified graph upstream slot is not a LoadImage image input")
                declared.append((node_id, node))
            if len(declared) != len(upstream):
                raise WorkflowVerificationError(
                    "verified graph is missing declared upstream image slots"
                )
            nodes = declared
        if len(nodes) != len(upstream):
            raise WorkflowVerificationError(
                "pipeline stage image inputs do not match LoadImage slots"
            )
        upstream_targets = {node_id for node_id, _node in nodes}

        # Validate every identity role/slot before the first provider upload.
        # A rejected topology must not leave staged CAS bytes behind even
        # though no /prompt request would have been issued.
        identity_roles = {
            str(getattr(item, "role", "reference") or "reference")
            for item in identity_assets
        }
        for item in identity_assets:
            if not str(getattr(item, "asset_id", "")).startswith("ast_") or not _HEX64.fullmatch(str(getattr(item, "checksum", ""))):
                raise WorkflowVerificationError("identity backing Asset binding is invalid")
        unsupported_identity_roles = identity_roles - {"reference"}
        if unsupported_identity_roles and _looks_like_standard_image_graph(graph):
            raise WorkflowVerificationError(
                "standard identity replacement does not support mask or LoRA backing Assets"
            )
        def preflight_identity_slots() -> None:
            if not identity_assets or _looks_like_standard_image_graph(graph):
                return
            bindings = getattr(record.definition, "runtime_bindings", {}) or {}

            def declared_targets(name: str, count: int) -> list[tuple[str, str]]:
                raw = bindings.get(name) if isinstance(bindings, Mapping) else None
                if isinstance(raw, Mapping) or (isinstance(raw, (tuple, list)) and len(raw) == 2 and all(isinstance(x, str) for x in raw)):
                    values = [raw]
                elif isinstance(raw, (tuple, list)):
                    values = list(raw)
                else:
                    values = []
                parsed: list[tuple[str, str]] = []
                for value in values:
                    if isinstance(value, Mapping):
                        node_id, input_name = value.get("node_id"), value.get("input", value.get("input_name"))
                    elif isinstance(value, (tuple, list)) and len(value) == 2:
                        node_id, input_name = value
                    else:
                        continue
                    if isinstance(node_id, str) and isinstance(input_name, str):
                        parsed.append((node_id, input_name))
                if len(parsed) != count:
                    raise WorkflowVerificationError(
                        f"verified graph is missing declared {name} identity slots"
                    )
                return parsed

            used: set[tuple[str, str]] = set()
            downstream_edges: dict[str, list[tuple[str, str]]] = {str(node_id): [] for node_id in result}
            for dest_id, raw_node in result.items():
                if not isinstance(raw_node, Mapping) or not isinstance(raw_node.get("inputs"), Mapping):
                    continue
                for input_name, value in raw_node["inputs"].items():
                    if isinstance(value, (list, tuple)) and len(value) >= 2 and isinstance(value[0], str) and value[0] in downstream_edges:
                        downstream_edges[value[0]].append((str(dest_id), str(input_name)))
                    # The edge list is the server-owned graph topology used
                    # by the identity preflight below.  It records both the
                    # child node and the input name so latent-only edges into
                    # a KSampler cannot masquerade as conditioning.
            def identity_output_sinks(start: str) -> set[str]:
                """Follow one identity slot through conditioner/KSampler to image sinks."""

                pending: list[tuple[str, bool, bool]] = [(start, False, False)]
                seen: set[tuple[str, bool, bool]] = set()
                sinks: set[str] = set()
                while pending:
                    current, conditioned, sampler_seen = pending.pop()
                    state = (current, conditioned, sampler_seen)
                    if state in seen:
                        continue
                    seen.add(state)
                    raw = result.get(current)
                    class_name = raw.get("class_type") if isinstance(raw, Mapping) else None
                    next_conditioned = conditioned or class_name in _IDENTITY_CONDITIONING_CLASSES
                    next_sampler_seen = sampler_seen or (next_conditioned and class_name == "KSampler")
                    if next_sampler_seen and current in declared_output_sinks:
                        sinks.add(current)
                    for child, input_name in downstream_edges.get(current, ()):
                        child_node = result.get(child)
                        child_class = child_node.get("class_type") if isinstance(child_node, Mapping) else None
                        if next_conditioned and not next_sampler_seen and child_class == "KSampler" and input_name not in {"model", "positive", "negative"}:
                            continue
                        pending.append((child, next_conditioned, next_sampler_seen))
                return sinks

            declared_output_sinks = _declared_image_output_sink_ids(
                result,
                record,
                require_declared=(stage.stage_type == "identity_replace"),
            )
            known_output_sinks = {
                str(node_id)
                for node_id, node in result.items()
                if isinstance(node, Mapping) and node.get("class_type") in _IMAGE_OUTPUT_SINK_CLASSES
            }
            if stage.stage_type == "identity_replace" and not known_output_sinks.issubset(declared_output_sinks):
                raise WorkflowVerificationError(
                    "verified graph contains an undeclared image output sink"
                )
            reached_output_sinks: set[str] = set()
            for role in ("reference", "mask", "lora"):
                role_assets = [
                    item
                    for item in identity_assets
                    if str(getattr(item, "role", "reference") or "reference") == role
                ]
                if not role_assets:
                    continue
                if role == "lora":
                    raise WorkflowVerificationError(
                        "verified graph does not expose a server-owned LoRA loader"
                    )
                slot_name = "identity_reference" if role == "reference" else "identity_mask"
                for node_id, input_name in declared_targets(slot_name, len(role_assets)):
                    if node_id in upstream_targets or (node_id, input_name) in used:
                        raise WorkflowVerificationError("verified graph identity slots overlap")
                    node = result.get(node_id)
                    if not isinstance(node, Mapping) or node.get("class_type") != "LoadImage" or input_name != "image":
                        raise WorkflowVerificationError("verified graph identity slot is not a LoadImage image input")
                    if stage.stage_type == "identity_replace":
                        sinks = identity_output_sinks(node_id)
                        if not sinks:
                            raise WorkflowVerificationError(
                                "verified graph identity slot does not reach the generation output"
                            )
                        reached_output_sinks.update(sinks)
                    used.add((node_id, input_name))

            if stage.stage_type == "identity_replace" and (
                not declared_output_sinks or reached_output_sinks != declared_output_sinks
            ):
                raise WorkflowVerificationError(
                    "identity-conditioned sampler does not reach every image output sink"
                )

        preflight_identity_slots()
        stage_image = getattr(self.adapter, "stage_image_input", None)
        if not callable(stage_image):
            raise WorkflowVerificationError(
                "Comfy input staging is unavailable for upstream pipeline output"
            )
        provenance: list[dict[str, str]] = []

        async def stage_asset(
            asset_id: str,
            checksum: str,
            storage_key: str,
            mime_hint: str | None,
            *,
            role: str,
        ) -> tuple[str, str]:
            try:
                if not self.storage.verify(storage_key, checksum):
                    raise PipelineExecutionError(
                        "upstream pipeline CAS checksum verification failed"
                    )
                mime = str(mime_hint or "").split(";", 1)[0].strip().lower()
                with self.storage.open(storage_key) as handle:
                    payload = handle.read(self.config.max_output_bytes + 1)
                if len(payload) > self.config.max_output_bytes:
                    raise PipelineExecutionError(
                        "upstream pipeline input exceeded configured response cap"
                    )
                if not mime.startswith("image/"):
                    mime = _detect_image_mime(payload)
                _validate_image_signature(payload, mime)
            except PipelineExecutionError:
                raise
            except Exception as exc:
                raise PipelineExecutionError(
                    "upstream pipeline CAS input is unavailable"
                ) from exc
            suffix = {
                "image/jpeg": ".jpg",
                "image/webp": ".webp",
                "image/gif": ".gif",
            }.get(mime, ".png")
            digest = hashlib.sha256(
                f"{asset_id}:{checksum}:{stage.stage_index}:{role}".encode("utf-8")
            ).hexdigest()[:24]
            filename = f"generation_studio_pipeline_input_{digest}{suffix}"
            try:
                staged_name = await _resolve(stage_image(filename, payload, mime))
            except Exception as exc:
                raise PipelineExecutionError(
                    "upstream pipeline input staging failed"
                ) from exc
            if (
                not isinstance(staged_name, str)
                or not staged_name
                or "\\" in staged_name
                or staged_name.startswith(("/", "\\"))
                or any(part in {"", ".", ".."} for part in staged_name.split("/"))
            ):
                raise PipelineExecutionError("Comfy returned an invalid staged image name")
            return staged_name, mime

        for (node_id, _node), ref in zip(nodes, upstream, strict=True):
            if isinstance(ref, PipelineOutputRef):
                cas = ref.cas_ref
                storage_key = cas.storage_key
                mime_hint = dict(cas.metadata or {}).get("mime_type")
            else:
                storage_key = self.storage.object_key(ref.checksum)
                mime_hint = None
            staged_name, _mime = await stage_asset(
                ref.asset_id,
                ref.checksum,
                storage_key,
                mime_hint,
                role="upstream",
            )
            result[node_id]["inputs"]["image"] = staged_name
            provenance.append({"asset_id": ref.asset_id, "checksum": ref.checksum})

        # Identity Version backing assets are image references owned by the
        # published server binding.  The formal standard Stage-2 graph uses a
        # bounded IPAdapterAdvanced chain so every approved backing image is
        # an actual identity-conditioning input.  The chain is injected only
        # by this server-owned transform (pinned by
        # ``PIPELINE_GRAPH_TRANSFORM_VERSION``); no browser-provided path or
        # graph fragment is accepted here.  LoRA/non-image bindings fail closed
        # rather than being silently ignored as if the identity had been
        # applied.
        identity_roles = {
            str(getattr(item, "role", "reference") or "reference")
            for item in identity_assets
        }
        unsupported_identity_roles = identity_roles - {"reference"}
        if unsupported_identity_roles and _looks_like_standard_image_graph(graph):
            raise WorkflowVerificationError(
                "standard identity replacement does not support mask or LoRA backing Assets"
            )
        if identity_assets and _looks_like_standard_image_graph(graph):
            # This is the only code-owned identity topology for the standard
            # SDXL checkpoint path.  ``IPAdapterAdvanced`` is an actual
            # conditioning node: unlike the former ImageBlend fallback it
            # mutates the MODEL conditioning path consumed by the sole
            # KSampler that feeds the declared SaveImage sink.
            required_identity_nodes = {
                "IPAdapterModelLoader",
                "CLIPVisionLoader",
                "IPAdapterAdvanced",
            }
            missing_identity_nodes = sorted(
                required_identity_nodes - set(capabilities.node_classes)
            )
            if missing_identity_nodes:
                raise WorkflowVerificationError(
                    "Comfy identity conditioner is unavailable: "
                    f"{missing_identity_nodes[0]}"
                )
            ipadapter_file = PIPELINE_IDENTITY_ADAPTER_FILE
            clip_vision_file = PIPELINE_IDENTITY_VISION_FILE
            ipadapter_values = capabilities.node_input_enums.get(
                "IPAdapterModelLoader", {}
            ).get("ipadapter_file", ())
            clip_vision_values = capabilities.node_input_enums.get(
                "CLIPVisionLoader", {}
            ).get("clip_name", ())
            if ipadapter_file not in ipadapter_values:
                raise WorkflowVerificationError(
                    "Comfy identity conditioner model is unavailable"
                )
            if clip_vision_file not in clip_vision_values:
                raise WorkflowVerificationError(
                    "Comfy identity vision model is unavailable"
                )
            numeric_ids = [int(str(node_id)) for node_id in result if str(node_id).isdigit()]
            next_id = max(numeric_ids, default=0) + 1
            # The model/vision loaders are immutable server-owned model pins;
            # their filenames are checked against the live object-info enums
            # above and never originate from a request.
            ipadapter_id, clip_vision_id = str(next_id), str(next_id + 1)
            next_id += 2
            result[ipadapter_id] = {
                "class_type": "IPAdapterModelLoader",
                "inputs": {"ipadapter_file": ipadapter_file},
            }
            result[clip_vision_id] = {
                "class_type": "CLIPVisionLoader",
                "inputs": {"clip_name": clip_vision_file},
            }
            checkpoint_nodes = [
                str(node_id)
                for node_id, node in result.items()
                if isinstance(node, Mapping)
                and node.get("class_type") == "CheckpointLoaderSimple"
            ]
            if len(checkpoint_nodes) != 1:
                raise WorkflowVerificationError(
                    "standard identity topology must contain one checkpoint loader"
                )
            current_model: list[Any] = [checkpoint_nodes[0], 0]
            encode_ids = [
                str(node_id)
                for node_id, node in result.items()
                if isinstance(node, Mapping) and node.get("class_type") == "VAEEncode"
            ]
            if len(encode_ids) != 1:
                raise WorkflowVerificationError(
                    "standard image graph must contain one VAEEncode"
                )
            for index, identity_asset in enumerate(identity_assets):
                asset_id = str(getattr(identity_asset, "asset_id", ""))
                checksum = str(getattr(identity_asset, "checksum", ""))
                if not asset_id.startswith("ast_") or not _HEX64.fullmatch(checksum):
                    raise WorkflowVerificationError(
                        "identity backing Asset binding is invalid"
                    )
                storage_key = self.storage.object_key(checksum)
                staged_name, _mime = await stage_asset(
                    asset_id,
                    checksum,
                    storage_key,
                    None,
                    role=f"identity-reference-{index}",
                )
                load_id, conditioner_id = str(next_id), str(next_id + 1)
                next_id += 2
                result[load_id] = {
                    "class_type": "LoadImage",
                    "inputs": {"image": staged_name},
                }
                result[conditioner_id] = {
                    "class_type": "IPAdapterAdvanced",
                    "inputs": {
                        "model": current_model,
                        "ipadapter": [ipadapter_id, 0],
                        "image": [load_id, 0],
                        "weight": 0.55,
                        "weight_type": "composition",
                        "combine_embeds": "concat",
                        "start_at": 0.0,
                        "end_at": 1.0,
                        "embeds_scaling": "K+V",
                        "clip_vision": [clip_vision_id, 0],
                    },
                }
                current_model = [conditioner_id, 0]
                provenance.append({"asset_id": asset_id, "checksum": checksum})
            # Route the conditioned model into the sole sampler, preserving
            # the upstream VAEEncode→latent image-to-image link.
            sampler_ids = [
                str(node_id)
                for node_id, node in result.items()
                if isinstance(node, Mapping) and node.get("class_type") == "KSampler"
            ]
            if len(sampler_ids) != 1:
                raise WorkflowVerificationError(
                    "standard identity topology must contain one KSampler"
                )
            result[sampler_ids[0]]["inputs"]["model"] = current_model
        elif identity_assets:
            # Non-standard verified graphs must declare every semantic media
            # slot.  Inferring by LoadImage order would allow a mask or
            # reference branch to receive the wrong CAS object after reload.
            bindings = getattr(record.definition, "runtime_bindings", {}) or {}

            def targets(name: str, count: int) -> list[tuple[str, str]]:
                raw = bindings.get(name) if isinstance(bindings, Mapping) else None
                if isinstance(raw, Mapping) or (isinstance(raw, (tuple, list)) and len(raw) == 2 and all(isinstance(x, str) for x in raw)):
                    values = [raw]
                elif isinstance(raw, (tuple, list)):
                    values = list(raw)
                else:
                    values = []
                result_targets: list[tuple[str, str]] = []
                for value in values:
                    if isinstance(value, Mapping):
                        node_id, input_name = value.get("node_id"), value.get("input", value.get("input_name"))
                    elif isinstance(value, (tuple, list)) and len(value) == 2:
                        node_id, input_name = value
                    else:
                        continue
                    if isinstance(node_id, str) and isinstance(input_name, str):
                        result_targets.append((node_id, input_name))
                if len(result_targets) != count:
                    raise WorkflowVerificationError(
                        f"verified graph is missing declared {name} identity slots"
                    )
                return result_targets

            used_targets: set[tuple[str, str]] = set()
            for role in ("reference", "mask", "lora"):
                role_assets = [item for item in identity_assets if str(getattr(item, "role", "reference") or "reference") == role]
                if not role_assets:
                    continue
                if role == "lora":
                    # A LoRA is a model dependency, not an image.  The
                    # provider adapter has no generic model-upload contract;
                    # reject it unless a future registry topology handles it
                    # explicitly rather than treating bytes as pixels.
                    raise WorkflowVerificationError(
                        "verified graph does not expose a server-owned LoRA loader"
                    )
                slot_name = "identity_reference" if role == "reference" else "identity_mask"
                for target, item in zip(targets(slot_name, len(role_assets)), role_assets, strict=True):
                    if target in used_targets:
                        raise WorkflowVerificationError("verified graph identity slots overlap")
                    node_id, input_name = target
                    if node_id in upstream_targets:
                        raise WorkflowVerificationError("verified graph identity slot overlaps upstream image slot")
                    node = result.get(node_id)
                    if not isinstance(node, Mapping) or node.get("class_type") != "LoadImage" or input_name != "image":
                        raise WorkflowVerificationError("verified graph identity slot is not a LoadImage image input")
                    asset_id = str(getattr(item, "asset_id", ""))
                    checksum = str(getattr(item, "checksum", ""))
                    if not asset_id.startswith("ast_") or not _HEX64.fullmatch(checksum):
                        raise WorkflowVerificationError("identity backing Asset binding is invalid")
                    staged_name, _mime = await stage_asset(
                        asset_id,
                        checksum,
                        self.storage.object_key(checksum),
                        None,
                        role=f"identity-{role}",
                    )
                    result[node_id]["inputs"][input_name] = staged_name
                    used_targets.add(target)
                    provenance.append({"asset_id": asset_id, "checksum": checksum})
        return dict(_safe_json(result, "bound pipeline image inputs")), tuple(provenance)

    async def execute_stage(
        self,
        scope: ScopeContext,
        run: PipelineRun,
        stage: PipelineStageRun,
        parameters: Mapping[str, Any] | None = None,
        crop: Any | None = None,
    ) -> PipelineExecutionReceipt:
        """Submit/poll one named stage and return output plus exact manifest.

        The immutable registry-bound ``ExecutionManifest`` sent to the
        provider is part of the completion receipt.  Returning only a CAS
        output would force the PostgreSQL store onto its legacy fallback path,
        which cannot reliably reconstruct Stage-2+ Identity provenance.
        """

        if run.workspace_id != scope.workspace_id or run.project_id != scope.project_id:
            raise PipelineExecutionError("pipeline run is outside worker scope")
        if stage.pipeline_run_id != run.pipeline_run_id:
            raise PipelineExecutionError("stage does not belong to pipeline run")
        if stage.status not in {"claimed", "running"}:
            raise PipelineExecutionError("stage must be claimed before provider execution")
        # 過去に作成済みの未対応 P-H3 Run も、compile/upload/submit 前に停止する。
        # 通常画像の予約 prompt 回復を、予約状態を持たない旧Pipelineへ移植しない。
        from .pipeline import ensure_pipeline_image_binding_supported
        ensure_pipeline_image_binding_supported(self._image_execution_binding(run, stage))
        output_kind = self._output_kind(run, stage, parameters)
        record = await self._workflow(stage.contract.workflow_definition_version, scope=scope)
        if record.version_id != stage.contract.workflow_definition_version:
            raise WorkflowVerificationError("stage workflow version is not the verified registry version")
        from .pipeline import ensure_pipeline_workflow_supported
        ensure_pipeline_workflow_supported(record)
        effective_parameters = dict(parameters or {})
        staged_pipeline_inputs: tuple[dict[str, str], ...] = ()
        if output_kind == "image" and stage.stage_index >= 2:
            if stage.stage_index == 3 and stage.stage_type not in {"repair", "img2img"}:
                raise WorkflowVerificationError(
                    "pipeline Stage 3 semantic requires a repair or img2img contract"
                )
            # Stage-2 replacement and Stage-3 repair are image-to-image
            # operations.  A missing caller control must not silently inherit
            # the text-to-image default of denoise=1.0.
            effective_parameters.setdefault(
                "denoise",
                0.35 if stage.stage_index == 2 else 0.2,
            )
            denoise = effective_parameters.get("denoise")
            if isinstance(denoise, bool) or not isinstance(denoise, (int, float)) or not 0.0 < float(denoise) < 1.0:
                raise WorkflowVerificationError("pipeline repair denoise must be between 0 and 1")
            if stage.stage_index == 3 and float(denoise) > 0.6:
                raise WorkflowVerificationError("pipeline repair denoise is not low-strength")
        if crop is None and isinstance(effective_parameters.get("crop"), Mapping):
            crop = effective_parameters.get("crop")
        crop_inputs, normalized_crop = _crop_named_inputs(crop, stage=stage, record=record) if crop is not None else ({}, {})
        if normalized_crop:
            # Keep the exact normalized values in the provider parameter
            # envelope as well as the named slots.  Lease/retry workers then
            # submit the same semantic crop instead of silently dropping it.
            effective_parameters["crop"] = normalized_crop
        graph = await self._compile(
            stage,
            run,
            record,
            scope=scope,
            parameters=effective_parameters,
            output_kind=output_kind,
            crop=normalized_crop or None,
            crop_inputs=crop_inputs,
        )
        # Keep the graph hash separate from the Registry's immutable
        # ``compiled_graph_hash``.  Stage-2/3 may receive server-owned,
        # checksum-pinned media bindings before submission; the bound digest
        # is the identity that provider history must attest.
        bound_graph_hash: str | None = None
        graph_binding: Mapping[str, str] | None = None
        image_binding = self._image_execution_binding(run, stage)
        if output_kind == "image" and _looks_like_api_graph(graph):
            # Formal API graphs may contain a dynamic checkpoint selector, but
            # they may never reach Comfy unresolved.  Legacy semantic fixtures
            # remain available to fake tests because they are not API graphs.
            if image_binding is None:
                raise WorkflowVerificationError(
                    "pipeline image execution binding is missing"
                )
            if (
                isinstance(self.workflow_registry, PostgresWorkflowRegistry)
                and stage.stage_index == 2
                and stage.stage_type == "identity_replace"
                and run.identity_binding is None
            ):
                raise WorkflowVerificationError(
                    "production identity replacement requires a resolved identity binding"
                )
            graph_binding = self._validate_pipeline_graph_binding(stage)
            self._validate_image_execution_binding(image_binding, record)
            graph = await self._bind_image_graph(
                graph,
                run=run,
                stage=stage,
                record=record,
                binding=image_binding,
                parameters=effective_parameters,
            )
            graph, staged_pipeline_inputs = await self._stage_pipeline_image_inputs(
                graph,
                run=run,
                stage=stage,
                record=record,
            )
            bound_graph_hash = _canonical_graph_hash(graph)
        prompt = self._prompt(run, stage, parameters)
        input_asset_ids = tuple(
            ref.asset_id if isinstance(ref, PipelineOutputRef) else ref.ref_id
            for ref in stage.input_refs
            if isinstance(ref, PipelineOutputRef) or getattr(ref, "ref_type", None) == "asset"
        )
        manifest = build_manifest(
            scope=scope,
            run_id=run.run_id,
            record=record,
            prompt=prompt,
            seed=run.seed,
            input_asset_ids=input_asset_ids,
        )
        provenance = dict(manifest.provenance or {})
        if run.identity_binding is not None and stage.stage_index >= 2:
            # Identity provenance is a server-owned Run binding.  It must be
            # present on the exact manifest submitted to the provider, not
            # synthesized later by PostgreSQL's compatibility fallback.
            provenance["identity_binding"] = run.identity_binding.model_dump(mode="json")
        if image_binding is not None:
            # Keep the immutable semantic selection/workflow crosswalk on the
            # submitted manifest.  The provider-specific model enum is
            # server-owned and is only used for binding; it is not read from a
            # browser graph or request body.
            provenance["image_execution_binding"] = image_binding.model_dump(mode="json")
        if staged_pipeline_inputs:
            # Keep only immutable CAS IDs/checksums in manifest provenance;
            # staged Comfy basenames are provider-internal and are never
            # exposed as a caller-controlled path.
            provenance["pipeline_image_inputs"] = list(staged_pipeline_inputs)
        if bound_graph_hash is not None:
            # This is an opaque digest only; raw provider graph values and
            # staged basenames remain outside the durable manifest provenance.
            provenance["bound_graph_hash"] = bound_graph_hash
        if graph_binding is not None:
            provenance["pipeline_graph_binding"] = dict(graph_binding)
        if output_kind == "image" and stage.stage_index >= 2:
            pipeline_provenance = dict(provenance.get("pipeline") or {})
            pipeline_provenance.update(
                {
                    "operation": (
                        "identity_replace"
                        if stage.stage_type == "identity_replace"
                        else "repair_img2img"
                        if stage.stage_type == "repair"
                        else stage.stage_type
                    ),
                    "denoise": float(effective_parameters["denoise"]),
                }
            )
            if (
                stage.stage_index == 2
                and run.identity_binding is not None
                and _looks_like_standard_image_graph(
                    getattr(record.definition, "graph_template", {})
                )
            ):
                # Keep the selected identity topology explicit beside the
                # opaque bound graph digest.  Provider filenames are
                # server-owned constants (validated against /object_info)
                # rather than caller-controlled graph data.
                pipeline_provenance.update(
                    {
                        "identity_conditioner": PIPELINE_IDENTITY_CONDITIONER_NODE,
                        "identity_adapter_file": PIPELINE_IDENTITY_ADAPTER_FILE,
                        "identity_vision_file": PIPELINE_IDENTITY_VISION_FILE,
                        "identity_reference_count": len(
                            tuple(run.identity_binding.backing_assets)
                        ),
                    }
                )
            provenance["pipeline"] = pipeline_provenance
        if normalized_crop:
            pipeline_provenance = dict(provenance.get("pipeline") or {})
            pipeline_provenance.update(
                {
                    "parameters": _safe_json(effective_parameters, "stage.parameters"),
                    "crop": _safe_json(normalized_crop, "stage.crop"),
                    "crop_inputs": _safe_json(crop_inputs, "stage.crop_inputs"),
                }
            )
            provenance["pipeline"] = pipeline_provenance
        if provenance:
            manifest = manifest.model_copy(update={"provenance": provenance})
        # The workflow compiler owns the graph.  Formal API graphs contain
        # only provider node IDs; never append a Studio metadata key because
        # that would change the durable compiled hash.  Legacy fake semantic
        # fixtures still receive the media hint used by their test adapter.
        is_api_graph = bool(graph) and all(
            isinstance(node, Mapping)
            and isinstance(node.get("class_type"), str)
            and isinstance(node.get("inputs"), Mapping)
            for node in graph.values()
        )
        if not is_api_graph:
            graph.setdefault("media", output_kind)
        submission = await _resolve(self.adapter.submit(graph, manifest))
        prompt_id = str(getattr(submission, "prompt_id", ""))
        if not prompt_id:
            raise PipelineExecutionError("Comfy did not return a prompt ID")
        await self._poll(scope, run, stage, prompt_id)
        history = await _resolve(self.adapter.history(prompt_id))
        if bound_graph_hash is not None:
            provider_graph_hash = history.get("provider_graph_hash") if isinstance(history, Mapping) else None
            if provider_graph_hash is not None:
                if not isinstance(provider_graph_hash, str) or not _HEX64.fullmatch(provider_graph_hash):
                    raise PipelineExecutionError("provider history graph hash is invalid")
                if provider_graph_hash != bound_graph_hash:
                    raise PipelineExecutionError("provider history graph hash does not match bound graph")
        # The registry-bound manifest submitted to Comfy is the immutable
        # provenance authority.  Do not allocate a second ID after history:
        # lineage, CAS metadata, and the persisted PipelineManifest must all
        # reference the exact object that was submitted.
        manifest_id = manifest.manifest_id
        parent_output = next((ref for ref in stage.input_refs if isinstance(ref, PipelineOutputRef)), None)
        source_output_id = parent_output.output_id if parent_output is not None else None

        if output_kind == "video":
            try:
                references = VideoOutputReference.from_history(prompt_id, history)
            except Exception as exc:
                raise PipelineExecutionError("Comfy history did not contain a typed video output") from exc
            if not references:
                raise PipelineExecutionError("Comfy history did not contain a typed video output")
            reference = references[0]
            payload = await self._video_bytes(reference)
            declared = video_metadata_declaration(prompt_id, history, reference)
            declared_mime = _mime_for_filename(reference.filename, declared.get("mime_type"), default="video/mp4")
            _validate_video_signature(payload, declared_mime)
            poster = await self._poster_bytes(reference, history)
            if self.video_probe is None:
                video_metadata = probe_video_metadata(
                    payload,
                    declared,
                    policy=self.config.video_probe_policy,
                    poster_bytes=poster,
                )
            else:
                video_metadata = await _resolve(self.video_probe(payload, declared, reference))
            lineage = self._lineage(
                scope,
                run,
                stage,
                manifest,
                prompt_id,
                media_kind="video",
                parameters=effective_parameters,
                crop=normalized_crop or None,
                crop_inputs=crop_inputs,
            )
            receipt = ingest_video_output(
                self.storage,
                payload,
                reference,
                video_metadata,
                poster_bytes=poster,
                policy=self.config.video_probe_policy,
                lineage=lineage,
            )
            metadata = {
                "media_kind": "video",
                "output_reference": reference.query_params(),
                "video_probe": video_metadata.to_storage_metadata(),
                "lineage": lineage,
                "parameters": _safe_json(effective_parameters, "stage.parameters"),
                "crop": _safe_json(normalized_crop, "stage.crop") if normalized_crop else None,
                "crop_inputs": _safe_json(crop_inputs, "stage.crop_inputs"),
                "poster_asset_id": receipt.poster.asset_id if receipt.poster else None,
                "poster_storage_key": receipt.poster.storage_key if receipt.poster else None,
            }
            return PipelineExecutionReceipt(
                output=self._pipeline_output(
                    scope,
                    run,
                    stage,
                    receipt.video,
                    manifest_id=manifest_id,
                    metadata=metadata,
                    source_output_id=source_output_id,
                ),
                execution_manifest=manifest,
            )

        declared_sink_ids: set[str] | None = None
        if (
            output_kind == "image"
            and stage.stage_type == "identity_replace"
            and run.identity_binding is not None
            and _looks_like_api_graph(graph)
        ):
            # The standard seven-node SDXL definition is extended by the
            # server-owned IPAdapter chain above, so the submitted graph is no
            # longer seven nodes by this point.  Use the immutable Registry
            # template (rather than the transformed graph) to decide whether
            # a custom workflow must explicitly declare its output sink.
            original_template = getattr(record.definition, "graph_template", {})
            declared_sink_ids = _declared_image_output_sink_ids(
                graph,
                record,
                require_declared=not _looks_like_standard_image_graph(original_template),
            )
        reference, entry = self._first_image_output(
            prompt_id,
            history,
            allowed_node_ids=declared_sink_ids,
        )
        streamer = getattr(self.adapter, "stream_output", None)
        if callable(streamer):
            payload = await self._collect(streamer(reference, max_bytes=self.config.max_output_bytes))
        else:
            payload = await self._collect(self.adapter.fetch_output(reference))
        mime = _mime_for_filename(reference.filename, entry.get("mime_type") or entry.get("format"))
        _validate_image_signature(payload, mime)
        lineage = self._lineage(
            scope,
            run,
            stage,
            manifest,
            prompt_id,
            media_kind="image",
            parameters=effective_parameters,
            crop=normalized_crop or None,
            crop_inputs=crop_inputs,
        )
        cas_object = self.storage.ingest(
            payload,
            mime_type=mime,
            metadata={
                "media_kind": "image",
                "mime_type": mime,
                "output_reference": {
                    "filename": reference.filename,
                    "subfolder": reference.subfolder,
                    "type": reference.file_type,
                },
                "lineage": lineage,
                "workspace_id": scope.workspace_id,
                "project_id": scope.project_id,
            },
            provenance={
                "source": "comfy",
                "stage_run_id": stage.stage_run_id,
                "prompt_id": prompt_id,
                "lineage": json.dumps(lineage, sort_keys=True, separators=(",", ":")),
            },
        )
        return PipelineExecutionReceipt(
            output=self._pipeline_output(
                scope,
                run,
                stage,
                cas_object,
                manifest_id=manifest_id,
                metadata={
                    "media_kind": "image",
                    "output_reference": {
                        "filename": reference.filename,
                        "subfolder": reference.subfolder,
                        "type": reference.file_type,
                    },
                    "lineage": lineage,
                    "parameters": _safe_json(effective_parameters, "stage.parameters"),
                    "crop": _safe_json(normalized_crop, "stage.crop") if normalized_crop else None,
                    "crop_inputs": _safe_json(crop_inputs, "stage.crop_inputs"),
                },
                source_output_id=source_output_id,
            ),
            execution_manifest=manifest,
        )

    # Names used by adapters that already call stage runners directly.
    run_stage = execute_stage
    execute = execute_stage


__all__ = [
    "PipelineExecutionCancelled",
    "PipelineExecutionConfig",
    "PipelineExecutionError",
    "PipelineExecutor",
    "PIPELINE_IDENTITY_ADAPTER_FILE",
    "PIPELINE_IDENTITY_CONDITIONER_NODE",
    "PIPELINE_IDENTITY_VISION_FILE",
    "PostgresWorkflowRegistry",
    "WorkflowVerificationError",
]
