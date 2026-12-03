from __future__ import annotations

import asyncio
import io
import inspect
import re
from collections.abc import (
    Awaitable,
    Callable,
    Mapping,
)
from typing import Any

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    status,
)
from PIL import Image, UnidentifiedImageError
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    create_model,
)

from apps.api.image_generation_contracts import (
    CreationArtifactPin,
    ImageGenerationSemanticRequest,
)

from generation_studio.body_repair import (
    BodyRepairCapability,
    BodyRepairCleanupPolicy,
    BodyRepairConflict,
    BodyRepairGenerateSettings,
    BodyRepairNotFound,
    BodyRepairPlanSnapshot,
    BodyRepairRunLineage,
    BodyRepairStatus,
    RepairMaskPresetCatalog,
    RepairSequenceSnapshot,
    body_repair_run_key,
    choose_person_by_mask_intersection,
    load_repair_mask_presets,
    repair_sequence_body_repair_key,
    stage_for_body_repair_status,
    validate_focus_parent,
)
from generation_studio.body_repair_masks import validate_manual_mask
from generation_studio.domain import (
    AssetMetadata,
    AssetState,
    ScopeContext,
    ScopeViolation,
    normalize_creation_artifact_pin,
)
from generation_studio.image_semantics import (
    ImageGenerationSemantics,
    ImageInpaintSpec,
)
from generation_studio.storage import StorageError


class BodyRepairCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_output_version_id: str = Field(
        pattern=(
            r"^outv_[A-Za-z0-9_-]{8,160}$"
        )
    )
    idempotency_key: str = Field(
        min_length=8,
        max_length=256,
        pattern=(
            r"^[A-Za-z0-9]"
            r"[A-Za-z0-9._:-]{7,255}$"
        ),
    )


class BodyRepairTargetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    person_index: int = Field(
        ge=0,
        le=63,
    )
    expected_revision: int = Field(ge=1)


class BodyRepairMaskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mask_asset_id: str = Field(
        pattern=r"^ast_[A-Za-z0-9_-]{8,160}$"
    )
    expected_revision: int = Field(ge=1)


class BodyRepairGenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected_revision: int = Field(ge=1)
    settings: BodyRepairGenerateSettings


class BodyRepairSequenceRequest(BaseModel):
    """Continue one completed Focus composite into Body Repair.

    Focus generation and its ``focus_composite`` are ordinary existing Runs.
    The request carries their immutable output version only after the image
    worker has published it, which makes replay after a reload safe.
    """

    model_config = ConfigDict(extra="forbid")

    source_output_version_id: str = Field(
        pattern=r"^outv_[A-Za-z0-9_-]{8,160}$"
    )
    focus_output_version_id: str = Field(
        pattern=r"^outv_[A-Za-z0-9_-]{8,160}$"
    )
    mask_asset_id: str = Field(
        pattern=r"^ast_[A-Za-z0-9_-]{8,160}$"
    )
    idempotency_key: str = Field(
        min_length=8,
        max_length=256,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$",
    )
    source_checksum: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
    )
    mask_checksum: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
    )
    focus_run_id: str | None = Field(
        default=None,
        pattern=r"^run_[A-Za-z0-9_-]{8,160}$",
    )
    focus_composite_run_id: str = Field(
        pattern=r"^run_[A-Za-z0-9_-]{8,160}$",
    )


class BodyRepairSequenceResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sequence: RepairSequenceSnapshot
    plan: BodyRepairPlanSnapshot


class BodyRepairSequenceTargetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mask_asset_id: str = Field(
        pattern=r"^ast_[A-Za-z0-9_-]{8,160}$"
    )
    expected_revision: int = Field(ge=1)
    min_overlap_ratio: float = Field(default=0.05, gt=0.0, le=1.0)
    tie_margin: float = Field(default=0.05, ge=0.0, lt=1.0)


class BodyRepairSequenceCancelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    idempotency_key: str | None = Field(
        default=None,
        min_length=8,
        max_length=256,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$",
    )
    expected_revision: int | None = Field(default=None, ge=1)


def _body_repair_generate_result_model(
    image_generation_response_model: type[BaseModel],
) -> type[BaseModel]:
    return create_model(
        "BodyRepairGenerateResult",
        __config__=ConfigDict(extra="forbid"),
        __module__=__name__,
        plan=(BodyRepairPlanSnapshot, ...),
        job=(image_generation_response_model, ...),
    )


def _scope_from_context(
    context: Any,
) -> ScopeContext:
    value = getattr(
        context,
        "scope",
        context,
    )

    if isinstance(value, ScopeContext):
        return value

    try:
        return ScopeContext.model_validate(value)
    except Exception as exc:
        raise HTTPException(
            status_code=401,
            detail="authentication required",
        ) from exc


def _probe_body_repair_source_dimensions(
    storage: Any,
    storage_key: str,
    checksum: str,
) -> tuple[int, int]:
    """Read and verify source dimensions from the checksum-bound CAS object."""

    verify = getattr(storage, "verify", None)
    opener = getattr(storage, "open", None)
    if not callable(verify) or not callable(opener):
        raise StorageError(
            "Body Repair source storage verification is unavailable"
        )
    if not verify(storage_key, checksum):
        raise StorageError(
            "Body Repair source checksum verification failed"
        )

    with opener(storage_key) as handle:
        data = handle.read()

    with Image.open(io.BytesIO(data)) as image:
        width, height = image.size
        image.verify()

    if (
        isinstance(width, bool)
        or not isinstance(width, int)
        or width <= 0
        or isinstance(height, bool)
        or not isinstance(height, int)
        or height <= 0
    ):
        raise ValueError(
            "Body Repair source dimensions are invalid"
        )
    return width, height


async def _resolve_body_repair_source(
    run_store: Any,
    storage: Any,
    scope: ScopeContext,
    output_version_id: str,
) -> dict[str, Any]:
    """Resolve a scoped output source and authoritative CAS dimensions."""

    try:
        source_resolver = getattr(
            run_store,
            "resolve_output_version_source",
            None,
        )
        if not callable(source_resolver):
            raise ValueError(
                "Body Repair source resolver is unavailable"
            )
        source = source_resolver(
            scope,
            output_version_id,
        )
        if inspect.isawaitable(source):
            source = await source
        if not isinstance(source, Mapping):
            raise ValueError(
                "Body Repair source projection is invalid"
            )

        source_version_id = source.get(
            "output_version_id"
        )
        source_output_id = source.get("output_id")
        source_asset_id = source.get("asset_id")
        source_checksum = source.get("checksum")
        if (
            source_version_id != output_version_id
            or not isinstance(source_output_id, str)
            or not isinstance(source_asset_id, str)
            or not isinstance(source_checksum, str)
        ):
            raise ValueError(
                "Body Repair source identity is invalid"
            )

        metadata_resolver = getattr(
            run_store,
            "resolve_asset_metadata",
            None,
        )
        if not callable(metadata_resolver):
            raise ValueError(
                "Body Repair source metadata resolver is unavailable"
            )
        metadata = metadata_resolver(
            scope,
            source_asset_id,
        )
        if inspect.isawaitable(metadata):
            metadata = await metadata
        if not isinstance(metadata, AssetMetadata):
            metadata = AssetMetadata.model_validate(metadata)

        if (
            metadata.workspace_id != scope.workspace_id
            or metadata.project_id != scope.project_id
            or metadata.asset_id != source_asset_id
            or metadata.checksum != source_checksum
        ):
            raise ValueError(
                "Body Repair source identity or checksum changed"
            )
        if (
            metadata.state != AssetState.READY
            or not metadata.mime_type.lower().startswith("image/")
        ):
            raise ValueError(
                "Body Repair source must be a ready image output"
            )

        stored_width = metadata.width
        stored_height = metadata.height
        for dimension in (stored_width, stored_height):
            if (
                dimension is not None
                and (
                    isinstance(dimension, bool)
                    or not isinstance(dimension, int)
                    or dimension <= 0
                )
            ):
                raise ValueError(
                    "Body Repair source dimensions are invalid"
                )

        if stored_width is None or stored_height is None:
            if not metadata.storage_key:
                raise HTTPException(
                    status_code=422,
                    detail=(
                        "Body Repair source image bytes are unavailable"
                    ),
                )
            probed_width, probed_height = await asyncio.to_thread(
                _probe_body_repair_source_dimensions,
                storage,
                metadata.storage_key,
                metadata.checksum,
            )
            if (
                stored_width is not None
                and stored_width != probed_width
            ) or (
                stored_height is not None
                and stored_height != probed_height
            ):
                raise HTTPException(
                    status_code=422,
                    detail=(
                        "Body Repair source dimensions do not match "
                        "the CAS image"
                    ),
                )
            width, height = probed_width, probed_height
        else:
            width, height = stored_width, stored_height

        return {
            "output_version_id": output_version_id,
            "output_id": source_output_id,
            "asset_id": metadata.asset_id,
            "checksum": metadata.checksum,
            "width": width,
            "height": height,
        }
    except ScopeViolation:
        raise
    except HTTPException:
        raise
    except (
        TypeError,
        ValueError,
        StorageError,
        OSError,
        UnidentifiedImageError,
    ) as exc:
        raise HTTPException(
            status_code=422,
            detail="Body Repair source image could not be validated",
        ) from exc


async def _resolve_verified_focus_generation_pin(
    run_store: Any,
    scope: ScopeContext,
    *,
    run_id: str,
    overlay_asset_id: str | None,
) -> dict[str, str] | None:
    """Read the Creation pin only from a verified Focus generation Run.

    The browser's continuation request is intentionally not a source for this
    identity.  The Run is resolved through the scoped store, its terminal
    status/purpose/output ownership are checked, and only then is the
    server-written compact pin copied into Body Repair's continuation JSON.
    """

    resolver = getattr(run_store, "get_run", None)
    if not callable(resolver):
        raise HTTPException(
            status_code=503,
            detail="Focus generation Run resolver is unavailable",
        )
    focus_run = resolver(scope, run_id)
    if inspect.isawaitable(focus_run):
        focus_run = await focus_run

    status_value = getattr(
        getattr(focus_run, "status", None),
        "value",
        getattr(focus_run, "status", None),
    )
    output_assets = tuple(
        getattr(focus_run, "output_asset_ids", ()) or ()
    )
    if (
        status_value != "succeeded"
        or getattr(focus_run, "purpose", None) != "image_generation"
        or getattr(focus_run, "output_kind", None) != "image"
        or (
            overlay_asset_id is not None
            and overlay_asset_id not in output_assets
        )
    ):
        raise HTTPException(
            status_code=409,
            detail={
                "code": "focus_run_lineage_mismatch",
                "message": (
                    "The Focus Generation Run does not own the Focus "
                    "patch output."
                ),
            },
        )

    # Older composite snapshots may not retain an overlay asset.  Preserve
    # their no-pin behavior rather than fabricating an artifact identity from
    # the browser's optional focus_run_id.
    if overlay_asset_id is None:
        return None

    request_json = getattr(focus_run, "request_json", None)
    if not isinstance(request_json, Mapping):
        return None
    raw_pin = request_json.get("creation_artifact_pin")
    raw_prompt_pin = request_json.get("prompt_pin")
    try:
        normalized = normalize_creation_artifact_pin(
            raw_pin,
            prompt_pin=raw_prompt_pin,
            default_media="image",
        )
        if normalized is None:
            return None
        pin = CreationArtifactPin.model_validate(
            {**normalized, "media": normalized.get("media") or "image"}
        )
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "focus_creation_artifact_pin_invalid",
                "message": (
                    "The verified Focus Generation Run has an invalid "
                    "Creation revision pin."
                ),
            },
        ) from exc
    if pin.media != "image":
        raise HTTPException(
            status_code=409,
            detail={
                "code": "focus_creation_artifact_pin_mismatch",
                "message": (
                    "The verified Focus Generation Run is not an image "
                    "Creation revision."
                ),
            },
        )
    return pin.model_dump(mode="json", exclude_none=True)


async def _resolve_verified_focus_composite(
    run_store: Any,
    scope: ScopeContext,
    *,
    run_id: str,
    focus_output_version_id: str,
    source: Mapping[str, Any],
    mask: AssetMetadata,
    provided_focus_run_id: str | None,
) -> tuple[Any, str | None, dict[str, str] | None]:
    """Require the Focus output to come from the canonical composite Run.

    Parent lineage alone is insufficient: another image-tool operation can
    derive an OutputVersion from the same source.  The continuation must use
    the immutable ``focus_composite`` Run snapshot and the exact source
    identity captured by that snapshot.
    """

    resolver = getattr(run_store, "get_run", None)
    if not callable(resolver):
        raise HTTPException(
            status_code=503,
            detail="Focus composite Run resolver is unavailable",
        )
    run = resolver(scope, run_id)
    if inspect.isawaitable(run):
        run = await run

    status_value = getattr(getattr(run, "status", None), "value", getattr(run, "status", None))
    if (
        getattr(run, "purpose", None) != "image_tool"
        or getattr(run, "executor_kind", None) != "local_image_tool"
        or getattr(run, "output_kind", None) != "image"
    ):
        raise HTTPException(
            status_code=409,
            detail={
                "code": "focus_composite_run_invalid",
                "message": "The continuation Run is not an Image Tools Run.",
            },
        )
    if status_value != "succeeded":
        raise HTTPException(
            status_code=409,
            detail={
                "code": "focus_composite_not_succeeded",
                "message": "Focus Composite must finish successfully before Body Repair.",
            },
        )
    if getattr(run, "output_version_id", None) != focus_output_version_id:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "focus_composite_output_mismatch",
                "message": "The Focus Composite Run does not own the selected output.",
            },
        )

    request_json = getattr(run, "request_json", None)
    snapshot = request_json.get("image_tool") if isinstance(request_json, Mapping) else None
    expected = {
        "operation": "focus_composite",
        "source_type": "output_version",
        "source_id": source["output_version_id"],
        "source_output_version_id": source["output_version_id"],
        "source_output_id": source["output_id"],
        "source_asset_id": source["asset_id"],
        "source_checksum": source["checksum"],
        "mask_asset_id": mask.asset_id,
        "mask_checksum": mask.checksum,
    }
    if not isinstance(snapshot, Mapping) or any(
        snapshot.get(key) != value for key, value in expected.items()
    ):
        raise HTTPException(
            status_code=409,
            detail={
                "code": "focus_composite_required",
                "message": "The selected output is not the verified Focus Composite for this source.",
            },
        )
    overlay_asset_id = snapshot.get("overlay_asset_id")
    formal_focus_run_id = snapshot.get("focus_run_id")
    if formal_focus_run_id is None:
        formal_focus_run_id = snapshot.get("focus_generation_run_id")
    if formal_focus_run_id is not None:
        if (
            not isinstance(formal_focus_run_id, str)
            or not re.fullmatch(r"^run_[A-Za-z0-9_-]{8,160}$", formal_focus_run_id)
        ):
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "focus_run_lineage_invalid",
                    "message": "The Focus Generation lineage is invalid.",
                },
            )
        if (
            provided_focus_run_id is not None
            and provided_focus_run_id != formal_focus_run_id
        ):
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "focus_run_lineage_mismatch",
                    "message": "The provided Focus Generation Run does not match the verified lineage.",
                },
            )
        return (
            run,
            formal_focus_run_id,
            await _resolve_verified_focus_generation_pin(
                run_store,
                scope,
                run_id=formal_focus_run_id,
                overlay_asset_id=(
                    overlay_asset_id
                    if isinstance(overlay_asset_id, str)
                    else None
                ),
            ),
        )
    if provided_focus_run_id is not None and isinstance(overlay_asset_id, str):
        return (
            run,
            provided_focus_run_id,
            await _resolve_verified_focus_generation_pin(
                run_store,
                scope,
                run_id=provided_focus_run_id,
                overlay_asset_id=overlay_asset_id,
            ),
        )
    # Older Focus Composite snapshots do not persist the crop-generation Run
    # id.  Do not copy an unverified browser value into durable sequence state.
    return run, None, None


def create_body_repair_router(
    *,
    auth_context_dependency:
        Callable[..., Awaitable[Any]],
    store: Any,
    run_store: Any,
    storage: Any,
    capability:
        Callable[
            [],
            Awaitable[
                BodyRepairCapability
            ],
        ],
    resolve_anima_selection_id:
        Callable[
            [],
            Awaitable[str | None],
        ],
    prepare_image_request:
        Callable[
            [
                ImageGenerationSemanticRequest,
                ScopeContext,
            ],
            Awaitable[
                Mapping[str, Any]
            ],
        ],
    enqueue_image_request:
        Callable[
            [
                Mapping[str, Any],
                str,
                ScopeContext,
            ],
            Awaitable[Any],
        ],
    image_generation_response_model:
        type[BaseModel],
) -> APIRouter:
    router = APIRouter(
        prefix="/api/v1/body-repairs",
        tags=["body-repair"],
    )
    generate_result_model = _body_repair_generate_result_model(
        image_generation_response_model
    )

    async def current_scope(
        auth_context: Any = Depends(
            auth_context_dependency
        ),
    ) -> ScopeContext:
        return _scope_from_context(
            auth_context
        )

    @router.get(
        "/capability",
        response_model=BodyRepairCapability,
    )
    async def get_capability(
        _scope: ScopeContext = Depends(
            current_scope
        ),
    ) -> BodyRepairCapability:
        return await capability()

    @router.get(
        "/mask-presets",
        response_model=RepairMaskPresetCatalog,
    )
    async def get_mask_presets(
        _scope: ScopeContext = Depends(
            current_scope
        ),
    ) -> RepairMaskPresetCatalog:
        """Return the bounded server-owned natural mask phrase catalog."""

        return load_repair_mask_presets()

    @router.post(
        "",
        status_code=status.HTTP_202_ACCEPTED,
        response_model=BodyRepairPlanSnapshot,
    )
    async def create_plan(
        payload: BodyRepairCreateRequest,
        scope: ScopeContext = Depends(
            current_scope
        ),
    ) -> BodyRepairPlanSnapshot:
        current = await capability()

        if not current.enabled:
            raise HTTPException(
                status_code=409,
                detail={
                    "code":
                        "body_repair_unavailable",
                    "issues": [
                        issue.model_dump(
                            mode="json"
                        )
                        for issue
                        in current.issues
                    ],
                },
            )

        try:
            source = await _resolve_body_repair_source(
                run_store,
                storage,
                scope,
                payload.source_output_version_id,
            )

            return await store.create_plan(
                scope,
                source=source,
                cleanup=BodyRepairCleanupPolicy(),
                idempotency_key=
                    payload.idempotency_key,
            )
        except BodyRepairNotFound as exc:
            raise HTTPException(
                status_code=404,
                detail=(
                    "Body Repair source "
                    "was not found"
                ),
            ) from exc
        except ScopeViolation:
            raise
        except BodyRepairConflict as exc:
            raise HTTPException(
                status_code=409,
                detail=str(exc),
            ) from exc

    @router.post(
        "/sequence",
        status_code=status.HTTP_202_ACCEPTED,
        response_model=BodyRepairSequenceResponse,
    )
    async def continue_repair_sequence(
        payload: BodyRepairSequenceRequest,
        scope: ScopeContext = Depends(
            current_scope
        ),
    ) -> BodyRepairSequenceResponse:
        """Attach one verified Focus composite to the existing Body Repair plan.

        The endpoint deliberately does not enqueue another kind of work.  A
        successful Focus composite already has an immutable OutputVersion and
        the normal Body Repair store owns the only subsequent preprocessing
        queue.  Replaying this request uses the same derived idempotency key.
        """

        current = await capability()
        if not current.enabled:
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "body_repair_unavailable",
                    "issues": [
                        issue.model_dump(mode="json")
                        for issue in current.issues
                    ],
                },
            )

        try:
            source = await _resolve_body_repair_source(
                run_store,
                storage,
                scope,
                payload.source_output_version_id,
            )
            if (
                payload.source_checksum is not None
                and payload.source_checksum != source["checksum"]
            ):
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "Repair sequence source output changed"
                    ),
                )

            focus = await _resolve_body_repair_source(
                run_store,
                storage,
                scope,
                payload.focus_output_version_id,
            )
            if (
                payload.focus_output_version_id
                == payload.source_output_version_id
            ):
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "Repair sequence requires a new Focus output"
                    ),
                )

            parent_resolver = getattr(
                run_store,
                "resolve_output_version_parent",
                None,
            )
            if not callable(parent_resolver):
                raise HTTPException(
                    status_code=503,
                    detail=(
                        "Repair sequence output lineage is unavailable"
                    ),
                )
            parent = parent_resolver(
                scope,
                payload.focus_output_version_id,
            )
            if inspect.isawaitable(parent):
                parent = await parent
            if not isinstance(parent, Mapping):
                parent = None
            validate_focus_parent(
                source=source,
                parent=(
                    {
                        "output_version_id": str(
                            parent.get("output_version_id")
                        ),
                        "output_id": str(
                            parent.get("output_id")
                        ),
                        "asset_id": str(
                            parent.get("asset_id")
                        ),
                        "checksum": str(
                            parent.get("checksum")
                        ),
                    }
                    if parent is not None
                    else None
                ),
            )

            mask_metadata = run_store.resolve_asset_metadata(
                scope,
                payload.mask_asset_id,
            )
            if inspect.isawaitable(mask_metadata):
                mask_metadata = await mask_metadata
            if not isinstance(mask_metadata, AssetMetadata):
                mask_metadata = AssetMetadata.model_validate(
                    mask_metadata
                )
            if (
                mask_metadata.state != AssetState.READY
                or not mask_metadata.mime_type.lower().startswith(
                    "image/"
                )
            ):
                raise HTTPException(
                    status_code=422,
                    detail="Repair sequence mask is unavailable",
                )
            if (
                payload.mask_checksum is not None
                and payload.mask_checksum != mask_metadata.checksum
            ):
                raise HTTPException(
                    status_code=409,
                    detail="Repair sequence mask changed",
                )
            if (
                mask_metadata.width is not None
                and mask_metadata.height is not None
                and (
                    mask_metadata.width != source["width"]
                    or mask_metadata.height != source["height"]
                )
            ):
                raise HTTPException(
                    status_code=422,
                    detail=(
                        "Repair sequence mask dimensions do not match "
                        "the selected source"
                    ),
                )

            (
                _composite_run,
                verified_focus_run_id,
                continuation_creation_artifact_pin,
            ) = await _resolve_verified_focus_composite(
                run_store,
                scope,
                run_id=payload.focus_composite_run_id,
                focus_output_version_id=payload.focus_output_version_id,
                source=source,
                mask=mask_metadata,
                provided_focus_run_id=payload.focus_run_id,
            )

            plan = await store.create_plan(
                scope,
                source=focus,
                cleanup=BodyRepairCleanupPolicy(
                    continuation_mask_asset_id=mask_metadata.asset_id,
                    continuation_creation_artifact_pin=(
                        continuation_creation_artifact_pin
                    ),
                ),
                idempotency_key=repair_sequence_body_repair_key(
                    payload.idempotency_key
                ),
            )
            sequence = RepairSequenceSnapshot(
                status=stage_for_body_repair_status(
                    plan.status.value,
                    result_output_version_id=(
                        plan.result_output_version_id
                    ),
                    error_code=plan.error_code,
                ),
                source_output_version_id=(
                    source["output_version_id"]
                ),
                source_output_id=source["output_id"],
                source_asset_id=source["asset_id"],
                source_checksum=source["checksum"],
                mask_asset_id=mask_metadata.asset_id,
                mask_checksum=mask_metadata.checksum,
                focus_run_id=verified_focus_run_id,
                focus_composite_run_id=(
                    payload.focus_composite_run_id
                ),
                focus_output_version_id=(
                    focus["output_version_id"]
                ),
                body_repair_plan_id=plan.plan_id,
                body_repair_status=plan.status.value,
                body_repair_run_id=plan.repair_run_id,
                result_output_version_id=(
                    plan.result_output_version_id
                ),
                error_code=plan.error_code,
                error_message=plan.error_message,
            )
            return BodyRepairSequenceResponse(
                sequence=sequence,
                plan=plan,
            )
        except HTTPException:
            raise
        except BodyRepairNotFound as exc:
            raise HTTPException(
                status_code=404,
                detail="Repair sequence Body Repair plan was not found",
            ) from exc
        except BodyRepairConflict as exc:
            raise HTTPException(
                status_code=409,
                detail=str(exc),
            ) from exc
        except ScopeViolation as exc:
            raise HTTPException(
                status_code=404,
                detail="Repair sequence output was not found",
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=409,
                detail=str(exc),
            ) from exc

    async def _cancel_sequence_plan(
        *,
        plan_id: str | None,
        payload: BodyRepairSequenceCancelRequest,
        scope: ScopeContext,
    ) -> BodyRepairPlanSnapshot:
        if plan_id is not None:
            plan = await store.get_plan(scope, plan_id)
        else:
            if payload.idempotency_key is None:
                raise HTTPException(
                    status_code=422,
                    detail="plan_id or idempotency_key is required",
                )
            resolver = getattr(store, "get_plan_by_idempotency", None)
            if not callable(resolver):
                raise HTTPException(
                    status_code=503,
                    detail="Body Repair idempotency lookup is unavailable",
                )
            plan = resolver(
                scope,
                repair_sequence_body_repair_key(payload.idempotency_key),
            )
            if inspect.isawaitable(plan):
                plan = await plan

        if payload.expected_revision is not None and (
            plan.revision != payload.expected_revision
        ):
            raise HTTPException(
                status_code=409,
                detail="Body Repair plan revision changed",
            )
        if plan.status in {
            BodyRepairStatus.COMPLETED,
            BodyRepairStatus.FAILED,
        }:
            return plan

        # A generated child Run is a normal image Run.  Request its existing
        # cancellation route before marking the plan terminal so a late worker
        # cannot publish after the user cancellation wins.
        if plan.repair_run_id is not None:
            cancel = getattr(run_store, "cancel", None)
            if not callable(cancel):
                raise HTTPException(
                    status_code=503,
                    detail="Body Repair child Run cancellation is unavailable",
                )
            child = cancel(scope, plan.repair_run_id)
            if inspect.isawaitable(child):
                child = await child
            child_status = getattr(
                getattr(child, "status", None),
                "value",
                getattr(child, "status", None),
            )
            if child_status == "succeeded":
                refreshed = await store.get_plan(scope, plan.plan_id)
                return refreshed

        cancel_plan = getattr(store, "cancel_plan", None)
        if not callable(cancel_plan):
            raise HTTPException(
                status_code=503,
                detail="Body Repair cancellation is unavailable",
            )
        result = cancel_plan(
            scope,
            plan_id=plan.plan_id,
            expected_revision=payload.expected_revision,
        )
        if inspect.isawaitable(result):
            result = await result
        return result

    @router.post(
        "/sequence/cancel",
        response_model=BodyRepairPlanSnapshot,
    )
    async def cancel_repair_sequence_by_idempotency(
        payload: BodyRepairSequenceCancelRequest,
        scope: ScopeContext = Depends(current_scope),
    ) -> BodyRepairPlanSnapshot:
        try:
            return await _cancel_sequence_plan(
                plan_id=None,
                payload=payload,
                scope=scope,
            )
        except HTTPException:
            raise
        except BodyRepairNotFound as exc:
            raise HTTPException(
                status_code=404,
                detail="Body Repair plan not found",
            ) from exc
        except BodyRepairConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ScopeViolation as exc:
            raise HTTPException(status_code=404, detail="Body Repair plan not found") from exc

    @router.post(
        "/sequence/{plan_id}/cancel",
        response_model=BodyRepairPlanSnapshot,
    )
    async def cancel_repair_sequence(
        plan_id: str,
        payload: BodyRepairSequenceCancelRequest,
        scope: ScopeContext = Depends(current_scope),
    ) -> BodyRepairPlanSnapshot:
        try:
            return await _cancel_sequence_plan(
                plan_id=plan_id,
                payload=payload,
                scope=scope,
            )
        except HTTPException:
            raise
        except BodyRepairNotFound as exc:
            raise HTTPException(status_code=404, detail="Body Repair plan not found") from exc
        except BodyRepairConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ScopeViolation as exc:
            raise HTTPException(status_code=404, detail="Body Repair plan not found") from exc

    @router.post(
        "/sequence/{plan_id}/target",
        response_model=BodyRepairPlanSnapshot,
    )
    async def auto_select_sequence_target(
        plan_id: str,
        payload: BodyRepairSequenceTargetRequest,
        scope: ScopeContext = Depends(
            current_scope
        ),
    ) -> BodyRepairPlanSnapshot:
        """Select a detected person from the immutable sequence mask.

        This is a thin continuation over the existing Body Repair lifecycle:
        it only changes ``awaiting_target`` to ``analyze_queued`` through the
        store's normal optimistic revision check.  Missing or ambiguous
        intersections stay visible to the caller and require manual choice.
        """

        try:
            plan = await store.get_plan(scope, plan_id)
            if plan.revision != payload.expected_revision:
                raise HTTPException(
                    status_code=409,
                    detail="Body Repair plan revision changed",
                )
            pinned_mask_asset_id = plan.cleanup.continuation_mask_asset_id
            if pinned_mask_asset_id is None:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "Body Repair plan has no automatic continuation "
                        "mask"
                    ),
                )
            if payload.mask_asset_id != pinned_mask_asset_id:
                raise HTTPException(
                    status_code=409,
                    detail="Repair sequence mask identity changed",
                )
            if plan.status != BodyRepairStatus.AWAITING_TARGET:
                if plan.status in {
                    BodyRepairStatus.ANALYZE_QUEUED,
                    BodyRepairStatus.ANALYZING,
                    BodyRepairStatus.READY,
                    BodyRepairStatus.GENERATING,
                    BodyRepairStatus.COMPLETED,
                }:
                    return plan
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "Body Repair automatic target selection is "
                        "unavailable for this plan"
                    ),
                )
            metadata = run_store.resolve_asset_metadata(
                scope,
                payload.mask_asset_id,
            )
            if inspect.isawaitable(metadata):
                metadata = await metadata
            if not isinstance(metadata, AssetMetadata):
                metadata = AssetMetadata.model_validate(metadata)
            if (
                metadata.state != AssetState.READY
                or not metadata.mime_type.lower().startswith("image/")
            ):
                raise HTTPException(
                    status_code=422,
                    detail=(
                        "Repair sequence mask does not match the "
                        "Body Repair source"
                    ),
                )

            # Legacy continuation-mask rows may omit width/height even when
            # the immutable CAS object is a valid image.  Validate the bytes
            # against the CAS checksum and use their decoded dimensions when
            # the optional metadata is absent.  Declared dimensions remain a
            # consistency check; they are never silently replaced.
            try:
                actual_width, actual_height = await asyncio.to_thread(
                    _probe_body_repair_source_dimensions,
                    storage,
                    metadata.storage_key,
                    metadata.checksum,
                )
            except (
                OSError,
                StorageError,
                TypeError,
                UnidentifiedImageError,
                ValueError,
            ) as exc:
                raise HTTPException(
                    status_code=422,
                    detail="Repair sequence mask could not be read",
                ) from exc

            if (
                (metadata.width is not None and metadata.width != actual_width)
                or (
                    metadata.height is not None
                    and metadata.height != actual_height
                )
                or actual_width != plan.source_width
                or actual_height != plan.source_height
            ):
                raise HTTPException(
                    status_code=422,
                    detail=(
                        "Repair sequence mask does not match the "
                        "Body Repair source"
                    ),
                )

            with storage.open(metadata.storage_key) as handle:
                source_mask = handle.read()

            candidate_masks: dict[int, bytes] = {}
            for person in plan.persons:
                person_metadata = run_store.resolve_asset_metadata(
                    scope,
                    person.mask_asset_id,
                )
                if inspect.isawaitable(person_metadata):
                    person_metadata = await person_metadata
                if not isinstance(person_metadata, AssetMetadata):
                    person_metadata = AssetMetadata.model_validate(
                        person_metadata
                    )
                with storage.open(person_metadata.storage_key) as handle:
                    candidate_masks[person.person_index] = handle.read()

            try:
                person_index = choose_person_by_mask_intersection(
                    source_mask,
                    candidate_masks,
                    min_overlap_ratio=payload.min_overlap_ratio,
                    tie_margin=payload.tie_margin,
                )
            except ValueError as exc:
                code = str(exc)
                if code not in {
                    "repair_target_not_found",
                    "repair_target_ambiguous",
                    "repair_target_mask_empty",
                }:
                    code = "repair_target_mask_invalid"
                message = {
                    "repair_target_not_found": (
                        "The mask does not identify a detected person. "
                        "Choose a person manually."
                    ),
                    "repair_target_ambiguous": (
                        "The mask overlaps multiple people similarly. "
                        "Choose a person manually."
                    ),
                    "repair_target_mask_empty": (
                        "The continuation mask is empty. "
                        "Choose a person manually."
                    ),
                    "repair_target_mask_invalid": (
                        "The continuation mask could not be matched. "
                        "Choose a person manually."
                    ),
                }[code]
                raise HTTPException(
                    status_code=409,
                    detail={
                        "code": code,
                        "message": message,
                        "manual_selection_required": True,
                    },
                ) from exc

            return await store.select_target(
                scope,
                plan_id=plan_id,
                person_index=person_index,
                expected_revision=payload.expected_revision,
            )
        except HTTPException:
            raise
        except BodyRepairNotFound as exc:
            raise HTTPException(
                status_code=404,
                detail="Body Repair plan not found",
            ) from exc
        except BodyRepairConflict as exc:
            raise HTTPException(
                status_code=409,
                detail=str(exc),
            ) from exc
        except ScopeViolation as exc:
            raise HTTPException(
                status_code=404,
                detail="Repair sequence mask or person was not found",
            ) from exc
        except (OSError, StorageError, ValueError) as exc:
            raise HTTPException(
                status_code=422,
                detail="Repair sequence mask could not be read",
            ) from exc

    @router.get(
        "/{plan_id}",
        response_model=BodyRepairPlanSnapshot,
    )
    async def get_plan(
        plan_id: str,
        scope: ScopeContext = Depends(
            current_scope
        ),
    ) -> BodyRepairPlanSnapshot:
        try:
            return await store.get_plan(
                scope,
                plan_id,
            )
        except BodyRepairNotFound as exc:
            raise HTTPException(
                status_code=404,
                detail=(
                    "Body Repair plan "
                    "not found"
                ),
            ) from exc

    @router.post(
        "/{plan_id}/target",
        response_model=BodyRepairPlanSnapshot,
    )
    async def select_target(
        plan_id: str,
        payload: BodyRepairTargetRequest,
        scope: ScopeContext = Depends(
            current_scope
        ),
    ) -> BodyRepairPlanSnapshot:
        try:
            return await store.select_target(
                scope,
                plan_id=plan_id,
                person_index=
                    payload.person_index,
                expected_revision=
                    payload.expected_revision,
            )
        except BodyRepairNotFound as exc:
            raise HTTPException(
                status_code=404,
                detail=(
                    "Body Repair plan "
                    "not found"
                ),
            ) from exc
        except BodyRepairConflict as exc:
            raise HTTPException(
                status_code=409,
                detail=str(exc),
            ) from exc

    @router.post(
        "/{plan_id}/mask",
        response_model=BodyRepairPlanSnapshot,
    )
    async def update_mask(
        plan_id: str,
        payload: BodyRepairMaskRequest,
        scope: ScopeContext = Depends(
            current_scope
        ),
    ) -> BodyRepairPlanSnapshot:
        plan = await store.get_plan(
            scope,
            plan_id,
        )

        if (
            plan.revision
            != payload.expected_revision
        ):
            raise HTTPException(
                status_code=409,
                detail=(
                    "Body Repair plan "
                    "revision changed"
                ),
            )

        if (
            plan.status
            != BodyRepairStatus.READY
        ):
            raise HTTPException(
                status_code=409,
                detail=(
                    "Body Repair analysis "
                    "is not ready"
                ),
            )

        metadata = (
            await run_store
            .resolve_asset_metadata(
                scope,
                payload.mask_asset_id,
            )
        )

        try:
            with storage.open(
                metadata.storage_key
            ) as handle:
                mask_bytes = handle.read()
        except Exception as exc:
            raise HTTPException(
                status_code=422,
                detail=(
                    "Body Repair mask "
                    "asset is unavailable"
                ),
            ) from exc

        try:
            canonical_png, _descriptor = (
                validate_manual_mask(
                    mask_bytes,
                    expected_width=
                        plan.source_width,
                    expected_height=
                        plan.source_height,
                    max_area_ratio=
                        plan.cleanup
                        .max_manual_area_ratio,
                )
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail=str(exc),
            ) from exc

        with Image.open(
            io.BytesIO(canonical_png)
        ) as image:
            width = image.width
            height = image.height

        obj = storage.ingest(
            canonical_png,
            mime_type="image/png",
            width=width,
            height=height,
            metadata={
                "body_repair_role":
                    "final_manual_mask",
                "body_repair_plan_id":
                    plan.plan_id,
            },
            provenance={
                "source":
                    "user-specified",
                "operation":
                    "exact",
            },
        )

        asset_id = (
            await run_store.create_asset(
                scope,
                AssetMetadata(
                    asset_id=obj.asset_id,
                    workspace_id=
                        scope.workspace_id,
                    project_id=
                        scope.project_id
                        or "",
                    checksum=obj.checksum,
                    mime_type=obj.mime_type,
                    byte_size=obj.byte_size,
                    width=obj.width,
                    height=obj.height,
                    duration_ms=None,
                    storage_key=
                        obj.storage_key,
                    state=AssetState.READY,
                    source="body_repair",
                    metadata=
                        obj.metadata or {},
                    provenance=
                        obj.provenance or {},
                ).model_dump(
                    mode="json"
                ),
            )
        )

        try:
            return await store.set_final_mask(
                scope,
                plan_id=plan_id,
                mask_asset_id=asset_id,
                expected_revision=
                    payload.expected_revision,
            )
        except BodyRepairConflict as exc:
            raise HTTPException(
                status_code=409,
                detail=str(exc),
            ) from exc

    @router.post(
        "/{plan_id}/generate",
        response_model=
            generate_result_model,
        status_code=
            status.HTTP_202_ACCEPTED,
    )
    async def generate(
        plan_id: str,
        payload: BodyRepairGenerateRequest,
        scope: ScopeContext = Depends(
            current_scope
        ),
    ) -> Any:
        plan = await store.get_plan(
            scope,
            plan_id,
        )

        if (
            plan.revision
            != payload.expected_revision
        ):
            raise HTTPException(
                status_code=409,
                detail=(
                    "Body Repair plan "
                    "revision changed"
                ),
            )

        if (
            plan.status
            != BodyRepairStatus.READY
        ):
            raise HTTPException(
                status_code=409,
                detail=(
                    "Body Repair analysis "
                    "is not ready"
                ),
            )

        if (
            plan.selected_person_index
            is None
            or plan.observed_mask_asset_id
            is None
            or plan.inferred_mask_asset_id
            is None
            or plan.final_mask_asset_id
            is None
        ):
            raise HTTPException(
                status_code=409,
                detail=(
                    "Body Repair plan "
                    "is incomplete"
                ),
            )

        runtime = await capability()
        if (
            not runtime.enabled
            or runtime.sam3d_model_id
            is None
        ):
            raise HTTPException(
                status_code=409,
                detail=(
                    "Body Repair capability "
                    "is unavailable"
                ),
            )

        if (
            payload.settings
            .structure_guide_enabled
            and not runtime
            .structure_guide_ready
        ):
            raise HTTPException(
                status_code=409,
                detail=(
                    "Body Repair structure "
                    "guide is unavailable"
                ),
            )

        selection_id = (
            await resolve_anima_selection_id()
        )
        if selection_id is None:
            raise HTTPException(
                status_code=409,
                detail=(
                    "Verified Anima Body Repair "
                    "selection is unavailable"
                ),
            )

        # Width/height stay in Comfy semantic generation settings,
        # rather than the NovelAI-oriented public custom-size fields.
        semantic_request = (
            ImageGenerationSemanticRequest(
                prompt=
                    payload.settings.prompt,
                negative_prompt=
                    payload.settings
                    .negative_prompt,
                seed=
                    payload.settings.seed,
                input_asset_ids=(),
                attachment_roles={},
                image_model_selection_id=
                    selection_id,
                generation_settings={
                    "width":
                        plan.source_width,
                    "height":
                        plan.source_height,
                    "denoise":
                        payload.settings.denoise,
                },
                image_semantics=
                    ImageGenerationSemantics(
                        characters=(),
                        preserve_character_order=True,
                        image_to_image=None,
                        inpaint=
                            ImageInpaintSpec(
                                asset_id=
                                    plan.source_asset_id,
                                mask_asset_id=
                                    plan.final_mask_asset_id,
                                add_original_image=True,
                            ),
                        vibes=(),
                    ),
            )
        )

        prepared = dict(
            await prepare_image_request(
                semantic_request,
                scope,
            )
        )

        if prepared.get(
            "executor_kind"
        ) != "comfy":
            raise HTTPException(
                status_code=409,
                detail=(
                    "Body Repair requires "
                    "local ComfyUI"
                ),
            )

        if (
            prepared.get("provider_id")
            is not None
            or prepared.get("model_id")
            is not None
        ):
            raise HTTPException(
                status_code=500,
                detail=(
                    "Body Repair server "
                    "selection is invalid"
                ),
            )

        prepared["purpose"] = (
            "body_repair"
        )
        prepared["output_kind"] = "image"

        from generation_studio.body_repair import ANIMA_INPAINT_PATCH_ID, ANIMA_INPAINT_PATCH_SHA256

        lineage = BodyRepairRunLineage(
            inpaint_patch_id=ANIMA_INPAINT_PATCH_ID,
            inpaint_patch_sha256=ANIMA_INPAINT_PATCH_SHA256,
            plan_id=plan.plan_id,
            plan_revision=plan.revision,
            source_output_version_id=
                plan.source_output_version_id,
            source_output_id=
                plan.source_output_id,
            source_asset_id=
                plan.source_asset_id,
            source_checksum=
                plan.source_checksum,
            selected_person_index=
                plan.selected_person_index,
            observed_mask_asset_id=
                plan.observed_mask_asset_id,
            inferred_mask_asset_id=
                plan.inferred_mask_asset_id,
            final_mask_asset_id=
                plan.final_mask_asset_id,
            overlay_asset_id=
                plan.overlay_asset_id,
            sam3d_model_id=
                runtime.sam3d_model_id,
            cleanup=plan.cleanup,
            generation=payload.settings,
        )

        prepared[
            "body_repair_lineage"
        ] = lineage.model_dump(
            mode="json"
        )
        if plan.cleanup.continuation_creation_artifact_pin is not None:
            prepared["creation_artifact_pin"] = dict(
                plan.cleanup.continuation_creation_artifact_pin
            )

        prepared_semantics = (
            ImageGenerationSemantics
            .model_validate(
                prepared.get(
                    "image_semantics"
                )
            )
        )

        inpaint = (
            prepared_semantics.inpaint
        )
        if (
            inpaint is None
            or inpaint.asset_id
            != plan.source_asset_id
            or inpaint.mask_asset_id
            != plan.final_mask_asset_id
            or inpaint.add_original_image
            is not True
        ):
            raise HTTPException(
                status_code=500,
                detail=(
                    "Body Repair canonical "
                    "inpaint contract was "
                    "not preserved"
                ),
            )

        expected_inputs = {
            plan.source_asset_id,
            plan.final_mask_asset_id,
        }
        if set(
            prepared.get(
                "input_asset_ids",
                (),
            )
        ) != expected_inputs:
            raise HTTPException(
                status_code=500,
                detail=(
                    "Body Repair canonical "
                    "input asset pin was "
                    "not preserved"
                ),
            )

        run_key = body_repair_run_key(
            plan.plan_id,
            plan.revision,
        )

        job = await enqueue_image_request(
            prepared,
            run_key,
            scope,
        )

        run_id = (
            getattr(
                job,
                "run_id",
                None,
            )
            or getattr(
                job,
                "image_generation_id",
                None,
            )
        )

        if not isinstance(run_id, str):
            raise HTTPException(
                status_code=500,
                detail=(
                    "Body Repair child Run "
                    "was not created"
                ),
            )

        try:
            await store.link_generation(
                scope,
                plan_id=plan.plan_id,
                run_id=run_id,
                expected_revision=
                    plan.revision,
                generation=
                    payload.settings
                    .model_dump(
                        mode="json"
                    ),
            )
        except BodyRepairConflict:
            cancel = getattr(
                run_store,
                "cancel",
                None,
            )
            if callable(cancel):
                try:
                    result = cancel(
                        scope,
                        run_id,
                    )
                    if inspect.isawaitable(
                        result
                    ):
                        await result
                except Exception:
                    pass

            raise HTTPException(
                status_code=409,
                detail=(
                    "Body Repair plan changed "
                    "while generation was queued"
                ),
            ) from None

        linked_plan = await store.get_plan(
            scope,
            plan.plan_id,
        )
        return generate_result_model(
            plan=linked_plan,
            job=job,
        )

    return router


__all__ = [
    "BodyRepairCreateRequest",
    "BodyRepairGenerateRequest",
    "BodyRepairMaskRequest",
    "BodyRepairSequenceCancelRequest",
    "BodyRepairSequenceRequest",
    "BodyRepairSequenceResponse",
    "BodyRepairSequenceTargetRequest",
    "BodyRepairTargetRequest",
    "create_body_repair_router",
]
