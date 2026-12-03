"""既存Run/CASへBFLの非同期画像結果を一度だけ取り込む。"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from typing import Any

from generation_studio.domain import FencingError, ImageExecutionSelection
from generation_studio.image_catalog import normalize_bfl_image_settings
from generation_studio.image_postprocess import ImagePostprocessError, public_scalar_provenance
from generation_studio.generated_image_save import public_image_save_provenance
from generation_studio.image_semantics import ImageGenerationSemantics


async def run_bfl_image_task(worker: Any, lease: Any, run: Any, manifest: Any, provider: Any, request: Any = None) -> str:
    from generation_studio.bfl_image_provider import (
        BFL_IMAGE_OUTPUT_MAX_BYTES,
        BflImageProviderError,
        BflImageSubmitReceipt,
        build_bfl_image_payload,
    )

    lease_ref = [lease]
    try:
        snapshot = run.request_json
        semantics = ImageGenerationSemantics.model_validate(snapshot.get("image_semantics") or {})
        if semantics.model_dump(mode="json") != manifest.image_semantics.model_dump(mode="json"):
            raise ValueError("BFL manifest semantics mismatch")
        selection = snapshot.get("image_selection") or snapshot.get("semantic_image_selection")
        if selection is None or manifest.image_selection is None:
            raise ValueError("BFL immutable image selection is required")
        if ImageExecutionSelection.model_validate(selection) != manifest.image_selection:
            raise ValueError("BFL immutable image selection mismatch")
        if snapshot.get("accept_metered_generation") is not True or manifest.metered is not True:
            raise ValueError("BFL metered acknowledgement is required")
        pinned_settings = dict(manifest.image_selection.settings)
        normalized_settings = normalize_bfl_image_settings(pinned_settings, region_plan=semantics.region_plan)
        if normalized_settings != pinned_settings:
            raise ValueError("BFL settings must be fully pinned before execution")
        if request is not None and (
            request.aspect_ratio != normalized_settings["aspect_ratio"]
            or request.generation_settings != {key: value for key, value in normalized_settings.items() if key != "aspect_ratio"}
        ):
            raise ValueError("BFL provider controls differ from the immutable manifest")
        current = await worker._get(run.run_id)
        if current.cancel_requested:
            await worker._cancel(lease_ref[0])
            return run.run_id
        task_id = current.provider_generation_id
        if task_id is None:
            if current.provider_generation_state in {"submitting", "submit_uncertain"}:
                await worker._mark_provider_submit_uncertain(lease_ref[0])
                return run.run_id
            if request is None:
                raise ValueError("BFL initial request is missing")
            # bytes/region/settingsの純粋検証はPOST前markerより先に済ませる。
            build_bfl_image_payload(request)
            await worker._mark_provider_submitting(lease_ref[0])
            submitted = await worker._remote_video_call_with_lease(
                run.run_id, lease_ref, lambda: provider.submit(request), provider=provider,
            )
            if submitted is None:
                return run.run_id
            receipt = BflImageSubmitReceipt.model_validate(submitted)
            task_id = receipt.provider_generation_id
            await worker._provider_lifecycle_call(
                "bind_provider_generation", lease_ref[0], task_id,
                provider_execution_receipt=receipt.model_dump(mode="json"),
            )
        else:
            receipt = BflImageSubmitReceipt.model_validate(current.provider_execution_receipt)
            if receipt.provider_generation_id != task_id:
                raise ValueError("BFL persisted receipt mismatch")

        submitted_at = receipt.submitted_at_utc
        if datetime.now(UTC) >= submitted_at + timedelta(seconds=worker.config.max_poll_seconds):
            await worker._fail(lease_ref[0], "bfl_image_poll_deadline_exceeded", quarantine=True)
            return run.run_id
        observed = await worker._remote_video_call_with_lease(
            run.run_id, lease_ref, lambda: provider.poll(receipt),
            provider=provider, generation_id=task_id,
        )
        if observed is None:
            return run.run_id
        current = await worker._get(run.run_id)
        if current.cancel_requested:
            await worker._cancel(lease_ref[0])
            return run.run_id
        if observed.status == "pending":
            await worker._record_provider_observation(lease_ref[0], "processing", provider_generation_id=task_id)
            await worker._defer_provider_reconcile(
                lease_ref[0], datetime.now(UTC) + timedelta(seconds=1.5),
                provider_generation_id=task_id,
            )
            return run.run_id
        result = observed.result
        if observed.status != "ready" or result is None or result.provider_generation_id != task_id:
            raise ValueError("BFL result is invalid")
        if not result.mime_type.startswith("image/") or len(result.image_bytes) > min(worker.config.max_output_bytes, BFL_IMAGE_OUTPUT_MAX_BYTES):
            raise ValueError("BFL result exceeds image policy")
        await worker._record_provider_observation(lease_ref[0], "succeeded", provider_generation_id=task_id)
        if str(getattr(current.status, "value", current.status)) != "output_pending":
            await worker._mark_output_pending(lease_ref[0])
        result_dimensions = (
            (result.width, result.height)
            if isinstance(result.width, int)
            and not isinstance(result.width, bool)
            and isinstance(result.height, int)
            and not isinstance(result.height, bool)
            else None
        )
        lease_ref[0], postprocessed = await worker._postprocess_generated_image(
            run,
            lease_ref[0],
            result.image_bytes,
            result.mime_type,
            result_dimensions,
            {
                "actual_seed": result.actual_seed,
                "seed_provenance": "provider_reported" if result.actual_seed is not None else "unreported",
            },
            manifest=manifest,
        )
        if postprocessed is None:
            return run.run_id
        image_postprocess = worker._image_postprocess_provenance(postprocessed)
        settings = dict(manifest.image_selection.settings)
        semantic_bytes = json.dumps(semantics.model_dump(mode="json"), ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        safe_receipt = result.safe_metadata()
        asset_postprocess_provenance = {
            **public_scalar_provenance(postprocessed),
            **public_image_save_provenance(postprocessed),
        }
        provenance = {
            "source": "remote_image", "provider": "bfl", "model": "flux-3-image",
            "provider_generation_id": task_id,
            "requested_version": settings.get("version", "latest"),
            "grounding": "true" if settings.get("grounding", False) else "false",
            "resolution": settings.get("resolution", "1k"),
            "image_semantics_digest": hashlib.sha256(semantic_bytes).hexdigest(),
            "provider_receipt_digest": hashlib.sha256(json.dumps(safe_receipt, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        }
        cas = worker.storage.ingest(
            postprocessed.content, mime_type=postprocessed.mime_type, width=postprocessed.width, height=postprocessed.height,
            metadata={"source": "remote_image", "aspect_ratio": settings.get("aspect_ratio"), "metered": True, "provider_receipt": safe_receipt, **image_postprocess},
            provenance={**provenance, **asset_postprocess_provenance},
        )
        completed = await worker._ingest_output(lease_ref[0], manifest, {
            "asset_id": cas.asset_id, "workspace_id": worker.scope.workspace_id,
            "project_id": worker.scope.project_id, "checksum": cas.checksum,
            "mime_type": cas.mime_type, "byte_size": cas.byte_size,
            "width": cas.width, "height": cas.height, "storage_key": cas.storage_key,
            "state": cas.state.value, "source": "remote_image",
            "metadata": cas.metadata or {}, "provenance": cas.provenance or {},
            "output_provenance": image_postprocess,
        })
        await worker._reconcile_canvas_completed(run, completed)
        await worker._record_gallery_item_for_output(run, cas, completed)
        return run.run_id
    except FencingError:
        return run.run_id
    except ImagePostprocessError as exc:
        try:
            await worker._fail(getattr(exc, "lease", lease_ref[0]), exc.code, quarantine=True)
        except FencingError:
            pass
        return run.run_id
    except Exception as exc:  # noqa: BLE001 - 外部送信結果不明時もsafe codeで隔離する
        try:
            current = await worker._get(run.run_id)
            state = str(getattr(current.status, "value", current.status))
            if state in {"succeeded", "failed", "cancelled", "quarantined"}:
                return run.run_id
            if current.provider_generation_id is None and current.provider_generation_state == "submitting" and isinstance(exc, BflImageProviderError) and not exc.submission_uncertain:
                # 料金不足・認証拒否など、明確な不受理は実原因を保持する。
                await worker._fail(lease_ref[0], exc.code, quarantine=False)
            elif current.provider_generation_id is None and current.provider_generation_state == "submitting":
                # POSTの応答・永続化が不明な窓は、新しいrequestに置換しない。
                await worker._mark_provider_submit_uncertain(lease_ref[0])
            elif isinstance(exc, BflImageProviderError) and exc.retryable and current.provider_generation_id:
                await worker._defer_provider_reconcile(
                    lease_ref[0], datetime.now(UTC) + timedelta(seconds=5),
                    provider_generation_id=current.provider_generation_id,
                )
            else:
                code = exc.code if isinstance(exc, BflImageProviderError) else "bfl_image_execution_invalid"
                await worker._fail(lease_ref[0], code, quarantine=True)
        except FencingError:
            pass
        return run.run_id
