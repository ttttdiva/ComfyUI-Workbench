"""非同期providerの永続化対象を厳密な実行identityで判定する。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

BFL_IMAGE_PAIR = ("bfl", "flux-3-image")
PREVIS_VIDEO_PAIRS = {
    "previs": ("fal", "minimax/h3-max-turbo/text-to-video"),
    "final": ("comfy", "byteplus/dreamina-seedance-2-0-260128"),
}
PREVIS_RESULT_RECOVERY_REASONS = frozenset({
    "previs_result_download_failed", "previs_result_ingest_failed",
})


def is_previs_provider_run(run: Any) -> bool:
    """プレビズ専用の確定済み provider/model と工程だけを受理する。"""
    request = getattr(run, "request_json", None)
    if not isinstance(request, Mapping) or request.get("purpose") != "video_previs":
        return False
    for name in ("purpose", "executor_kind", "provider_id", "model_id"):
        projected = getattr(run, name, None)
        if projected is not None and request.get(name) != projected:
            return False
    envelope = request.get("previs_video")
    if not isinstance(envelope, Mapping) or not isinstance(envelope.get("stage"), str):
        return False
    return (
        request.get("executor_kind") == "remote_video"
        and (request.get("provider_id"), request.get("model_id"))
        == PREVIS_VIDEO_PAIRS.get(envelope.get("stage"))
    )


def assert_previs_result_resumable(run: Any) -> None:
    """成功済み生成の取得失敗だけを復旧し、再生成と取消の解除を禁止する。"""
    from .domain import InvalidTransition, validate_previs_video_request

    if (not is_previs_provider_run(run)
            or getattr(run, "status", None) not in {"failed", "quarantined"}
            or getattr(run, "cancel_requested", False)
            or getattr(run, "provider_generation_state", None) != "succeeded"
            or getattr(run, "quarantine_reason", None) not in PREVIS_RESULT_RECOVERY_REASONS
            or getattr(run, "output_version_id", None) is not None):
        raise InvalidTransition("provider result recovery requires an uncancelled failed result download or ingest")
    task_id = getattr(run, "provider_generation_id", None)
    if not task_id:
        raise InvalidTransition("provider result recovery requires a persisted task ID")
    try:
        validate_previs_video_request(run.request_json)
        validated_provider_receipt(run, task_id, getattr(run, "provider_execution_receipt", None))
    except (TypeError, ValueError) as exc:
        raise InvalidTransition("provider result recovery requires a valid persisted receipt") from exc


def is_bfl_image_run(run: Any) -> bool:
    request = getattr(run, "request_json", None)
    request = request if isinstance(request, Mapping) else {}
    for name in ("executor_kind", "provider_id", "model_id"):
        stored, projected = request.get(name), getattr(run, name, None)
        if stored is not None and projected is not None and stored != projected:
            return False
    executor = request.get("executor_kind") or getattr(run, "executor_kind", None)
    provider = request.get("provider_id") or getattr(run, "provider_id", None)
    model = request.get("model_id") or getattr(run, "model_id", None)
    return executor == "remote_image" and (provider, model) == BFL_IMAGE_PAIR


def uses_provider_lifecycle(run: Any) -> bool:
    request = getattr(run, "request_json", None)
    request = request if isinstance(request, Mapping) else {}
    for name in ("executor_kind", "provider_id", "model_id"):
        stored, projected = request.get(name), getattr(run, name, None)
        if stored is not None and projected is not None and stored != projected:
            return False
    executor = request.get("executor_kind") or getattr(run, "executor_kind", None)
    return executor == "remote_video" or is_bfl_image_run(run)


def validated_provider_receipt(run: Any, task_id: str, receipt: Any) -> dict[str, Any] | None:
    """対応 provider の照会先だけを server-only receipt として保存する。"""

    if is_previs_provider_run(run):
        from .fal_previs_provider import ProviderQueueHandle

        allowed = {"provider_id", "model_id", "request_id", "status_url", "response_url", "cancel_url"}
        if (not isinstance(receipt, Mapping) or set(receipt) != allowed
                or any(not isinstance(value, str) for value in receipt.values())):
            raise ValueError("provider receipt fields are invalid")
        request = run.request_json
        if ((receipt["provider_id"], receipt["model_id"])
                != (request["provider_id"], request["model_id"])
                or receipt["request_id"] != task_id):
            raise ValueError("provider receipt identity mismatch")
        return ProviderQueueHandle(**dict(receipt)).durable_projection()
    if not is_bfl_image_run(run):
        if receipt is not None:
            raise ValueError("provider receipt is unsupported for this run")
        return None
    from .bfl_image_provider import BflImageSubmitReceipt

    parsed = BflImageSubmitReceipt.model_validate(receipt)
    if parsed.provider_generation_id != task_id:
        raise ValueError("provider receipt task ID mismatch")
    return parsed.model_dump(mode="json")
