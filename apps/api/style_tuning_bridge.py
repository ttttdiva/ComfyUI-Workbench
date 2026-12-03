"""画風探索を既存catalog/semantic prepare/Run/CASへ接続する。"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from generation_studio.style_tuning import StyleTuningError
from generation_studio.variation_style import (
    assert_seed_supported,
    execution_fingerprint,
    set_image_seed,
    synchronize_prompt,
)

from apps.api.image_generation_contracts import ImageGenerationSemanticRequest


def mapping(value: Any) -> dict[str, Any]:
    return value.model_dump(mode="json") if hasattr(value, "model_dump") else dict(value)


class WorkbenchTuningBridge:
    def __init__(
        self, *, prepare: Any, enqueue: Any, lookup: Any, selection: Any, project_job: Any
    ):
        self.prepare_callback = prepare
        self.enqueue_callback = enqueue
        self.lookup_callback = lookup
        self.selection_callback = selection
        self.project_callback = project_job

    async def selection(self, selection_id: str) -> dict[str, Any]:
        selection = mapping(await self.selection_callback(selection_id))
        if (
            selection.get("provider_id") != "novelai"
            and selection.get("provider_family") != "novelai"
        ):
            raise StyleTuningError(
                "tuning_model", "画風探索にはNovelAIのImage Modelを選択してください。"
            )
        return selection

    async def prepare(
        self, scope: Any, semantic: dict[str, Any], seed: int, consent: bool
    ) -> dict[str, Any]:
        request = deepcopy(semantic)
        request["seed"] = seed
        request["accept_metered_generation"] = consent
        request.setdefault("generation_settings", {}).pop("seed", None)
        prepared = dict(
            await self.prepare_callback(
                ImageGenerationSemanticRequest.model_validate(request),
                scope,
                allow_empty_prompt=False,
            )
        )
        if (
            prepared.get("provider_id") != "novelai"
            or prepared.get("executor_kind") != "remote_image"
        ):
            raise StyleTuningError("tuning_model", "画風探索の実行先はNovelAIに固定してください。")
        assert_seed_supported(prepared, seed)
        return set_image_seed(prepared, seed)

    @staticmethod
    def fingerprint(prepared: dict[str, Any]) -> str:
        return execution_fingerprint(set_image_seed(prepared, 0))

    @staticmethod
    def compose(prepared: dict[str, Any], tags: str) -> dict[str, Any]:
        prompt = ", ".join(value for value in (prepared["prompt"].strip(), tags) if value)
        # prompt最大長/安全性は通常入力と同じ契約で再検証する。
        ImageGenerationSemanticRequest(prompt=prompt)
        return synchronize_prompt(prepared, prompt, prepared.get("negative_prompt", ""))

    @staticmethod
    def compose_negative(prepared: dict[str, Any], negative: str) -> dict[str, Any]:
        # 重みの意味を新しく解釈せず、通常NAI入力の安全性と実行設定同期を共有する。
        ImageGenerationSemanticRequest(negative_prompt=negative)
        return synchronize_prompt(prepared, prepared["prompt"], negative)

    async def lookup(self, scope: Any, *, run_id: str | None, key: str) -> Any | None:
        return await self.lookup_callback(
            scope, run_id=run_id, idempotency_key=None if run_id else key
        )

    async def enqueue(self, scope: Any, prepared: dict[str, Any], key: str) -> Any:
        return await self.enqueue_callback(prepared, idempotency_key=key, current_scope=scope)

    def project(self, job: Any) -> dict[str, Any]:
        return mapping(self.project_callback(job))
