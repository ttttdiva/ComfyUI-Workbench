"""通常の material 作成処理を呼ぶための限定された Agent 境界。

操作キーと scope は信頼済みの呼び出し側から渡す。モデルの引数に
権限や冪等性を選ばせない。
"""
from __future__ import annotations

import hashlib
from typing import Any, Literal, Mapping

from pydantic import BaseModel, ConfigDict, Field

from apps.api.variation_program_routes import (
    PromptComponentCreateRequest,
    _component_payload,
    _field,
    _require_write,
    _store_call,
)
from generation_studio.domain import ScopeContext
from generation_studio.prompt_job_scope import resolve_prompt_job_requester_scope


class CreateMaterialArguments(BaseModel):
    """ユーザーが新たに指示した内容だけで構成する作成引数。"""

    model_config = ConfigDict(extra="forbid")
    namespace_path: str
    component_kind: Literal["selectable", "fragment"] = "selectable"
    role_id: str | None = None
    label: str = Field(min_length=1, max_length=160, pattern=r"^[^\r\n]+$")
    template_source: str = Field(min_length=1, max_length=100_000)
    default_category: str = Field(min_length=1, max_length=80)


async def create_material(
    store: Any,
    scope: ScopeContext,
    arguments: Mapping[str, Any],
    *,
    idempotency_key: str,
) -> dict[str, Any]:
    """既存 store の冪等作成を利用し、識別情報のみを返す。"""
    _require_write(scope)
    if scope.project_id is None:
        raise ValueError("project scope is required")
    args = CreateMaterialArguments.model_validate(arguments)
    request = PromptComponentCreateRequest.model_validate(
        {**args.model_dump(), "idempotency_key": idempotency_key}
    )
    row = await _store_call(
        store, ("create_component", "create_prompt_component"), scope,
        _component_payload(request), idempotency_key=request.idempotency_key,
    )
    return {
        "component_id": _field(row, "component_id"),
        "revision_id": _field(row, "latest_revision_id"),
        "state": _field(row, "status"),
    }


def material_create_tool_schema() -> dict[str, object]:
    """モデルに公開するのは新規素材の内容だけ。"""
    return {
        "type": "function",
        "function": {
            "name": "create_material",
            "description": "Create a new reusable material preset from the user's instruction. Use only newly supplied content; do not copy existing canonical prompts.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "namespace_path": {"type": "string", "description": "New unique slash-separated lowercase ASCII path, using letters, digits, underscore, hyphen or dot; for example scenery/quiet_lake."},
                    "component_kind": {"type": "string", "enum": ["selectable", "fragment"], "description": "Use selectable for a preset; fragment only for a reusable fragment."},
                    "role_id": {"type": ["string", "null"], "description": "For a selectable preset use a lowercase ASCII role such as background; use null for a fragment."},
                    "label": {"type": "string", "minLength": 1, "maxLength": 160, "pattern": "^[^\\r\\n]+$"},
                    "template_source": {"type": "string", "minLength": 1, "maxLength": 100000},
                    "default_category": {"type": "string", "minLength": 1, "maxLength": 80},
                },
                "required": ["namespace_path", "component_kind", "role_id", "label", "template_source", "default_category"],
                "additionalProperties": False,
            },
        },
    }


async def dispatch_material_create(
    store: Any, worker_scope: ScopeContext, session_factory: Any,
    job_id: str, ordinal: int, arguments: Mapping[str, Any],
) -> dict[str, Any]:
    """保存済み作成者で認可し、ジョブ内の呼出順から冪等キーを作る。"""
    if not isinstance(job_id, str) or not job_id.strip():
        raise ValueError("job_id is required")
    if isinstance(ordinal, bool) or not isinstance(ordinal, int) or ordinal < 0:
        raise ValueError("tool call ordinal is invalid")
    args = CreateMaterialArguments.model_validate(arguments)
    scope = await resolve_prompt_job_requester_scope(
        job_id, worker_scope=worker_scope, session_factory=session_factory
    )
    digest = hashlib.sha256(job_id.encode("utf-8")).hexdigest()
    result = await create_material(
        store, scope, args.model_dump(), idempotency_key=f"agent-material:{digest}:{ordinal}"
    )
    return {**result, "label": args.label}
