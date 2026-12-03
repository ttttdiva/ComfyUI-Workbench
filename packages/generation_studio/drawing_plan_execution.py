"""保存済み drawing_plan.v1 の指定ページを既存 Sequence/Run 画像生成境界へ接続する。

``DrawingPlanService.get_drawing_plan`` の公開契約だけを使い、保存層の
``source_document`` / ``current`` / ``versions`` の内部構造へ直接触らない。
計画の検証は ``drawing_plan.validate_drawing_plan``、ページの描画は
``drawing_plan_rendering``、画像モデルの選択は既存
``resolve_image_selection``、Run の構築は正式な
``build_scene_run_request``（``image_semantics`` は正式な引数で渡す。
client の ``generation_settings`` へ注入する抜け道は使わない）に任せる。

- 入力の Sequence revision・計画 revision/SHA・source snapshot・選択した
  画像モデル・対象ページ ID を pin する。確認済み計画だけを対象にし、
  「計画だけ」を作る処理から生成しない。
- 安定した操作キーで既存 Run を照会・再利用する。同じキーで内容が異なる
  再要求は競合として扱う。指定ページの再生成は新候補を作り、既存の採用
  OutputVersion・既存 Run を保持する。
- 外部送信の結果が不明な場合は独立した状態を返し、無条件で再送しない。
  既存の照会（run_lookup）で受領を確認できた場合だけ、その受領を返す。
  結果不明になった操作キーは、このプロセス内では再送を止める。
  再送の耐久的な抑止は正式 RunStore の冪等な create_run が担うため、
  ``run_queue_hook`` には外部送信を直接行う汎用 hook ではなく、正式な
  Run 境界（同一キー・同一内容なら既存 Run を返す冪等なキュー）を渡す
  契約とする。
- 正式 queue 後の get→discovery 投影で sequence_revision が進むと、
  同一要求の再実行が _load_pins の revision 検査で衝突する。この場合は
  呼出し側の pin が過去版のときだけ、正式 RunStore の受領で同一性
  （scope・計画 SHA・ページ・モデル・seed）を検証した冪等回復を試み、
  全対象の受領が一致すれば初回受領を reused として返す。受領が無い・
  内容が違う・検証できない場合は再送せず SequenceConflict を返す。
  未来版の pin・ユーザー編集・モデル変更・ページ変更は拒否する。
- 受領の同一性判定は Sequence と同じ契約を使う。RunStore の
  ``request_digest`` は transport pin を含む保存 payload の digest で、
  SceneRunRequest の digest とは一致しない。保存済み ``request_json``
  から SceneRunRequest を復元し、``_scene_request_digest`` の意味上の
  digest 同士で比較する。
- 新しい漫画計画の初回実行は、改訂指示 2-C のとおり脚本確認を標準と
  する。検証警告の確認とは別に、対象ページ・枚数・生成先・入力版を
  pin した明示承認（``confirm=True``）がなければ実行しない。既存 73 の
  短文一括経路には影響しない。
- 計画→生成の対応付けは、別台帳や第二の queue を作らず既存境界で
  成立させる。計画は Sequence の provenance に版・SHA で pin され、
  ページは Sequence の item（86 引継ぎが作る ``sqi_<page_id>``）に
  対応付け、Run の ``scene_id`` をその item_id に一致させる。Run は
  正式 RunStore が操作キーで冪等に持ち、OutputVersion は Run の出力
  として返る。実行結果は page_id・item_id・run_id・output_version_ids
  を返すため、86 は採用 ID を受け取れる。再読込時の対応は run_lookup
  （正式 reconcile）で復元する。item.runs の Canvas 投影は Sequence
  自身の生成フローの所有であり、この境界は書き換えない（作成済みの
  採用版を保護する）。
- 対応する Sequence item が無いページは、prepare/execute とも queue 前
  に全体を明示拒否する（code=sequence_item_not_connected、queue 0）。
  ページ item を1つも持たない単独 Sequence も例外としない。今回の
  DrawingPlanExecution は新機能で、既存 73 の短文→6枚の
  StoryboardAutomation とは別の経路であり、旧合成 fixture が generic
  な item を使っていたことを製品互換要件へ昇格させない。対応 item が
  無い場合は正式 Sequence 更新で対応 item を耐久作成してから実行する。
  73 単独の新 UI には実行前に正式 item を作る接続を別途合わせる。
- 実外部 LLM・課金画像生成はこのモジュールでは行わない。課金同意は既存
  境界（prepare enricher / selection の requires_metered_confirmation）で
  確認する。新しい確認手順を既存 73 の短文→本文→6枚へ強制しない。
"""

from __future__ import annotations

import hashlib
import inspect
import re
import weakref
from collections.abc import Callable, Mapping
from typing import Any

from generation_studio.drawing_plan import (
    DrawingPlanError,
    drawing_plan_sha256,
    validate_drawing_plan,
)
from generation_studio.drawing_plan_rendering import (
    render_drawing_plan_page,
    render_drawing_plan_panel,
)
from generation_studio.scenario import (
    ModelUnavailableError,
    SceneRunRequest,
    build_scene_run_request,
    resolve_image_selection,
)
from generation_studio.sequence import (
    SequenceConflict,
    SequenceNotFound,
    _scene_request_digest,
)

_UNKNOWN_STATUSES = {"unknown", "uncertain", "undetermined", "timeout", "send_unknown"}
_KEY_SAFE_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")


class DrawingPlanExecutionError(ValueError):
    """作画計画の実行準備・接続の失敗。呼び出し元へ本文を含めず返す。"""

    def __init__(
        self,
        message: str,
        *,
        code: str = "drawing_plan_execution_error",
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.details = dict(details or {})


async def _maybe(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


def _sequence_revision_conflict() -> SequenceConflict:
    """_load_pins と同じ code の sequence revision 衝突を作る。"""

    conflict = SequenceConflict("sequence changed; reload before executing")
    conflict.code = "sequence_revision_conflict"
    return conflict


def _sanitize_key_part(value: str) -> str:
    if _KEY_SAFE_RE.fullmatch(value):
        return value
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def _bounded_operation_key(base: str, plan_sha256: str) -> str:
    if len(base) <= 200:
        return base
    digest = hashlib.sha256(base.encode("utf-8")).hexdigest()[:16]
    return f"drawing-plan-{plan_sha256[:12]}-{digest}"


def drawing_plan_operation_key(sequence_id: str, plan_sha256: str, target_id: str) -> str:
    """Sequence・計画 SHA・対象 ID から安定した操作キーを作る。

    同じ計画を別 Sequence へ取り込んでもキーが衝突しないよう Sequence ID
    を名前空間に入れる。RunStore の 256 文字制限内。
    """

    base = (
        f"drawing-plan-{_sanitize_key_part(sequence_id)}"
        f"-{plan_sha256[:12]}-{_sanitize_key_part(target_id)}"
    )
    return _bounded_operation_key(base, plan_sha256)


def _user_operation_key(
    user_key: str, sequence_id: str, plan_sha256: str, target_id: str
) -> str:
    """呼出し側の操作キーへ、Sequence・計画版・対象 ID を対応付ける。

    既存 Sequence の ``sequence-{user}-{item}`` と同じく、呼出しキーを
    そのまま全ページで共有せず、対象ごとに別のキーを作る。同じ計画を
    別 Sequence へ取り込んだ場合にも衝突しないよう Sequence ID も
    名前空間に入れる。
    """

    base = (
        f"drawing-plan-{_sanitize_key_part(user_key)}"
        f"-{_sanitize_key_part(sequence_id)}"
        f"-{plan_sha256[:12]}-{_sanitize_key_part(target_id)}"
    )
    return _bounded_operation_key(base, plan_sha256)


def _receipt_matches(receipt: Mapping[str, Any], request: SceneRunRequest) -> bool | None:
    """受領が同一内容か判定する。判定材料がなければ None を返す。

    Sequence の reconcile と同じ契約を使う。正式 RunStore の受領は
    保存済み ``request_json`` を持ち、その ``request_digest`` は transport
    pin を含む保存 payload の digest で SceneRunRequest の digest とは
    一致しない。request_json から SceneRunRequest を復元し、意味上の
    digest（``_scene_request_digest``）同士で比較する。
    """

    raw_request = receipt.get("request_json")
    if isinstance(raw_request, Mapping):
        allowed = (set(SceneRunRequest.model_fields) - {"workflow_definition_id", "workflow_version_id"}) | {
            "selection"
        }
        payload = {key: value for key, value in raw_request.items() if key in allowed}
        payload["run_id"] = str(receipt.get("run_id") or payload.get("run_id") or "")
        try:
            stored = SceneRunRequest.model_validate(payload)
        except (TypeError, ValueError):
            return None
        return _scene_request_digest(stored) == _scene_request_digest(request)
    stored_digest = receipt.get("request_digest")
    if isinstance(stored_digest, str) and stored_digest:
        return stored_digest == _scene_request_digest(request)
    return None


# 結果不明になった送信の再送抑止（プロセス内）。耐久的な抑止は正式
# RunStore の冪等な create_run が担い、この registry は汎用 hook 境界で
# 同一プロセスの再呼出しが無条件再送にならないための補助である。
_unknown_sends: weakref.WeakKeyDictionary[Any, dict[str, set[str]]] = weakref.WeakKeyDictionary()
_unknown_sends_fallback: dict[int, dict[str, set[str]]] = {}


def _unknown_registry(plan_service: Any) -> dict[str, set[str]]:
    try:
        registry = _unknown_sends.get(plan_service)
        if registry is None:
            registry = {}
            _unknown_sends[plan_service] = registry
        return registry
    except TypeError:
        return _unknown_sends_fallback.setdefault(id(plan_service), {})


def _provider_adapter(provider_id: str | None) -> str:
    provider = str(provider_id or "").casefold()
    if provider == "novelai" or provider.startswith("nai"):
        return "novelai"
    return "generic"


class DrawingPlanExecutionService:
    """保存済み作画計画の指定ページを既存 Run 境界へ渡す。"""

    def __init__(
        self,
        plan_service: Any,
        *,
        selection_resolver: Any = None,
        selection_resolver_async: Any = None,
        run_queue_hook: Callable[[SceneRunRequest], Any] | None = None,
        run_lookup: Callable[[str], Any] | None = None,
        prepare: Callable[[SceneRunRequest, Any], Any] | None = None,
        scope: Any = None,
    ) -> None:
        self.plan_service = plan_service
        self.selection_resolver = selection_resolver
        self.selection_resolver_async = selection_resolver_async
        self.run_queue_hook = run_queue_hook
        self.run_lookup = run_lookup
        self.prepare = prepare
        self.scope = scope

    async def _load_pins(
        self,
        sequence_id: str,
        *,
        expected_sequence_revision: int | None,
        image_model_selection_id: str | None,
    ) -> dict[str, Any]:
        saved = await _maybe(self.plan_service.get_drawing_plan(sequence_id))
        if saved is None:
            raise DrawingPlanExecutionError(
                "作画計画が保存されていません",
                code="drawing_plan_missing",
                details={"sequence_id": sequence_id},
            )
        sequence_revision = saved.get("sequence_revision")
        if expected_sequence_revision is not None and expected_sequence_revision != sequence_revision:
            conflict = SequenceConflict("sequence changed; reload before executing")
            conflict.code = "sequence_revision_conflict"
            raise conflict
        plan = saved.get("plan") or {}
        stored_sha = saved.get("plan_sha256")
        if isinstance(stored_sha, str) and stored_sha and stored_sha != drawing_plan_sha256(plan):
            raise DrawingPlanExecutionError(
                "保存済みの作画計画の SHA が一致しません",
                code="drawing_plan_sha_mismatch",
            )
        sequence = None
        sequence_service = getattr(self.plan_service, "sequence_service", None)
        if sequence_service is not None:
            sequence = await _maybe(sequence_service.get(sequence_id))
        if sequence is None:
            raise SequenceNotFound(f"sequence not found: {sequence_id}")
        resolved_selection_id = image_model_selection_id
        if resolved_selection_id is None:
            resolved_selection_id = getattr(sequence, "image_model_selection_id", None)
        if not resolved_selection_id:
            raise DrawingPlanExecutionError(
                "画像モデルを選択してください。",
                code="image_model_selection_missing",
            )
        # 86 引継ぎが作る Sequence item（item_id = sqi_<page_id>）への対応。
        # 一致する item があるページだけ Run の scene_id を item_id に揃える。
        # 対応する item が無いページは prepare/execute とも queue 前に未接続
        # として全体を止める。ページ item を持たない単独 Sequence も例外と
        # しない（B追補 1794018724 の設計判断。旧合成 fixture の generic な
        # item を製品互換要件へ昇格させない）。
        item_id_by_page: dict[str, str] = {}
        for item in getattr(sequence, "items", None) or []:
            item_id = str(getattr(item, "item_id", "") or "")
            if item_id.startswith("sqi_") and len(item_id) > 4:
                item_id_by_page.setdefault(item_id[4:], item_id)
        return {
            "saved": saved,
            "plan": plan,
            "sequence": sequence,
            "sequence_revision": sequence_revision,
            "plan_revision": saved.get("plan_revision"),
            "plan_sha256": saved.get("plan_sha256"),
            "source_snapshot_sha256": saved.get("source_snapshot_sha256"),
            "image_model_selection_id": str(resolved_selection_id),
            "item_id_by_page": item_id_by_page,
        }

    async def _resolve_selection(self, selection_id: str) -> Any:
        """同期／非同期の live catalog から選択を解決する（Sequence と同じ契約）。"""

        try:
            if self.selection_resolver_async is not None:
                resolved = self.selection_resolver_async(selection_id)
                resolved = await _maybe(resolved)
                return resolve_image_selection(selection_id, resolved_selection=resolved)
            return resolve_image_selection(selection_id, resolver=self.selection_resolver)
        except ModelUnavailableError as exc:
            raise DrawingPlanExecutionError(
                str(exc) or "選択した画像モデルは利用できません。",
                code="model_unavailable",
                details={"image_model_selection_id": selection_id},
            ) from exc
        except Exception as exc:  # catalog の issue を保って変換する
            issue = getattr(exc, "issue", None)
            if issue is None:
                raise
            message = str(
                getattr(issue, "message", "")
                or (issue.get("message") if isinstance(issue, Mapping) else "")
                or str(exc)
                or "選択した画像モデルは利用できません。"
            )
            raise DrawingPlanExecutionError(
                message,
                code="model_unavailable",
                details={"image_model_selection_id": selection_id},
            ) from exc

    async def _prepare_request(
        self,
        request: SceneRunRequest,
    ) -> dict[str, Any] | None:
        if self.prepare is None:
            return None
        try:
            enriched = self.prepare(request, self.scope)
            enriched = await _maybe(enriched)
        except Exception as exc:  # 事前検査境界の失敗は実行失敗として扱う
            raise DrawingPlanExecutionError(
                f"事前検査に失敗しました: {exc}",
                code="prepare_failed",
            ) from exc
        if not isinstance(enriched, Mapping):
            raise DrawingPlanExecutionError("事前検査の結果が不正です", code="prepare_failed")
        return {key: value for key, value in enriched.items() if value is not None}

    def _render_targets(
        self,
        pins: Mapping[str, Any],
        selection: Any,
        *,
        page_ids: list[str] | None,
        adapter: str | None,
        material_resolver: Callable[[str, Any], bool | None] | None,
    ) -> list[dict[str, Any]]:
        plan = pins["plan"]
        render_method = plan.get("render_method")
        pages = plan.get("pages") or []
        if not isinstance(pages, list):
            raise DrawingPlanExecutionError("作画計画に pages がありません", code="drawing_plan_invalid")
        ordered_pages = [page for page in pages if isinstance(page, Mapping)]
        ordered_pages.sort(key=lambda page: page.get("ordinal") if isinstance(page.get("ordinal"), int) else 0)
        if page_ids is not None:
            wanted = set(page_ids)
            ordered_pages = [page for page in ordered_pages if str(page.get("id")) in wanted]
            missing = wanted - {str(page.get("id")) for page in ordered_pages}
            if missing:
                raise DrawingPlanExecutionError(
                    f"指定されたページが見つかりません: {', '.join(sorted(missing))}",
                    code="page_not_found",
                    details={"page_ids": sorted(missing)},
                )
        item_id_by_page = pins.get("item_id_by_page") or {}
        capabilities = getattr(selection, "structured_capabilities", None)
        resolved_adapter = adapter or _provider_adapter(getattr(selection, "provider_id", None))
        targets: list[dict[str, Any]] = []
        for page in ordered_pages:
            page_id = str(page.get("id") or "")
            item_id = item_id_by_page.get(page_id)
            if render_method == "individual_panels":
                panels = page.get("panels") or []
                panels = [panel for panel in panels if isinstance(panel, Mapping)]
                panels.sort(
                    key=lambda panel: panel.get("reading_order")
                    if isinstance(panel.get("reading_order"), int)
                    else 0
                )
                for panel in panels:
                    rendered = render_drawing_plan_panel(
                        plan,
                        page_id,
                        str(panel.get("id") or ""),
                        adapter=resolved_adapter,
                        capabilities=capabilities,
                        material_resolver=material_resolver,
                    )
                    targets.append(
                        {"page": page, "panel": panel, "rendered": rendered, "item_id": item_id}
                    )
            else:
                rendered = render_drawing_plan_page(
                    plan,
                    page_id,
                    adapter=resolved_adapter,
                    capabilities=capabilities,
                    material_resolver=material_resolver,
                )
                targets.append(
                    {"page": page, "panel": None, "rendered": rendered, "item_id": item_id}
                )
        return targets

    def _build_request(
        self,
        pins: Mapping[str, Any],
        selection: Any,
        target: Mapping[str, Any],
        *,
        regenerate: bool,
        operation_idempotency_key: str | None,
        seed: int | None,
        previous_run_id: str | None,
    ) -> tuple[SceneRunRequest, str, str]:
        rendered = target["rendered"]
        plan_sha = str(pins["plan_sha256"] or "")
        sequence = pins["sequence"]
        sequence_id = str(getattr(sequence, "id", "") or "")
        base_key = drawing_plan_operation_key(sequence_id, plan_sha, rendered.target_id)
        if operation_idempotency_key:
            key = _user_operation_key(
                operation_idempotency_key, sequence_id, plan_sha, rendered.target_id
            )
        else:
            key = base_key
        request = build_scene_run_request(
            scenario_id=sequence.scenario_id or sequence.id,
            scene_id=str(target.get("item_id") or rendered.target_id),
            scene=rendered.scene,
            image_model_selection_id=str(pins["image_model_selection_id"]),
            resolved_selection=selection,
            image_semantics=rendered.semantics,
            seed=seed,
            regeneration_of_run_id=previous_run_id if regenerate else None,
            idempotency_key=key,
        )
        digest = _scene_request_digest(request)
        if regenerate and not operation_idempotency_key:
            regen_key = f"{base_key}-regen-{digest[:12]}"
            request = request.model_copy(update={"idempotency_key": regen_key})
            key = regen_key
        return request, key, digest

    async def _lookup_receipt(self, key: str) -> Mapping[str, Any] | None:
        if self.run_lookup is None:
            return None
        found = await _maybe(self.run_lookup(key))
        if found is None:
            return None
        if not isinstance(found, Mapping):
            return None
        return found

    def _page_result(
        self,
        target: Mapping[str, Any],
        *,
        status: str,
        request: SceneRunRequest | None = None,
        key: str | None = None,
        digest: str | None = None,
        run_id: str | None = None,
        reused: bool = False,
        reconciled: bool = False,
        regeneration_of_run_id: str | None = None,
        output_version_ids: list[str] | None = None,
        prepared: dict[str, Any] | None = None,
        queue_calls: int = 0,
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        rendered = target["rendered"]
        result: dict[str, Any] = {
            "page_id": rendered.page_id,
            "target_id": rendered.target_id,
            "item_id": target.get("item_id"),
            "target_kind": rendered.target_kind,
            "status": status,
            "needs_confirmation": [dict(item) for item in rendered.needs_confirmation],
            "unsupported": [dict(item) for item in rendered.unsupported],
            "silent": rendered.silent,
            "correspondences": [dict(item) for item in rendered.correspondences],
        }
        if request is not None:
            result["request_digest"] = digest
            result["idempotency_key"] = key
            result["regeneration_of_run_id"] = regeneration_of_run_id
            result["provider_id"] = request.provider_id
            result["provider_model_id"] = request.provider_model_id
            result["scene_prompt"] = request.prompt
            result["character_prompt_count"] = len(request.image_semantics.characters)
        if run_id is not None:
            result["run_id"] = run_id
        if reused:
            result["reused"] = True
        if reconciled:
            result["reconciled"] = True
        if output_version_ids:
            result["output_version_ids"] = list(output_version_ids)
        if prepared is not None:
            result["prepared"] = prepared
        if queue_calls:
            result["queue_calls"] = queue_calls
        if extra:
            result.update(dict(extra))
        return result

    @staticmethod
    def _overall_status(page_statuses: list[str]) -> str:
        queued = {"queued", "succeeded", "reused"}
        if page_statuses and all(status in queued for status in page_statuses):
            return "done"
        if any(status in queued for status in page_statuses):
            return "partial"
        if any(status == "unknown" for status in page_statuses):
            return "unknown"
        if any(status == "needs_confirmation" for status in page_statuses):
            return "needs_confirmation"
        if any(status == "conflict" for status in page_statuses):
            return "conflict"
        if any(status == "unsupported" for status in page_statuses):
            return "unsupported"
        return "failed"

    @staticmethod
    def _reject_unconnected_targets(
        pins: Mapping[str, Any], targets: list[dict[str, Any]]
    ) -> None:
        """対応する Sequence item が無い対象ページがあれば全体を拒否する。

        prepare/execute 共通の対応検証。ページ item を1つも持たない単独
        Sequence も例外としない（B追補 1794018724）。未接続のページが
        1つでもあれば queue 前に全体を止め、黙って一部だけ進めない。
        """
        unconnected_page_ids = sorted(
            {
                str(target["page"].get("id") or "")
                for target in targets
                if target.get("item_id") is None
            }
        )
        if not unconnected_page_ids:
            return
        raise DrawingPlanExecutionError(
            "Sequence の項目に対応しないページがあるため実行を停止しました"
            "（対応する項目 sqi_<page_id> が必要です）: "
            + ", ".join(unconnected_page_ids),
            code="sequence_item_not_connected",
            details={
                "page_ids": unconnected_page_ids,
                "connected_item_ids": sorted(
                    str(item_id)
                    for item_id in (pins.get("item_id_by_page") or {}).values()
                ),
            },
        )

    async def prepare_execution(        self,
        sequence_id: str,
        *,
        page_ids: list[str] | None = None,
        image_model_selection_id: str | None = None,
        adapter: str | None = None,
        confirm: bool = False,
        accept_metered_generation: bool = False,
        material_resolver: Callable[[str, Any], bool | None] | None = None,
        expected_sequence_revision: int | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Run を作らず、指定ページの生成準備（描画・事前検査）だけを行う。"""

        pins = await self._load_pins(
            sequence_id,
            expected_sequence_revision=expected_sequence_revision,
            image_model_selection_id=image_model_selection_id,
        )
        plan = pins["plan"]
        validation = validate_drawing_plan(plan, material_resolver=material_resolver)
        if not validation["valid"]:
            raise DrawingPlanError(
                "作画計画の検証に失敗しました",
                errors=validation["errors"],
                needs_confirmation=validation["needs_confirmation"],
            )
        selection = await self._resolve_selection(str(pins["image_model_selection_id"]))
        if bool(getattr(selection, "requires_metered_confirmation", False)) and not accept_metered_generation:
            return {
                "sequence_id": sequence_id,
                "sequence_revision": pins["sequence_revision"],
                "plan_revision": pins["plan_revision"],
                "plan_sha256": pins["plan_sha256"],
                "source_snapshot_sha256": pins["source_snapshot_sha256"],
                "image_model_selection_id": str(pins["image_model_selection_id"]),
                "provider_id": getattr(selection, "provider_id", None),
                "provider_model_id": getattr(selection, "provider_model_id", None),
                "status": "needs_confirmation",
                "needs_confirmation": [
                    {
                        "code": "metered_generation_confirmation_required",
                        "message": "課金生成の同意が必要です",
                    }
                ],
                "pages": [],
            }
        needs_confirmation = list(validation["needs_confirmation"])
        if not confirm and needs_confirmation:
            # 計画全体の要確認がある場合は、対象ページの描画へ進まない。
            return {
                "sequence_id": sequence_id,
                "sequence_revision": pins["sequence_revision"],
                "plan_revision": pins["plan_revision"],
                "plan_sha256": pins["plan_sha256"],
                "source_snapshot_sha256": pins["source_snapshot_sha256"],
                "image_model_selection_id": str(pins["image_model_selection_id"]),
                "provider_id": getattr(selection, "provider_id", None),
                "provider_model_id": getattr(selection, "provider_model_id", None),
                "status": "needs_confirmation",
                "needs_confirmation": needs_confirmation,
                "pages": [],
            }
        targets = self._render_targets(
            pins,
            selection,
            page_ids=page_ids,
            adapter=adapter,
            material_resolver=material_resolver,
        )
        self._reject_unconnected_targets(pins, targets)
        pages: list[dict[str, Any]] = []
        for target in targets:
            rendered = target["rendered"]
            if rendered.unsupported:
                pages.append(self._page_result(target, status="unsupported"))
                continue
            if rendered.needs_confirmation and not confirm:
                pages.append(self._page_result(target, status="needs_confirmation"))
                continue
            request, key, digest = self._build_request(
                pins,
                selection,
                target,
                regenerate=False,
                operation_idempotency_key=None,
                seed=seed,
                previous_run_id=None,
            )
            prepared = None
            try:
                prepared = await self._prepare_request(request)
            except DrawingPlanExecutionError as exc:
                pages.append(
                    self._page_result(
                        target,
                        status="failed",
                        request=request,
                        key=key,
                        digest=digest,
                        extra={"error": {"code": exc.code, "message": str(exc)}},
                    )
                )
                continue
            pages.append(
                self._page_result(
                    target,
                    status="prepared",
                    request=request,
                    key=key,
                    digest=digest,
                    prepared=prepared,
                )
            )
        if not pages or all(item["status"] == "prepared" for item in pages):
            status = "prepared"
        else:
            status = self._overall_status([item["status"] for item in pages])
        return {
            "sequence_id": sequence_id,
            "sequence_revision": pins["sequence_revision"],
            "plan_revision": pins["plan_revision"],
            "plan_sha256": pins["plan_sha256"],
            "source_snapshot_sha256": pins["source_snapshot_sha256"],
            "image_model_selection_id": str(pins["image_model_selection_id"]),
            "provider_id": getattr(selection, "provider_id", None),
            "provider_model_id": getattr(selection, "provider_model_id", None),
            "status": status,
            "needs_confirmation": needs_confirmation,
            "pages": pages,
        }

    async def execute(
        self,
        sequence_id: str,
        *,
        page_ids: list[str] | None = None,
        image_model_selection_id: str | None = None,
        adapter: str | None = None,
        confirm: bool = False,
        regenerate: bool = False,
        operation_idempotency_key: str | None = None,
        accept_metered_generation: bool = False,
        material_resolver: Callable[[str, Any], bool | None] | None = None,
        expected_sequence_revision: int | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """保存済み計画の指定ページを既存 Run 境界へ渡す。"""

        if self.run_queue_hook is None:
            raise DrawingPlanExecutionError(
                "Run のキューが設定されていません",
                code="run_queue_not_configured",
            )
        revision_conflicted = False
        try:
            pins = await self._load_pins(
                sequence_id,
                expected_sequence_revision=expected_sequence_revision,
                image_model_selection_id=image_model_selection_id,
            )
        except SequenceConflict:
            # 正式 queue 後の get→discovery 投影で sequence_revision が進み、
            # 同一要求の再実行が衝突する場合がある。呼出し側の pin が未来版
            # なら即座に拒否し、過去版のときだけ正式 RunStore の受領で同一性
            # を検証した冪等回復を試みる。受領の有無・一致は対象ごとの照会で
            # 確認し、再送はしない。
            if expected_sequence_revision is None:
                raise
            saved_now = await _maybe(self.plan_service.get_drawing_plan(sequence_id))
            current_revision = (
                saved_now.get("sequence_revision") if isinstance(saved_now, Mapping) else None
            )
            if not isinstance(current_revision, int) or expected_sequence_revision >= current_revision:
                raise
            revision_conflicted = True
            pins = await self._load_pins(
                sequence_id,
                expected_sequence_revision=None,
                image_model_selection_id=image_model_selection_id,
            )
        plan = pins["plan"]
        validation = validate_drawing_plan(plan, material_resolver=material_resolver)
        if not validation["valid"]:
            raise DrawingPlanError(
                "作画計画の検証に失敗しました",
                errors=validation["errors"],
                needs_confirmation=validation["needs_confirmation"],
            )
        selection = await self._resolve_selection(str(pins["image_model_selection_id"]))
        if bool(getattr(selection, "requires_metered_confirmation", False)) and not accept_metered_generation:
            return {
                "sequence_id": sequence_id,
                "sequence_revision": pins["sequence_revision"],
                "plan_revision": pins["plan_revision"],
                "plan_sha256": pins["plan_sha256"],
                "source_snapshot_sha256": pins["source_snapshot_sha256"],
                "image_model_selection_id": str(pins["image_model_selection_id"]),
                "provider_id": getattr(selection, "provider_id", None),
                "provider_model_id": getattr(selection, "provider_model_id", None),
                "status": "needs_confirmation",
                "needs_confirmation": [
                    {
                        "code": "metered_generation_confirmation_required",
                        "message": "課金生成の同意が必要です",
                    }
                ],
                "pages": [],
            }
        needs_confirmation = list(validation["needs_confirmation"])
        if not confirm and str(plan.get("mode") or "") == "manga":
            # 改訂指示 2-C: 新しい漫画計画の初回実行は脚本確認を標準とする。
            # 検証警告の確認とは別に、対象・枚数・生成先・入力版を pin した
            # 明示承認がなければ Run を作らない。
            planned_pages = [page for page in plan.get("pages") or [] if isinstance(page, Mapping)]
            if page_ids is not None:
                wanted_pages = set(page_ids)
                planned_pages = [page for page in planned_pages if str(page.get("id")) in wanted_pages]
            needs_confirmation.append(
                {
                    "code": "initial_plan_review_required",
                    "message": (
                        "新しい漫画計画の初回実行には、対象ページ・枚数・生成先・"
                        "入力版を確認した明示承認が必要です"
                    ),
                    "page_ids": [str(page.get("id") or "") for page in planned_pages],
                    "page_count": len(planned_pages),
                }
            )
        if not confirm and needs_confirmation:
            return {
                "sequence_id": sequence_id,
                "sequence_revision": pins["sequence_revision"],
                "plan_revision": pins["plan_revision"],
                "plan_sha256": pins["plan_sha256"],
                "source_snapshot_sha256": pins["source_snapshot_sha256"],
                "image_model_selection_id": str(pins["image_model_selection_id"]),
                "provider_id": getattr(selection, "provider_id", None),
                "provider_model_id": getattr(selection, "provider_model_id", None),
                "status": "needs_confirmation",
                "needs_confirmation": needs_confirmation,
                "pages": [],
            }
        targets = self._render_targets(
            pins,
            selection,
            page_ids=page_ids,
            adapter=adapter,
            material_resolver=material_resolver,
        )
        pages: list[dict[str, Any]] = []
        self._reject_unconnected_targets(pins, targets)
        for target in targets:
            rendered = target["rendered"]
            if rendered.unsupported:
                pages.append(self._page_result(target, status="unsupported"))
                continue
            if rendered.needs_confirmation and not confirm:
                pages.append(self._page_result(target, status="needs_confirmation"))
                continue
            previous_run_id = None
            if regenerate:
                base_key = drawing_plan_operation_key(
                    sequence_id, str(pins["plan_sha256"] or ""), rendered.target_id
                )
                previous = await self._lookup_receipt(base_key)
                if previous is not None:
                    previous_run_id = str(previous.get("run_id") or "") or None
            request, key, digest = self._build_request(
                pins,
                selection,
                target,
                regenerate=regenerate,
                operation_idempotency_key=operation_idempotency_key,
                seed=seed,
                previous_run_id=previous_run_id,
            )
            try:
                prepared = await self._prepare_request(request)
            except DrawingPlanExecutionError as exc:
                pages.append(
                    self._page_result(
                        target,
                        status="failed",
                        request=request,
                        key=key,
                        digest=digest,
                        regeneration_of_run_id=previous_run_id,
                        extra={"error": {"code": exc.code, "message": str(exc)}},
                    )
                )
                continue
            unknown_keys = _unknown_registry(self.plan_service).setdefault(sequence_id, set())
            existing = await self._lookup_receipt(key)
            if revision_conflicted and existing is None:
                # 冪等回復で受領が無い対象がある。同一要求の再実行ではない
                # ため、再送せず revision 衝突として拒否する。
                raise _sequence_revision_conflict()
            if existing is not None:
                unknown_keys.discard(key)
                matched = _receipt_matches(existing, request)
                if revision_conflicted and matched is not True:
                    # 冪等回復で内容が違う・検証できない受領がある。ユーザー
                    # 編集・モデル変更等による stale revision として拒否する。
                    raise _sequence_revision_conflict()
                if matched is None:
                    # 照合材料がない受領を再利用扱いにしない。内容を確認
                    # できない受領は不明として返し、再送もしない。
                    unknown_keys.add(key)
                    pages.append(
                        self._page_result(
                            target,
                            status="unknown",
                            request=request,
                            key=key,
                            digest=digest,
                            regeneration_of_run_id=previous_run_id,
                            prepared=prepared,
                            queue_calls=0,
                            extra={
                                "error": {
                                    "code": "receipt_unverifiable",
                                    "message": "保存済み受領の内容を確認できないため再利用しません",
                                },
                                "resent": False,
                            },
                        )
                    )
                    continue
                if matched is False:
                    pages.append(
                        self._page_result(
                            target,
                            status="conflict",
                            request=request,
                            key=key,
                            digest=digest,
                            run_id=str(existing.get("run_id") or "") or None,
                            regeneration_of_run_id=previous_run_id,
                            output_version_ids=list(existing.get("output_version_ids") or []),
                            prepared=prepared,
                            extra={
                                "error": {
                                    "code": "operation_key_conflict",
                                    "message": "同じ操作キーで内容が異なる再要求です",
                                }
                            },
                        )
                    )
                    continue
                pages.append(
                    self._page_result(
                        target,
                        status="reused",
                        request=request,
                        key=key,
                        digest=digest,
                        run_id=str(existing.get("run_id") or "") or None,
                        reused=True,
                        reconciled=True,
                        regeneration_of_run_id=previous_run_id,
                        output_version_ids=list(existing.get("output_version_ids") or []),
                        prepared=prepared,
                    )
                )
                continue
            if revision_conflicted and key in unknown_keys:
                # 冪等回復で結果不明のキーが残っている。受領を確認できない
                # ため再送せず revision 衝突として拒否する。
                raise _sequence_revision_conflict()
            if key in unknown_keys:
                # 前回の送信結果が不明なキー。照会で受領を確認できない限り
                # 再送せず、不明状態を独立して返す。
                pages.append(
                    self._page_result(
                        target,
                        status="unknown",
                        request=request,
                        key=key,
                        digest=digest,
                        regeneration_of_run_id=previous_run_id,
                        prepared=prepared,
                        queue_calls=0,
                        extra={"resent": False, "send_previously_unknown": True},
                    )
                )
                continue
            queue_calls = 0
            queue_error: str | None = None
            result: Mapping[str, Any] | None = None
            try:
                queue_calls += 1
                outcome = self.run_queue_hook(request)
                outcome = await _maybe(outcome)
                result = outcome if isinstance(outcome, Mapping) else {}
            except Exception as exc:  # noqa: BLE001 - 送信境界の失敗は不明状態として扱う
                queue_error = f"{type(exc).__name__}: {exc}"
            if result is None:
                # 送信結果が不明。既存の照会で受領を確認できた場合だけ返す。
                reconciled = await self._lookup_receipt(key)
                if reconciled is not None:
                    pages.append(
                        self._page_result(
                            target,
                            status=str(reconciled.get("status") or "queued"),
                            request=request,
                            key=key,
                            digest=digest,
                            run_id=str(reconciled.get("run_id") or "") or None,
                            reconciled=True,
                            regeneration_of_run_id=previous_run_id,
                            output_version_ids=list(reconciled.get("output_version_ids") or []),
                            prepared=prepared,
                            queue_calls=queue_calls,
                            extra={"queue_error": queue_error},
                        )
                    )
                else:
                    unknown_keys.add(key)
                    pages.append(
                        self._page_result(
                            target,
                            status="unknown",
                            request=request,
                            key=key,
                            digest=digest,
                            regeneration_of_run_id=previous_run_id,
                            prepared=prepared,
                            queue_calls=queue_calls,
                            extra={"queue_error": queue_error, "resent": False},
                        )
                    )
                continue
            status = str(result.get("status") or "queued")
            if status in _UNKNOWN_STATUSES:
                reconciled = await self._lookup_receipt(key)
                if reconciled is not None:
                    pages.append(
                        self._page_result(
                            target,
                            status=str(reconciled.get("status") or "queued"),
                            request=request,
                            key=key,
                            digest=digest,
                            run_id=str(reconciled.get("run_id") or "") or None,
                            reconciled=True,
                            regeneration_of_run_id=previous_run_id,
                            output_version_ids=list(reconciled.get("output_version_ids") or []),
                            prepared=prepared,
                            queue_calls=queue_calls,
                        )
                    )
                else:
                    unknown_keys.add(key)
                    pages.append(
                        self._page_result(
                            target,
                            status="unknown",
                            request=request,
                            key=key,
                            digest=digest,
                            regeneration_of_run_id=previous_run_id,
                            prepared=prepared,
                            queue_calls=queue_calls,
                            extra={"resent": False},
                        )
                    )
                continue
            outputs = result.get("output_version_ids")
            pages.append(
                self._page_result(
                    target,
                    status=status,
                    request=request,
                    key=key,
                    digest=digest,
                    run_id=str(result.get("run_id") or request.run_id),
                    regeneration_of_run_id=previous_run_id,
                    output_version_ids=list(outputs) if isinstance(outputs, list) else [],
                    prepared=prepared,
                    queue_calls=queue_calls,
                )
            )
        return {
            "sequence_id": sequence_id,
            "sequence_revision": pins["sequence_revision"],
            "plan_revision": pins["plan_revision"],
            "plan_sha256": pins["plan_sha256"],
            "source_snapshot_sha256": pins["source_snapshot_sha256"],
            "image_model_selection_id": str(pins["image_model_selection_id"]),
            "provider_id": getattr(selection, "provider_id", None),
            "provider_model_id": getattr(selection, "provider_model_id", None),
            "status": self._overall_status([item["status"] for item in pages]) if pages else "done",
            "needs_confirmation": needs_confirmation,
            "pages": pages,
        }


__all__ = [
    "DrawingPlanExecutionError",
    "DrawingPlanExecutionService",
    "drawing_plan_operation_key",
]
