from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from apps.api.main import create_app
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.domain import IdempotencyConflict
from generation_studio.h3 import (
    H3Plan,
    H3PromptPair,
    H3Store,
    PostgresH3Store,
    _edit_h3_content,
    _fake_content,
    _prompt_pair_checksum,
    render_h3_plain,
)
from generation_studio.llm import InMemoryPromptStore
from tests.h3_contract.test_h3_durability_contract import _SessionFactory


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id="prn_aaaaaaaaaaaa",
        session_id="ses_aaaaaaaaaaaa",
        workspace_id="wsp_aaaaaaaaaaaa",
        project_id="prj_aaaaaaaaaaaa",
        role=MembershipRole.OWNER,
    )


def _durable_rows_for_plan(plan: Any, preview: Any, validation: Any, revision: Any) -> dict[str, list[Any]]:
    """Serialize the in-memory lineage into restart rows for Postgres hydration."""

    common = {
        "workspace_id": plan.workspace_id,
        "project_id": plan.project_id,
        "created_at": plan.created_at,
    }
    return {
        "h3_plans": [
            SimpleNamespace(
                id=plan.plan_id,
                principal_id=plan.principal_id,
                kind=plan.kind,
                purpose=plan.purpose,
                provider_id=plan.provider_id,
                model_id=plan.model_id,
                guide_revision_id=plan.guide_revision_id,
                natural_request=plan.natural_request,
                asset_bindings_json=[item.model_dump(mode="json") for item in plan.asset_bindings],
                workflow_controls_json=plan.workflow_controls.model_dump(mode="json"),
                content_json=plan.content.model_dump(mode="json") if plan.content else None,
                prompt_pair_json=plan.prompt_pair.model_dump(mode="json") if plan.prompt_pair else None,
                last_edit_instruction_ja=plan.last_edit_instruction_ja,
                change_summary_ja=list(plan.change_summary_ja),
                current_revision_id=plan.current_revision_id,
                generic_job_id=plan.prompt_generation_job_id,
                prompt_draft_id=plan.prompt_draft_id,
                status=plan.status,
                plan_checksum=plan.plan_checksum,
                updated_at=plan.updated_at,
                **common,
            )
        ],
        "h3_previews": [
            SimpleNamespace(
                id=preview.preview_id,
                principal_id=preview.principal_id,
                plan_id=preview.plan_id,
                kind=preview.kind,
                exact_output=preview.exact_output,
                internal_plan_checksum=preview.internal_plan_checksum,
                guide_revision_id=preview.guide_revision_id,
                validation_state=preview.validation_state,
                idempotency_key=preview.idempotency_key,
                request_digest=None,
                **common,
            )
        ],
        "h3_validations": [
            SimpleNamespace(
                id=validation.validation_id,
                principal_id=validation.principal_id,
                preview_id=validation.preview_id,
                valid=validation.valid,
                errors_json=[item.model_dump(mode="json") for item in validation.errors],
                guide_revision_id=validation.guide_revision_id,
                validator_version=validation.validator_version,
                validated_plan_checksum=validation.validated_plan_checksum,
                idempotency_key=validation.idempotency_key,
                request_digest=None,
                validated_at=validation.validated_at,
                **common,
            )
        ],
        "h3_revisions": [
            SimpleNamespace(
                id=revision.revision_id,
                principal_id=revision.principal_id,
                plan_id=revision.plan_id,
                preview_id=revision.preview_id,
                revision=revision.revision,
                content_json=revision.content.model_dump(mode="json"),
                prompt_pair_json=revision.prompt_pair.model_dump(mode="json") if revision.prompt_pair else None,
                edit_instruction_ja=revision.edit_instruction_ja,
                change_summary_ja=list(revision.change_summary_ja),
                asset_bindings_json=[item.model_dump(mode="json") for item in revision.asset_bindings],
                exact_output=revision.exact_output,
                output_checksum=revision.output_checksum,
                plan_checksum=revision.plan_checksum,
                provider_id=revision.provider_id,
                model_id=revision.model_id,
                guide_revision_id=revision.guide_revision_id,
                parent_revision_id=revision.parent_revision_id,
                reuse_source_revision_id=revision.reuse_source_revision_id,
                idempotency_key=revision.idempotency_key,
                request_digest=None,
                **common,
            )
        ],
    }


def test_bilingual_edit_is_current_plan_revision_and_preserves_unspecified_content() -> None:
    scope = _scope()
    worker = scope.model_copy(update={"role": MembershipRole.WORKER})

    async def exercise() -> None:
        prompt_store = InMemoryPromptStore()
        store = H3Store(prompt_store)
        initial = await store.create_job(
            scope,
            natural_request="A rainy station at night with a girl walking under a red umbrella.",
            purpose="h3_base",
            provider_id="fake",
            model_id="fake-v1",
            mode="T2VA",
            idempotency_key="h3-bilingual-initial-01",
        )
        await store.process_job(worker, initial.job_id)
        plan = await store.get_plan(scope, initial.plan_id or "")
        assert plan.prompt_pair is not None
        assert plan.prompt_pair.english_prompt == render_h3_plain(plan.content)  # type: ignore[arg-type]
        assert "シーン・被写体・行動" in plan.prompt_pair.japanese_prompt
        original_description = plan.content.integrated_multimodal_description  # type: ignore[union-attr]
        original_revision_id = plan.current_revision_id

        edit = await store.create_job(
            scope,
            natural_request=plan.natural_request,
            purpose="h3_base",
            provider_id="fake",
            model_id="fake-v1",
            mode="T2VA",
            current_plan_id=plan.plan_id,
            edit_instruction_ja="カメラをもっと人物に寄せて。BGMはいらない",
            expected_plan_checksum=plan.plan_checksum,
            idempotency_key="h3-bilingual-edit-01",
        )
        assert edit.plan_id == plan.plan_id
        assert edit.base_revision_id == original_revision_id
        generic_job = prompt_store.jobs[edit.prompt_generation_job_id or ""]
        assert "Current typed H3 structured content" in generic_job.request.request
        assert "Current Japanese review prompt" in generic_job.request.request
        assert "Current English H3 prompt" in generic_job.request.request
        assert "カメラをもっと人物に寄せて" in generic_job.request.request
        with pytest.raises(IdempotencyConflict):
            await store.create_job(
                scope,
                natural_request=plan.natural_request,
                purpose="h3_base",
                provider_id="fake",
                model_id="fake-v1",
                mode="T2VA",
                current_plan_id=plan.plan_id,
                edit_instruction_ja="最後に笑顔にして",
                expected_plan_checksum=plan.plan_checksum,
                idempotency_key="h3-bilingual-edit-01",
            )

        await store.process_job(worker, edit.job_id)
        edited = await store.get_plan(scope, plan.plan_id)
        # The first response may be lost after the worker commits.  Replay
        # the exact edit request with its original CAS checksum: idempotency
        # must win before the now-stale current-plan guard.
        replay = await store.create_job(
            scope,
            natural_request=plan.natural_request,
            purpose="h3_base",
            provider_id="fake",
            model_id="fake-v1",
            mode="T2VA",
            current_plan_id=plan.plan_id,
            edit_instruction_ja="カメラをもっと人物に寄せて。BGMはいらない",
            expected_plan_checksum=plan.plan_checksum,
            idempotency_key="h3-bilingual-edit-01",
        )
        assert replay.job_id == edit.job_id
        assert edited.current_revision_id != original_revision_id
        assert edited.prompt_pair is not None
        assert edited.prompt_pair.edit_instruction_ja == "カメラをもっと人物に寄せて。BGMはいらない"
        assert edited.prompt_pair.english_prompt == render_h3_plain(edited.content)  # type: ignore[arg-type]
        assert "camera moves closer" in edited.content.integrated_multimodal_description  # type: ignore[union-attr]
        assert original_description in edited.content.integrated_multimodal_description  # type: ignore[union-attr]
        assert edited.prompt_pair.changes_ja == ("カメラを人物へ寄せる", "BGMを削除する")
        revision = await store.get_revision(scope, edited.current_revision_id or "")
        assert revision.prompt_pair is not None
        assert revision.prompt_pair.checksum == edited.prompt_pair.checksum
        assert revision.parent_revision_id == original_revision_id

    asyncio.run(exercise())


def test_manual_typed_revision_regenerates_pair_from_canonical_content() -> None:
    scope = _scope()
    worker = scope.model_copy(update={"role": MembershipRole.WORKER})

    async def exercise() -> None:
        store = H3Store(InMemoryPromptStore())
        job = await store.create_job(
            scope,
            natural_request="A quiet room with a single subject.",
            purpose="h3_base",
            provider_id="fake",
            model_id="fake-v1",
            mode="T2VA",
            idempotency_key="h3-bilingual-manual-01",
        )
        await store.process_job(worker, job.job_id)
        plan = await store.get_plan(scope, job.plan_id or "")
        preview = await store.preview(scope, plan.plan_id, idempotency_key="h3-bilingual-manual-preview")
        validation = await store.validate_preview(
            scope,
            preview.preview_id,
            content={
                **plan.content.model_dump(mode="json"),  # type: ignore[union-attr]
                "overall_soundscape": "Footsteps remain audible in the quiet room.",
            },
            expected_plan_checksum=plan.plan_checksum,
            idempotency_key="h3-bilingual-manual-validation",
        )
        assert validation.valid
        validated_plan = await store.get_plan(scope, plan.plan_id)
        assert validated_plan.prompt_pair is not None
        assert validated_plan.prompt_pair.sync_state == "synced"
        assert validated_plan.prompt_pair.english_prompt == render_h3_plain(validated_plan.content)  # type: ignore[arg-type]
        # The durable model boundary must accept the post-validation snapshot;
        # a stale pair would fail this restart/hydration invariant.
        roundtripped = H3Plan.model_validate(validated_plan.model_dump(mode="json"))
        assert roundtripped.prompt_pair is not None
        assert roundtripped.prompt_pair.english_prompt == render_h3_plain(roundtripped.content)  # type: ignore[arg-type]
        typed = {
            **plan.content.model_dump(mode="json"),  # type: ignore[union-attr]
            "overall_soundscape": "Footsteps remain audible in the quiet room.",
        }
        revision = await store.create_revision(
            scope,
            plan.plan_id,
            typed,
            preview_id=preview.preview_id,
            expected_plan_checksum=validation.validated_plan_checksum,
            idempotency_key="h3-bilingual-manual-revision",
        )
        assert revision.prompt_pair is not None
        assert revision.prompt_pair.english_prompt == render_h3_plain(revision.content)
        assert revision.prompt_pair.japanese_prompt.startswith("MiniMax H3 動画プロンプト")
        current = await store.get_plan(scope, plan.plan_id)
        assert current.prompt_pair is not None
        assert current.prompt_pair.english_prompt == revision.prompt_pair.english_prompt

    asyncio.run(exercise())


def test_current_plan_edit_requires_checksum_and_rejects_lost_update() -> None:
    scope = _scope()
    worker = scope.model_copy(update={"role": MembershipRole.WORKER})

    async def exercise() -> None:
        store = H3Store(InMemoryPromptStore())
        initial = await store.create_job(
            scope,
            natural_request="A quiet room with a single subject.",
            purpose="h3_base",
            provider_id="fake",
            model_id="fake-v1",
            mode="T2VA",
            idempotency_key="h3-cas-initial-01",
        )
        await store.process_job(worker, initial.job_id)
        plan = await store.get_plan(scope, initial.plan_id or "")
        with pytest.raises(ValueError, match="expected_plan_checksum"):
            await store.create_job(
                scope,
                natural_request=plan.natural_request,
                purpose="h3_base",
                provider_id=plan.provider_id,
                model_id=plan.model_id,
                mode="T2VA",
                current_plan_id=plan.plan_id,
                edit_instruction_ja="カメラをもっと人物に寄せて。BGMはいらない",
                idempotency_key="h3-cas-missing-01",
            )
        first = await store.create_job(
            scope,
            natural_request=plan.natural_request,
            purpose="h3_base",
            provider_id=plan.provider_id,
            model_id=plan.model_id,
            mode="T2VA",
            current_plan_id=plan.plan_id,
            edit_instruction_ja="カメラをもっと人物に寄せて。BGMはいらない",
            expected_plan_checksum=plan.plan_checksum,
            idempotency_key="h3-cas-edit-01",
        )
        with pytest.raises(IdempotencyConflict, match="pending edit"):
            await store.create_job(
                scope,
                natural_request=plan.natural_request,
                purpose="h3_base",
                provider_id=plan.provider_id,
                model_id=plan.model_id,
                mode="T2VA",
                current_plan_id=plan.plan_id,
                edit_instruction_ja="譛蠕後↓隨鷹｡斐↓縺励※",
                expected_plan_checksum=plan.plan_checksum,
                idempotency_key="h3-cas-edit-pending-02",
            )
        await store.process_job(worker, first.job_id)
        changed = await store.get_plan(scope, plan.plan_id)
        assert changed.plan_checksum != plan.plan_checksum
        with pytest.raises(IdempotencyConflict, match="changed since it was read"):
            await store.create_job(
                scope,
                natural_request=plan.natural_request,
                purpose="h3_base",
                provider_id=plan.provider_id,
                model_id=plan.model_id,
                mode="T2VA",
                current_plan_id=plan.plan_id,
                edit_instruction_ja="最後に笑顔にして",
                expected_plan_checksum=plan.plan_checksum,
                idempotency_key="h3-cas-edit-02",
            )

    asyncio.run(exercise())


def test_validated_typed_edit_survives_restart_and_api_history_reload() -> None:
    scope = _scope()
    worker = scope.model_copy(update={"role": MembershipRole.WORKER})

    async def exercise() -> None:
        store = H3Store(InMemoryPromptStore())
        job = await store.create_job(
            scope,
            natural_request="A quiet room with a single subject.",
            purpose="h3_base",
            provider_id="fake",
            model_id="fake-v1",
            mode="T2VA",
            idempotency_key="h3-bilingual-restart-01",
        )
        await store.process_job(worker, job.job_id)
        plan = await store.get_plan(scope, job.plan_id or "")
        preview = await store.preview(scope, plan.plan_id, idempotency_key="h3-bilingual-restart-preview")
        typed = {
            **plan.content.model_dump(mode="json"),  # type: ignore[union-attr]
            "overall_soundscape": "Footsteps remain audible in the quiet room.",
        }
        validation = await store.validate_preview(
            scope,
            preview.preview_id,
            content=typed,
            expected_plan_checksum=plan.plan_checksum,
            idempotency_key="h3-bilingual-restart-validation",
        )
        assert validation.valid
        validated = await store.get_plan(scope, plan.plan_id)
        assert validated.prompt_pair is not None
        assert validated.prompt_pair.english_prompt == render_h3_plain(validated.content)  # type: ignore[arg-type]
        # This is the exact boundary that failed before the fix: a stale pair
        # made model validation reject the edited plan on restart.
        H3Plan.model_validate(validated.model_dump(mode="json"))

        revision = await store.create_revision(
            scope,
            plan.plan_id,
            typed,
            preview_id=preview.preview_id,
            expected_plan_checksum=validation.validated_plan_checksum,
            idempotency_key="h3-bilingual-restart-revision",
        )
        current = await store.get_plan(scope, plan.plan_id)
        rows = _durable_rows_for_plan(current, await store.get_preview(scope, preview.preview_id), validation, revision)
        restarted = PostgresH3Store(_SessionFactory(rows), InMemoryPromptStore())
        hydrated = await restarted.get_plan(scope, plan.plan_id)
        assert hydrated.prompt_pair is not None
        assert hydrated.prompt_pair.english_prompt == render_h3_plain(hydrated.content)  # type: ignore[arg-type]
        history = await restarted.history(scope, plan_id=plan.plan_id)
        assert history and history[0].prompt_pair is not None
        assert history[0].prompt_pair.english_prompt == render_h3_plain(history[0].content)

        app = create_app(scope=scope, llm_store=restarted.prompt_store, h3_store=restarted)
        with TestClient(app) as client:
            plan_payload = client.get(f"/api/v1/h3/plans/{plan.plan_id}").json()
            history_payload = client.get(f"/api/v1/h3/history?plan_id={plan.plan_id}").json()
        assert plan_payload["english_prompt"] == hydrated.prompt_pair.english_prompt
        assert plan_payload["prompt_pair"]["sync_state"] == "synced"
        assert history_payload["items"][0]["english_prompt"] == history[0].prompt_pair.english_prompt

    asyncio.run(exercise())


def test_prompt_pair_checksum_rejects_stale_bilingual_surfaces() -> None:
    checksum = _prompt_pair_checksum("日本語", "English prompt")
    with pytest.raises(ValueError, match="checksum"):
        H3PromptPair(
            japanese_prompt="日本語",
            english_prompt="Changed English prompt",
            checksum=checksum,
        )


def test_unknown_director_edit_does_not_rewrite_canonical_content() -> None:
    content = _fake_content("base", "T2VA", "a calm station scene", ())
    edited, changes = _edit_h3_content(content, "現在の内容を確認して")
    assert edited == content
    assert changes == ("指定された部分だけを変更し、その他の要素を維持する",)
