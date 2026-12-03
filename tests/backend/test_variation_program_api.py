from __future__ import annotations

import json

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

import apps.api.variation_program_routes as variation_program_routes
from apps.api.image_generation_contracts import ImageGenerationSemanticRequest
from apps.api.variation_program_routes import PromptProgramPreviewRequest, _compile_preview_plans, _plan_combinations, create_variation_program_router
from apps.worker.runner import _preset_lineage, _prompt_fragment_provenance, _variation_lineage, _with_variation_provenance
from generation_studio.domain import ExecutionManifest, ImageExecutionSelection, MembershipRole, ScopeContext, opaque_id
from generation_studio.variation_program import builtin_direct_compose_program_input, builtin_prompt_schema_input
from generation_studio.variation_program_postgres import InMemoryPromptProgramStore


class _Store:
    def __init__(self) -> None:
        self.components: dict[str, dict] = {}
        self.previews: dict[str, dict] = {}
        self.runs: dict[str, str] = {}
        self.create_runs = 0

    async def validate_template(self, scope, payload):
        return {"valid": True, "ast": {"kind": "text", "length": len(str(payload.get("template_source", "")))}}

    async def create_component(self, scope, payload, *, idempotency_key):
        revision = {
            "component_revision_id": "vpcr_testrevision",
            "component_id": "vpc_testcomponent",
            "revision": 1,
            "label": payload["label"],
            "template_source": payload.get("template_source", ""),
            "positive_segments": payload.get("positive_segments", []),
            "negative_template_source": payload.get("negative_template_source", ""),
            "parameters": payload.get("parameters", {}),
            "exports": payload.get("exports", {}),
            "compatibility": payload.get("compatibility", {}),
            "metadata": payload.get("metadata", {}),
            "base_weight": payload.get("base_weight", 1.0),
            "quality_score": payload.get("quality_score", 0.5),
            "checksum": "a" * 64,
            "immutable": True,
            "created_by_principal_id": scope.principal_id,
            "created_at": "2026-09-11T00:00:00Z",
        }
        row = {
            "component_id": "vpc_testcomponent",
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
            "component_kind": payload.get("component_kind", "selectable"),
            "role_id": payload.get("role_id"),
            "namespace_path": payload["namespace_path"],
            "status": "active",
            "latest_revision_id": revision["component_revision_id"],
            "latest_revision": revision,
            "revisions": [revision],
        }
        self.components[row["component_id"]] = row
        return row

    async def list_components(self, scope, **kwargs):
        return list(self.components.values())

    async def get_component(self, scope, component_id, **kwargs):
        return self.components[component_id]

    async def create_preview(self, scope, payload, **kwargs):
        row = {
            "preview_id": "vpre_testpreview",
            "schema_version": "2.0",
            "program_id": "vpg_testprogram",
            "program_revision_id": payload["program_revision_id"],
            "program_checksum": "b" * 64,
            "prompt_schema_id": "vps_testschema",
            "prompt_schema_revision_id": payload["prompt_schema_revision_id"],
            "prompt_schema_checksum": "c" * 64,
            "compiler_version": "prompt-program-v2",
            "public_image_request": payload["image_request"],
            "combinations": [
                {
                    "combination_id": "vcom_testcombo",
                    "positive_prompt": "a synthetic scene",
                    "negative_prompt": "",
                    "sample_seed": 12,
                    "ordinal": 0,
                    "combination_checksum": "a" * 64,
                    "members": [],
                }
            ],
        }
        self.previews[row["preview_id"]] = row
        return row

    async def get_preview(self, scope, preview_id):
        return self.previews[preview_id]

    async def get_combination(self, scope, preview_id, combination_id):
        return next(item for item in self.previews[preview_id]["combinations"] if item["combination_id"] == combination_id)

    async def claim_submit_operation(self, *args, **kwargs):
        return None

    async def get_run_binding(self, scope, **kwargs):
        combination_id = kwargs.get("combination_id")
        run_id = self.runs.get(combination_id)
        return {"combination_id": combination_id, "run_id": run_id} if run_id else None

    async def bind_run(self, scope, *, combination_id, run_id, **kwargs):
        self.runs[combination_id] = run_id


class _DirectStore(_Store):
    """Small API contract store exposing an immutable Direct revision."""

    async def get_program_revision(self, scope, revision_id):
        return {
            "program_revision_id": revision_id,
            "prompt_program_id": "vpg_directcompose",
            "program_kind": "direct_compose",
        }

    async def create_preview(self, scope, payload, **kwargs):
        self.preview_payload = dict(payload)
        image_request = dict(payload["image_request"])
        row = {
            "preview_id": "vpre_directpreview",
            "schema_version": "2.0",
            "program_id": "vpg_directcompose",
            "program_revision_id": payload["program_revision_id"],
            "program_checksum": "b" * 64,
            "prompt_schema_id": "vps_testschema",
            "prompt_schema_revision_id": payload["prompt_schema_revision_id"],
            "prompt_schema_checksum": "c" * 64,
            "compiler_version": "prompt-program-v2",
            "program_kind": "direct_compose",
            "public_image_request": image_request,
            "combinations": [
                {
                    "combination_id": "vcom_directcombo",
                    "positive_prompt": "masterpiece, alice prompt",
                    "negative_prompt": "component bad",
                    "sample_seed": 987654,
                    "ordinal": 0,
                    "combination_checksum": "a" * 64,
                    "members": [],
                }
            ],
        }
        self.previews[row["preview_id"]] = row
        return row


class _ListPreviewStore(_Store):
    async def list_previews(self, scope, *, limit=20):
        return [{
            "id": "vpre_listpreview",
            "prompt_program_revision_id": "vpgr_listpreview",
            "prompt_schema_revision_id": "vpsr_listpreview",
            "requested_count": 3,
            "program": {"id": None},
            "prompt_schema": {"id": "vps_listpreview"},
        }]

    async def get_program_revision(self, scope, revision_id):
        return {"prompt_program_id": "vpg_listpreview", "label": "Character Scene", "checksum": "p" * 64}

    async def get_schema_revision(self, scope, revision_id):
        return {"prompt_schema_id": "vps_listpreview", "label": "Character Scene Prompt Schema", "checksum": "s" * 64}


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id="prn_variation_program_api",
        session_id="ses_variation_program_api",
        workspace_id="wsp_variation_program_api",
        project_id="prj_variation_program_api",
        role=MembershipRole.OWNER,
    )


class _DirectConflictStore(_DirectStore):
    async def create_preview(self, scope, payload, **kwargs):
        row = await super().create_preview(scope, payload, **kwargs)
        row["combinations"][0]["members"] = [{"role_id": "character", "slot_index": 0}]
        self.previews[row["preview_id"]] = row
        return row


class _CanonicalPreviewStore(_Store):
    async def create_preview(self, scope, payload, **kwargs):
        self.preview_payload = dict(payload)
        self.preview_kwargs = dict(kwargs)
        row = {
            "preview_id": "vpre_canonicalpreview",
            "schema_version": "2.0",
            "program_revision_id": payload["program_revision_id"],
            "prompt_schema_revision_id": payload["prompt_schema_revision_id"],
            "public_image_request": kwargs["public_image_request"],
            "combinations": list(payload.get("combinations", ())),
        }
        self.previews[row["preview_id"]] = row
        return row


class _RecommendationCanonicalStore(_DirectStore):
    async def create_preview(self, scope, payload, **kwargs):
        row = await super().create_preview(scope, payload, **kwargs)
        row["combinations"][0].update(
            {
                "base_positive_prompt": "free draft, recommended overlay",
                "common_prompt": "role contribution",
                "positive_prompt": "free draft, recommended overlay, role contribution",
                "base_negative_prompt": "actual negative, recommended negative",
                "common_negative_prompt": "role negative",
                "negative_prompt": "actual negative, recommended negative, role negative",
            }
        )
        row["canonical_image_request"] = {
            **dict(payload["image_request"]),
            "prompt": "free draft, recommended overlay",
            "negative_prompt": "actual negative, recommended negative",
            "recommendation_resolution": {
                "resolved": True,
                "trace": [{"resource_kind": "model", "resource_id": "ims_recommendation", "revision": "r1"}],
                "preset_refs": [{"preset_id": "pst_recommendation", "revision": 1, "revision_id": "psr_recommendation", "checksum": "b" * 64}],
            },
        }
        self.previews[row["preview_id"]] = row
        return row


def _client(store=None):
    scope = ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )
    store = store or _Store()
    calls: list[dict] = []

    async def prepare(payload, current_scope, **kwargs):
        return payload.model_dump(mode="json")

    async def enqueue(payload, **kwargs):
        calls.append(dict(payload))
        store.last_enqueue_kwargs = dict(kwargs)
        store.create_runs += 1
        run_id = f"run_variation_program_{store.create_runs}"
        return {"run_id": run_id, "image_generation_id": run_id}

    app = FastAPI()
    app.include_router(
        create_variation_program_router(
            store,
            lambda: scope,
            prepare_image_request=prepare,
            enqueue_image_request=enqueue,
        )
    )
    return TestClient(app), store, calls


def _bulk_component(path: str, label: str, template: str) -> dict[str, object]:
    return {
        "component_kind": "selectable",
        "role_id": "character",
        "namespace_path": path,
        "label": label,
        "template_source": template,
        "default_category": "positive",
        "metadata": {"kind": "character"},
    }


def test_bulk_component_route_is_canonical_atomic_and_idempotent() -> None:
    client, _store, _calls = _client(InMemoryPromptProgramStore())
    payload = {
        "components": [
            _bulk_component("characters/bulk/alpha", "Alpha", "alpha"),
            _bulk_component("characters/bulk/beta", "Beta", "beta"),
        ],
        "idempotency_key": "v2-component-bulk-01",
    }

    first = client.post("/api/v1/variation-components/bulk", json=payload)
    assert first.status_code == 201, first.text
    first_rows = first.json()
    assert len(first_rows) == 2
    assert all(row["component_kind"] == "selectable" for row in first_rows)
    assert all(row["role_id"] == "character" for row in first_rows)
    assert [row["namespace_path"] for row in first_rows] == ["characters/bulk/alpha", "characters/bulk/beta"]
    assert all("id" not in row and "component" not in row for row in first_rows)
    assert all("component_revision_id" in row["latest_revision"] for row in first_rows)
    assert all("id" not in row["latest_revision"] and "revision_id" not in row["latest_revision"] for row in first_rows)

    listed = client.get("/api/v1/variation-components")
    assert listed.status_code == 200, listed.text
    assert len(listed.json()) == 2
    assert all("latest_revision" in row and "revisions" in row for row in listed.json())

    replay = client.post("/api/v1/variation-components/bulk", json=payload)
    assert replay.status_code == 201, replay.text
    assert [row["component_id"] for row in replay.json()] == [row["component_id"] for row in first_rows]

    conflict = client.post(
        "/api/v1/variation-components/bulk",
        json={
            **payload,
            "components": [_bulk_component("characters/bulk/alpha", "Changed", "changed")],
        },
    )
    assert conflict.status_code == 409, conflict.text


@pytest.mark.asyncio
async def test_bulk_component_store_rolls_back_all_items_on_validation_failure() -> None:
    store = InMemoryPromptProgramStore()
    scope = _scope()
    with pytest.raises(ValueError):
        await store.bulk_create_components(
            scope,
            [
                _bulk_component("characters/atomic/alpha", "Alpha", "alpha"),
                {**_bulk_component("characters/atomic/beta", "Beta", "beta"), "template_source": "https://example.invalid/private"},
            ],
            idempotency_key="v2-component-bulk-02",
        )
    assert await store.list_components(scope, include_revisions=True) == ()


def test_direct_preview_accepts_explicit_image_seed_without_creating_run() -> None:
    client, store, calls = _client(_DirectStore())
    response = client.post(
        "/api/v1/variation-program-previews",
        json={
            "image_request": {"prompt": "masterpiece", "seed": 12345},
            "program_revision_id": "vpgr_directcompose",
            "prompt_schema_revision_id": "vpsr_testschema",
            "sample_count": 1,
            "idempotency_key": "direct-preview-seed-1",
        },
    )
    assert response.status_code == 201, response.text
    assert response.json()["public_image_request"]["seed"] == 12345
    assert calls == []
    assert store.create_runs == 0


def test_preview_list_hydrates_program_alias_and_summary_fields() -> None:
    client, _store, _calls = _client(_ListPreviewStore())

    response = client.get("/api/v1/variation-program-previews?limit=1")

    assert response.status_code == 200, response.text
    preview = response.json()[0]
    assert preview["program"] == {
        "id": "vpg_listpreview",
        "revision_id": "vpgr_listpreview",
        "label": "Character Scene",
        "checksum": "p" * 64,
    }
    assert preview["program_label"] == "Character Scene"
    assert preview["prompt_schema_label"] == "Character Scene Prompt Schema"
    assert preview["combination_count"] == 3


def test_direct_random_override_and_submit_cardinality_fail_closed() -> None:
    client, store, calls = _client(_DirectStore())
    random_override = client.post(
        "/api/v1/variation-program-previews",
        json={
            "image_request": {"prompt": "masterpiece", "seed": 12345},
            "program_revision_id": "vpgr_directcompose",
            "prompt_schema_revision_id": "vpsr_testschema",
            "sample_count": 1,
            "stage_overrides": [{"stage_id": "character", "slot_index": 0, "mode": "random"}],
            "idempotency_key": "direct-preview-random-1",
        },
    )
    assert random_override.status_code == 422
    assert store.previews == {}

    preview = client.post(
        "/api/v1/variation-program-previews",
        json={
            "image_request": {"prompt": "masterpiece", "seed": 12345},
            "program_revision_id": "vpgr_directcompose",
            "prompt_schema_revision_id": "vpsr_testschema",
            "sample_count": 1,
            "idempotency_key": "direct-preview-submit-1",
        },
    )
    assert preview.status_code == 201, preview.text
    too_many = client.post(
        "/api/v1/variation-program-previews/vpre_directpreview/submit",
        json={"combination_ids": ["vcom_directcombo", "vcom_othercombo"], "idempotency_key": "direct-submit-many-1"},
    )
    assert too_many.status_code == 422
    assert calls == []

    submitted = client.post(
        "/api/v1/variation-program-previews/vpre_directpreview/submit",
        json={"combination_ids": ["vcom_directcombo"], "idempotency_key": "direct-submit-one-1"},
    )
    assert submitted.status_code == 202, submitted.text
    assert calls[0]["seed"] == 12345
    assert store.last_enqueue_kwargs["server_provenance"]["sample_seed"] == 987654
    assert store.last_enqueue_kwargs["server_provenance"]["ordinal"] == 0
    assert store.create_runs == 1


def test_submit_provenance_roundtrips_through_worker_canonical_validator() -> None:
    client, store, _calls = _client()

    preview = client.post(
        "/api/v1/variation-program-previews",
        json={
            "image_request": {"prompt": ""},
            "program_revision_id": "vpgr_testprogram",
            "prompt_schema_revision_id": "vpsr_testschema",
            "sample_count": 1,
            "idempotency_key": "producer-roundtrip-preview",
        },
    )
    assert preview.status_code == 201, preview.text
    atom = {
        "atom_key": "character:synthetic",
        "text": "synthetic",
        "category": "character",
        "weight": 1.0,
        "channel": "positive",
        "component_id": "vpc_testcomp01",
        "component_revision_id": "vpcr_testcomp01",
        "component_checksum": "d" * 64,
        "stage_id": "character",
        "slot_index": 0,
        "frame_index": 0,
        "rule_id": "",
        "labels": [],
        "suppressed": False,
    }
    pin = {
        "stage_id": "character",
        "role_id": "character",
        "slot_index": 0,
        "component_id": "vpc_testcomp01",
        "component_revision_id": "vpcr_testcomp01",
        "namespace_path": "characters/test",
        "checksum": "d" * 64,
        "component_checksum": "d" * 64,
        "locked": True,
        "score": 1.0,
    }
    store.previews["vpre_testpreview"]["combinations"][0].update({
        "members": [pin],
        "shared_revision_pins": [pin],
        "frames": [{
            "frame_index": 0,
            "source_order": 1,
            "frame_id": "frame-test",
            "pose_frame_checksum": "e" * 64,
            "structured": {},
            "common_positive_atoms": [atom],
            "common_nodes": [atom],
            "common_negative_atoms": [],
            "common_negative_nodes": [],
            "slot_overrides": [{
                "slot_index": 0,
                "placement": None,
                "positive_atoms": [atom],
                "negative_atoms": [],
                "nodes": [atom],
                "negative_nodes": [],
            }],
            "placements": [],
            "shared_revision_pins": [pin],
            "fired_rules": [],
            "visibility_traces": [],
            "backtracking_traces": [],
        }],
    })

    submitted = client.post(
        "/api/v1/variation-program-previews/vpre_testpreview/submit",
        json={"combination_ids": ["vcom_testcombo"], "idempotency_key": "producer-roundtrip-submit"},
    )
    assert submitted.status_code == 202, submitted.text

    lineage = store.last_enqueue_kwargs["server_provenance"]
    validated = _variation_lineage({"variation_lineage": lineage})

    assert validated["schema_version"] == "2.0"
    assert validated["trace_checksum"] == lineage["trace_checksum"]
    assert validated["ordinal"] == 0
    assert validated["program_id"] == "vpg_testprogram"
    assert validated["prompt_schema_id"] == "vps_testschema"
    assert validated["frames"][0]["common_positive_atoms"][0]["text"] == "synthetic"
    assert validated["frames"][0]["slot_overrides"][0]["positive_atoms"][0]["text"] == "synthetic"
    serialized = json.dumps(lineage, sort_keys=True)
    assert "shared_component_pins" not in serialized
    assert '"frame_checksum"' not in serialized
    assert '"slot_placements"' not in serialized
    assert '"nodes"' not in serialized
    assert '"negative_nodes"' not in serialized


def test_direct_manual_and_component_prompts_merge_once() -> None:
    combinations = _plan_combinations(
        [{"flat_positive_prompt": "alice prompt", "flat_negative_prompt": "component bad", "plan_checksum": "b" * 64}],
        ImageGenerationSemanticRequest(prompt="masterpiece, detailed eyes", negative_prompt="manual bad"),
        master_seed=4,
    )
    assert combinations[0]["positive_prompt"] == "masterpiece, detailed eyes, alice prompt"
    assert combinations[0]["positive_prompt"].count("alice prompt") == 1
    assert combinations[0]["negative_prompt"] == "manual bad, component bad"


def test_fragment_prompt_is_compiled_into_combination_before_submit() -> None:
    combinations = _plan_combinations(
        [{
            "flat_positive_prompt": "alice prompt",
            "flat_negative_prompt": "component bad",
            "fragment_positive_prompt": "soft light",
            "fragment_negative_prompt": "hard shadows",
            "prompt_fragment_provenance": [{
                "component_id": "vpc_fragment01",
                "component_revision_id": "vpcr_fragment01",
                "revision": 1,
                "checksum": "a" * 64,
                "namespace": "snippets/light",
                "selection_order": 0,
            }],
            "plan_checksum": "c" * 64,
        }],
        ImageGenerationSemanticRequest(prompt="masterpiece", negative_prompt="blurry"),
        master_seed=4,
    )
    assert combinations[0]["positive_prompt"] == "masterpiece, soft light, alice prompt"
    assert combinations[0]["negative_prompt"] == "blurry, hard shadows, component bad"
    assert combinations[0]["prompt_fragment_provenance"][0]["namespace"] == "snippets/light"


def test_preview_combination_uses_canonical_prepared_base_without_expanding_public_request_twice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scope = ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )
    store = _CanonicalPreviewStore()

    async def compile_plans(_store, _scope, payload, **kwargs):
        del _store, _scope, kwargs
        assert payload.image_request.prompt == "manual subject"
        assert payload.image_request.preset_ids == ("pst_abcdefgh",)
        assert len(payload.image_request.prompt_fragments) == 1
        return ({
            "flat_positive_prompt": "alice prompt",
            "flat_negative_prompt": "component bad",
            "fragment_positive_prompt": "soft light",
            "fragment_negative_prompt": "hard shadows",
            "prompt_fragment_provenance": [{
                "component_id": "vpc_fragment01",
                "component_revision_id": "vpcr_fragment01",
                "revision": 1,
                "checksum": "a" * 64,
                "namespace": "snippets/light",
                "selection_order": 0,
            }],
            "plan_checksum": "c" * 64,
        },)

    monkeypatch.setattr(
        variation_program_routes,
        "_compile_preview_plans",
        compile_plans,
    )

    async def prepare(image_request, current_scope, **kwargs):
        assert current_scope == scope
        assert kwargs["allow_empty_prompt"] is True

        # The browser input remains identity-only at this boundary.
        assert image_request.prompt == "manual subject"
        assert image_request.preset_ids == ("pst_abcdefgh",)
        assert image_request.prompt_fragments[0].component_revision_id == "vpcr_fragment01"

        # This models the canonical main.py prepare contract after the
        # Preset/free-text/fragment fix.
        return {
            **image_request.model_dump(mode="json"),
            "prompt": "preset portrait, manual subject, soft light",
            "negative_prompt": "blurry, hard shadows",
        }

    app = FastAPI()
    app.include_router(
        create_variation_program_router(
            store,
            lambda: scope,
            prepare_image_request=prepare,
        )
    )
    client = TestClient(app)

    response = client.post(
        "/api/v1/variation-program-previews",
        json={
            "image_request": {
                "prompt": "manual subject",
                "negative_prompt": "blurry",
                "preset_ids": ["pst_abcdefgh"],
                "prompt_fragments": [{
                    "component_id": "vpc_fragment01",
                    "component_revision_id": "vpcr_fragment01",
                }],
            },
            "program_revision_id": "vpgr_testprogram",
            "prompt_schema_revision_id": "vpsr_testschema",
            "sample_count": 1,
            "master_seed": 4,
            "idempotency_key": "canonical-preview-1",
        },
    )

    assert response.status_code == 201, response.text
    body = response.json()

    # Visible immutable Combination uses the exact prepared base, then V2
    # role components. Fragment text occurs once.
    combination = body["combinations"][0]
    assert (
        combination["positive_prompt"]
        == "preset portrait, manual subject, soft light, alice prompt"
    )
    assert combination["positive_prompt"].count("soft light") == 1
    assert (
        combination["negative_prompt"]
        == "blurry, hard shadows, component bad"
    )
    assert combination["negative_prompt"].count("hard shadows") == 1
    assert (
        combination["prompt_fragment_provenance"][0]["component_revision_id"]
        == "vpcr_fragment01"
    )

    # The browser/public projection must remain identity-only. Preset and
    # fragment rendered text must never be baked back into this request.
    public_request = body["public_image_request"]
    assert public_request["prompt"] == "manual subject"
    assert public_request["preset_ids"] == ["pst_abcdefgh"]
    assert public_request["prompt_fragments"] == [{
        "component_id": "vpc_fragment01",
        "component_revision_id": "vpcr_fragment01",
        "label": None,
        "namespace_path": None,
    }]
    assert "preset portrait" not in public_request["prompt"]
    assert "soft light" not in public_request["prompt"]

    # Durable canonical input remains the submit authority.
    assert (
        store.preview_kwargs["canonical_image_request"]["prompt"]
        == "preset portrait, manual subject, soft light"
    )


def test_direct_character_conflicts_with_advanced_character_semantics() -> None:
    client, _, calls = _client(_DirectConflictStore())
    response = client.post(
        "/api/v1/variation-program-previews",
        json={
            "image_request": {"prompt": "masterpiece", "image_semantics": {"characters": [{"prompt": "advanced"}]}},
            "program_revision_id": "vpgr_directcompose",
            "prompt_schema_revision_id": "vpsr_testschema",
            "sample_count": 1,
            "idempotency_key": "direct-conflict-preview-1",
        },
    )
    assert response.status_code == 201, response.text
    submitted = client.post(
        "/api/v1/variation-program-previews/vpre_directpreview/submit",
        json={"combination_ids": ["vcom_directcombo"], "idempotency_key": "direct-conflict-submit-1"},
    )
    assert submitted.status_code == 422
    assert calls == []


def test_variation_submit_does_not_apply_recommendation_overlay_twice() -> None:
    scope = _scope()
    store = _RecommendationCanonicalStore()
    prepare_calls: list[dict] = []
    enqueued: list[dict] = []

    async def prepare(payload, current_scope, **kwargs):
        del current_scope, kwargs
        body = payload.model_dump(mode="json")
        prepare_calls.append(body)
        if len(prepare_calls) == 1:
            return {
                **body,
                "prompt": "free draft, recommended overlay",
                "negative_prompt": "actual negative, recommended negative",
                "recommendation_resolution": {"resolved": True, "trace": []},
            }
        return body

    async def enqueue(payload, **kwargs):
        del kwargs
        enqueued.append(dict(payload))
        return {"run_id": "run_recommendation_variation", "image_generation_id": "run_recommendation_variation"}

    app = FastAPI()
    app.include_router(
        create_variation_program_router(
            store,
            lambda: scope,
            prepare_image_request=prepare,
            enqueue_image_request=enqueue,
        )
    )
    client = TestClient(app)
    preview = client.post(
        "/api/v1/variation-program-previews",
        json={
            "image_request": {
                "prompt": "free draft",
                "recommendation_preset_refs": [{"preset_id": "pst_recommendation", "revision": 1}],
                "recommendation_switches": {"model": {"prompt_enabled": True}},
            },
            "program_revision_id": "vpgr_directcompose",
            "prompt_schema_revision_id": "vpsr_testschema",
            "sample_count": 1,
            "master_seed": 4,
            "idempotency_key": "recommendation-preview-1",
        },
    )
    assert preview.status_code == 201, preview.text
    submitted = client.post(
        "/api/v1/variation-program-previews/vpre_directpreview/submit",
        json={"combination_ids": ["vcom_directcombo"], "idempotency_key": "recommendation-submit-1"},
    )
    assert submitted.status_code == 202, submitted.text
    assert len(prepare_calls) == 2
    assert prepare_calls[0]["recommendation_preset_refs"]
    assert not prepare_calls[1]["recommendation_preset_refs"]
    assert prepare_calls[1]["recommendation_switches"]["model"]["prompt_enabled"] is None
    assert not prepare_calls[1]["recommendation_lora_switches"]
    assert enqueued[0]["prompt"] == "free draft, recommended overlay, role contribution"
    assert enqueued[0]["negative_prompt"] == "actual negative, recommended negative, role negative"


@pytest.mark.asyncio
async def test_v2_preview_resolves_server_side_fragment_choice_before_combination() -> None:
    scope = ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )
    store = InMemoryPromptProgramStore()
    program = await store.create_program(scope, builtin_direct_compose_program_input().model_dump(mode="json"), idempotency_key="fragment-program-01")
    schema = await store.create_schema(scope, builtin_prompt_schema_input().model_dump(mode="json"), idempotency_key="fragment-schema-01")
    fragment = await store.create_component(
        scope,
        {
            "component_kind": "fragment",
            "namespace_path": "snippets/server-choice",
            "label": "Server choice",
            "template_source": "{red|blue}",
            "default_category": "positive",
            "metadata": {"kind": "generic", "mode": "one-of-lines"},
        },
        idempotency_key="fragment-component-01",
    )
    revision = fragment["latest_revision"]["component_revision_id"]
    payload = PromptProgramPreviewRequest(
        image_request=ImageGenerationSemanticRequest(
            prompt="",
            prompt_fragments=({"component_id": fragment["component_id"], "component_revision_id": revision},),
        ),
        program_revision_id=program["latest_revision"]["program_revision_id"],
        prompt_schema_revision_id=schema["latest_revision"]["schema_revision_id"],
        requested_party_size=1,
        sample_count=1,
        master_seed=4,
        idempotency_key="fragment-preview-01",
    )
    plans = await _compile_preview_plans(store, scope, payload)
    assert plans is not None and len(plans) == 1
    assert plans[0]["fragment_positive_prompt"] in {"red", "blue"}
    combination = _plan_combinations(plans, payload.image_request, master_seed=4)[0]
    assert combination["positive_prompt"] in {"red", "blue"}
    assert combination["prompt_fragment_provenance"][0]["component_revision_id"] == revision

    from generation_studio.prompt_profiles import PROMPT_PROFILES
    enabled_plans = await _compile_preview_plans(store, scope, payload, profile=PROMPT_PROFILES["anima"])
    enabled = _plan_combinations(enabled_plans, payload.image_request, master_seed=4)[0]
    common = enabled["compiled_plan_json"]["common_execution"]
    assert common["prompt_profile_rules_enabled"] is True
    assert common["prompt_profile_id"] == "anima"
    assert common["prompt_profile_version"] == PROMPT_PROFILES["anima"].profile_version
    assert "prompt_profile_id" not in combination["compiled_plan_json"]["common_execution"]


def test_component_validate_route_precedes_dynamic_component_id() -> None:
    client, store, _ = _client()
    response = client.post("/api/v1/variation-components/validate-template", json={"template_source": "{red|blue}"})
    assert response.status_code == 200
    assert response.json()["valid"] is True
    created = client.post(
        "/api/v1/variation-components",
        json={
            "component_kind": "selectable",
            "role_id": "character",
            "namespace_path": "characters/original/synthetic",
            "label": "Synthetic Character",
            "template_source": "synthetic character",
            "default_category": "character",
            "metadata": {"kind": "character"},
            "idempotency_key": "component-api-1",
        },
    )
    assert created.status_code == 201
    assert store.components


def test_v2_preview_has_no_run_side_effect_and_browser_seed_is_rejected() -> None:
    client, _, calls = _client()
    payload = {
        "image_request": {"prompt": ""},
        "program_revision_id": "vpgr_testprogram",
        "prompt_schema_revision_id": "vpsr_testschema",
        "sample_count": 1,
        "idempotency_key": "program-preview-1",
    }
    response = client.post("/api/v1/variation-program-previews", json=payload)
    assert response.status_code == 201
    assert response.json()["schema_version"] == "2.0"
    assert calls == []
    seeded = client.post(
        "/api/v1/variation-program-previews",
        json={**payload, "idempotency_key": "program-preview-2", "image_request": {"prompt": "", "seed": 4}},
    )
    assert seeded.status_code == 422


def test_v2_submit_accepts_only_saved_combination_ids_and_replays() -> None:
    client, store, calls = _client()
    client.post(
        "/api/v1/variation-program-previews",
        json={
            "image_request": {"prompt": ""},
            "program_revision_id": "vpgr_testprogram",
            "prompt_schema_revision_id": "vpsr_testschema",
            "sample_count": 1,
            "idempotency_key": "program-preview-3",
        },
    )
    body = {"combination_ids": ["vcom_testcombo"], "idempotency_key": "program-submit-1"}
    first = client.post("/api/v1/variation-program-previews/vpre_testpreview/submit", json=body)
    assert first.status_code == 202
    assert len(calls) == 1
    assert store.runs["vcom_testcombo"].startswith("run_")
    second = client.post("/api/v1/variation-program-previews/vpre_testpreview/submit", json=body)
    assert second.status_code == 202
    assert len(calls) == 1


def test_worker_accepts_v2_lineage_but_rejects_raw_template_fields() -> None:
    lineage = {
        "schema_version": "2.0",
        "preview_id": "vpre_abcdefgh",
        "combination_id": "vcom_abcdefgh",
        "program_id": "vpg_abcdefgh",
        "program_revision_id": "vpgr_abcdefgh",
        "prompt_schema_id": "vps_abcdefgh",
        "prompt_schema_revision_id": "vpsr_abcdefgh",
        "program_checksum": "a" * 64,
        "prompt_schema_checksum": "b" * 64,
        "combination_checksum": "c" * 64,
        "compiled_plan_checksum": "e" * 64,
        "compiler_version": "prompt-program-v2",
        "master_seed": 4,
        "sample_seed": 4,
        "trace_checksum": "f" * 64,
        "ordinal": 0,
        "party_size": 1,
        "pose_frame_index": None,
        "pinned_fragments": [],
        "members": [
            {
                "stage_id": "pose",
                "role_id": "pose",
                "slot_index": None,
                "component_id": "vpc_abcdefgh",
                "component_revision_id": "vpcr_abcdefgh",
                "component_checksum": "d" * 64,
                "namespace_path": "poses/synthetic",
                "label": "Synthetic pose",
                "selection_mode": "random",
                "score": {},
            }
        ],
    }
    result = _variation_lineage({"variation_lineage": lineage})
    assert result["schema_version"] == "2.0"
    canonical_schema = _variation_lineage({"variation_lineage": {**lineage, "prompt_schema_id": "vps_default"}})
    assert canonical_schema["prompt_schema_id"] == "vps_default"
    forged = {**lineage, "members": [{"raw_template_source": "forged"}]}
    try:
        _variation_lineage({"variation_lineage": forged})
    except ValueError:
        pass
    else:  # pragma: no cover - defensive assertion
        raise AssertionError("raw V2 lineage fields must fail closed")


def test_worker_rejects_noncanonical_v2_lineage_fields() -> None:
    canonical = {
        "schema_version": "2.0",
        "preview_id": "vpre_abcdefgh",
        "combination_id": "vcom_abcdefgh",
        "program_id": "vpg_abcdefgh",
        "program_revision_id": "vpgr_abcdefgh",
        "prompt_schema_id": "vps_abcdefgh",
        "prompt_schema_revision_id": "vpsr_abcdefgh",
        "program_checksum": "a" * 64,
        "prompt_schema_checksum": "b" * 64,
        "combination_checksum": "c" * 64,
        "compiled_plan_checksum": "e" * 64,
        "compiler_version": "prompt-program-v2",
        "master_seed": 4,
        "sample_seed": 4,
        "trace_checksum": "f" * 64,
        "ordinal": 0,
        "party_size": 1,
        "pose_frame_index": None,
        "pinned_fragments": [],
        "members": [],
    }

    for field in ("trace_checksum", "ordinal", "program_id", "prompt_schema_id"):
        missing = dict(canonical)
        missing.pop(field)
        with pytest.raises(ValueError):
            _variation_lineage({"variation_lineage": missing})

    for version in ("1.0", "3.0"):
        with pytest.raises(ValueError):
            _variation_lineage({"variation_lineage": {**canonical, "schema_version": version}})

    alias_cases = (
        {"shared_component_pins": []},
        {"frames": [{"frame_checksum": "a" * 64}]},
        {"frames": [{"slot_placements": []}]},
        {"frames": [{"nodes": []}]},
        {"members": [{"stage_id": "character", "role_id": "character", "component_id": "vpc_abcdefgh", "component_revision_id": "vpcr_abcdefgh", "namespace_path": "characters/test", "label": "Character", "checksum": "d" * 64}]},
    )
    for aliases in alias_cases:
        with pytest.raises(ValueError):
            _variation_lineage({"variation_lineage": {**canonical, **aliases}})


def test_worker_validates_preset_manifest_lineage() -> None:
    lineage = _preset_lineage({
        "preset_lineage": {
            "preset_ids": ["pst_abcdefgh"],
            "layers": ["pst_abcdefgh"],
            "resolved_checksum": "a" * 64,
            "layer_revisions": [{
                "preset_id": "pst_abcdefgh",
                "revision_id": "psr_abcdefgh",
                "revision": 2,
                "checksum": "b" * 64,
                "stack_order": 0,
            }],
        }
    })
    assert lineage is not None
    assert lineage["layer_revisions"][0]["stack_order"] == 0
    with pytest.raises(ValueError):
        _preset_lineage({"preset_lineage": {**lineage, "layers": ["pst_wrongid"]}})


def test_worker_validates_manual_prompt_fragment_provenance() -> None:
    value = _prompt_fragment_provenance({
        "prompt_fragment_provenance": [{
            "component_id": "vpc_abcdefgh",
            "component_revision_id": "vpcr_abcdefgh",
            "revision": 1,
            "checksum": "a" * 64,
            "namespace": "snippets/colour",
            "selection_order": 0,
        }]
    })
    assert value is not None
    assert value[0]["namespace"] == "snippets/colour"


def test_worker_merges_preset_and_fragment_lineage_into_image_manifest() -> None:
    manifest = ExecutionManifest(
        run_id="run_manifest01",
        scope=ScopeContext(
            principal_id="prn_manifest01",
            session_id="ses_manifest01",
            workspace_id="wsp_manifest01",
            project_id="prj_manifest01",
            role=MembershipRole.WORKER,
        ),
        executor_kind="comfy",
        workflow_definition_id="wfd_manifest01",
        workflow_version_id="wfv_manifest01",
        workflow_hash="a" * 64,
        compiled_graph_hash="b" * 64,
        compiler_version="test",
        purpose="image_generation",
        image_selection=ImageExecutionSelection(engine_id="comfy", family_id="sdxl", model_id="imd_manifest01"),
    )
    enriched = _with_variation_provenance(
        manifest,
        {
            "preset_lineage": {
                "preset_ids": ["pst_manifest01"],
                "layers": ["pst_manifest01"],
                "resolved_checksum": "c" * 64,
                "layer_revisions": [{"preset_id": "pst_manifest01", "revision_id": "psr_manifest01", "revision": 1, "checksum": "d" * 64, "stack_order": 0}],
            },
            "prompt_fragment_provenance": [{"component_id": "vpc_manifest01", "component_revision_id": "vpcr_manifest01", "revision": 1, "checksum": "e" * 64, "namespace": "snippets/test", "selection_order": 0}],
        },
    )
    assert enriched.provenance["presets"]["layer_revisions"][0]["revision_id"] == "psr_manifest01"
    assert enriched.provenance["prompt_fragments"][0]["selection_order"] == 0


@pytest.mark.asyncio
async def test_nested_fragment_provenance_is_carried_into_combination() -> None:
    store = InMemoryPromptProgramStore()
    scope = ScopeContext(
        principal_id="prn_nested_api1",
        session_id="ses_nested_api1",
        workspace_id="wsp_nested_api1",
        project_id="prj_nested_api1",
        role=MembershipRole.OWNER,
    )

    child = await store.create_component(
        scope,
        {
            "component_kind": "fragment",
            "namespace_path": "snippets/nested",
            "revision": {
                "label": "Nested",
                "template_source": "nested text",
                "default_category": "quality",
            },
        },
        idempotency_key="nested-child-create-01",
    )
    parent = await store.create_component(
        scope,
        {
            "component_kind": "fragment",
            "namespace_path": "snippets/parent",
            "revision": {
                "label": "Parent",
                "template_source":
                    "parent, __snippets/nested__",
                "default_category": "quality",
            },
        },
        idempotency_key="nested-parent-create-01",
    )

    program = await store.create_program(
        scope,
        builtin_direct_compose_program_input().model_dump(
            mode="json"
        ),
        idempotency_key="nested-program-01",
    )
    schema = await store.create_schema(
        scope,
        builtin_prompt_schema_input().model_dump(mode="json"),
        idempotency_key="nested-schema-01",
    )

    parent_revision = parent["latest_revision"]
    payload = PromptProgramPreviewRequest(
        image_request=ImageGenerationSemanticRequest(
            prompt="manual",
            prompt_fragments=({
                "component_id": parent["component_id"],
                "component_revision_id":
                    parent_revision["component_revision_id"],
            },),
        ),
        program_revision_id=(
            program["latest_revision"]["program_revision_id"]
        ),
        prompt_schema_revision_id=(
            schema["latest_revision"]["schema_revision_id"]
        ),
        requested_party_size=1,
        sample_count=1,
        master_seed=9,
        idempotency_key="nested-preview-01",
    )

    plans = await _compile_preview_plans(store, scope, payload)
    assert plans is not None and len(plans) == 1

    provenance = plans[0]["prompt_fragment_provenance"]
    assert {
        item["namespace"]
        for item in provenance
    } == {
        "snippets/parent",
        "snippets/nested",
    }

    combination = _plan_combinations(
        plans,
        payload.image_request,
        master_seed=9,
    )[0]
    assert combination["positive_prompt"].startswith(
        "manual, parent, nested text"
    )
    assert {
        item["namespace"]
        for item in combination["prompt_fragment_provenance"]
    } == {
        "snippets/parent",
        "snippets/nested",
    }


def test_worker_accepts_top_level_and_nested_fragment_lineage() -> None:
    value = _prompt_fragment_provenance({
        "prompt_fragment_provenance": [
            {
                "component_id": "vpc_top_level01",
                "component_revision_id": "vpcr_top_level01",
                "revision": 1,
                "checksum": "a" * 64,
                "namespace": "snippets/top",
                "selection_order": 0,
            },
            {
                "component_id": "vpc_nested_ref01",
                "component_revision_id": "vpcr_nested_ref01",
                "revision": 3,
                "checksum": "b" * 64,
                "namespace": "snippets/nested",
                "selection_order": 1,
            },
        ],
    })

    assert value is not None
    assert [
        item["component_revision_id"]
        for item in value
    ] == [
        "vpcr_top_level01",
        "vpcr_nested_ref01",
    ]


def test_submit_restores_saved_profile_for_character_and_provenance() -> None:
    class ProfileStore(_DirectStore):
        async def create_preview(self, scope, payload, **kwargs):
            row = await super().create_preview(scope, payload, **kwargs)
            row["combinations"][0]["compiled_plan_json"] = {
                "renderer_target": "stable_diffusion",
                "renderer_version": "typed-prompt-v1",
                "common_execution": {"prompt_profile_rules_enabled": True, "prompt_profile_id": "anima", "prompt_profile_version": "1"},
                "structured": {"slots": [{"slot_index": 0, "positive_atoms": [{"atom_key": "artist", "text": "artist:name", "category": "artist"}]}]},
            }
            return row

    scope = _scope()
    store = ProfileStore()
    captured = []

    async def prepare(payload, current_scope, **kwargs):
        return payload.model_dump(mode="json")

    async def enqueue(payload, **kwargs):
        captured.append((payload, kwargs["server_provenance"]))
        return {"run_id": "run_profile", "image_generation_id": "run_profile"}

    app = FastAPI()
    app.include_router(create_variation_program_router(store, lambda: scope, prepare_image_request=prepare, enqueue_image_request=enqueue))
    client = TestClient(app)
    preview = client.post("/api/v1/variation-program-previews", json={
        "image_request": {"prompt": "base"}, "program_revision_id": "vpgr_directcompose",
        "prompt_schema_revision_id": "vpsr_testschema", "sample_count": 1,
        "idempotency_key": "profile-submit-preview",
    })
    assert preview.status_code == 201, preview.text
    submitted = client.post("/api/v1/variation-program-previews/vpre_directpreview/submit", json={
        "combination_ids": ["vcom_directcombo"], "idempotency_key": "profile-submit-run",
    })
    assert submitted.status_code == 202, submitted.text
    assert captured[0][0]["image_semantics"]["characters"][0]["prompt"] == "@name"
    assert {key: captured[0][1][key] for key in ("prompt_profile_rules_enabled", "prompt_profile_id", "prompt_profile_version")} == {
        "prompt_profile_rules_enabled": True, "prompt_profile_id": "anima", "prompt_profile_version": "1",
    }
