from __future__ import annotations

import asyncio

import generation_studio.variation_starter_library as starter_library
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from generation_studio.domain import MembershipRole, ScopeContext

import apps.api.variation_program_routes as routes
from apps.api.variation_program_routes import create_variation_program_router


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id="prn_variation_bundle_api",
        session_id="ses_variation_bundle_api",
        workspace_id="wsp_variation_bundle_api",
        project_id="prj_variation_bundle_api",
        role=MembershipRole.OWNER,
    )


def _author_scope() -> ScopeContext:
    return ScopeContext(
        principal_id="prn_variation_bundle_author",
        session_id="ses_variation_bundle_author",
        workspace_id="wsp_2eae928f43edd976600dc2c9",
        project_id="prj_d9a9570a679a17da296d4584",
        role=MembershipRole.OWNER,
    )


class _Store:
    async def list_components(self, scope, **kwargs):
        return [
            {
                "component_id": "vpc_bundle_character",
                "component_kind": "selectable",
                "role_id": "character",
                "namespace_path": "builtin/character/bundle-test",
                "status": "active",
                "latest_revision_id": "vpcr_bundle_character_v1",
                "revisions": [{"component_revision_id": "vpcr_bundle_character_v1", "revision": 1, "label": "Bundle Character"}],
            },
            {
                "component_id": "vpc_bundle_fragment",
                "component_kind": "fragment",
                "role_id": None,
                "namespace_path": "builtin/snippet/bundle-test",
                "status": "active",
                "latest_revision_id": "vpcr_bundle_fragment_v1",
                "revisions": [{"component_revision_id": "vpcr_bundle_fragment_v1", "revision": 1, "label": "Bundle Fragment"}],
            },
        ]


class _AuthoritativeStore:
    async def list_components(self, scope, **kwargs):
        assert scope.workspace_id == "wsp_2eae928f43edd976600dc2c9"
        assert scope.project_id == "prj_d9a9570a679a17da296d4584"
        return [
            {
                "component_id": "vpc_aDjR5PwKrKfPuaUcelrt1Lg7",
                "component_kind": "selectable",
                "role_id": "pose",
                "namespace_path": "builtin/pose/1-person/standing",
                "status": "active",
                "revisions": [{
                    "component_revision_id": "vpcr_a4I9ZrCLK06DuLoawDzxfT7l",
                    "revision": 1,
                    "label": "立つ",
                }],
            },
            {
                "component_id": "vpc_DotHKqhpC59sgInmuVN7wOO1",
                "component_kind": "selectable",
                "role_id": "situation",
                "namespace_path": "builtin/situation/quiet",
                "status": "active",
                "revisions": [{
                    "component_revision_id": "vpcr_HcMKUYOh7UIOmpQpYe-v1uX_",
                    "revision": 1,
                    "label": "静かな時間",
                }],
            },
            {
                "component_id": "vpc_CI-0dOXpf8LMfVafxF0YcIbc",
                "component_kind": "selectable",
                "role_id": "camera",
                "namespace_path": "builtin/camera/portrait",
                "status": "active",
                "revisions": [{
                    "component_revision_id": "vpcr_uC6YV0xx_60U46ChNLM3Ac3Y",
                    "revision": 1,
                    "label": "顔のアップ",
                }],
            },
            {
                "component_id": "vpc_AlO0AhTFqVxB6d4DE2t8EST6",
                "component_kind": "selectable",
                "role_id": "expression",
                "namespace_path": "builtin/expression/neutral",
                "status": "active",
                "revisions": [{
                    "component_revision_id": "vpcr_634AQRZwxMCDNLlOEU_cqZOX",
                    "revision": 1,
                    "label": "自然な表情",
                }],
            },
            {
                "component_id": "vpc_LiEMx6rtv5oZizHYBgw_k_7P",
                "component_kind": "fragment",
                "role_id": None,
                "namespace_path": "builtin/snippet/quality/analog-film",
                "status": "active",
                "revisions": [{
                    "component_revision_id": "vpcr_8uK_JJ72uxXkATR7guEiLttm",
                    "revision": 1,
                    "label": "アナログフィルム",
                }],
            },
        ]


def _client() -> TestClient:
    app = FastAPI()
    app.include_router(create_variation_program_router(_Store(), lambda: _scope()))
    return TestClient(app)


def _author_client(scope: ScopeContext | None = None) -> TestClient:
    app = FastAPI()
    app.include_router(create_variation_program_router(_AuthoritativeStore(), lambda: scope or _author_scope()))
    return TestClient(app)


def _author_records() -> list[dict]:
    return routes._bundle_component_records(
        asyncio.run(_AuthoritativeStore().list_components(_author_scope()))
    )


def _author_definition() -> dict:
    return next(
        item
        for item in starter_library.starter_prompt_bundles()
        if item.get("id") == "bundle-quiet-standing-portrait-film-v1"
    )


def test_scene_sets_are_authenticated_ordered_read_projection() -> None:
    response = _client().get("/api/v1/variation-scene-sets")
    assert response.status_code == 200
    rows = response.json()
    assert rows
    assert rows[0]["namespace_prefix"] == "builtin/situation/set-romantic-bedroom"
    assert rows[0]["steps"][:2] == ["rb-01-clothed", "rb-02-seduction"]


def test_prompt_bundle_resolves_catalog_identity_without_prompt_text(monkeypatch) -> None:
    monkeypatch.setattr(
        routes,
        "starter_prompt_bundles",
        lambda: [{
            "id": "bundle-test",
            "label": "Bundle Test",
            "description": "identity-only test",
            "party_size": 1,
            "role_overrides": [{"role_id": "character", "slot_index": 0, "namespace_path": "builtin/character/bundle-test", "revision": 1}],
            "fragments": [{"namespace_path": "builtin/snippet/bundle-test", "revision": 1}],
        }],
    )
    response = _client().get("/api/v1/variation-prompt-bundles")
    assert response.status_code == 200
    row = response.json()[0]
    assert row["available"] is True
    assert row["role_overrides"][0]["fixed_component_revision_id"] == "vpcr_bundle_character_v1"
    assert row["role_overrides"][0]["component"]["component_id"] == "vpc_bundle_character"
    assert row["fragments"][0]["component_revision_id"] == "vpcr_bundle_fragment_v1"
    assert "template_source" not in response.text


def test_prompt_bundle_unknown_revision_is_visible_unavailable_and_empty(monkeypatch) -> None:
    monkeypatch.setattr(
        routes,
        "starter_prompt_bundles",
        lambda: [{
            "id": "bundle-unavailable",
            "label": "Unavailable Bundle",
            "role_overrides": [{"role_id": "character", "namespace_path": "builtin/character/bundle-test", "revision": 99}],
        }],
    )
    response = _client().get("/api/v1/variation-prompt-bundles")
    assert response.status_code == 200
    row = response.json()[0]
    assert row["available"] is False
    assert "component_revision_not_found" in row["unavailable_reasons"]
    assert row["role_overrides"] == []
    assert row["fragments"] == []


def test_optional_bundle_loader_distinguishes_missing_parse_and_unsupported_version(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(starter_library, "_LIBRARY_DIR", tmp_path)
    missing = starter_library.starter_prompt_bundle_catalog()
    assert missing == {"status": "missing", "reason": "bundles_file_missing", "bundles": []}

    (tmp_path / "bundles.json").write_text("{", encoding="utf-8")
    parse_failed = starter_library.starter_prompt_bundle_catalog()
    assert parse_failed["status"] == "parse_failed"
    assert parse_failed["reason"] != missing["reason"]
    assert parse_failed["bundles"] == []

    (tmp_path / "bundles.json").write_text('{"schema_version": 99, "bundles": []}', encoding="utf-8")
    unsupported = starter_library.starter_prompt_bundle_catalog()
    assert unsupported == {"status": "unsupported_version", "reason": "bundles_schema_version_unsupported", "bundles": []}
    assert starter_library.starter_prompt_bundles() == []


def test_authoritative_bundle_definition_resolves_immutable_identity_under_declared_scope() -> None:
    definitions = starter_library.starter_prompt_bundles()
    definition = next(
        item
        for item in definitions
        if item.get("id") == "bundle-quiet-standing-portrait-film-v1"
    )
    assert definition["scope"] == {
        "workspace_id": "wsp_2eae928f43edd976600dc2c9",
        "project_id": "prj_d9a9570a679a17da296d4584",
    }

    response = _author_client().get("/api/v1/variation-prompt-bundles")
    assert response.status_code == 200
    row = next(item for item in response.json() if item["id"] == definition["id"])
    assert row["available"] is True
    assert row["party_size"] == 1
    assert [item["fixed_component_revision_id"] for item in row["role_overrides"]] == [
        "vpcr_a4I9ZrCLK06DuLoawDzxfT7l",
        "vpcr_HcMKUYOh7UIOmpQpYe-v1uX_",
        "vpcr_uC6YV0xx_60U46ChNLM3Ac3Y",
        "vpcr_634AQRZwxMCDNLlOEU_cqZOX",
    ]
    assert row["role_overrides"][3]["slot_index"] == 0
    assert row["fragments"][0]["component_revision_id"] == "vpcr_8uK_JJ72uxXkATR7guEiLttm"


def test_prompt_bundle_scope_mismatch_is_unavailable_and_empty(monkeypatch) -> None:
    monkeypatch.setattr(
        routes,
        "starter_prompt_bundles",
        lambda: [{
            "id": "bundle-scoped",
            "label": "Scoped Bundle",
            "scope": {"workspace_id": "wsp_other", "project_id": "prj_other"},
            "party_size": 1,
            "role_overrides": [{
                "stage_id": "pose",
                "role_id": "pose",
                "component_id": "vpc_aDjR5PwKrKfPuaUcelrt1Lg7",
                "component_revision_id": "vpcr_a4I9ZrCLK06DuLoawDzxfT7l",
            }],
        }],
    )
    response = _author_client().get("/api/v1/variation-prompt-bundles")
    assert response.status_code == 200
    row = response.json()[0]
    assert row["available"] is False
    assert "bundle_scope_mismatch" in row["unavailable_reasons"]
    assert row["role_overrides"] == []
    assert row["fragments"] == []


@pytest.mark.parametrize(
    ("scope_field", "scope_value"),
    [
        ("project_id", "prj_other_authoritative_project"),
        ("workspace_id", "wsp_other_authoritative_workspace"),
    ],
)
def test_authoritative_bundle_scope_rejects_cross_scope_with_all_identity_records(
    scope_field: str,
    scope_value: str,
) -> None:
    definition = _author_definition()
    scope = ScopeContext.model_validate({
        **_author_scope().model_dump(mode="json"),
        scope_field: scope_value,
    })
    projection = routes._resolve_prompt_bundle(definition, _author_records(), scope=scope)
    assert projection is not None
    assert projection.available is False
    assert projection.unavailable_reasons == ("bundle_scope_mismatch",)
    assert projection.role_overrides == ()
    assert projection.fragments == ()


def test_prompt_bundle_scoped_definition_without_resolver_scope_is_unavailable() -> None:
    definition = {
        "id": "bundle-scope-required",
        "label": "Scope Required",
        "scope": {
            "workspace_id": "wsp_2eae928f43edd976600dc2c9",
            "project_id": "prj_d9a9570a679a17da296d4584",
        },
    }
    projection = routes._resolve_prompt_bundle(definition, (), scope=None)
    assert projection is not None
    assert projection.available is False
    assert projection.unavailable_reasons == ("bundle_scope_unavailable",)
    assert projection.role_overrides == ()
    assert projection.fragments == ()


def test_prompt_bundle_immutable_revision_does_not_fallback_to_numeric_revision(monkeypatch) -> None:
    monkeypatch.setattr(
        routes,
        "starter_prompt_bundles",
        lambda: [{
            "id": "bundle-wrong-immutable-revision",
            "label": "Wrong Revision",
            "party_size": 1,
            "role_overrides": [{
                "stage_id": "pose",
                "role_id": "pose",
                "namespace_path": "builtin/pose/1-person/standing",
                "component_id": "vpc_aDjR5PwKrKfPuaUcelrt1Lg7",
                "component_revision_id": "vpcr_wrong_revision",
                "revision": 1,
            }],
        }],
    )
    response = _author_client().get("/api/v1/variation-prompt-bundles")
    row = response.json()[0]
    assert row["available"] is False
    assert "component_revision_not_found" in row["unavailable_reasons"]
    assert row["role_overrides"] == []


def test_prompt_bundle_duplicate_role_slot_and_fragment_make_bundle_unavailable(monkeypatch) -> None:
    monkeypatch.setattr(
        routes,
        "starter_prompt_bundles",
        lambda: [{
            "id": "bundle-duplicates",
            "label": "Duplicate Roles",
            "party_size": 1,
            "role_overrides": [
                {
                    "stage_id": "expression",
                    "role_id": "expression",
                    "slot_index": 0,
                    "component_id": "vpc_AlO0AhTFqVxB6d4DE2t8EST6",
                    "component_revision_id": "vpcr_634AQRZwxMCDNLlOEU_cqZOX",
                },
                {
                    "stage_id": "expression-alias",
                    "role_id": "expression",
                    "slot_index": 0,
                    "component_id": "vpc_AlO0AhTFqVxB6d4DE2t8EST6",
                    "component_revision_id": "vpcr_634AQRZwxMCDNLlOEU_cqZOX",
                },
            ],
            "fragments": [
                {
                    "namespace_path": "builtin/snippet/quality/analog-film",
                    "component_id": "vpc_LiEMx6rtv5oZizHYBgw_k_7P",
                    "component_revision_id": "vpcr_8uK_JJ72uxXkATR7guEiLttm",
                },
                {
                    "namespace_path": "builtin/snippet/quality/analog-film",
                    "component_id": "vpc_LiEMx6rtv5oZizHYBgw_k_7P",
                    "component_revision_id": "vpcr_8uK_JJ72uxXkATR7guEiLttm",
                },
            ],
        }],
    )
    response = _author_client().get("/api/v1/variation-prompt-bundles")
    row = response.json()[0]
    assert row["available"] is False
    assert "duplicate_role_override" in row["unavailable_reasons"]
    assert "duplicate_fragment" in row["unavailable_reasons"]
    assert row["role_overrides"] == []
    assert row["fragments"] == []


def test_prompt_bundle_party_one_rejects_expression_slot_one(monkeypatch) -> None:
    monkeypatch.setattr(
        routes,
        "starter_prompt_bundles",
        lambda: [{
            "id": "bundle-invalid-slot",
            "label": "Invalid Slot",
            "party_size": 1,
            "role_overrides": [{
                "stage_id": "expression",
                "role_id": "expression",
                "slot_index": 1,
                "component_id": "vpc_AlO0AhTFqVxB6d4DE2t8EST6",
                "component_revision_id": "vpcr_634AQRZwxMCDNLlOEU_cqZOX",
            }],
        }],
    )
    response = _author_client().get("/api/v1/variation-prompt-bundles")
    row = response.json()[0]
    assert row["available"] is False
    assert "slot_index_out_of_party_size" in row["unavailable_reasons"]
    assert row["role_overrides"] == []
