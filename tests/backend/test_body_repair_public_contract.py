from __future__ import annotations

from apps.api.main import create_app
from generation_studio.comfy import FakeComfyAdapter
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.queue import InMemoryRunQueue


FORBIDDEN_BODY_REPAIR_PUBLIC_FIELDS = {
    "scope",
    "session_id",
    "principal_id",
    "workspace_id",
    "project_id",
    "role",
    "policy_version",
    "storage_key",
}

FORBIDDEN_PLAN_FIELDS = {
    *FORBIDDEN_BODY_REPAIR_PUBLIC_FIELDS,
    "graph",
    "workflow",
    "model_path",
    "provider_id",
    "model_id",
}
FORBIDDEN_SCHEMA_REF_SUFFIXES = (
    "/ScopeContext",
    "/AuthContext",
    "/SessionResponse",
    "/ScopeResponse",
)


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id="prn_12345678",
        session_id="ses_12345678",
        workspace_id="wsp_12345678",
        project_id="prj_12345678",
        role=MembershipRole.OWNER,
    )


def _openapi_components() -> dict[str, object]:
    app = create_app(
        queue=InMemoryRunQueue(),
        scope=_scope(),
        adapter=FakeComfyAdapter(),
    )
    return app.openapi()["components"]["schemas"]


def _assert_safe_schema_tree(
    schema: object,
    components: dict[str, object],
    *,
    seen: set[str] | None = None,
) -> None:
    """Walk Body Repair schema fields and refs, not human descriptions."""

    if seen is None:
        seen = set()
    if not isinstance(schema, dict):
        return

    ref = schema.get("$ref")
    if isinstance(ref, str):
        assert not ref.endswith(FORBIDDEN_SCHEMA_REF_SUFFIXES), ref
        prefix = "#/components/schemas/"
        if ref.startswith(prefix):
            target = ref[len(prefix) :]
            if target not in seen:
                seen.add(target)
                _assert_safe_schema_tree(
                    components.get(target),
                    components,
                    seen=seen,
                )

    properties = schema.get("properties")
    if isinstance(properties, dict):
        assert set(properties).isdisjoint(FORBIDDEN_BODY_REPAIR_PUBLIC_FIELDS), properties
        for child in properties.values():
            _assert_safe_schema_tree(child, components, seen=seen)

    for key in ("items", "anyOf", "oneOf", "allOf", "not", "additionalProperties"):
        value = schema.get(key)
        if isinstance(value, list):
            for child in value:
                _assert_safe_schema_tree(child, components, seen=seen)
        else:
            _assert_safe_schema_tree(value, components, seen=seen)


def test_body_repair_openapi_does_not_expose_scope_identity() -> None:
    components = _openapi_components()
    body_repair_schema_names = {
        "BodyRepairCapability",
        "BodyRepairCapabilityIssue",
        "BodyRepairCreateRequest",
        "BodyRepairGenerateRequest",
        "BodyRepairGenerateSettings",
        "BodyRepairMaskRequest",
        "BodyRepairPerson",
        "BodyRepairPlanSnapshot",
        "BodyRepairTargetRequest",
    }

    for name in body_repair_schema_names:
        assert name in components, name
        _assert_safe_schema_tree(components[name], components)


def test_body_repair_plan_schema_has_only_canonical_media_routes() -> None:
    plan = _openapi_components()["BodyRepairPlanSnapshot"]
    properties = plan["properties"]

    assert "source_content_url" in properties
    assert "observed_mask_content_url" in properties
    assert "inferred_mask_content_url" in properties
    assert "auto_mask_content_url" in properties
    assert "final_mask_content_url" in properties
    assert "overlay_content_url" in properties

    assert set(properties).isdisjoint(FORBIDDEN_PLAN_FIELDS)
    _assert_safe_schema_tree(plan, _openapi_components())
