"""Qwen の Postgres verify 契約を検証する。"""

import os
from types import SimpleNamespace

import pytest
from generation_studio import workflow
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.qwen_image21_comfy_profiles import QWEN_IMAGE21_COMFY_PROFILES
from generation_studio.qwen_image21_comfy_workflows import qwen_image21_comfy_workflow_definition
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from tests.backend.test_qwen_image21_comfy_verification import case


def scope():
    return ScopeContext(
        principal_id="prn_core_contract_editor",
        session_id="ses_qwen_registration",
        workspace_id="wsp_core_contract_fixture",
        project_id="prj_core_contract_fixture",
        role=MembershipRole.OWNER,
    )


@pytest.mark.asyncio
async def test_postgres_passes_immutable_to_runtime_verifier(monkeypatch):
    profile = next(iter(QWEN_IMAGE21_COMFY_PROFILES.values()))
    item, evidence, _, cap, _ = case(profile, 0)
    version = SimpleNamespace(
        id="wfv_test",
        immutable=True,
        compiled_graph_hash=item["compiled_graph_hash"],
        compiled_graph_json=item["compiled_graph"],
        definition_hash=item["definition_hash"],
        studio_definition_json=item["studio_definition"],
    )

    class Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    class Adapter:
        async def capabilities(self):
            return cap

    registry = workflow.PostgresWorkflowRegistry(lambda: Session())

    async def replay(*args):
        return None

    async def load(*args, **kwargs):
        return version, object(), []

    class Seen(Exception):
        pass

    async def verify(passed, *args, **kwargs):
        assert passed["immutable"] is True
        raise Seen

    monkeypatch.setattr(registry, "_replay", replay)
    monkeypatch.setattr(registry, "_load_version", load)
    monkeypatch.setattr(workflow, "_assert_immutable_hashes", lambda version: None)
    monkeypatch.setattr(workflow, "_missing_capabilities", lambda *args: [])
    monkeypatch.setattr(workflow, "_verify_runtime_evidence", verify)
    with pytest.raises(Seen):
        await registry.verify(
            scope(), version.id, evidence, adapter=Adapter(), idempotency_key="qwen-verify-test"
        )


@pytest.mark.skipif(
    not os.environ.get("GENERATION_STUDIO_TEST_DATABASE_URL"),
    reason="専用 PostgreSQL runner が必要",
)
@pytest.mark.parametrize("profile", list(QWEN_IMAGE21_COMFY_PROFILES.values()))
@pytest.mark.parametrize("operation", ["t2i", "image_edit"])
@pytest.mark.asyncio
async def test_qwen_postgres_verify(profile, operation, monkeypatch):
    import generation_studio.qwen_image21_comfy_verification as verifier

    url = make_url(os.environ["GENERATION_STUDIO_TEST_DATABASE_URL"])
    assert url.host == "127.0.0.1" and url.database == "core_contract_fixture"
    engine = create_async_engine(url)

    async def ready(*args, **kwargs):
        return {"ready": True, "runtime_roots_attested": True}

    monkeypatch.setattr(verifier, "verify_qwen_image21_comfy_adapter_runtime", ready)
    try:
        registry = workflow.PostgresWorkflowRegistry(
            async_sessionmaker(engine, expire_on_commit=False)
        )
        definition = qwen_image21_comfy_workflow_definition(profile, operation)
        key = f"qwen-reg-{profile.key}-{operation}"
        row = await registry.create_definition(
            scope(), definition.model_dump(mode="json"), idempotency_key=key
        )
        _, evidence, _, _, adapter = case(profile, int(operation == "image_edit"))
        result = await registry.verify(
            scope(),
            row["workflow_version_id"],
            evidence,
            adapter=adapter,
            idempotency_key=key + "-verify",
        )
        assert result["verification"] == "verified" and result["active"] is True
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_real_comfy_prompt_array_is_accepted(monkeypatch):
    import generation_studio.qwen_image21_comfy_verification as verifier

    profile = next(iter(QWEN_IMAGE21_COMFY_PROFILES.values()))
    item, _, history, cap, adapter = case(profile, 0)
    graph = history.pop("prompt_graph")
    history["prompt"] = [1, "prompt-id", graph, {}, []]

    async def ready(*args, **kwargs):
        return {"ready": True, "runtime_roots_attested": True}

    monkeypatch.setattr(verifier, "verify_qwen_image21_comfy_adapter_runtime", ready)
    await verifier.verify_qwen_image21_comfy_history(item, history, adapter, cap)


@pytest.mark.parametrize("profile", list(QWEN_IMAGE21_COMFY_PROFILES.values()), ids=lambda p: p.key)
def test_edit_reference_placeholder_skips_live_loadimage_enum(profile):
    """登録 template の参照 placeholder は live の LoadImage enum に存在しない。"""
    from generation_studio.comfy import ComfyCapabilities

    definition = qwen_image21_comfy_workflow_definition(profile, "image_edit")
    assert definition.graph_template["100"]["inputs"]["image"] == "*studio_qwen_image21_reference_1*.png"
    caps = ComfyCapabilities(
        server_version="test",
        object_info_hash="0" * 64,
        node_inputs={"LoadImage": ("image",)},
        node_input_enums={"LoadImage": {"image": ("real_upload.png",)}},
    )
    assert "LoadImage.image" not in workflow._missing_graph_inputs(definition, caps)


def test_other_loadimage_values_still_require_live_enum():
    from generation_studio.comfy import ComfyCapabilities

    profile = next(iter(QWEN_IMAGE21_COMFY_PROFILES.values()))
    definition = qwen_image21_comfy_workflow_definition(profile, "image_edit")
    caps = ComfyCapabilities(
        server_version="test",
        object_info_hash="0" * 64,
        node_inputs={"LoadImage": ("image",)},
        node_input_enums={"LoadImage": {"image": ("real_upload.png",)}},
    )
    for value in ("*studio_qwen_image21_reference_2*.png", "missing.png", "studio_qwen_image21_reference_1.png"):
        changed = definition.model_copy(deep=True)
        changed.graph_template["100"]["inputs"]["image"] = value
        assert "LoadImage.image" in workflow._missing_graph_inputs(changed, caps)
