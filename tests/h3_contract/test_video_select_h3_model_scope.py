from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.h3_contract.h3_graph_fixtures import h3_native_t2va_graph

SPEC = importlib.util.spec_from_file_location(
    "video_select_h3_model",
    Path(__file__).resolve().parents[2] / "scripts/video-select-h3-model.py",
)
assert SPEC and SPEC.loader
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def profile(id, conditioning="MiniMaxH3ReferenceToVideo"):
    return SimpleNamespace(
        id=id,
        workflow_selector_id="sel-" + id,
        workflow_version_id="wf-" + id,
        render_profile_id="render-" + id,
        generation_model_ids_json=["gmd_old"],
        conditioning=conditioning,
    )


def capability(id, *profiles, models=None):
    return SimpleNamespace(
        id=id,
        workflow_selector_ids_json=[p.workflow_selector_id for p in profiles],
        workflow_version_ids_json=[p.workflow_version_id for p in profiles],
        render_profile_ids_json=[p.render_profile_id for p in profiles],
        generation_model_ids_json=["gmd_old"] if models is None else models,
    )


class Session:
    def __init__(self, profiles, capabilities):
        self.profiles, self.capabilities, self.commits = profiles, capabilities, 0

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return None

    async def scalars(self, statement):
        entity = statement.column_descriptions[0]["entity"]
        values = self.profiles if entity is module.VideoProfileRecord else self.capabilities
        return SimpleNamespace(all=lambda: values)

    async def scalar(self, statement):
        params = statement.compile().params
        wf = next(v for k, v in params.items() if k.startswith("id_"))
        p = next(p for p in self.profiles if p.workflow_version_id == wf)
        graph = h3_native_t2va_graph()
        graph["6"]["class_type"] = p.conditioning
        graph["1"]["inputs"]["unet_name"] = "older-default.safetensors"
        return SimpleNamespace(
            id=wf, immutable=True, compiled_graph_hash="b" * 64, compiled_graph_json=graph
        )

    async def commit(self):
        self.commits += 1


@pytest.fixture
def setup(monkeypatch):
    target, turbo, unrelated = (
        profile("ref"),
        profile("turbo", "MiniMaxH3ImageToVideo"),
        profile("other"),
    )
    shared, other = capability("shared", target, turbo), capability("other-cap", unrelated)
    session = Session([target, turbo, unrelated], [shared, other])

    class Engine:
        async def dispose(self):
            pass

    async def resolve(*args):
        return SimpleNamespace(model_id="gmd_new", label="model")

    monkeypatch.setattr(module, "_resolve_live_model", resolve)
    monkeypatch.setattr(module, "_database_url", lambda _: "unused")
    monkeypatch.setattr(module, "create_engine", lambda _: Engine())
    monkeypatch.setattr(module, "async_sessionmaker", lambda *args, **kwargs: lambda: session)
    return session, target, turbo, unrelated, shared, other


async def bind(ids, *, dry_run=False, conditioning="ref2va"):
    return await module._bind(
        {"workspace_id": "w", "project_id": "p"},
        "model",
        dry_run=dry_run,
        profile_ids=ids,
        conditioning=conditioning,
    )


@pytest.mark.asyncio
async def test_explicit_scope_appends_preserving_other_profiles_and_shared_capability(setup):
    session, target, turbo, unrelated, shared, other = setup
    result = await bind(["ref"])
    assert target.generation_model_ids_json == ["gmd_old", "gmd_new"]
    assert turbo.generation_model_ids_json == unrelated.generation_model_ids_json == ["gmd_old"]
    assert shared.generation_model_ids_json == ["gmd_old", "gmd_new"]
    assert other.generation_model_ids_json == ["gmd_old"]
    assert result["profiles"] == ["ref"] and result["capabilities"] == ["shared"]
    await bind(["ref"])
    assert (
        target.generation_model_ids_json
        == shared.generation_model_ids_json
        == ["gmd_old", "gmd_new"]
    )
    assert session.commits == 2


@pytest.mark.asyncio
async def test_dry_run_and_invalid_scope_do_not_change_rows(setup):
    session, target, turbo, _, shared, _ = setup
    await bind(["ref"], dry_run=True)
    assert target.generation_model_ids_json == shared.generation_model_ids_json == ["gmd_old"]
    for ids in ([], ["ref", "ref"], ["unknown"], ["turbo"]):
        with pytest.raises(RuntimeError):
            await bind(ids)
    assert session.commits == 0
    assert turbo.generation_model_ids_json == ["gmd_old"]


@pytest.mark.asyncio
async def test_empty_capability_does_not_grant_access(setup):
    _, target, _, _, shared, _ = setup
    shared.generation_model_ids_json = []
    with pytest.raises(RuntimeError, match="no matching verified capability"):
        await bind(["ref"])
    assert target.generation_model_ids_json == ["gmd_old"]
    assert shared.generation_model_ids_json == []


@pytest.mark.asyncio
async def test_shared_capability_cannot_enable_unrestricted_other_profile(setup):
    session, target, turbo, _, shared, _ = setup
    turbo.generation_model_ids_json = []
    with pytest.raises(RuntimeError, match="unrestricted unselected profile"):
        await bind(["ref"])
    assert target.generation_model_ids_json == shared.generation_model_ids_json == ["gmd_old"]
    assert session.commits == 0
