from __future__ import annotations

import hashlib
import io
from types import SimpleNamespace
from typing import Any

import pytest
from generation_studio.domain import (
    ExecutionManifest,
    ImageExecutionSelection,
    MembershipRole,
    ScopeContext,
)
from generation_studio.moss_image_profiles import (
    MOSS_KALOSCOPE_ENGINE_ID,
    MOSS_KALOSCOPE_REFERENCE_PROFILE,
)
from generation_studio.moss_image_workflows import build_moss_image_graph
from PIL import Image

from apps.worker.runner import StudioWorker


def _fixture_image() -> bytes:
    stream = io.BytesIO()
    Image.new("RGB", (8, 8), (90, 40, 160)).save(stream, format="PNG")
    return stream.getvalue()


class _RunStore:
    def __init__(self, checksum: str, payload: bytes, *, project_id: str = "prj_kaloscope_ref") -> None:
        self.checksum = checksum
        self.payload = payload
        self.project_id = project_id

    async def resolve_asset_metadata(self, scope: ScopeContext, asset_id: str) -> Any:
        return SimpleNamespace(
            asset_id=asset_id,
            workspace_id=scope.workspace_id,
            project_id=self.project_id,
            checksum=self.checksum,
            mime_type="image/png",
            state="ready",
            storage_key="cas/ref",
            byte_size=len(self.payload),
        )


class _Storage:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload

    def open(self, _key: str):
        return io.BytesIO(self.payload)


class _Adapter:
    def __init__(self) -> None:
        self.staged: list[tuple[str, bytes, str]] = []

    async def stage_image_input(self, filename: str, data: bytes, mime: str) -> str:
        self.staged.append((filename, data, mime))
        return f"input/{filename}"


def _request(asset_id: str, checksum: str) -> dict[str, Any]:
    return {
        "input_asset_ids": [asset_id],
        "attachment_roles": {asset_id: "reference"},
        "input_asset_checksums": {asset_id: checksum},
        "image_semantics": {},
        "image_selection": {
            "image_model_selection_id": MOSS_KALOSCOPE_REFERENCE_PROFILE.selection_id,
            "settings": {"style_strength": 0.0},
        },
    }


def _manifest(scope: ScopeContext, asset_id: str, checksum: str, run_id: str = "run_kaloscope_ref_0001") -> ExecutionManifest:
    profile = MOSS_KALOSCOPE_REFERENCE_PROFILE
    selection = ImageExecutionSelection(
        image_model_selection_id=profile.selection_id,
        engine_id=MOSS_KALOSCOPE_ENGINE_ID,
        family_id=profile.family_id,
        model_id=profile.model_id,
        max_input_assets=1,
        max_reference_assets=1,
        settings={"style_strength": 0.0},
    )
    return ExecutionManifest(
        run_id=run_id,
        scope=scope,
        workflow_definition_id=profile.workflow_definition_id or "wfd_kaloscope_reference",
        workflow_version_id="wfv_kaloscope_ref_0001",
        workflow_hash="c" * 64,
        compiled_graph_hash="d" * 64,
        compiler_version="kaloscope-test/1",
        purpose="image_generation",
        input_asset_ids=(asset_id,),
        input_asset_checksums={asset_id: checksum},
        image_selection=selection,
    )


@pytest.mark.asyncio
async def test_kaloscope_reference_staging_uses_manifest_checksum_and_style_role_only() -> None:
    payload = _fixture_image()
    checksum = hashlib.sha256(payload).hexdigest()
    asset_id = "ast_kaloscope_ref_0001"
    scope = ScopeContext(
        principal_id="prn_kaloscope_ref",
        session_id="ses_kaloscope_ref",
        workspace_id="wsp_kaloscope_ref",
        project_id="prj_kaloscope_ref",
        role=MembershipRole.WORKER,
    )
    adapter = _Adapter()
    worker = StudioWorker(
        _RunStore(checksum, payload),
        adapter,
        _Storage(payload),
        scope,
    )
    run = SimpleNamespace(
        run_id="run_kaloscope_ref_0001",
        request_json=_request(asset_id, checksum),
        input_asset_ids=(asset_id,),
    )
    manifest = _manifest(scope, asset_id, checksum)
    names = await worker._stage_kaloscope_reference_input(run, manifest)
    assert len(names) == 1
    assert names[0].startswith("input/generation_studio_kaloscope_style_")
    assert asset_id not in names[0]
    assert adapter.staged == [(names[0].removeprefix("input/"), payload, "image/png")]

    graph = build_moss_image_graph(MOSS_KALOSCOPE_REFERENCE_PROFILE)
    graph["6"]["inputs"]["image"] = names[0]
    assert graph["7"]["inputs"]["reference_images"] == ["6", 0]
    assert graph["14"]["inputs"]["latent_image"] == ["11", 0]
    assert graph["14"]["inputs"]["noise_seed"] == 0


@pytest.mark.asyncio
async def test_kaloscope_reference_staging_rejects_checksum_and_role_drift() -> None:
    payload = _fixture_image()
    checksum = hashlib.sha256(payload).hexdigest()
    asset_id = "ast_kaloscope_ref_0002"
    scope = ScopeContext(
        principal_id="prn_kaloscope_ref",
        session_id="ses_kaloscope_ref",
        workspace_id="wsp_kaloscope_ref",
        project_id="prj_kaloscope_ref",
        role=MembershipRole.WORKER,
    )
    worker = StudioWorker(_RunStore(checksum, payload), _Adapter(), _Storage(payload), scope)
    run = SimpleNamespace(
        run_id="run_kaloscope_ref_0002",
        request_json=_request(asset_id, "b" * 64),
        input_asset_ids=(asset_id,),
    )
    stale_manifest = _manifest(scope, asset_id, "b" * 64, run.run_id)
    with pytest.raises(Exception, match="image_input_checksum_mismatch"):
        await worker._stage_kaloscope_reference_input(run, stale_manifest)

    invalid_role = _request(asset_id, checksum)
    invalid_role["attachment_roles"] = {asset_id: "image-to-image"}
    run.request_json = invalid_role
    with pytest.raises(Exception, match="style-reference pin") as error:
        await worker._stage_kaloscope_reference_input(run, _manifest(scope, asset_id, checksum, run.run_id))
    assert getattr(error.value, "code", None) == "unsupported_reference_mode"
