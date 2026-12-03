"""通常画像RunのPNG/JPEG保存とHistory復元を実PostgreSQLで検証する。"""

from __future__ import annotations

import io
import shutil
import socket
import subprocess
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from generation_studio.comfy import FakeComfyAdapter
from generation_studio.domain import MembershipRole, RunSnapshot, RunStatus, ScopeContext
from generation_studio.generated_image_save import build_generation_studio_projection
from generation_studio.image_provider import (
    DEFAULT_IMAGE_MODEL_ID,
    DEFAULT_IMAGE_PROVIDER_ID,
    FakeImageGenerationProvider,
    ImageGenerationProviderRequest,
    ImageGenerationProviderResult,
    ImageProviderRegistry,
)
from generation_studio.models import (
    Asset,
    ExecutionManifest,
    OutputVersion,
    Principal,
    Project,
    ProjectMembership,
    Workspace,
    WorkspaceMembership,
)
from generation_studio.repository import PostgresRunStore
from generation_studio.security import FakeScopeResolver
from generation_studio.storage import CasStorage
from PIL import Image
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from apps.api.main import _safe_image_generation_snapshot, create_app
from apps.worker.runner import StudioWorker, WorkerConfig
from tests.video_contract import test_video_truevision_provision_postgres as postgres_helper

ROOT = Path(__file__).resolve().parents[2]
PG_ROOT = ROOT / ".runtime" / "jpeg-history-cpu-backend"
DB_NAME = "jpeg_history_backend"
WORKSPACE_ID = "wsp_jpeg_history_backend"
PROJECT_ID = "prj_jpeg_history_backend"
OWNER_ID = "prn_jpeg_history_owner"
WORKER_ID = "prn_jpeg_history_worker"
OWNER_SESSION_ID = "ses_jpeg_history_owner"
WORKER_SESSION_ID = "ses_jpeg_history_worker"


def _pg_bin(name: str) -> Path:
    candidate = shutil.which(name)
    if candidate:
        return Path(candidate)
    candidate = Path("C:/Program Files/PostgreSQL/16/bin") / f"{name}.exe"
    if candidate.is_file():
        return candidate
    raise RuntimeError(f"PostgreSQL 16 binary is unavailable: {name}")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _hidden_process_kwargs() -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    if creation_flags:
        kwargs["creationflags"] = creation_flags
    startup_info_type = getattr(subprocess, "STARTUPINFO", None)
    if startup_info_type is not None:
        startup_info = startup_info_type()
        startup_info.dwFlags |= getattr(subprocess, "STARTF_USESHOWWINDOW", 0)
        startup_info.wShowWindow = 0
        kwargs["startupinfo"] = startup_info
    return kwargs


def _run_hidden(args: list[str | Path], **kwargs: Any) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(value) for value in args],
        check=True,
        text=True,
        **_hidden_process_kwargs(),
        **kwargs,
    )


def _port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.2)
        try:
            probe.connect(("127.0.0.1", port))
        except OSError:
            return False
        return True


def _start_postgres() -> SimpleNamespace:
    cluster = PG_ROOT / f"run-{uuid.uuid4().hex}"
    cluster.parent.mkdir(parents=True, exist_ok=True)
    port = _free_port()
    version = _run_hidden([_pg_bin("pg_config"), "--version"], capture_output=True).stdout.strip()
    if not version.startswith("PostgreSQL 16."):
        raise RuntimeError(f"PostgreSQL 16 is required, got {version}")
    cluster.mkdir()
    started = False
    try:
        _run_hidden(
            [
                _pg_bin("initdb"),
                "-D",
                cluster,
                "-U",
                "postgres",
                "--auth-host=trust",
                "--auth-local=trust",
                "--no-locale",
                "--encoding=UTF8",
            ],
            capture_output=True,
        )
        _run_hidden(
            [
                _pg_bin("pg_ctl"),
                "-D",
                cluster,
                "-o",
                f"-p {port} -h 127.0.0.1",
                "-l",
                cluster / "server.log",
                "-w",
                "start",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        started = True
        _run_hidden(
            [
                _pg_bin("psql"),
                "-h",
                "127.0.0.1",
                "-p",
                str(port),
                "-U",
                "postgres",
                "-d",
                "postgres",
                "-v",
                "ON_ERROR_STOP=1",
                "-c",
                f"CREATE DATABASE {DB_NAME}",
            ],
            capture_output=True,
        )
    except Exception:
        if started:
            _stop_postgres(SimpleNamespace(cluster=cluster, port=port))
        raise
    return SimpleNamespace(
        cluster=cluster,
        port=port,
        database_url=f"postgresql+asyncpg://postgres:@127.0.0.1:{port}/{DB_NAME}",
    )


def _stop_postgres(state: SimpleNamespace) -> None:
    if not (state.cluster / "postmaster.pid").exists():
        return
    _run_hidden(
        [_pg_bin("pg_ctl"), "-D", state.cluster, "stop", "-m", "fast", "-w"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.monotonic() + 5.0
    while _port_open(state.port) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not _port_open(state.port)


async def _seed_scope(factory: async_sessionmaker[Any]) -> None:
    async with factory() as session, session.begin():
        session.add_all(
            [
                Principal(id=OWNER_ID, display_name="JPEG History Owner"),
                Principal(id=WORKER_ID, display_name="JPEG History Worker"),
                Workspace(id=WORKSPACE_ID, name="JPEG History Backend"),
            ]
        )
        await session.flush()
        session.add(Project(id=PROJECT_ID, workspace_id=WORKSPACE_ID, name="JPEG History Backend"))
        session.add_all(
            [
                WorkspaceMembership(principal_id=OWNER_ID, workspace_id=WORKSPACE_ID, role="owner"),
                WorkspaceMembership(principal_id=WORKER_ID, workspace_id=WORKSPACE_ID, role="worker"),
            ]
        )
        await session.flush()
        session.add_all(
            [
                ProjectMembership(principal_id=OWNER_ID, workspace_id=WORKSPACE_ID, project_id=PROJECT_ID, role="owner"),
                ProjectMembership(principal_id=WORKER_ID, workspace_id=WORKSPACE_ID, project_id=PROJECT_ID, role="worker"),
            ]
        )


def _owner_scope() -> ScopeContext:
    return ScopeContext(
        principal_id=OWNER_ID,
        session_id=OWNER_SESSION_ID,
        workspace_id=WORKSPACE_ID,
        project_id=PROJECT_ID,
        role=MembershipRole.OWNER,
    )


def _worker_scope() -> ScopeContext:
    return ScopeContext(
        principal_id=WORKER_ID,
        session_id=WORKER_SESSION_ID,
        workspace_id=WORKSPACE_ID,
        project_id=PROJECT_ID,
        role=MembershipRole.WORKER,
    )


def _fixture_png() -> bytes:
    image = Image.new("RGB", (32, 24), (40, 80, 120))
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


class _CpuRemoteImageProvider(FakeImageGenerationProvider):
    def __init__(self) -> None:
        super().__init__(output=_fixture_png(), mime_type="image/png")

    async def generate(self, request: ImageGenerationProviderRequest) -> ImageGenerationProviderResult:
        self.requests.append(request)
        return ImageGenerationProviderResult(
            image_bytes=self.output,
            mime_type=self.mime_type,
            width=32,
            height=24,
            provider_generation_id=f"fixture-{len(self.requests)}",
            actual_seed=7302,
        )


def _history_seed_run() -> tuple[RunSnapshot, dict[str, Any]]:
    run = RunSnapshot(
        run_id="run_jpeg_history_seed",
        principal_id="prn_jpeg_history_seed",
        workspace_id="wsp_jpeg_history_seed",
        project_id="prj_jpeg_history_seed",
        idempotency_key="jpeg-history-seed-01",
        request_digest="a" * 64,
        request_json={
            "prompt": "seed fixture",
            "seed": 42,
            "image_selection": {
                "image_model_selection_id": "ims_jpeg_history_seed",
                "settings": {"seed": 42},
            },
        },
        status=RunStatus.SUCCEEDED,
        purpose="image_generation",
        output_kind="image",
        executor_kind="remote_image",
        provider_id=DEFAULT_IMAGE_PROVIDER_ID,
        model_id=DEFAULT_IMAGE_MODEL_ID,
        manifest_id="man_jpeg_history_seed",
        output_version_id="outv_jpeg_history_seed",
        output_asset_ids=("ast_jpeg_history_seed",),
    )
    manifest = {
        "manifest_id": run.manifest_id,
        "run_id": run.run_id,
        "scope": {"workspace_id": run.workspace_id, "project_id": run.project_id},
        "prompt": "seed fixture",
        "image_selection": {
            "image_model_selection_id": "ims_jpeg_history_seed",
            "settings": {"seed": 42},
        },
    }
    return run, manifest


@pytest.mark.parametrize(
    ("actual_seed", "seed_provenance", "expected_seed"),
    [
        (7302, "provider_reported", 7302),
        (2**63 - 1, "provider_reported", 2**63 - 1),
        (True, "provider_reported", 42),
        (-1, "provider_reported", 42),
        (None, "provider_reported", 42),
        (1.5, "provider_reported", 42),
        (7302, "unreported", 42),
    ],
)
def test_history_uses_only_valid_provider_reported_actual_seed(
    actual_seed: Any,
    seed_provenance: str,
    expected_seed: int,
) -> None:
    run, manifest = _history_seed_run()
    snapshot = _safe_image_generation_snapshot(
        run,
        manifest,
        output_provenance={
            "generation_result": {
                "actual_seed": actual_seed,
                "seed_provenance": seed_provenance,
            }
        },
    )
    assert snapshot is not None
    assert snapshot.settings["seed"] == expected_seed
    projection = build_generation_studio_projection(
        {
            "prompt": "seed fixture",
            "seed": 42,
            "generation_settings": {
                "seed": 42,
                "actual_seed": 999,
                "seed_provenance": "requested",
            },
        },
        generation_facts={
            "actual_seed": actual_seed,
            "seed_provenance": seed_provenance,
        },
    )
    if type(actual_seed) is int and 0 <= actual_seed <= 2**63 - 1:
        assert projection["seed"] == projection["actual_seed"] == actual_seed
        assert projection["seed_provenance"] == "provider_reported"
    else:
        assert projection["seed"] == 42
        assert "actual_seed" not in projection
        assert projection["seed_provenance"] == "requested"


@pytest.fixture
async def jpeg_history_pg(monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("asyncpg")
    monkeypatch.setenv("GENERATION_STUDIO_IMAGE_PROVIDER_ID", DEFAULT_IMAGE_PROVIDER_ID)
    monkeypatch.setenv("GENERATION_STUDIO_IMAGE_MODEL_ID", DEFAULT_IMAGE_MODEL_ID)
    monkeypatch.setenv("GENERATION_STUDIO_IMAGE_DRIVER_PATH", "fixture-driver")
    try:
        state = _start_postgres()
    except (FileNotFoundError, RuntimeError) as exc:
        pytest.skip(str(exc))
    engine = create_async_engine(state.database_url, pool_pre_ping=True)
    try:
        await postgres_helper._migrate(engine)
        factory = async_sessionmaker(engine, expire_on_commit=False)
        await _seed_scope(factory)
        yield SimpleNamespace(**vars(state), engine=engine, factory=factory)
    finally:
        try:
            await engine.dispose()
        finally:
            _stop_postgres(state)


@pytest.mark.asyncio
async def test_normal_remote_worker_png_jpeg_history_roundtrip(jpeg_history_pg, tmp_path) -> None:
    state = jpeg_history_pg
    owner_scope = _owner_scope()
    worker_scope = _worker_scope()
    cas = CasStorage(tmp_path / "cas")
    app = create_app(
        database_url=state.database_url,
        scope=owner_scope,
        auth_resolver=FakeScopeResolver(owner_scope),
        storage=cas,
    )
    provider = _CpuRemoteImageProvider()
    worker = StudioWorker(
        PostgresRunStore(state.factory),
        FakeComfyAdapter(),
        cas,
        worker_scope,
        WorkerConfig("wrk_jpeg_history_backend"),
        core_store=app.state.studio.core_store,
        image_provider_registry=ImageProviderRegistry((provider,)),
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://jpeg-history.test") as client:
        common = {
            "prompt": "fixture portrait",
            "negative_prompt": "",
            "seed": 42,
            "input_asset_ids": [],
            "generation_settings": {
                "steps": 20,
                "cfg": 4.0,
                "sampler": "euler",
                "width": 32,
                "height": 24,
                "actual_seed": 999,
                "seed_provenance": "requested",
            },
        }
        png = await client.post(
            "/api/v1/image-generations",
            json={
                **common,
                "image_save": {"format": "png"},
                "idempotency_key": "jpeg-history-backend-png-01",
            },
        )
        jpeg = await client.post(
            "/api/v1/image-generations",
            json={
                **common,
                "image_save": {"format": "jpeg", "quality": 84, "jpeg_background": "#c0d8ee"},
                "idempotency_key": "jpeg-history-backend-jpeg-01",
            },
        )
        assert png.status_code == 202, png.text
        assert jpeg.status_code == 202, jpeg.text
        png_run_id = png.json()["run_id"]
        jpeg_run_id = jpeg.json()["run_id"]

        assert await worker.run_once() == png_run_id
        assert await worker.run_once() == jpeg_run_id

        jobs = {
            "png": await client.get(f"/api/v1/jobs/{png_run_id}"),
            "jpeg": await client.get(f"/api/v1/jobs/{jpeg_run_id}"),
        }
        assert all(response.status_code == 200 for response in jobs.values())
        payloads = {key: response.json() for key, response in jobs.items()}
        assert all(payload["status"] == "succeeded" for payload in payloads.values())
        assert payloads["png"]["generation_snapshot"]["negative_prompt"] == ""
        assert payloads["jpeg"]["generation_snapshot"]["negative_prompt"] == ""
        assert payloads["png"]["generation_snapshot"]["settings"]["seed"] == 7302
        assert payloads["jpeg"]["generation_snapshot"]["settings"]["seed"] == 7302
        assert payloads["png"]["generation_snapshot"]["settings"]["steps"] == 20
        assert payloads["jpeg"]["generation_snapshot"]["settings"]["steps"] == 20
        assert payloads["png"]["generation_snapshot"]["settings"]["sampler"] == "euler"
        assert payloads["jpeg"]["generation_snapshot"]["settings"]["sampler"] == "euler"
        assert payloads["png"]["generation_snapshot"]["image_save"] == {
            "format": "png",
            "quality": 90,
            "jpeg_background": "#ffffff",
        }
        assert payloads["jpeg"]["generation_snapshot"]["image_save"] == {
            "format": "jpeg",
            "quality": 84,
            "jpeg_background": "#c0d8ee",
        }
        assert payloads["png"]["generation_snapshot"]["postprocess"]["output_checksum"]
        assert payloads["jpeg"]["generation_snapshot"]["postprocess"]["output_checksum"]
        assert payloads["png"]["generation_snapshot"]["postprocess"]["output_checksum"] != payloads["jpeg"]["generation_snapshot"]["postprocess"]["output_checksum"]

        async with state.factory() as session:
            rows = {}
            for key, body in payloads.items():
                asset_id = body["output_asset_ids"][0]
                output_version_id = body["output_version_ids"][0]
                asset = await session.scalar(select(Asset).where(Asset.id == asset_id))
                output_version = await session.scalar(select(OutputVersion).where(OutputVersion.id == output_version_id))
                manifest = await session.scalar(select(ExecutionManifest).where(ExecutionManifest.run_id == body["job_id"]))
                assert asset is not None and output_version is not None and manifest is not None
                assert output_version.asset_id == asset.id
                assert output_version.checksum == asset.checksum
                assert output_version.manifest_id == manifest.id
                assert output_version.provenance_json["image_save"]["output_checksum"] == asset.checksum
                rows[key] = (asset, output_version)

        assert rows["png"][0].mime_type == "image/png"
        assert rows["jpeg"][0].mime_type == "image/jpeg"
        assert rows["png"][1].id != rows["jpeg"][1].id
        for key, body in payloads.items():
            asset_id = body["output_asset_ids"][0]
            output_version_id = body["output_version_ids"][0]
            snapshot = body["generation_snapshot"]
            assert snapshot["postprocess"]["output_checksum"] == rows[key][0].checksum
            for source_type, source_id in (("asset", asset_id), ("output_version", output_version_id)):
                metadata = await client.get(f"/api/v1/image-tools/metadata/{source_type}/{source_id}")
                assert metadata.status_code == 200, metadata.text
                inspected = metadata.json()["metadata"]
                assert inspected["format"] == ("PNG" if key == "png" else "JPEG")
                assert inspected["prompt"] == snapshot["prompt"] == "fixture portrait"
                assert inspected["negative_prompt"] == snapshot["negative_prompt"] == ""
                assert inspected["seed"] == inspected["actual_seed"] == snapshot["settings"]["seed"] == 7302
                assert inspected["studio"]["seed"] == 7302
                assert inspected["width"] == snapshot["settings"]["width"] == 32
                assert inspected["height"] == snapshot["settings"]["height"] == 24
                assert inspected["cfg"] == snapshot["settings"]["cfg"] == 4.0
                assert inspected["model_selection_id"] == snapshot["model_selection_id"]
