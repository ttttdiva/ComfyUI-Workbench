from __future__ import annotations

import hashlib
import io
import json
import subprocess
import threading
import time
from pathlib import Path

import generation_studio.generated_output_projection as projection
import pytest
from generation_studio.generated_output_projection import (
    GeneratedOutputProjectionConfig,
    GeneratedOutputProjectionError,
    emit_backup_event,
    project_generated_output,
)
from generation_studio.image_metadata import (
    ImageMetadataBundle,
    embed_jpeg_metadata,
    extract_image_metadata,
)
from generation_studio.storage import CasStorage
from PIL import Image
from PIL.ExifTags import IFD as ExifIFD
from PIL.ExifTags import Base as ExifBase


def _metadata_rich_jpeg_fixture() -> tuple[bytes, str, bytes]:
    icc_profile = b"ICC_PROFILE-private-profile-" + bytes(range(64))
    exif = Image.Exif()
    exif[ExifBase.Model] = "private camera model"
    exif.get_ifd(ExifIFD.Exif)[ExifBase.UserComment] = (
        b"ASCII\x00\x00\x00private usercomment"
    )
    base = io.BytesIO()
    Image.new("RGB", (16, 16), (80, 120, 160)).save(
        base,
        format="JPEG",
        quality=94,
        exif=exif.tobytes(),
        icc_profile=icc_profile,
    )
    workflow = json.dumps(
        {
            "nodes": [
                {
                    "id": 1,
                    "class_type": "KSampler",
                    "private_graph": "private graph " + ("x" * 70_000),
                }
            ]
        },
        separators=(",", ":"),
    )
    bundle = ImageMetadataBundle(
        text={"private_text": "private prompt"},
        comfy={"prompt": "private prompt", "workflow": workflow},
        a1111_parameters="private usercomment",
        novelai={},
        exif_bytes=exif.tobytes(),
        icc_profile=icc_profile,
        xmp=b"<x:xmpmeta>private xmp prompt</x:xmpmeta>",
        detected=(),
        warnings=(),
        studio={"prompt": "private studio prompt"},
    )
    base_content = base.getvalue()
    content = embed_jpeg_metadata(
        base_content,
        bundle,
        source_checksum=hashlib.sha256(base_content).hexdigest(),
    )
    return content, workflow, icc_profile


def test_projection_materializes_extension_bearing_copy_idempotently(tmp_path: Path) -> None:
    storage = CasStorage(tmp_path / "cas")
    payload = b"synthetic png bytes"
    cas = storage.ingest(payload, mime_type="image/png")
    config = GeneratedOutputProjectionConfig(export_root=(tmp_path / "generated").absolute())

    first = project_generated_output(storage, cas, config)
    second = project_generated_output(storage, cas, config)

    assert first == second
    assert first == config.export_root / "image" / f"{cas.checksum}.png"
    assert first.read_bytes() == payload
    assert hashlib.sha256(first.read_bytes()).hexdigest() == cas.checksum


def test_projection_rejects_existing_content_addressed_mismatch(tmp_path: Path) -> None:
    storage = CasStorage(tmp_path / "cas")
    cas = storage.ingest(b"expected", mime_type="video/mp4")
    config = GeneratedOutputProjectionConfig(export_root=(tmp_path / "generated").absolute())
    target = config.export_root / "video" / f"{cas.checksum}.mp4"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"tampered")

    with pytest.raises(GeneratedOutputProjectionError, match="checksum mismatch"):
        project_generated_output(storage, cas, config)
    assert target.read_bytes() == b"tampered"


def test_projection_ignores_non_image_video_mime(tmp_path: Path) -> None:
    storage = CasStorage(tmp_path / "cas")
    cas = storage.ingest(b"json", mime_type="application/json")
    config = GeneratedOutputProjectionConfig(export_root=(tmp_path / "generated").absolute())
    assert project_generated_output(storage, cas, config) is None
    assert not config.export_root.exists()


@pytest.mark.parametrize("mime,extension", [
    ("image/apng", ".png"), ("image/gif", ".gif"),
    ("image/webp", ".webp"), ("image/avif", ".avif"),
])
def test_projection_preserves_animated_image_payload_and_extension(
    tmp_path: Path, mime: str, extension: str,
) -> None:
    storage = CasStorage(tmp_path / "cas")
    cas = storage.ingest(b"animation payload", mime_type=mime)
    config = GeneratedOutputProjectionConfig(export_root=tmp_path / "generated")
    target = project_generated_output(storage, cas, config)
    assert target is not None and target.suffix == extension
    assert target.read_bytes() == b"animation payload"


def test_incomplete_backup_environment_keeps_export_but_disables_backup(tmp_path: Path) -> None:
    config = GeneratedOutputProjectionConfig.from_env(
        {
            "GENERATION_STUDIO_GENERATED_EXPORT_ROOT": str((tmp_path / "generated").absolute()),
            "GENERATION_STUDIO_HF_BACKUP_EVENT_DIR": str((tmp_path / "inbox").absolute()),
        }
    )
    assert config is not None
    assert config.export_root == (tmp_path / "generated").absolute()
    assert config.backup_enabled is False


def test_backup_event_invokes_existing_adapter_without_hf_credentials(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "generated" / "image" / ("a" * 64 + ".png")
    output.parent.mkdir(parents=True)
    output.write_bytes(b"image")
    adapter = tmp_path / "emit-output-backup-event.ps1"
    adapter.write_text("# adapter", encoding="utf-8")
    config = GeneratedOutputProjectionConfig(
        export_root=(tmp_path / "generated").absolute(),
        backup_event_inbox=(tmp_path / "events" / "inbox").absolute(),
        backup_destination="private-assets",
        backup_adapter_script=adapter.absolute(),
    )
    captured: dict[str, object] = {}

    def fake_run(args, **kwargs):
        captured["args"] = list(args)
        captured["kwargs"] = kwargs
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setenv("PSModulePath", "synthetic incompatible PowerShell module path")
    monkeypatch.setenv("HF_TOKEN", "synthetic must not inherit")
    assert emit_backup_event(output, config) is True
    args = captured["args"]
    assert "-OutputPath" in args
    assert "-AllowedSourceRoot" in args
    assert "-EventInbox" in args
    assert "-Destination" in args
    assert "private-assets" in args
    assert all("HF_TOKEN" not in str(value) for value in args)
    assert captured["kwargs"]["stdout"] is subprocess.DEVNULL
    assert captured["kwargs"]["stderr"] is subprocess.DEVNULL
    assert "PSModulePath" not in captured["kwargs"]["env"]
    assert "HF_TOKEN" not in captured["kwargs"]["env"]


@pytest.mark.parametrize("extension", [".png", ".mp4"])
def test_public_media_event_is_schema_v2_and_separate_from_backup(
    tmp_path: Path, extension: str,
) -> None:
    output = tmp_path / f"synthetic{extension}"
    output.write_bytes(b"synthetic media")
    inbox = tmp_path / "inbox"
    script = Path(__file__).resolve().parents[2] / "scripts" / "emit-output-backup-event.ps1"
    completed = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-File", str(script),
         "-OutputPath", str(output), "-AllowedSourceRoot", str(tmp_path),
         "-EventInbox", str(inbox), "-Destination", "public-media",
         "-Purpose", "media-publication", "-StabilitySeconds", "0", "-SkipDispatch"],
        capture_output=True, timeout=30, check=False, env=projection._backup_orchestrator_environment(),
    )
    assert completed.returncode == 0
    event = json.loads(next(inbox.glob("*.json")).read_text(encoding="utf-8"))
    assert event["schema_version"] == 2
    assert event["purpose"] == "media-publication"
    assert event["required_visibility"] == "public"
    assert event["destination"] == "public-media"
    assert event["status_key"].startswith("public-media-")
    assert event["companion_paths"] == []
    assert event["inline_metadata"] == {}
    assert event["include_metadata"] is False


@pytest.mark.parametrize("extension, extra", [(".dump", []), (".png", ["-IncludeMetadata"])])
def test_public_media_adapter_rejects_database_and_metadata(
    tmp_path: Path, extension: str, extra: list[str],
) -> None:
    output = tmp_path / f"synthetic{extension}"
    output.write_bytes(b"synthetic input")
    inbox = tmp_path / "inbox"
    script = Path(__file__).resolve().parents[2] / "scripts" / "emit-output-backup-event.ps1"
    completed = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-File", str(script),
         "-OutputPath", str(output), "-AllowedSourceRoot", str(tmp_path),
         "-EventInbox", str(inbox), "-Destination", "public-media",
         "-Purpose", "media-publication", "-StabilitySeconds", "0", "-SkipDispatch", *extra],
        capture_output=True, timeout=30, check=False, env=projection._backup_orchestrator_environment(),
    )
    assert completed.returncode != 0
    assert not inbox.exists()


def test_public_purpose_reaches_adapter_without_private_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = tmp_path / "adapter.ps1"
    adapter.write_text("# 合成adapter", encoding="utf-8")
    config = GeneratedOutputProjectionConfig.from_env({
        "GENERATION_STUDIO_GENERATED_EXPORT_ROOT": str(tmp_path),
        "GENERATION_STUDIO_HF_BACKUP_EVENT_DIR": str(tmp_path / "inbox"),
        "GENERATION_STUDIO_HF_BACKUP_DESTINATION": "public-media",
        "GENERATION_STUDIO_HF_BACKUP_ADAPTER": str(adapter),
        "GENERATION_STUDIO_HF_EVENT_PURPOSE": "media-publication",
    })
    assert config is not None
    from PIL import Image

    Image.new("RGB", (8, 8), "blue").save(tmp_path / "synthetic.png")
    captured = []
    monkeypatch.setattr(subprocess, "run", lambda args, **kwargs: (
        captured.extend(args) or subprocess.CompletedProcess(args, 0)
    ))
    assert emit_backup_event(tmp_path / "synthetic.png", config)
    assert captured[captured.index("-Purpose") + 1] == "media-publication"
    assert "private-assets" not in captured
    assert Path(captured[captured.index("-OutputPath") + 1]).parent == tmp_path / "public"


def test_public_jpeg_projection_passes_sanitized_jpg_to_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    content, workflow, icc_profile = _metadata_rich_jpeg_fixture()
    storage = CasStorage(tmp_path / "cas")
    cas = storage.ingest(content, mime_type="image/jpeg")
    adapter = tmp_path / "adapter.ps1"
    adapter.write_text("adapter", encoding="utf-8")
    config = GeneratedOutputProjectionConfig(
        export_root=(tmp_path / "generated").absolute(),
        backup_event_inbox=(tmp_path / "inbox").absolute(),
        backup_destination="public-media",
        backup_adapter_script=adapter.absolute(),
        event_purpose="media-publication",
    )

    projected = project_generated_output(storage, cas, config)

    assert projected is not None
    assert projected.suffix == ".jpg"
    assert projected.parent == config.export_root / "image"
    assert projected.read_bytes() == content
    assert len(workflow.encode("utf-8")) > 64 * 1024
    assert b"ICC_PROFILE" in content
    assert b"http://ns.adobe.com/xap/1.0/\x00" in content
    assert b"http://ns.adobe.com/xmp/extension/\x00" in content
    before = projected.read_bytes()
    captured: list[str] = []
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda args, **kwargs: captured.extend(args) or subprocess.CompletedProcess(args, 0),
    )

    assert emit_backup_event(projected, config)

    output_path = Path(captured[captured.index("-OutputPath") + 1])
    assert output_path.suffix == ".jpg"
    assert output_path.parent == config.export_root / "public"
    assert output_path != projected
    raw = output_path.read_bytes()
    assert all(
        marker not in raw
        for marker in (
            b"private camera model",
            b"private prompt",
            b"private graph",
            b"private usercomment",
            b"ICC_PROFILE",
            b"http://ns.adobe.com/xap/1.0/\x00",
            b"http://ns.adobe.com/xmp/extension/\x00",
        )
    )
    with Image.open(output_path) as public:
        assert not public.getexif()
        assert not any(
            key in public.info for key in ("exif", "icc_profile", "xmp", "XML:com.adobe.xmp")
        )
        restored = extract_image_metadata(public)
        assert not restored.text
        assert not restored.comfy
        assert restored.a1111_parameters is None
        assert not restored.studio
        assert restored.icc_profile is None
        assert restored.xmp is None
    assert projected.read_bytes() == before
    assert output_path.exists()
    assert icc_profile not in raw


def test_public_sanitization_failure_never_emits_original(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = tmp_path / "adapter.ps1"
    adapter.write_text("# 合成adapter", encoding="utf-8")
    output = tmp_path / "invalid.png"
    output.write_bytes(b"private data")
    config = GeneratedOutputProjectionConfig(
        export_root=tmp_path,
        backup_event_inbox=tmp_path / "inbox",
        backup_destination="public-media",
        backup_adapter_script=adapter,
        event_purpose="media-publication",
    )
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: calls.append(args))
    with pytest.raises(GeneratedOutputProjectionError, match="公開コピー"):
        emit_backup_event(output, config)
    assert calls == []
    assert not config.backup_event_inbox.exists()


@pytest.mark.parametrize("publication_enabled", [True, False])
def test_launcher_selects_explicit_public_lane_without_changing_backup(
    tmp_path: Path, publication_enabled: bool,
) -> None:
    repo = Path(__file__).resolve().parents[2]
    source = (repo / "scripts" / "generation-studio.ps1").read_text(encoding="utf-8-sig")
    start = source.index("function Ensure-Worker(")
    end = source.index("\nfunction ", start + 1)
    owner = tmp_path / "58_BackupOrchestrator"
    (owner / ".backup_state").mkdir(parents=True)
    (owner / ".backup_state" / "hf_assets.config.json").write_text("{}", encoding="utf-8")

    def quoted(path: Path) -> str:
        return "'" + str(path).replace("'", "''") + "'"

    fixture = f"""
$RepoRoot = {quoted(repo)}
$BackupOrchestratorDefaultRoot = {quoted(owner)}
$GeneratedExportDefaultRoot = {quoted(tmp_path / 'generated')}
function Get-ManagedProcess($component) {{ return $null }}
function Get-ChildEnvironment($config, $worker) {{ return @{{}} }}
function Get-WorkerPollSettings($config) {{ return @{{ max_poll_seconds = '0'; max_poll_attempts = '0' }} }}
function Get-RuntimeProperty($config, $name, $fallback) {{
    $value = $config.PSObject.Properties[$name]
    if ($null -eq $value) {{ return $fallback }}
    return $value.Value
}}
function Test-BackupOrchestratorRuntime($root, $python, $entrypoint) {{ return $true }}
function Start-Managed($name, $python, $taskStartArgs, $environment, $marker) {{
    $script:captured = $environment
    return [pscustomobject]@{{ status = 'new' }}
}}
function Save-State($state) {{}}
{source[start:end]}
$config = [pscustomobject]@{{
    hf_asset_backup_enabled = $true
    hf_asset_backup_destination = 'private-assets'
    hf_media_publication_enabled = ${str(publication_enabled).lower()}
    hf_media_publication_destination = 'selected-public-media'
}}
$state = [pscustomobject]@{{ components = [pscustomobject]@{{ worker = $null }} }}
Ensure-Worker $config 'synthetic-python.exe' $state
@{{ purpose = $script:captured['GENERATION_STUDIO_HF_EVENT_PURPOSE'];
    destination = $script:captured['GENERATION_STUDIO_HF_BACKUP_DESTINATION'] }} | ConvertTo-Json -Compress
"""
    script = tmp_path / "launcher-fixture.ps1"
    script.write_text(fixture, encoding="utf-8-sig")
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-File", str(script)],
        capture_output=True, timeout=30, check=False, env=projection._backup_orchestrator_environment(),
    )
    assert result.returncode == 0 and result.stdout.strip(), result.stderr.decode("utf-8", "replace")
    # Ensure-Worker は poll 上限などの情報行を先に出すため、最後の行だけを JSON として読む。
    stdout = result.stdout.decode("utf-8-sig")
    actual = json.loads(stdout.strip().splitlines()[-1])
    assert actual == {
        "purpose": "media-publication" if publication_enabled else "backup",
        "destination": "selected-public-media" if publication_enabled else "private-assets",
    }


def test_backup_event_starts_short_lived_cli_only_after_durable_adapter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "generated" / "image" / ("b" * 64 + ".png")
    output.parent.mkdir(parents=True)
    output.write_bytes(b"image")
    adapter = tmp_path / "emit-output-backup-event.ps1"
    adapter.write_text("# adapter", encoding="utf-8")
    orchestrator = tmp_path / "58_BackupOrchestrator"
    python_executable = orchestrator / "venv" / "Scripts" / "python.exe"
    entrypoint = orchestrator / "main.py"
    python_executable.parent.mkdir(parents=True)
    python_executable.write_bytes(b"python")
    entrypoint.write_text("# entrypoint", encoding="utf-8")
    config = GeneratedOutputProjectionConfig(
        export_root=(tmp_path / "generated").absolute(),
        backup_event_inbox=(tmp_path / "events" / "inbox").absolute(),
        backup_destination="private-assets",
        backup_adapter_script=adapter.absolute(),
        backup_orchestrator_root=orchestrator.absolute(),
        backup_orchestrator_python=python_executable.absolute(),
        backup_orchestrator_entrypoint=entrypoint.absolute(),
    )
    calls: list[tuple[str, object]] = []
    cli_started = threading.Event()

    class ImmediateProcess:
        def wait(self) -> int:
            return 0

    def fake_run(args, **kwargs):
        calls.append(("adapter", list(args)))
        return subprocess.CompletedProcess(args, 0)

    def fake_popen(args, **kwargs):
        calls.append(("cli", {"args": list(args), "kwargs": kwargs}))
        cli_started.set()
        return ImmediateProcess()

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setenv("HF_TOKEN_disguisequence", "must-not-inherit")
    monkeypatch.setenv("GENERATION_STUDIO_BOOTSTRAP_TOKEN", "must-not-inherit")
    monkeypatch.setenv("hF_ToKeN_mixedCase", "must-not-inherit")
    monkeypatch.setenv("gEnErAtIoN_sTuDiO_bootstrap_mixedCase", "must-not-inherit")

    assert emit_backup_event(output, config) is True
    assert cli_started.wait(2)
    dispatcher = projection._BACKUP_CLI_DISPATCH_THREAD
    if dispatcher is not None:
        dispatcher.join(timeout=2)
    assert [kind for kind, _ in calls] == ["adapter", "cli"]
    cli = calls[1][1]
    assert cli["args"] == [str(python_executable), str(entrypoint), "hf-assets", "run"]
    assert cli["kwargs"]["cwd"] == str(orchestrator)
    assert cli["kwargs"]["stdin"] is subprocess.DEVNULL
    assert cli["kwargs"]["stdout"] is subprocess.DEVNULL
    assert cli["kwargs"]["stderr"] is subprocess.DEVNULL
    assert cli["kwargs"]["creationflags"] == getattr(subprocess, "CREATE_NO_WINDOW", 0)
    assert cli["kwargs"]["env"].get("HF_TOKEN_disguisequence") is None
    assert cli["kwargs"]["env"].get("GENERATION_STUDIO_BOOTSTRAP_TOKEN") is None
    assert all("hf_token_mixedcase" != key.lower() for key in cli["kwargs"]["env"])
    assert all(
        "generation_studio_bootstrap_mixedcase" != key.lower()
        for key in cli["kwargs"]["env"]
    )


def test_event_during_live_cli_retriggers_after_exit_without_parallel_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "generated" / "image" / ("d" * 64 + ".png")
    output.parent.mkdir(parents=True)
    output.write_bytes(b"image")
    adapter = tmp_path / "emit-output-backup-event.ps1"
    adapter.write_text("# adapter", encoding="utf-8")
    orchestrator = tmp_path / "58_BackupOrchestrator"
    python_executable = orchestrator / "venv" / "Scripts" / "python.exe"
    entrypoint = orchestrator / "main.py"
    python_executable.parent.mkdir(parents=True)
    python_executable.write_bytes(b"python")
    entrypoint.write_text("# entrypoint", encoding="utf-8")
    config = GeneratedOutputProjectionConfig(
        export_root=(tmp_path / "generated").absolute(),
        backup_event_inbox=(tmp_path / "events" / "inbox").absolute(),
        backup_destination="private-assets",
        backup_adapter_script=adapter.absolute(),
        backup_orchestrator_root=orchestrator.absolute(),
        backup_orchestrator_python=python_executable.absolute(),
        backup_orchestrator_entrypoint=entrypoint.absolute(),
    )
    started: list[list[str]] = []

    first_started = threading.Event()
    release_first = threading.Event()
    second_started = threading.Event()
    release_second = threading.Event()
    process_number = 0

    class LiveProcess:
        def __init__(self, number: int) -> None:
            self.number = number

        def wait(self) -> int:
            if self.number == 1:
                first_started.set()
                assert release_first.wait(2)
            else:
                second_started.set()
                assert release_second.wait(2)
            return 0

    def fake_run(args, **kwargs):
        return subprocess.CompletedProcess(args, 0)

    def fake_popen(args, **kwargs):
        nonlocal process_number
        process_number += 1
        started.append(list(args))
        return LiveProcess(process_number)

    monkeypatch.setattr(projection, "_BACKUP_CLI_PROCESS", None)
    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    assert emit_backup_event(output, config) is True
    assert first_started.wait(2)
    # This event is published while the first CLI is still alive.  The
    # dispatcher must retain a follow-up trigger instead of suppressing it.
    assert emit_backup_event(output, config) is True
    assert len(started) == 1
    release_first.set()
    assert second_started.wait(2)
    assert len(started) == 2
    dispatcher = projection._BACKUP_CLI_DISPATCH_THREAD
    assert dispatcher is not None
    release_second.set()
    dispatcher.join(timeout=2)
    assert not dispatcher.is_alive()


def test_dispatcher_slot_cleanup_allows_new_thread_without_lost_trigger(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "58_BackupOrchestrator"
    python_executable = root / "venv" / "Scripts" / "python.exe"
    entrypoint = root / "main.py"
    python_executable.parent.mkdir(parents=True)
    python_executable.write_bytes(b"python")
    entrypoint.write_text("# entrypoint", encoding="utf-8")
    first_started = threading.Event()
    release_first = threading.Event()
    second_started = threading.Event()
    release_second = threading.Event()
    started: list[int] = []

    class ControlledProcess:
        def __init__(self, number: int) -> None:
            self.number = number

        def wait(self) -> int:
            if self.number == 1:
                first_started.set()
                assert release_first.wait(2)
            else:
                second_started.set()
                assert release_second.wait(2)
            return 0

    def fake_popen(args, **kwargs):
        number = len(started) + 1
        started.append(number)
        return ControlledProcess(number)

    monkeypatch.setattr(projection, "_BACKUP_CLI_PROCESS", None)
    monkeypatch.setattr(projection, "_BACKUP_CLI_DISPATCH_THREAD", None)
    monkeypatch.setattr(projection, "_BACKUP_CLI_RETRIGGER", False)
    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    projection._start_backup_orchestrator_cli(root, python_executable, entrypoint)
    assert first_started.wait(2)

    producer_done = threading.Event()

    def producer_after_slot_cleanup() -> None:
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            with projection._BACKUP_CLI_CONDITION:
                if projection._BACKUP_CLI_DISPATCH_THREAD is None:
                    projection._start_backup_orchestrator_cli(root, python_executable, entrypoint)
                    producer_done.set()
                    return
            time.sleep(0.005)

    producer = threading.Thread(target=producer_after_slot_cleanup, daemon=True)
    producer.start()
    release_first.set()
    assert producer_done.wait(2)
    assert second_started.wait(2)
    assert started == [1, 2]
    release_second.set()
    producer.join(timeout=2)
    dispatcher = projection._BACKUP_CLI_DISPATCH_THREAD
    if dispatcher is not None:
        dispatcher.join(timeout=2)
        assert not dispatcher.is_alive()


def test_backup_cli_path_failure_happens_after_event_adapter_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "generated" / "image" / ("c" * 64 + ".png")
    output.parent.mkdir(parents=True)
    output.write_bytes(b"image")
    adapter = tmp_path / "emit-output-backup-event.ps1"
    adapter.write_text("# adapter", encoding="utf-8")
    root = tmp_path / "58_BackupOrchestrator"
    root.mkdir()
    config = GeneratedOutputProjectionConfig(
        export_root=(tmp_path / "generated").absolute(),
        backup_event_inbox=(tmp_path / "events" / "inbox").absolute(),
        backup_destination="private-assets",
        backup_adapter_script=adapter.absolute(),
        backup_orchestrator_root=root.absolute(),
        backup_orchestrator_python=(root / "missing-python.exe").absolute(),
        backup_orchestrator_entrypoint=(root / "missing-main.py").absolute(),
    )
    invoked = False

    def fake_run(args, **kwargs):
        nonlocal invoked
        invoked = True
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(GeneratedOutputProjectionError, match="backup CLI python is unavailable"):
        emit_backup_event(output, config)
    assert invoked is True
