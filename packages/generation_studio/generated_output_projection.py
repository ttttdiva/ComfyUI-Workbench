"""Non-canonical generated-media projection and backup event bridge.

Generation Studio's CAS/Asset/OutputVersion rows remain authoritative.  This
module materializes a disposable, extension-bearing copy for human media
browsers and then (optionally) invokes the existing BackupOrchestrator event
adapter.  It never uploads to Hugging Face itself.  Once the adapter has
atomically published the event, the BackupOrchestrator ``hf-assets run`` CLI is
started as a short-lived background process.  The worker does not wait for the
upload or make a canonical generation depend on its result.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .storage import CasStorage


class GeneratedOutputProjectionError(RuntimeError):
    """Projection or event-emission failure that must not rewrite canonical state."""


_MIME_EXTENSIONS = {
    "image/png": (".png", "image"),
    "image/apng": (".png", "image"),
    "image/jpeg": (".jpg", "image"),
    "image/webp": (".webp", "image"),
    "image/gif": (".gif", "image"),
    "image/bmp": (".bmp", "image"),
    "image/avif": (".avif", "image"),
    "video/mp4": (".mp4", "video"),
    "video/webm": (".webm", "video"),
    "video/quicktime": (".mov", "video"),
    "video/x-matroska": (".mkv", "video"),
    "video/x-msvideo": (".avi", "video"),
}
_DESTINATION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_BACKUP_ENV_ALLOWLIST = frozenset(
    {
        "ALLUSERSPROFILE",
        "APPDATA",
        "COMSPEC",
        "HOMEDRIVE",
        "HOMEPATH",
        "LOCALAPPDATA",
        "NUMBER_OF_PROCESSORS",
        "OS",
        "PATH",
        "PATHEXT",
        "PROCESSOR_ARCHITECTURE",
        "PROGRAMDATA",
        "SystemDrive",
        "SystemRoot",
        "TEMP",
        "TMP",
        "USERPROFILE",
        "USERNAME",
        "WINDIR",
    }
)
_BACKUP_CLI_CONDITION = threading.Condition()
_BACKUP_CLI_PROCESS: Any | None = None
_BACKUP_CLI_DISPATCH_THREAD: threading.Thread | None = None
_BACKUP_CLI_RETRIGGER = False


def _is_reparse_or_symlink(path: Path) -> bool:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    if stat.S_ISLNK(info.st_mode):
        return True
    return bool(getattr(info, "st_file_attributes", 0) & 0x400)


def _assert_normal_directory_tree(path: Path) -> Path:
    if not path.is_absolute():
        raise GeneratedOutputProjectionError("generated export root must be absolute")
    path.mkdir(parents=True, exist_ok=True)
    absolute = path.absolute()
    current = Path(absolute.anchor)
    for part in absolute.parts[1:]:
        current = current / part
        if current.exists() and _is_reparse_or_symlink(current):
            raise GeneratedOutputProjectionError("generated export root contains a reparse point")
    if not path.is_dir():
        raise GeneratedOutputProjectionError("generated export root is not a directory")
    return path


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class GeneratedOutputProjectionConfig:
    export_root: Path
    backup_event_inbox: Path | None = None
    backup_destination: str | None = None
    backup_adapter_script: Path | None = None
    backup_orchestrator_root: Path | None = None
    backup_orchestrator_python: Path | None = None
    backup_orchestrator_entrypoint: Path | None = None
    powershell_executable: str = "powershell.exe"
    event_purpose: str = "backup"

    def __post_init__(self) -> None:
        if self.event_purpose not in {"backup", "media-publication"}:
            raise GeneratedOutputProjectionError("HF event purpose is invalid")

    @property
    def backup_enabled(self) -> bool:
        return bool(
            self.backup_event_inbox
            and self.backup_destination
            and self.backup_adapter_script
        )

    @property
    def backup_dispatch_enabled(self) -> bool:
        """Whether a durable event should trigger one short-lived CLI run."""

        return bool(
            self.backup_orchestrator_root
            and self.backup_orchestrator_python
            and self.backup_orchestrator_entrypoint
        )

    @classmethod
    def from_env(cls, env: dict[str, str] | Any = os.environ) -> GeneratedOutputProjectionConfig | None:
        raw_root = str(env.get("GENERATION_STUDIO_GENERATED_EXPORT_ROOT", "")).strip()
        if not raw_root:
            return None
        inbox_raw = str(env.get("GENERATION_STUDIO_HF_BACKUP_EVENT_DIR", "")).strip()
        destination = str(env.get("GENERATION_STUDIO_HF_BACKUP_DESTINATION", "")).strip()
        adapter_raw = str(env.get("GENERATION_STUDIO_HF_BACKUP_ADAPTER", "")).strip()
        event_purpose = str(env.get("GENERATION_STUDIO_HF_EVENT_PURPOSE", "backup")).strip()
        orchestrator_root_raw = str(
            env.get("GENERATION_STUDIO_HF_BACKUP_ORCHESTRATOR_ROOT", "")
        ).strip()
        orchestrator_python_raw = str(
            env.get("GENERATION_STUDIO_HF_BACKUP_ORCHESTRATOR_PYTHON", "")
        ).strip()
        orchestrator_entrypoint_raw = str(
            env.get("GENERATION_STUDIO_HF_BACKUP_ORCHESTRATOR_ENTRYPOINT", "")
        ).strip()
        if any((inbox_raw, destination, adapter_raw)) and not all((inbox_raw, destination, adapter_raw)):
            # Export remains useful for IIB; incomplete backup configuration is
            # deliberately disabled rather than turning the worker into a
            # startup dependency on BackupOrchestrator.
            inbox_raw = destination = adapter_raw = ""
        if any(
            (
                orchestrator_root_raw,
                orchestrator_python_raw,
                orchestrator_entrypoint_raw,
            )
        ) and not all(
            (
                orchestrator_root_raw,
                orchestrator_python_raw,
                orchestrator_entrypoint_raw,
            )
        ):
            # A durable event is still useful when dispatch is not configured,
            # but never construct a partially specified child command.
            orchestrator_root_raw = orchestrator_python_raw = orchestrator_entrypoint_raw = ""
        return cls(
            export_root=Path(raw_root).expanduser(),
            backup_event_inbox=Path(inbox_raw).expanduser() if inbox_raw else None,
            backup_destination=destination or None,
            backup_adapter_script=Path(adapter_raw).expanduser() if adapter_raw else None,
            event_purpose=event_purpose,
            backup_orchestrator_root=(
                Path(orchestrator_root_raw).expanduser() if orchestrator_root_raw else None
            ),
            backup_orchestrator_python=(
                Path(orchestrator_python_raw).expanduser() if orchestrator_python_raw else None
            ),
            backup_orchestrator_entrypoint=(
                Path(orchestrator_entrypoint_raw).expanduser()
                if orchestrator_entrypoint_raw
                else None
            ),
            powershell_executable=str(
                env.get("GENERATION_STUDIO_HF_BACKUP_POWERSHELL", "powershell.exe")
            ).strip()
            or "powershell.exe",
        )


def project_generated_output(
    storage: CasStorage,
    cas_object: Any,
    config: GeneratedOutputProjectionConfig,
) -> Path | None:
    """Atomically materialize one image/video CAS object for external browsing.

    The target name is content-addressed, so rerunning this projection is
    idempotent.  Existing mismatched files are never replaced.
    """

    mime = str(getattr(cas_object, "mime_type", "")).split(";", 1)[0].strip().lower()
    mapped = _MIME_EXTENSIONS.get(mime)
    if mapped is None:
        return None
    extension, media_kind = mapped
    checksum = str(getattr(cas_object, "checksum", "")).strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", checksum):
        raise GeneratedOutputProjectionError("CAS checksum is invalid")
    storage_key = str(getattr(cas_object, "storage_key", "")).strip()
    if not storage_key:
        raise GeneratedOutputProjectionError("CAS storage key is missing")

    root = _assert_normal_directory_tree(config.export_root)
    target_dir = _assert_normal_directory_tree(root / media_kind)
    target = target_dir / f"{checksum}{extension}"
    if target.exists():
        if not target.is_file() or _is_reparse_or_symlink(target):
            raise GeneratedOutputProjectionError("generated projection target is not a regular file")
        if _hash_file(target) != checksum:
            raise GeneratedOutputProjectionError("generated projection checksum mismatch")
        return target

    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=".generation-studio-",
            suffix=".tmp",
            dir=target_dir,
            delete=False,
        ) as destination:
            temp_path = Path(destination.name)
            digest = hashlib.sha256()
            with storage.open(storage_key) as source:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(chunk)
                    destination.write(chunk)
            destination.flush()
            os.fsync(destination.fileno())
        if digest.hexdigest() != checksum:
            raise GeneratedOutputProjectionError("CAS bytes do not match the committed checksum")
        if target.exists():
            if _hash_file(target) != checksum:
                raise GeneratedOutputProjectionError("generated projection checksum mismatch")
            temp_path.unlink(missing_ok=True)
            return target
        os.replace(temp_path, target)
        temp_path = None
        if _hash_file(target) != checksum:
            target.unlink(missing_ok=True)
            raise GeneratedOutputProjectionError("generated projection verification failed")
        return target
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def emit_backup_event(
    output_path: Path,
    config: GeneratedOutputProjectionConfig,
) -> bool:
    """Durably publish an event, then trigger one short-lived HF drain.

    The PowerShell adapter performs the atomic event-file write.  Only after it
    returns successfully do we start ``hf-assets run``.  The CLI is intentionally
    detached from this producer: upload latency and upload failures must not
    change the already-committed Generation Studio result.  If process launch
    fails, the event remains in the inbox for a later manual run or recovery.
    """

    if not config.backup_enabled:
        return False
    assert config.backup_event_inbox is not None
    assert config.backup_destination is not None
    assert config.backup_adapter_script is not None

    script = config.backup_adapter_script
    if not script.is_absolute() or not script.is_file() or _is_reparse_or_symlink(script):
        raise GeneratedOutputProjectionError("backup adapter script is unavailable")
    inbox = config.backup_event_inbox
    if not inbox.is_absolute():
        raise GeneratedOutputProjectionError("backup event inbox must be absolute")
    if not _DESTINATION_RE.fullmatch(config.backup_destination):
        raise GeneratedOutputProjectionError("backup destination alias is invalid")

    if config.event_purpose == "media-publication":
        from .public_media import PublicMediaError, prepare_public_media

        root = _assert_normal_directory_tree(config.export_root)
        source = output_path.absolute()
        try:
            relative = source.relative_to(root.absolute())
        except ValueError:
            raise GeneratedOutputProjectionError("公開対象がexport rootの外にあります") from None
        cursor = root
        for part in relative.parts:
            cursor = cursor / part
            if _is_reparse_or_symlink(cursor):
                raise GeneratedOutputProjectionError("公開対象のpathにreparse pointがあります")
        if not source.is_file():
            raise GeneratedOutputProjectionError("公開対象のファイルを確認できません")
        public_root = _assert_normal_directory_tree(root / "public")
        try:
            output_path = prepare_public_media(source, public_root)
        except PublicMediaError as exc:
            raise GeneratedOutputProjectionError(str(exc)) from None

    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        completed = subprocess.run(
            [
                config.powershell_executable,
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(script),
                "-OutputPath",
                str(output_path),
                "-AllowedSourceRoot",
                str(config.export_root),
                "-EventInbox",
                str(inbox),
                "-Destination",
                config.backup_destination,
                "-Purpose",
                config.event_purpose,
                "-StabilitySeconds",
                "0",
                "-BackupOrchestratorRoot",
                str(config.backup_orchestrator_root or ""),
                "-BackupOrchestratorPython",
                str(config.backup_orchestrator_python or ""),
                "-BackupOrchestratorEntrypoint",
                str(config.backup_orchestrator_entrypoint or ""),
                "-SkipDispatch",
            ],
            cwd=str(script.parent),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=180,
            check=False,
            creationflags=creationflags,
            env=_backup_orchestrator_environment(),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise GeneratedOutputProjectionError("backup adapter process failed") from exc
    if completed.returncode != 0:
        raise GeneratedOutputProjectionError("backup adapter rejected the generated output")

    if config.backup_dispatch_enabled:
        assert config.backup_orchestrator_root is not None
        assert config.backup_orchestrator_python is not None
        assert config.backup_orchestrator_entrypoint is not None
        root, python_executable, entrypoint = _validate_backup_orchestrator(
            config.backup_orchestrator_root,
            config.backup_orchestrator_python,
            config.backup_orchestrator_entrypoint,
        )
        try:
            # The child reads its own .env/config.  Do not inherit Studio
            # provider keys, bootstrap tokens, or arbitrary developer-shell
            # values into the backup process.
            _start_backup_orchestrator_cli(root, python_executable, entrypoint)
        except (OSError, subprocess.SubprocessError) as exc:
            raise GeneratedOutputProjectionError("backup CLI process could not be started") from exc
    return True


def _start_backup_orchestrator_cli(root: Path, python_executable: Path, entrypoint: Path) -> bool:
    """Start at most one live drain per Generation Studio worker process.

    The event itself is already durable, so a producer that observes another
    drain in flight can return immediately.  A dispatcher thread records a
    retrigger while the child is alive and starts exactly one follow-up child
    after it exits.  This closes the race where an event lands after the
    central CLI's final inbox scan but before its process exit, while still
    preventing one Popen per concurrent generation from waiting on the same
    300-second lock timeout.
    """

    global _BACKUP_CLI_DISPATCH_THREAD, _BACKUP_CLI_RETRIGGER
    with _BACKUP_CLI_CONDITION:
        thread = _BACKUP_CLI_DISPATCH_THREAD
        if thread is None or not thread.is_alive():
            # Consume the event that starts this dispatcher.  Any producer
            # arriving after the thread slot is published sets the flag below
            # and is therefore retained during thread startup.
            _BACKUP_CLI_RETRIGGER = False
            thread = threading.Thread(
                target=_backup_cli_dispatch_loop,
                args=(root, python_executable, entrypoint),
                name="generation-studio-hf-backup-dispatch",
                daemon=True,
            )
            _BACKUP_CLI_DISPATCH_THREAD = thread
            thread.start()
        else:
            _BACKUP_CLI_RETRIGGER = True
        _BACKUP_CLI_CONDITION.notify_all()
    return True


def _backup_cli_dispatch_loop(root: Path, python_executable: Path, entrypoint: Path) -> None:
    """Own one CLI at a time and honor retriggers that arrive during its run."""

    global _BACKUP_CLI_PROCESS, _BACKUP_CLI_DISPATCH_THREAD, _BACKUP_CLI_RETRIGGER
    first_launch = True
    while True:
        with _BACKUP_CLI_CONDITION:
            if first_launch:
                # The event that created this dispatcher is the first launch;
                # _start_backup_orchestrator_cli already consumed it before
                # publishing the thread slot.
                first_launch = False
            elif not _BACKUP_CLI_RETRIGGER:
                # Mark the thread slot free while holding the condition.  A
                # producer arriving immediately after this point can therefore
                # create a fresh dispatcher instead of losing its trigger.
                _BACKUP_CLI_DISPATCH_THREAD = None
                return
            else:
                # Consume the coalesced events and let this same dispatcher
                # launch one follow-up after the current child has exited.
                _BACKUP_CLI_RETRIGGER = False
        try:
            process = subprocess.Popen(
                [str(python_executable), str(entrypoint), "hf-assets", "run"],
                cwd=str(root),
                env=_backup_orchestrator_environment(),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                close_fds=True,
            )
        except (OSError, ValueError, subprocess.SubprocessError):
            # The event remains durable.  A later producer/manual invocation
            # can retry; do not keep a failing dispatcher thread alive.
            with _BACKUP_CLI_CONDITION:
                _BACKUP_CLI_PROCESS = None
                _BACKUP_CLI_RETRIGGER = False
                _BACKUP_CLI_DISPATCH_THREAD = None
            return
        with _BACKUP_CLI_CONDITION:
            _BACKUP_CLI_PROCESS = process
        try:
            process.wait()
        except (OSError, subprocess.SubprocessError):
            # Process termination is enough to release the single-flight slot;
            # any event published during the lifetime is still handled below.
            pass
        finally:
            with _BACKUP_CLI_CONDITION:
                _BACKUP_CLI_PROCESS = None


def _validate_backup_orchestrator(
    root: Path,
    python_executable: Path,
    entrypoint: Path,
) -> tuple[Path, Path, Path]:
    """Validate the configured sibling runtime without exposing its paths."""

    try:
        root = root.expanduser().absolute()
        python_executable = python_executable.expanduser().absolute()
        entrypoint = entrypoint.expanduser().absolute()
    except (OSError, RuntimeError) as exc:
        raise GeneratedOutputProjectionError("backup CLI paths are invalid") from exc
    if not root.is_dir() or _is_reparse_or_symlink(root):
        raise GeneratedOutputProjectionError("backup CLI root is unavailable")
    for path, label in ((python_executable, "python"), (entrypoint, "entrypoint")):
        if not path.is_file() or _is_reparse_or_symlink(path):
            raise GeneratedOutputProjectionError(f"backup CLI {label} is unavailable")
        try:
            path.relative_to(root)
        except ValueError as exc:
            raise GeneratedOutputProjectionError(f"backup CLI {label} is outside its root") from exc
    return root, python_executable, entrypoint


def _backup_orchestrator_environment() -> dict[str, str]:
    """Return a minimal non-secret environment for the detached CLI."""

    current = os.environ
    # Environment names are case-insensitive on Windows.  Match by lower-case
    # key so a differently-cased developer variable cannot bypass the allowlist.
    allowed = {name.lower() for name in _BACKUP_ENV_ALLOWLIST}
    return {key: value for key, value in current.items() if key.lower() in allowed}


__all__ = [
    "GeneratedOutputProjectionConfig",
    "GeneratedOutputProjectionError",
    "emit_backup_event",
    "project_generated_output",
]
