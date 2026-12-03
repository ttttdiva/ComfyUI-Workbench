"""Browser operated ChatGPT and Nano Banana image providers.

The provider intentionally implements the existing ``remote_image``
``ImageGenerationProvider`` protocol.  The transport is different from the
API adapters: a worker-owned ``cua_repl`` MCP process drives the user's
already-authenticated browser, while this module owns only the temporary
input/output files, durable submission journal, and output validation.

No browser cookie, storage state, access token, or API key is read or copied.
The browser driver is a fixed server-owned script.  User requests can supply
semantic prompt/settings and CAS bytes only; they cannot choose an executable,
MCP arguments, browser endpoint, path, or URL.
"""

from __future__ import annotations

import asyncio
import base64
import importlib.resources
import json
import math
import os
import re
import shutil
import tempfile
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import TracebackType
from typing import Any

from PIL import Image, UnidentifiedImageError

from .browser_mcp_runtime import (
    BrowserMcpConfigError,
    BrowserMcpError,
    BrowserMcpHealth,
    BrowserMcpServerConfig,
    McpStdioSession,
    load_trusted_cua_config,
)
from .image_provider import (
    IMAGE_INPUT_MAX_BYTES,
    IMAGE_OUTPUT_MAX_BYTES,
    ImageGenerationProviderError,
    ImageGenerationProviderRequest,
    ImageGenerationProviderResult,
)

CHATGPT_BROWSER_PROVIDER_ID = "chatgpt_browser"
CHATGPT_BROWSER_MODEL_ID = "chatgpt-web-images"
GEMINI_BROWSER_PROVIDER_ID = "gemini_browser"
GEMINI_BROWSER_MODEL_ID = "nano-banana-web"

BROWSER_DRIVER_PROTOCOL = "generation_studio.browser_image.v1"
BROWSER_DRIVER_MARKER = "STUDIO_BROWSER_IMAGE:"
BROWSER_DRIVER_MAX_BYTES = 256 * 1024
BROWSER_OUTPUT_MAX_BASE64_CHARS = ((IMAGE_OUTPUT_MAX_BYTES + 2) // 3) * 4 + 4
BROWSER_MAX_PIXELS = 16_777_216
BROWSER_MAX_DIMENSION = 16_384
BROWSER_MAX_POLL_SECONDS = 10 * 60.0
BROWSER_DEFAULT_TIMEOUT_SECONDS = 10 * 60.0
# The installed browser bridge on the target desktop is Edge.  This is a
# worker-owned backend selection; API requests cannot override it.  A
# deployment that intentionally uses another documented CUA backend supplies
# the value from its server-owned runtime configuration.
BROWSER_DEFAULT_BROWSER_ID = "edge"
BROWSER_JOURNAL_VERSION = 1

_ALLOWED_IMAGE_MIME_TYPES = frozenset({"image/png", "image/jpeg", "image/webp"})
_FORMAT_MIME_TYPES = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}
_SAFE_RUN_ID = re.compile(r"^run_[A-Za-z0-9_-]{8,160}$")
_SAFE_GENERATION_ID = re.compile(r"^[A-Za-z0-9._:-]{1,160}$")
_SAFE_BROWSER_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}$")
_WINDOWS_ABSOLUTE_PATH = re.compile(r"^[A-Za-z]:[\\/]")
_URL_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")
_SAFE_FAILURE_CODES = frozenset(
    {
        "browser_composer_unavailable",
        "browser_connection_required",
        "browser_file_upload_not_allowed",
        "browser_generated_image_missing",
        "browser_generation_refused",
        "browser_human_verification_required",
        "browser_image_copy_unavailable",
        "browser_image_dimensions_mismatch",
        "browser_image_acquisition_timeout",
        "browser_image_too_large",
        "browser_invalid_image",
        "browser_login_required",
        "browser_multiple_upload_unavailable",
        "browser_not_prepared",
        "browser_not_submitted",
        "browser_rate_limited",
        "browser_download_failed",
        "browser_prepare_failed",
        "control_interrupted",
        "driver_api_unavailable",
        "input_invalid",
        "journal_invalid",
        "locator_timeout",
        "output_invalid",
        "output_acquisition_invalid",
        "output_byte_length_mismatch",
        "output_cardinality_invalid",
        "output_checksum_invalid",
        "output_checksum_mismatch",
        "output_decode_invalid",
        "output_dimensions_invalid",
        "output_encoding_invalid",
        "output_file_unavailable",
        "output_format_invalid",
        "output_mime_invalid",
        "output_mime_mismatch",
        "output_missing",
        "output_path_invalid",
        "output_receipt_invalid",
        "output_size_exceeded",
        "output_state_invalid",
        "rate_limited",
        "reference_error",
        "unknown_failure",
    }
)
_SAFE_FAILURE_CAUSES = frozenset(
    {
        "cancellation",
        "driver",
        "input_validation",
        "journal",
        "mcp_transport",
        "output_validation",
        "provider",
        "timeout",
    }
)
_EXPLICIT_DRIVER_FAILURE_CODES = (
    "browser_rate_limited",
    "browser_download_failed",
    "browser_prepare_failed",
    "browser_image_acquisition_timeout",
    "browser_image_too_large",
    "browser_login_required",
    "browser_connection_required",
    "browser_file_upload_not_allowed",
    "browser_multiple_upload_unavailable",
    "browser_composer_unavailable",
    "browser_generated_image_missing",
    "browser_generation_refused",
    "browser_human_verification_required",
    "browser_image_copy_unavailable",
    "browser_image_dimensions_mismatch",
    "browser_invalid_image",
    "browser_not_prepared",
    "browser_not_submitted",
)
_KNOWN_REJECTED_FAILURE_CODES = frozenset(
    {
        "browser_composer_unavailable",
        "browser_connection_required",
        "browser_file_upload_not_allowed",
        "browser_generation_refused",
        "browser_login_required",
        "browser_multiple_upload_unavailable",
        "browser_rate_limited",
    }
)
_SAFE_DRIVER_ERROR_NAMES = frozenset(
    {
        "AbortError",
        "Error",
        "NotAllowedError",
        "PlaywrightError",
        "ReferenceError",
        "SecurityError",
        "TimeoutError",
        "TypeError",
        "UnknownError",
    }
)
_SAFE_DRIVER_ERROR_CODES = frozenset(
    _SAFE_FAILURE_CODES
    | {
        "browser_driver_error",
        "EACCES",
        "EEXIST",
        "ENOSPC",
        "ENOENT",
        "EPERM",
        "EROFS",
        "ERR_ACCESS_DENIED",
        "ERR_INVALID_ARG_TYPE",
        "ERR_INVALID_ARG_VALUE",
        "ERR_MODULE_NOT_FOUND",
        "unclassified",
    }
)
_SAFE_FAILURE_SUBPHASE = re.compile(r"^[a-z][a-z0-9_.-]{1,63}$")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SOURCE_BROWSER_DRIVER_PATH = _REPO_ROOT / "packages" / "browser-image-driver" / "driver.js"
try:
    _BUNDLED_BROWSER_DRIVER_PATH = Path(
        str(importlib.resources.files(__package__).joinpath("browser_image_driver", "driver.js"))
    )
except (ModuleNotFoundError, FileNotFoundError, TypeError, AttributeError):
    _BUNDLED_BROWSER_DRIVER_PATH = None
DEFAULT_BROWSER_DRIVER_PATH = (
    _SOURCE_BROWSER_DRIVER_PATH
    if _SOURCE_BROWSER_DRIVER_PATH.is_file()
    else (_BUNDLED_BROWSER_DRIVER_PATH or _SOURCE_BROWSER_DRIVER_PATH)
)
DEFAULT_BROWSER_JOB_ROOT = _REPO_ROOT / "runtime" / "generation-studio" / "browser-jobs"
DEFAULT_BROWSER_JOURNAL_ROOT = _REPO_ROOT / "runtime" / "generation-studio" / "browser-journal"


class BrowserImageGenerationError(ImageGenerationProviderError):
    """Sanitized browser generation failure with static journal metadata."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "unknown_failure",
        cause: str = "provider",
        phase: str | None = None,
        subphase: str | None = None,
        driver_error_name: str | None = None,
        driver_error_code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.failure_code = code if code in _SAFE_FAILURE_CODES else "unknown_failure"
        self.safe_error_code = self.failure_code
        self.failure_cause = cause if cause in _SAFE_FAILURE_CAUSES else "provider"
        self.failure_phase = phase
        self.failure_subphase = subphase if isinstance(subphase, str) and _SAFE_FAILURE_SUBPHASE.fullmatch(subphase) else None
        self.driver_error_name = (
            driver_error_name if isinstance(driver_error_name, str) and driver_error_name in _SAFE_DRIVER_ERROR_NAMES else None
        )
        self.driver_error_code = (
            driver_error_code if isinstance(driver_error_code, str) and driver_error_code in _SAFE_DRIVER_ERROR_CODES else None
        )


class BrowserGenerationNeedsAttention(BrowserImageGenerationError):
    """The submission outcome is unknown and must not be sent again."""


class BrowserGenerationAlreadyCompleted(BrowserImageGenerationError):
    """A durable Run already has a completed browser submission."""


class BrowserGenerationReconciliationRequired(BrowserGenerationNeedsAttention):
    """Compatibility alias for callers that name the recovery state."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()  # noqa: UP017 - Python 3.10 runtime compatibility


def _safe_id(value: Any, *, field_name: str, pattern: re.Pattern[str]) -> str:
    if not isinstance(value, str) or not pattern.fullmatch(value) or ".." in value:
        raise BrowserImageGenerationError(f"browser {field_name} is invalid")
    return value


def _safe_timeout(value: Any, *, field_name: str, maximum: float = BROWSER_DEFAULT_TIMEOUT_SECONDS) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BrowserImageGenerationError(f"browser {field_name} is invalid")
    result = float(value)
    if not math.isfinite(result) or result < 0.001 or result > maximum:
        raise BrowserImageGenerationError(f"browser {field_name} is invalid")
    return result


def _classify_failure_text(value: Any, *, default: str = "unknown_failure") -> str:
    """Map transient provider text to a bounded, non-sensitive code."""

    if not isinstance(value, str):
        return default if default in _SAFE_FAILURE_CODES else "unknown_failure"
    text = value[:8_192].lower()
    for code in _EXPLICIT_DRIVER_FAILURE_CODES:
        if re.search(rf"(?<![a-z0-9_]){re.escape(code)}(?![a-z0-9_])", text):
            return code
    if re.search(r"rate.?limit|too many requests|429|リクエストが多すぎ", text):
        return "rate_limited"
    if re.search(r"interrupt|cancel|canceled|cancelled|stopped|user stopped", text):
        return "control_interrupted"
    if re.search(r"deadline exceeded|timed out|timeout|time limit|waiting on|no_matches|locator", text):
        return "locator_timeout"
    if re.search(r"referenceerror|is not defined|unsupported .*api|capability|protocol", text):
        return "reference_error"
    if re.search(r"output|image|mime|dimension|decode|clipboard|url|path", text):
        return "output_invalid"
    if re.search(r"input|upload|filechooser|source", text):
        return "input_invalid"
    if re.search(r"mcp|transport|process|session|browser.*unavailable", text):
        return "driver_api_unavailable"
    return default if default in _SAFE_FAILURE_CODES else "unknown_failure"


def _failure_metadata(exc: BaseException, phase: str) -> tuple[str, str, str]:
    code = getattr(exc, "failure_code", None)
    cause = getattr(exc, "failure_cause", None)
    if not isinstance(code, str) or code not in _SAFE_FAILURE_CODES or code == "unknown_failure":
        code = _classify_failure_text(
            str(exc),
            default="driver_api_unavailable" if isinstance(exc, (BrowserMcpError, OSError)) else "unknown_failure",
        )
    if not isinstance(cause, str) or cause not in _SAFE_FAILURE_CAUSES or (
        cause == "provider" and code in {"output_invalid", "input_invalid"}
    ):
        if isinstance(exc, asyncio.CancelledError):
            cause = "cancellation"
        elif isinstance(exc, TimeoutError):
            cause = "timeout"
        elif isinstance(exc, BrowserMcpError):
            cause = "mcp_transport"
        elif code == "output_invalid":
            cause = "output_validation"
        elif code == "input_invalid":
            cause = "input_validation"
        elif code in {"locator_timeout", "control_interrupted"}:
            cause = "driver"
        else:
            cause = "provider"
    return code, cause, phase


def _needs_attention_error(exc: BaseException, phase: str) -> BrowserGenerationNeedsAttention:
    code, cause, failure_phase = _failure_metadata(exc, phase)
    return BrowserGenerationNeedsAttention(
        "browser submission outcome is unknown; reconcile the Run before retrying",
        code=code,
        cause=cause,
        phase=failure_phase,
        subphase=getattr(exc, "failure_subphase", None),
        driver_error_name=getattr(exc, "driver_error_name", None),
        driver_error_code=getattr(exc, "driver_error_code", None),
    )


def _needs_attention_from_record(record: Mapping[str, Any]) -> BrowserGenerationNeedsAttention:
    code = record.get("safe_error_code", record.get("failure_code", "unknown_failure"))
    cause = record.get("cause_type", record.get("failure_cause", "provider"))
    phase = record.get("failure_phase", "unknown")
    if not isinstance(code, str) or code not in _SAFE_FAILURE_CODES:
        code = "unknown_failure"
    if not isinstance(cause, str) or cause not in _SAFE_FAILURE_CAUSES:
        cause = "provider"
    if not isinstance(phase, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,31}", phase):
        phase = "unknown"
    return BrowserGenerationNeedsAttention(
        "browser submission outcome is unknown; reconcile the Run before retrying",
        code=code,
        cause=cause,
        phase=phase,
    )


def _browser_kind(provider_id: str, model_id: str) -> str:
    pair = (provider_id, model_id)
    if pair == (CHATGPT_BROWSER_PROVIDER_ID, CHATGPT_BROWSER_MODEL_ID):
        return "chatgpt"
    if pair == (GEMINI_BROWSER_PROVIDER_ID, GEMINI_BROWSER_MODEL_ID):
        return "gemini"
    raise BrowserImageGenerationError("unknown browser image provider/model")


def _canonical_request_digest(request: ImageGenerationProviderRequest) -> str:
    payload = {
        "run_id": request.run_id,
        "prompt_sha256": sha256(request.prompt.encode("utf-8")).hexdigest(),
        "negative_prompt_sha256": sha256(request.negative_prompt.encode("utf-8")).hexdigest(),
        "seed": request.seed,
        "aspect_ratio": request.aspect_ratio,
        "width": request.width,
        "height": request.height,
        "image_semantics": request.image_semantics.model_dump(mode="json"),
        "generation_settings": request.generation_settings,
        "inputs": [
            {"asset_id": item.asset_id, "checksum": item.checksum, "mime_type": item.mime_type}
            for item in request.input_images
        ],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return sha256(encoded).hexdigest()


@dataclass(frozen=True)
class BrowserImageProviderConfig:
    """Worker-owned browser transport settings.

    ``mcp_config`` and ``driver_script_path`` are dependency-injection seams
    for the worker and tests.  They are never reconstructed from an API
    request.  When omitted, the installed Codex ``cua_repl`` config and this
    repository's fixed driver path are used.
    """

    provider_id: str = CHATGPT_BROWSER_PROVIDER_ID
    model_id: str = CHATGPT_BROWSER_MODEL_ID
    mcp_config: BrowserMcpServerConfig | None = None
    driver_script_path: Path = DEFAULT_BROWSER_DRIVER_PATH
    browser_id: str = BROWSER_DEFAULT_BROWSER_ID
    job_root: Path = DEFAULT_BROWSER_JOB_ROOT
    journal_root: Path = DEFAULT_BROWSER_JOURNAL_ROOT
    timeout_seconds: float = BROWSER_DEFAULT_TIMEOUT_SECONDS
    poll_interval_seconds: float = 0.5

    def __post_init__(self) -> None:
        _browser_kind(self.provider_id, self.model_id)
        if not isinstance(self.driver_script_path, Path):
            object.__setattr__(self, "driver_script_path", Path(self.driver_script_path))
        if not self.driver_script_path.is_absolute():
            raise BrowserImageGenerationError("browser driver path must be server-owned and absolute")
        if not isinstance(self.job_root, Path):
            object.__setattr__(self, "job_root", Path(self.job_root))
        if not isinstance(self.journal_root, Path):
            object.__setattr__(self, "journal_root", Path(self.journal_root))
        for value, name in ((self.job_root, "job root"), (self.journal_root, "journal root")):
            if not value.is_absolute():
                raise BrowserImageGenerationError(f"browser {name} must be absolute")
        _safe_id(self.browser_id, field_name="browser id", pattern=_SAFE_BROWSER_ID)
        object.__setattr__(
            self,
            "timeout_seconds",
            _safe_timeout(self.timeout_seconds, field_name="timeout", maximum=BROWSER_DEFAULT_TIMEOUT_SECONDS),
        )
        object.__setattr__(
            self,
            "poll_interval_seconds",
            _safe_timeout(self.poll_interval_seconds, field_name="poll interval", maximum=30.0),
        )

    @classmethod
    def from_trusted_config(
        cls,
        *,
        provider_id: str = CHATGPT_BROWSER_PROVIDER_ID,
        model_id: str = CHATGPT_BROWSER_MODEL_ID,
        driver_script_path: Path = DEFAULT_BROWSER_DRIVER_PATH,
        browser_id: str = BROWSER_DEFAULT_BROWSER_ID,
        job_root: Path = DEFAULT_BROWSER_JOB_ROOT,
        journal_root: Path = DEFAULT_BROWSER_JOURNAL_ROOT,
        timeout_seconds: float = BROWSER_DEFAULT_TIMEOUT_SECONDS,
        poll_interval_seconds: float = 0.5,
    ) -> BrowserImageProviderConfig:
        try:
            mcp_config = load_trusted_cua_config()
        except BrowserMcpConfigError:
            # Catalog/status can still represent the provider as unavailable;
            # generate() fails closed without opening any process.
            mcp_config = None
        return cls(
            provider_id=provider_id,
            model_id=model_id,
            mcp_config=mcp_config,
            driver_script_path=driver_script_path,
            browser_id=browser_id,
            job_root=job_root,
            journal_root=journal_root,
            timeout_seconds=timeout_seconds,
            poll_interval_seconds=poll_interval_seconds,
        )


class BrowserGenerationJournal:
    """Small atomic, secret-free journal keyed by durable Run id."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def _path(self, run_id: str) -> Path:
        _safe_id(run_id, field_name="run id", pattern=_SAFE_RUN_ID)
        return self.root / f"{run_id}.json"

    def _output_path(self, run_id: str) -> Path:
        _safe_id(run_id, field_name="run id", pattern=_SAFE_RUN_ID)
        return self.root / f"{run_id}.image"

    def _diagnostic_path(self, run_id: str) -> Path:
        _safe_id(run_id, field_name="run id", pattern=_SAFE_RUN_ID)
        return self.root / "diagnostics" / f"{run_id}.image"

    def read(self, run_id: str) -> dict[str, Any] | None:
        path = self._path(run_id)
        try:
            if not path.is_file() or path.is_symlink():
                return None
            raw = path.read_text(encoding="utf-8")
            if len(raw.encode("utf-8")) > 128 * 1024:
                raise BrowserImageGenerationError("browser generation journal is invalid")
            value = json.loads(raw)
        except BrowserImageGenerationError:
            raise
        except (OSError, UnicodeError, json.JSONDecodeError):
            raise BrowserImageGenerationError("browser generation journal is invalid") from None
        if not isinstance(value, dict) or value.get("version") != BROWSER_JOURNAL_VERSION:
            raise BrowserImageGenerationError("browser generation journal is invalid")
        return value

    def write(self, record: Mapping[str, Any]) -> None:
        run_id = _safe_id(record.get("run_id"), field_name="run id", pattern=_SAFE_RUN_ID)
        clean = dict(record)
        clean["version"] = BROWSER_JOURNAL_VERSION
        clean["updated_at"] = _now()
        encoded = json.dumps(clean, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        if len(encoded) > 128 * 1024:
            raise BrowserImageGenerationError("browser generation journal is too large")
        self.root.mkdir(parents=True, exist_ok=True)
        target = self._path(run_id)
        temporary: Path | None = None
        try:
            fd, temporary_name = tempfile.mkstemp(prefix=f".{run_id}.", suffix=".tmp", dir=self.root)
            temporary = Path(temporary_name)
            with os.fdopen(fd, "wb") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, target)
        except (OSError, ValueError):
            raise BrowserImageGenerationError("browser generation journal could not be saved") from None
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass

    def persist_output(self, run_id: str, data: bytes) -> None:
        """Retain a validated output for idempotent post-worker recovery."""

        if not isinstance(data, bytes) or not data or len(data) > IMAGE_OUTPUT_MAX_BYTES:
            raise BrowserImageGenerationError("browser output retention is invalid")
        self.root.mkdir(parents=True, exist_ok=True)
        target = self._output_path(run_id)
        temporary: Path | None = None
        try:
            fd, temporary_name = tempfile.mkstemp(prefix=f".{run_id}.", suffix=".image.tmp", dir=self.root)
            temporary = Path(temporary_name)
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, target)
        except (OSError, ValueError):
            raise BrowserImageGenerationError("browser output could not be retained") from None
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass

    def read_output(self, run_id: str, expected_checksum: str) -> bytes:
        path = self._output_path(run_id)
        try:
            if not path.is_file() or path.is_symlink():
                raise BrowserGenerationNeedsAttention("completed browser output is unavailable; reconcile the Run")
            size = path.stat().st_size
            if size < 1 or size > IMAGE_OUTPUT_MAX_BYTES:
                raise BrowserGenerationNeedsAttention("completed browser output is invalid; reconcile the Run")
            with path.open("rb") as handle:
                data = handle.read(IMAGE_OUTPUT_MAX_BYTES + 1)
        except BrowserGenerationNeedsAttention:
            raise
        except OSError:
            raise BrowserGenerationNeedsAttention("completed browser output is unavailable; reconcile the Run") from None
        if len(data) > IMAGE_OUTPUT_MAX_BYTES or sha256(data).hexdigest() != expected_checksum:
            raise BrowserGenerationNeedsAttention("completed browser output checksum is invalid; reconcile the Run")
        return data

    def persist_diagnostic_image(self, run_id: str, data: bytes) -> tuple[str, str]:
        """Retain a bounded diagnostic screenshot outside the output CAS."""

        if not isinstance(data, bytes) or not data or len(data) > IMAGE_OUTPUT_MAX_BYTES:
            raise BrowserImageGenerationError("browser diagnostic image is invalid")
        target = self._diagnostic_path(run_id)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary: Path | None = None
        try:
            fd, temporary_name = tempfile.mkstemp(prefix=f".{run_id}.", suffix=".diagnostic.tmp", dir=target.parent)
            temporary = Path(temporary_name)
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, target)
        except (OSError, ValueError):
            raise BrowserImageGenerationError("browser diagnostic image could not be retained") from None
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
        return str(target.relative_to(self.root)), sha256(data).hexdigest()

    def read_retry_disposition(
        self,
        run_id: str,
        *,
        provider_id: str,
        model_id: str,
        request_digest: str | None = None,
    ) -> BrowserRetryDisposition:
        """Classify a worker retry using only trusted journal/cache state.

        When supplied, the caller's complete server-owned request digest must
        match exactly. A legacy three-argument admission call may omit it,
        but then ``digest_verified`` is false and the worker must perform its
        own complete digest check before adopting a replay candidate. This
        helper never reconstructs a digest from API input and never writes
        state, starts a browser session, or returns a raw journal/path
        projection.
        """

        try:
            record = self.read(run_id)
        except BrowserImageGenerationError:
            return BrowserRetryDisposition("uncertain", "journal_invalid")
        if record is None:
            return BrowserRetryDisposition("safe_pre_submit", "journal_missing")
        if (
            record.get("run_id") != run_id
            or record.get("provider_id") != provider_id
            or record.get("model_id") != model_id
            or (request_digest is not None and record.get("request_digest") != request_digest)
        ):
            return BrowserRetryDisposition("uncertain", "journal_identity_mismatch")
        state = record.get("state")
        if state in {"downloaded", "succeeded"}:
            try:
                if request_digest is None:
                    journal_digest = record.get("request_digest")
                    if not isinstance(journal_digest, str) or not re.fullmatch(r"[a-f0-9]{64}", journal_digest):
                        raise BrowserGenerationNeedsAttention("browser retry journal digest is invalid; reconcile the Run")
                    checksum = record.get("output_checksum")
                    declared_mime = record.get("mime_type")
                    if not isinstance(checksum, str) or not re.fullmatch(r"[a-f0-9]{64}", checksum):
                        raise BrowserGenerationNeedsAttention("browser retry journal output checksum is invalid; reconcile the Run")
                    if not isinstance(declared_mime, str) or declared_mime not in _ALLOWED_IMAGE_MIME_TYPES:
                        raise BrowserGenerationNeedsAttention("browser retry journal MIME type is invalid; reconcile the Run")
                    data = self.read_output(run_id, checksum)
                    image_bytes, mime_type, width, height = _decode_image_bytes(data, declared_mime=declared_mime)
                    generation_id = record.get("provider_generation_id")
                    if generation_id is not None and (
                        not isinstance(generation_id, str) or not _SAFE_GENERATION_ID.fullmatch(generation_id)
                    ):
                        raise BrowserGenerationNeedsAttention("browser retry journal generation id is invalid; reconcile the Run")
                    replay = BrowserGenerationReplay(
                        run_id=run_id,
                        provider_id=provider_id,
                        model_id=model_id,
                        request_digest=journal_digest,
                        state=str(record["state"]),
                        output_checksum=checksum,
                        mime_type=mime_type,
                        width=width,
                        height=height,
                        provider_generation_id=generation_id,
                        image_bytes=image_bytes,
                    )
                else:
                    replay = self.read_replay_projection(
                        run_id,
                        provider_id=provider_id,
                        model_id=model_id,
                        request_digest=request_digest,
                    )
            except BrowserImageGenerationError:
                return BrowserRetryDisposition("uncertain", "cached_output_invalid")
            if replay is None:
                return BrowserRetryDisposition("uncertain", "cached_output_missing")
            return BrowserRetryDisposition(
                "replayable",
                "cached_output_valid",
                replay=replay,
                digest_verified=request_digest is not None,
            )
        if state in {"submit_sent", "submitted", "unknown_submission", "polling", "downloading", "cancel_requested"} or (
            state in {"failed", "cancelled"} and record.get("external_submission_started") is True
        ):
            return BrowserRetryDisposition("uncertain", "external_submission_unknown")
        if state in {"created", "prepared", "failed", "cancelled"}:
            return BrowserRetryDisposition("safe_pre_submit", "pre_submit_failure")
        return BrowserRetryDisposition("uncertain", "journal_state_invalid")

    def read_replay_projection(
        self,
        run_id: str,
        *,
        provider_id: str,
        model_id: str,
        request_digest: str,
    ) -> BrowserGenerationReplay | None:
        """Read a validated downloaded/succeeded result without mutation.

        This is the worker retry seam. It only accepts an exact Run/provider/
        model/request-digest match and the journal's fixed output path; it
        never consults browser state or starts a new submission.
        """

        record = self.read(run_id)
        if record is None:
            return None
        if (
            record.get("run_id") != run_id
            or record.get("provider_id") != provider_id
            or record.get("model_id") != model_id
            or record.get("request_digest") != request_digest
        ):
            raise BrowserImageGenerationError("browser retry journal does not match the Run")
        if record.get("state") not in {"downloaded", "succeeded"}:
            return None
        if not isinstance(request_digest, str) or not re.fullmatch(r"[a-f0-9]{64}", request_digest):
            raise BrowserGenerationNeedsAttention("browser retry journal digest is invalid; reconcile the Run")
        checksum = record.get("output_checksum")
        if not isinstance(checksum, str) or not re.fullmatch(r"[a-f0-9]{64}", checksum):
            raise BrowserGenerationNeedsAttention("browser retry journal output checksum is invalid; reconcile the Run")
        data = self.read_output(run_id, checksum)
        declared_mime = record.get("mime_type")
        if not isinstance(declared_mime, str) or declared_mime not in _ALLOWED_IMAGE_MIME_TYPES:
            raise BrowserGenerationNeedsAttention("browser retry journal MIME type is invalid; reconcile the Run")
        image_bytes, mime_type, width, height = _decode_image_bytes(data, declared_mime=declared_mime)
        generation_id = record.get("provider_generation_id")
        if generation_id is not None and (
            not isinstance(generation_id, str) or not _SAFE_GENERATION_ID.fullmatch(generation_id)
        ):
            raise BrowserGenerationNeedsAttention("browser retry journal generation id is invalid; reconcile the Run")
        return BrowserGenerationReplay(
            run_id=run_id,
            provider_id=provider_id,
            model_id=model_id,
            request_digest=request_digest,
            state=str(record["state"]),
            output_checksum=checksum,
            mime_type=mime_type,
            width=width,
            height=height,
            provider_generation_id=generation_id,
            image_bytes=image_bytes,
        )

    read_replayable = read_replay_projection


@dataclass(frozen=True)
class BrowserGenerationReplay:
    """Validated worker-only browser output replay projection."""

    run_id: str
    provider_id: str
    model_id: str
    request_digest: str
    state: str
    output_checksum: str
    mime_type: str
    width: int
    height: int
    provider_generation_id: str | None
    image_bytes: bytes

    def as_dict(self) -> dict[str, Any]:
        """Return metadata only; output bytes stay inside the worker."""

        return {
            "replayable": True,
            "run_id": self.run_id,
            "provider_id": self.provider_id,
            "model_id": self.model_id,
            "request_digest": self.request_digest,
            "state": self.state,
            "output_checksum": self.output_checksum,
            "mime_type": self.mime_type,
            "width": self.width,
            "height": self.height,
            "provider_generation_id": self.provider_generation_id,
        }


@dataclass(frozen=True)
class BrowserRetryDisposition:
    """Typed worker-only retry classification with no raw path/bytes export."""

    decision: str
    reason_code: str
    replay: BrowserGenerationReplay | None = None
    digest_verified: bool = False

    def __post_init__(self) -> None:
        if self.decision not in {"replayable", "uncertain", "safe_pre_submit"}:
            raise ValueError("browser retry decision is invalid")
        if not re.fullmatch(r"[a-z][a-z0-9_]{2,63}", self.reason_code):
            raise ValueError("browser retry reason code is invalid")
        if (self.decision == "replayable") != (self.replay is not None):
            raise ValueError("browser retry replay projection is inconsistent")
        if not isinstance(self.digest_verified, bool):
            raise TypeError("browser retry digest verification is invalid")
        if self.digest_verified and self.replay is None:
            raise ValueError("browser retry digest verification is inconsistent")

    @property
    def disposition(self) -> str:
        return self.decision

    @property
    def status(self) -> str:
        return self.decision

    @property
    def replay_candidate(self) -> BrowserGenerationReplay | None:
        return self.replay

    def as_dict(self) -> dict[str, Any]:
        value: dict[str, Any] = {
            "decision": self.decision,
            "reason_code": self.reason_code,
            "digest_verified": self.digest_verified,
        }
        if self.replay is not None:
            value["replay"] = self.replay.as_dict()
        return value


def read_browser_generation_replay(
    journal_root: Path,
    run_id: str,
    *,
    provider_id: str,
    model_id: str,
    request_digest: str,
) -> BrowserGenerationReplay | None:
    """Read-only convenience wrapper for worker retry/reconciliation code."""

    return BrowserGenerationJournal(journal_root).read_replay_projection(
        run_id,
        provider_id=provider_id,
        model_id=model_id,
        request_digest=request_digest,
    )


def read_browser_generation_retry_status(
    run_id: str,
    provider_id: str,
    model_id: str,
    request_digest: str | None = None,
    *,
    journal_root: Path = DEFAULT_BROWSER_JOURNAL_ROOT,
) -> BrowserRetryDisposition:
    """Read a retry disposition using the worker's complete request digest.

    A missing digest leaves ``digest_verified`` false on a replayable
    disposition. The worker must perform its complete request digest check
    before adopting those bytes; this helper never derives a digest from API
    input.
    """

    return BrowserGenerationJournal(journal_root).read_retry_disposition(
        run_id,
        provider_id=provider_id,
        model_id=model_id,
        request_digest=request_digest,
    )


@dataclass
class _ActiveBrowserRun:
    run_id: str
    session: McpStdioSession
    journal: BrowserGenerationJournal
    record: dict[str, Any]


_PAIR_LOCKS: dict[tuple[str, str], asyncio.Lock] = {}
_PAIR_LOCKS_GUARD = asyncio.Lock()


class _BrowserInterprocessLock:
    """Advisory lock for the shared OS clipboard/browser session.

    The asyncio pair lock prevents concurrent provider instances in one
    worker. This file lock extends the same guarantee to separately launched
    worker processes, which is required because clipboard image acquisition
    is desktop-global.
    """

    def __init__(self, path: Path, *, timeout: float) -> None:
        self.path = path
        self.timeout = timeout
        self._handle: Any = None

    async def acquire(self) -> None:
        await asyncio.to_thread(self._acquire_sync)

    def _acquire_sync(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            handle = self.path.open("a+b")
            if self.path.stat().st_size == 0:
                handle.write(b"\0")
                handle.flush()
            handle.seek(0)
            deadline = time.monotonic() + self.timeout
            while True:
                try:
                    if os.name == "nt":
                        import msvcrt

                        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    self._handle = handle
                    return
                except (BlockingIOError, OSError):
                    if time.monotonic() >= deadline:
                        handle.close()
                        raise BrowserImageGenerationError("browser image session is busy") from None
                    time.sleep(0.05)
        except BrowserImageGenerationError:
            raise
        except OSError:
            raise BrowserImageGenerationError("browser image session lock is unavailable") from None

    async def release(self) -> None:
        await asyncio.to_thread(self._release_sync)

    def _release_sync(self) -> None:
        handle = self._handle
        self._handle = None
        if handle is None:
            return
        try:
            handle.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            handle.close()

    async def __aenter__(self) -> "_BrowserInterprocessLock":  # noqa: PYI034, UP037 - Python 3.10 runtime compatibility
        await self.acquire()
        return self

    async def __aexit__(self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None) -> None:
        await self.release()


async def _pair_lock(pair: tuple[str, str]) -> asyncio.Lock:
    # A single lock per provider/model pair serializes browser UI sessions,
    # including separate provider instances created by worker wiring.
    lock = _PAIR_LOCKS.get(pair)
    if lock is not None:
        return lock
    async with _PAIR_LOCKS_GUARD:
        return _PAIR_LOCKS.setdefault(pair, asyncio.Lock())


def _decode_image_bytes(data: bytes, *, declared_mime: str | None = None) -> tuple[bytes, str, int, int]:
    if not isinstance(data, bytes) or not data:
        raise BrowserImageGenerationError("browser image output is empty")
    if len(data) > IMAGE_OUTPUT_MAX_BYTES:
        raise BrowserImageGenerationError("browser image output exceeds the byte limit")
    try:
        with Image.open(BytesIO(data)) as probe:
            image_format = str(probe.format or "").upper()
            if image_format not in _FORMAT_MIME_TYPES:
                raise BrowserImageGenerationError("browser image output format is unsupported")
            width, height = probe.size
            if (
                not isinstance(width, int)
                or not isinstance(height, int)
                or width < 1
                or height < 1
                or width > BROWSER_MAX_DIMENSION
                or height > BROWSER_MAX_DIMENSION
                or width * height > BROWSER_MAX_PIXELS
            ):
                raise BrowserImageGenerationError("browser image output dimensions are invalid")
            # verify() parses the complete compressed stream without keeping
            # decoded pixels; reopening below confirms the image can be
            # decoded under Pillow's decompression-bomb limits.
            probe.verify()
        with Image.open(BytesIO(data)) as decoded:
            decoded.load()
            actual_width, actual_height = decoded.size
            if (actual_width, actual_height) != (width, height):
                raise BrowserImageGenerationError("browser image output dimensions are inconsistent")
    except BrowserImageGenerationError:
        raise
    except (
        UnidentifiedImageError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
        OSError,
        OverflowError,
        SyntaxError,
        ValueError,
    ):
        raise BrowserImageGenerationError("browser image output is invalid") from None
    actual_mime = _FORMAT_MIME_TYPES[image_format]
    if declared_mime is not None and declared_mime != actual_mime:
        raise BrowserImageGenerationError("browser image output MIME type does not match its bytes")
    return data, actual_mime, width, height


def _read_bounded_output_file(path: Path, output_root: Path) -> bytes:
    try:
        root = output_root.resolve(strict=True)
        if path.is_symlink():
            raise BrowserImageGenerationError("browser image output path is invalid")
        resolved = path.resolve(strict=True)
        if os.path.commonpath((str(root), str(resolved))) != str(root):
            raise BrowserImageGenerationError("browser image output path is invalid")
        if not resolved.is_file() or resolved.is_symlink():
            raise BrowserImageGenerationError("browser image output file is invalid")
        size = resolved.stat().st_size
        if size < 1 or size > IMAGE_OUTPUT_MAX_BYTES:
            raise BrowserImageGenerationError("browser image output exceeds the byte limit")
        with resolved.open("rb") as handle:
            data = handle.read(IMAGE_OUTPUT_MAX_BYTES + 1)
    except BrowserImageGenerationError:
        raise
    except (OSError, ValueError):
        raise BrowserImageGenerationError("browser image output file is invalid") from None
    if len(data) > IMAGE_OUTPUT_MAX_BYTES:
        raise BrowserImageGenerationError("browser image output exceeds the byte limit")
    return data


def _extract_tool_value(value: Any) -> Any:
    """Unwrap MCP ``tools/call`` content and the driver's marker JSON."""

    if isinstance(value, str):
        text = value.strip()
        marker_index = text.rfind(BROWSER_DRIVER_MARKER)
        if marker_index >= 0:
            text = text[marker_index + len(BROWSER_DRIVER_MARKER) :].strip()
        if not text:
            raise BrowserImageGenerationError("browser driver returned an empty result", code="reference_error", cause="driver")
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            raise BrowserImageGenerationError("browser driver returned invalid output", code="reference_error", cause="driver") from None
    if isinstance(value, Mapping):
        if value.get("isError") is True:
            content = value.get("content")
            text_parts: list[str] = []
            if isinstance(content, Sequence) and not isinstance(content, (str, bytes, bytearray)):
                total = 0
                for item in content:
                    part = item.get("text") if isinstance(item, Mapping) else None
                    if not isinstance(part, str):
                        continue
                    remaining = 8_192 - total
                    if remaining <= 0:
                        break
                    text_parts.append(part[:remaining])
                    total += min(len(part), remaining)
            text = " ".join(text_parts)
            raise BrowserImageGenerationError(
                "browser driver reported an error",
                code=_classify_failure_text(text, default="driver_api_unavailable"),
                cause="driver",
            )
        # MCP servers commonly return content:[{type:"text",text:"..."}].
        content = value.get("content")
        if isinstance(content, Sequence) and not isinstance(content, (str, bytes, bytearray)):
            texts = [
                item.get("text")
                for item in content
                if isinstance(item, Mapping) and isinstance(item.get("text"), str)
            ]
            # The CUA server prepends documentation and may also emit media
            # blocks. Find the small driver marker without joining/copying a
            # potentially large text payload.
            for text in reversed(texts):
                if BROWSER_DRIVER_MARKER in text:
                    return _extract_tool_value(text)
            if texts:
                for text in reversed(texts):
                    try:
                        return _extract_tool_value(text)
                    except BrowserImageGenerationError:
                        continue
        if "structuredContent" in value:
            return _extract_tool_value(value["structuredContent"])
        if "result" in value and len(value) <= 2:
            return _extract_tool_value(value["result"])
        return dict(value)
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        for item in value:
            try:
                return _extract_tool_value(item)
            except BrowserImageGenerationError:
                continue
    raise BrowserImageGenerationError("browser driver returned invalid output")


def _driver_error_projection(raw: Any) -> tuple[str | None, str | None]:
    """Return only an allowlisted driver error name/code from raw MCP data."""

    if not isinstance(raw, Mapping):
        return None, None
    content = raw.get("content")
    texts = (
        [item.get("text") for item in content if isinstance(item, Mapping) and isinstance(item.get("text"), str)]
        if isinstance(content, Sequence) and not isinstance(content, (str, bytes, bytearray))
        else []
    )
    text_parts: list[str] = []
    total = 0
    for part in texts:
        remaining = 8_192 - total
        if remaining <= 0:
            break
        text_parts.append(part[:remaining])
        total += min(len(part), remaining)
    text = " ".join(text_parts)[:8_192]
    lowered = text.lower()
    code = _classify_failure_text(text, default="driver_api_unavailable")
    name: str | None = None
    if "deadline exceeded" in lowered or "timed out" in lowered or "timeout" in lowered:
        name = "TimeoutError"
    elif "referenceerror" in lowered or "is not defined" in lowered:
        name = "ReferenceError"
    elif "not allowed" in lowered or "permission" in lowered:
        name = "NotAllowedError"
    elif "abort" in lowered or "interrupt" in lowered:
        name = "AbortError"
    elif "typeerror" in lowered:
        name = "TypeError"
    elif text:
        name = "Error"
    return name, code if code in _SAFE_DRIVER_ERROR_CODES else "browser_driver_error"


def _driver_payload(raw: Any, *, phase: str) -> dict[str, Any]:
    try:
        value = _extract_tool_value(raw)
    except BrowserImageGenerationError as exc:
        driver_error_name, driver_error_code = _driver_error_projection(raw)
        exc.failure_subphase = f"{phase}.mcp"
        exc.driver_error_name = driver_error_name
        exc.driver_error_code = driver_error_code
        raise
    if not isinstance(value, Mapping):
        raise BrowserImageGenerationError("browser driver returned invalid output", code="reference_error", cause="driver")
    result = dict(value)
    if result.get("protocol") not in (None, BROWSER_DRIVER_PROTOCOL):
        raise BrowserImageGenerationError("browser driver protocol is invalid", code="reference_error", cause="driver")
    if result.get("phase") not in (None, phase):
        raise BrowserImageGenerationError("browser driver phase is invalid", code="reference_error", cause="driver", phase=phase)
    nested = result.get("value")
    if isinstance(nested, Mapping):
        driver_phase = nested.get("phase")
        result = {
            **dict(nested),
            "phase": driver_phase if isinstance(driver_phase, str) else phase,
        }
    if result.get("ok") is False or result.get("error"):
        details = " ".join(str(result.get(key)) for key in ("code", "error") if result.get(key) is not None)
        raise BrowserImageGenerationError(
            "browser driver reported an error",
            code=_classify_failure_text(details, default="driver_api_unavailable"),
            cause="driver",
            phase=phase,
            subphase=f"{phase}.result",
            driver_error_name="Error",
            driver_error_code=_classify_failure_text(details, default="driver_api_unavailable"),
        )
    return result


def _extract_mcp_image(raw: Any) -> tuple[bytes, str, int, int] | None:
    """Extract one bounded MCP ImageContent item without paths or URLs."""

    if not isinstance(raw, Mapping):
        return None
    content = raw.get("content")
    if not isinstance(content, Sequence) or isinstance(content, (str, bytes, bytearray)):
        return None
    images = [item for item in content if isinstance(item, Mapping) and item.get("type") == "image"]
    if len(images) != 1:
        return None
    item = images[0]
    encoded = item.get("data")
    if not isinstance(encoded, str) or len(encoded) > BROWSER_OUTPUT_MAX_BASE64_CHARS:
        return None
    try:
        data = base64.b64decode(encoded, validate=True)
    except (TypeError, ValueError):
        return None
    declared_mime = item.get("mimeType", item.get("mime_type"))
    if not isinstance(declared_mime, str) or declared_mime not in _ALLOWED_IMAGE_MIME_TYPES:
        return None
    try:
        return _decode_image_bytes(data, declared_mime=declared_mime)
    except BrowserImageGenerationError:
        return None


def _extract_diagnostic_image(raw: Any) -> bytes | None:
    """Extract only the emitted MCP screenshot from driver.diagnose()."""

    media = _extract_mcp_image(raw)
    return media[0] if media is not None else None


def _download_media_result(raw: Any, payload: Mapping[str, Any]) -> tuple[bytes, str, int, int] | None:
    """Validate an ImageContent download against its required receipt."""

    media = _extract_mcp_image(raw)
    if media is None:
        return None
    image_bytes, actual_mime, actual_width, actual_height = media
    if payload.get("state") != "downloaded":
        raise BrowserImageGenerationError(
            "browser image output state receipt is invalid",
            code="output_state_invalid",
            cause="output_validation",
            phase="downloading",
            subphase="download.media_receipt",
        )
    acquisition = payload.get("acquisition")
    # ``generated-image`` is reserved for the driver's public pageAssets
    # artifact path.  Both accepted acquisitions still require the same
    # bounded MCP ImageContent receipt below.
    if acquisition not in {"clipboard-image", "generated-image"}:
        raise BrowserImageGenerationError(
            "browser image output acquisition is invalid",
            code="output_acquisition_invalid",
            cause="output_validation",
            phase="downloading",
            subphase="download.media_receipt",
        )
    declared_mime = payload.get("mimeType")
    if declared_mime != "image/png" or actual_mime != "image/png":
        code = "output_receipt_invalid" if not isinstance(declared_mime, str) else "output_mime_mismatch"
        raise BrowserImageGenerationError(
            "browser image output MIME type does not match its bytes",
            code=code,
            cause="output_validation",
            phase="downloading",
            subphase="download.media_receipt",
        )
    for key, actual in (("width", actual_width), ("height", actual_height)):
        expected = payload.get(key)
        if isinstance(expected, bool) or not isinstance(expected, int) or expected <= 0:
            raise BrowserImageGenerationError(
                "browser image output dimension receipt is invalid",
                code="output_receipt_invalid",
                cause="output_validation",
                phase="downloading",
                subphase="download.media_receipt",
            )
        if expected != actual:
            raise BrowserImageGenerationError(
                "browser image output dimensions do not match its receipt",
                code="output_dimensions_invalid",
                cause="output_validation",
                phase="downloading",
                subphase="download.media_receipt",
            )
    byte_length = payload.get("byteLength")
    if isinstance(byte_length, bool) or not isinstance(byte_length, int) or byte_length <= 0:
        raise BrowserImageGenerationError(
            "browser image output byte length receipt is invalid",
            code="output_receipt_invalid",
            cause="output_validation",
            phase="downloading",
            subphase="download.media_receipt",
        )
    if byte_length != len(image_bytes):
        raise BrowserImageGenerationError(
            "browser image output byte length does not match its receipt",
            code="output_byte_length_mismatch",
            cause="output_validation",
            phase="downloading",
            subphase="download.media_receipt",
        )
    expected_checksum = payload.get("sha256")
    if not isinstance(expected_checksum, str) or not re.fullmatch(r"[a-f0-9]{64}", expected_checksum):
        raise BrowserImageGenerationError(
            "browser image output checksum receipt is invalid",
            code="output_receipt_invalid",
            cause="output_validation",
            phase="downloading",
            subphase="download.media_receipt",
        )
    if sha256(image_bytes).hexdigest() != expected_checksum:
        raise BrowserImageGenerationError(
            "browser image output checksum does not match its receipt",
            code="output_checksum_mismatch",
            cause="output_validation",
            phase="downloading",
            subphase="download.media_receipt",
        )
    return media


def _state(payload: Mapping[str, Any]) -> str | None:
    raw = payload.get("state", payload.get("status"))
    if raw is None:
        return None
    if not isinstance(raw, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,31}", raw):
        raise BrowserImageGenerationError("browser driver state is invalid", code="reference_error", cause="driver")
    return raw.lower()


def _driver_error_fields(payload: Mapping[str, Any], phase: str) -> tuple[str, str, str | None, str | None]:
    nested = payload.get("failure")
    failure = nested if isinstance(nested, Mapping) else {}
    raw_code = payload.get("code", payload.get("errorCode"))
    code = raw_code if isinstance(raw_code, str) and raw_code in _SAFE_FAILURE_CODES else _classify_failure_text(raw_code, default="driver_api_unavailable")
    raw_subphase = failure.get("subphase", payload.get("subphase"))
    subphase = raw_subphase if isinstance(raw_subphase, str) and _SAFE_FAILURE_SUBPHASE.fullmatch(raw_subphase) else phase
    raw_name = failure.get("errorName", payload.get("errorName"))
    name = raw_name if isinstance(raw_name, str) and raw_name in _SAFE_DRIVER_ERROR_NAMES else None
    raw_error_code = failure.get("errorCode", payload.get("errorCode"))
    error_code = raw_error_code if isinstance(raw_error_code, str) and raw_error_code in _SAFE_DRIVER_ERROR_CODES else None
    return code, subphase, name, error_code


def _journal_failure(
    record: dict[str, Any],
    journal: BrowserGenerationJournal,
    exc: BaseException,
    phase: str,
    *,
    state: str,
) -> None:
    code, cause, failure_phase = _failure_metadata(exc, phase)
    raw_subphase = getattr(exc, "failure_subphase", None)
    subphase = raw_subphase if isinstance(raw_subphase, str) and _SAFE_FAILURE_SUBPHASE.fullmatch(raw_subphase) else failure_phase
    raw_error_name = getattr(exc, "driver_error_name", None)
    error_name = raw_error_name if isinstance(raw_error_name, str) and raw_error_name in _SAFE_DRIVER_ERROR_NAMES else None
    raw_error_code = getattr(exc, "driver_error_code", None)
    error_code = raw_error_code if isinstance(raw_error_code, str) and raw_error_code in _SAFE_DRIVER_ERROR_CODES else None
    record.update(
        {
            "state": state,
            "failure_code": code,
            "safe_error_code": code,
            "failure_cause": cause,
            "cause_type": cause,
            "error_type": cause,
            "failure_phase": failure_phase,
            "failure_subphase": subphase,
            "driver_error_name": error_name,
            "driver_error_code": error_code,
        }
    )
    journal.write(record)


class BrowserImageProvider:
    """Common browser transport for ChatGPT Web and Nano Banana Web."""

    def __init__(
        self,
        config: BrowserImageProviderConfig | None = None,
        *,
        provider_id: str | None = None,
        model_id: str | None = None,
        mcp_config: BrowserMcpServerConfig | None = None,
        driver_script_path: Path | None = None,
        browser_id: str = BROWSER_DEFAULT_BROWSER_ID,
        job_root: Path = DEFAULT_BROWSER_JOB_ROOT,
        journal_root: Path = DEFAULT_BROWSER_JOURNAL_ROOT,
        timeout_seconds: float = BROWSER_DEFAULT_TIMEOUT_SECONDS,
        poll_interval_seconds: float = 0.5,
        process_factory: Callable[..., Awaitable[asyncio.subprocess.Process]] | None = None,
        session_factory: Callable[..., McpStdioSession] | None = None,
    ) -> None:
        if config is None:
            config = BrowserImageProviderConfig.from_trusted_config(
                provider_id=provider_id or CHATGPT_BROWSER_PROVIDER_ID,
                model_id=model_id or CHATGPT_BROWSER_MODEL_ID,
                driver_script_path=driver_script_path or DEFAULT_BROWSER_DRIVER_PATH,
                browser_id=browser_id,
                job_root=job_root,
                journal_root=journal_root,
                timeout_seconds=timeout_seconds,
                poll_interval_seconds=poll_interval_seconds,
            )
            if mcp_config is not None:
                config = BrowserImageProviderConfig(
                    provider_id=config.provider_id,
                    model_id=config.model_id,
                    mcp_config=mcp_config,
                    driver_script_path=config.driver_script_path,
                    browser_id=config.browser_id,
                    job_root=config.job_root,
                    journal_root=config.journal_root,
                    timeout_seconds=config.timeout_seconds,
                    poll_interval_seconds=config.poll_interval_seconds,
                )
        elif any(value is not None for value in (provider_id, model_id, mcp_config, driver_script_path)):
            raise BrowserImageGenerationError("browser provider config cannot be overridden")
        self.config = config
        self._process_factory = process_factory
        self._session_factory = session_factory or McpStdioSession
        self._active: dict[str, _ActiveBrowserRun] = {}

    @property
    def provider_id(self) -> str:
        return self.config.provider_id

    @property
    def model_id(self) -> str:
        return self.config.model_id

    @property
    def browser_kind(self) -> str:
        return _browser_kind(self.provider_id, self.model_id)

    async def status(self) -> dict[str, Any]:
        """Return a server-only MCP health signal.

        The result intentionally contains no credential/configuration bit,
        command, path, session token, or page state.
        """

        try:
            driver_ready = self.config.driver_script_path.is_file() and not self.config.driver_script_path.is_symlink()
        except OSError:
            driver_ready = False
        if self.config.mcp_config is None:
            return BrowserMcpHealth(available=False, reason_code="browser_connection_required").as_dict()
        if not driver_ready:
            return BrowserMcpHealth(available=False, reason_code="browser_unavailable").as_dict()
        lock = await _pair_lock((self.provider_id, self.model_id))
        # Status is a read-only catalog probe. Never queue behind a potentially
        # ten-minute image operation or clipboard lock; report busy and let
        # the API's existing short TTL retry later.
        if lock.locked():
            return BrowserMcpHealth(available=False, reason_code="browser_unavailable").as_dict() | {"browser_ready": False, "browser_busy": True}
        try:
            async with self._interprocess_lock(timeout=0.001), lock:
                return await self._status_locked()
        except BrowserImageGenerationError:
            return BrowserMcpHealth(available=False, reason_code="browser_unavailable").as_dict() | {"browser_ready": False, "browser_busy": True}

    async def _status_locked(self) -> dict[str, Any]:
        session = self._new_session(request_meta=self._request_meta("health"))
        try:
            await session.start()
            # Keep this the first CUA API call in the session.  The
            # returned inventory is intentionally not copied or exposed;
            # successful execution alone is the browser-ready signal.
            raw = await session.call_tool("js", {"code": "await cua.getState()"})
            if isinstance(raw, Mapping) and raw.get("isError") is True:
                return BrowserMcpHealth(
                    available=False,
                    reason_code="browser_connection_required",
                    server_ready=True,
                    tools_ready=True,
                ).as_dict() | {"browser_ready": False}
            browser_id = self._browser_id_from_state(raw, requested=self.config.browser_id)
            return BrowserMcpHealth(
                available=browser_id is not None,
                reason_code=None if browser_id is not None else "browser_connection_required",
                server_ready=True,
                tools_ready=True,
            ).as_dict() | {"browser_ready": browser_id is not None}
        except BrowserMcpConfigError:
            return BrowserMcpHealth(available=False, reason_code="browser_connection_required").as_dict() | {"browser_ready": False}
        except (BrowserMcpError, OSError, ValueError, TypeError):
            return BrowserMcpHealth(available=False, reason_code="browser_unavailable").as_dict() | {"browser_ready": False}
        finally:
            try:
                await session.close()
            except (BrowserMcpError, OSError, ValueError, RuntimeError):
                pass

    async def preflight(self) -> dict[str, Any]:
        return await self.status()

    async def generate(self, request: ImageGenerationProviderRequest) -> ImageGenerationProviderResult:
        if request.run_id is None:
            raise BrowserImageGenerationError("browser image generation requires a durable Run id")
        run_id = _safe_id(request.run_id, field_name="run id", pattern=_SAFE_RUN_ID)
        try:
            async with self._interprocess_lock():
                return await asyncio.wait_for(self._generate_locked(request, run_id), timeout=self.config.timeout_seconds)
        except TimeoutError:
            record = BrowserGenerationJournal(self.config.journal_root).read(run_id)
            if record and record.get("state") in {"submit_sent", "submitted", "unknown_submission", "polling", "downloading"}:
                raise _needs_attention_from_record(record) from None
            raise BrowserImageGenerationError("browser image generation timed out") from None

    async def _generate_locked(self, request: ImageGenerationProviderRequest, run_id: str) -> ImageGenerationProviderResult:
        lock = await _pair_lock((self.provider_id, self.model_id))
        async with lock:
            journal = BrowserGenerationJournal(self.config.journal_root)
            digest = _canonical_request_digest(request)
            existing = journal.read(run_id)
            if existing is not None:
                if (existing.get("provider_id"), existing.get("model_id"), existing.get("request_digest")) != (self.provider_id, self.model_id, digest):
                    raise BrowserGenerationNeedsAttention(
                        "browser Run journal does not match the request",
                        code="journal_invalid",
                        cause="journal",
                        phase="created",
                    )
                state = existing.get("state")
                if state in {"succeeded", "downloaded"}:
                    return self._replay_completed(journal, existing, run_id)
                if state in {"submit_sent", "submitted", "unknown_submission", "polling", "downloading", "cancel_requested"} or (
                    state == "failed" and existing.get("external_submission_started") is True
                ):
                    raise BrowserGenerationNeedsAttention("browser submission outcome is unknown; reconcile the Run before retrying")
            correlation_id = (
                str(existing.get("correlation_id"))
                if existing and isinstance(existing.get("correlation_id"), str)
                else f"bgj_{sha256(f'{run_id}:{self.provider_id}:{self.model_id}'.encode()).hexdigest()[:32]}"
            )
            record: dict[str, Any] = {
                "version": BROWSER_JOURNAL_VERSION,
                "run_id": run_id,
                "provider_id": self.provider_id,
                "model_id": self.model_id,
                "request_digest": digest,
                "correlation_id": correlation_id,
                "state": "created",
                "external_submission_started": False,
            }
            journal.write(record)
            job_dir: Path | None = None
            active: _ActiveBrowserRun | None = None
            session: McpStdioSession | None = None
            current_phase = "created"
            try:
                job_dir, source_paths = self._stage_job(request, run_id, correlation_id)
                output_dir = job_dir / "output"
                session = self._new_session(request_meta=self._request_meta(run_id))
                active = _ActiveBrowserRun(run_id=run_id, session=session, journal=journal, record=record)
                self._active[run_id] = active
                await session.start()
                # The public CUA contract requires the first JavaScript call
                # in a fresh session to be exactly this discovery call.  It
                # also keeps browser backend/session selection inside CUA;
                # the worker never reads cookies, storage state, or tabs.
                browser_id = await self._bootstrap_cua(session)
                await self._load_driver(session)

                current_phase = "prepare"
                prepared = await self._prepare_until_ready(
                    session,
                    phase="prepare",
                    job_dir=job_dir,
                    args={
                        "provider": self.browser_kind,
                        "browserId": browser_id or self.config.browser_id,
                        "runId": run_id,
                        "outputDir": str(output_dir),
                        "sourcePaths": [str(path) for path in source_paths],
                    },
                )
                if _state(prepared) not in {None, "ready", "prepared"}:
                    error_code, subphase, error_name, driver_code = _driver_error_fields(prepared, "prepare")
                    raise BrowserImageGenerationError(
                        "browser prepare phase did not become ready",
                        code=error_code,
                        cause="driver",
                        phase="prepare",
                        subphase=subphase,
                        driver_error_name=error_name,
                        driver_error_code=driver_code,
                    )
                record.update({"state": "prepared"})
                journal.write(record)

                # This checkpoint is written before the public browser tool
                # can send a prompt.  A response loss therefore cannot cause
                # a retry to submit the same Run twice.
                current_phase = "submit_sent"
                record.update({"state": "submit_sent", "external_submission_started": True})
                journal.write(record)
                submitted = await self._submit_until_ack(
                    session,
                    phase="submit",
                    job_dir=job_dir,
                    args={"prompt": self._submit_prompt(request)},
                )
                submit_state = _state(submitted)
                if submit_state in {"failed", "error", "cancelled", "canceled"}:
                    record.update({"state": "failed"})
                    journal.write(record)
                    error_code, subphase, error_name, driver_code = _driver_error_fields(submitted, "submit")
                    raise BrowserImageGenerationError(
                        "browser image submission failed",
                        code=error_code,
                        cause="driver",
                        phase="submit",
                        subphase=subphase,
                        driver_error_name=error_name,
                        driver_error_code=driver_code,
                    )
                submission_observation = (
                    submit_state == "running"
                    and submitted.get("phase") == "submit-observation"
                    and submitted.get("submissionAttempted") is True
                )
                if submit_state not in {"submitted", "complete", "completed", "succeeded", "success"} and not submission_observation:
                    record.update({"state": "failed"})
                    journal.write(record)
                    raise BrowserImageGenerationError(
                        "browser image submission state is invalid",
                        code="reference_error",
                        cause="driver",
                        phase="submit",
                    )
                generation_id = self._generation_id(submitted, correlation_id)
                record.update({"state": "submitted", "provider_generation_id": generation_id})
                journal.write(record)
                current_phase = "polling"
                record.update({"state": "polling"})
                journal.write(record)
                if active is not None:
                    active.record.update(record)
                await self._poll_until_complete(session, job_dir, record, journal)

                current_phase = "downloading"
                record.update({"state": "downloading"})
                journal.write(record)
                image_bytes, mime_type, width, height = await self._download_until_ready(
                    session,
                    job_dir,
                    output_dir,
                )
                checksum = sha256(image_bytes).hexdigest()
                journal.persist_output(run_id, image_bytes)
                # Keep a replayable downloaded checkpoint before the final
                # worker return checkpoint. A crash between these writes can
                # therefore recover the exact bytes without another browser
                # submit.
                record.update({"state": "downloaded", "output_checksum": checksum, "mime_type": mime_type, "width": width, "height": height})
                journal.write(record)
                record.update({"state": "succeeded"})
                try:
                    journal.write(record)
                except (BrowserImageGenerationError, OSError, ValueError, TypeError):
                    # The validated downloaded checkpoint is already durable.
                    # Keep the in-memory terminal state so cleanup does not
                    # cancel a completed browser action; a later worker call
                    # replays the on-disk ``downloaded`` checkpoint.
                    record["state"] = "succeeded"
                return ImageGenerationProviderResult(
                    image_bytes=image_bytes,
                    mime_type=mime_type,
                    width=width,
                    height=height,
                    provider_generation_id=generation_id,
                )
            except asyncio.CancelledError:
                if current_phase in {"submit_sent", "submitted", "polling", "downloading"}:
                    _journal_failure(record, journal, asyncio.CancelledError(), current_phase, state="unknown_submission")
                raise
            except BrowserGenerationNeedsAttention as exc:
                await self._maybe_capture_diagnostic(session, job_dir, journal, record, current_phase)
                _journal_failure(record, journal, exc, current_phase, state="unknown_submission")
                raise
            except BrowserMcpError as exc:
                await self._maybe_capture_diagnostic(session, job_dir, journal, record, current_phase)
                if current_phase in {"submit_sent", "submitted", "polling", "downloading"}:
                    state = "unknown_submission"
                    attention = _needs_attention_error(exc, current_phase)
                    _journal_failure(record, journal, attention, current_phase, state=state)
                    raise attention from None
                else:
                    state = "failed"
                _journal_failure(record, journal, exc, current_phase, state=state)
                raise BrowserImageGenerationError("browser MCP transport failed") from None
            except BrowserImageGenerationError as exc:
                await self._maybe_capture_diagnostic(session, job_dir, journal, record, current_phase)
                post_submit = current_phase in {"submit_sent", "submitted", "polling", "downloading"}
                code, _, _ = _failure_metadata(exc, current_phase)
                if post_submit and code not in _KNOWN_REJECTED_FAILURE_CODES:
                    attention = _needs_attention_error(exc, current_phase)
                    _journal_failure(record, journal, attention, current_phase, state="unknown_submission")
                    raise attention from None
                state = "failed"
                _journal_failure(record, journal, exc, current_phase, state=state)
                raise
            except (OSError, ValueError, TypeError) as exc:
                await self._maybe_capture_diagnostic(session, job_dir, journal, record, current_phase)
                if current_phase in {"submit_sent", "submitted", "polling", "downloading"}:
                    attention = _needs_attention_error(exc, current_phase)
                    _journal_failure(record, journal, attention, current_phase, state="unknown_submission")
                    raise attention from None
                else:
                    state = "failed"
                _journal_failure(record, journal, exc, current_phase, state=state)
                raise BrowserImageGenerationError("browser image generation failed") from None
            finally:
                if session is not None and session.started:
                    # Cleanup is a fixed driver call.  A cleanup failure must
                    # not leak the worker-owned MCP process or tab.
                    try:
                        if current_phase in {"submit_sent", "submitted", "polling", "downloading"} and record.get("state") != "succeeded":
                            await asyncio.shield(self._call_driver(session, phase="cancel", job_dir=job_dir, args={}))
                    except (
                        BrowserMcpError,
                        BrowserImageGenerationError,
                        OSError,
                        ValueError,
                        TypeError,
                        TimeoutError,
                        RuntimeError,
                        asyncio.CancelledError,
                    ) as cleanup_error:
                        del cleanup_error
                    try:
                        await asyncio.shield(self._call_driver(session, phase="cleanup", job_dir=job_dir, args={}))
                    except (
                        BrowserMcpError,
                        BrowserImageGenerationError,
                        OSError,
                        ValueError,
                        TypeError,
                        TimeoutError,
                        RuntimeError,
                        asyncio.CancelledError,
                    ) as cleanup_error:
                        del cleanup_error
                    try:
                        await asyncio.shield(session.close())
                    except (
                        BrowserMcpError,
                        BrowserImageGenerationError,
                        OSError,
                        ValueError,
                        TypeError,
                        TimeoutError,
                        RuntimeError,
                        asyncio.CancelledError,
                    ) as cleanup_error:
                        del cleanup_error
                self._active.pop(run_id, None)
                if job_dir is not None:
                    try:
                        shutil.rmtree(job_dir, ignore_errors=True)
                    except OSError:
                        pass

    @staticmethod
    def _replay_completed(
        journal: BrowserGenerationJournal,
        record: Mapping[str, Any],
        run_id: str,
    ) -> ImageGenerationProviderResult:
        checksum = record.get("output_checksum")
        if not isinstance(checksum, str) or not re.fullmatch(r"[a-f0-9]{64}", checksum):
            raise BrowserGenerationNeedsAttention("completed browser output metadata is invalid; reconcile the Run")
        data = journal.read_output(run_id, checksum)
        declared_mime = record.get("mime_type") if isinstance(record.get("mime_type"), str) else None
        image_bytes, mime_type, width, height = _decode_image_bytes(data, declared_mime=declared_mime)
        generation_id = record.get("provider_generation_id")
        if not isinstance(generation_id, str) or not _SAFE_GENERATION_ID.fullmatch(generation_id):
            generation_id = None
        return ImageGenerationProviderResult(
            image_bytes=image_bytes,
            mime_type=mime_type,
            width=width,
            height=height,
            provider_generation_id=generation_id,
        )

    def _request_meta(self, correlation: str) -> dict[str, str]:
        seed = f"{self.provider_id}:{self.model_id}:{correlation}".encode()
        digest = sha256(seed).hexdigest()[:32]
        return {
            "session_id": f"ses_browser_{digest}",
            "turn_id": f"turn_browser_{digest}",
        }

    @staticmethod
    def _submit_prompt(request: ImageGenerationProviderRequest) -> str:
        if request.aspect_ratio is None:
            return request.prompt
        # Browser image services choose the concrete raster dimensions. Keep
        # the catalog control useful as a natural-language hint and never
        # claim that an API preset such as 1024px is guaranteed.
        return f"{request.prompt}\n\n[Aspect ratio hint: {request.aspect_ratio}; choose the provider's available output size.]"

    def _interprocess_lock(self, *, timeout: float | None = None) -> _BrowserInterprocessLock:
        return _BrowserInterprocessLock(
            self.config.journal_root.parent / ".browser-image.lock",
            timeout=self.config.timeout_seconds if timeout is None else timeout,
        )

    def _new_session(self, *, request_meta: Mapping[str, str] | None = None) -> McpStdioSession:
        if self.config.mcp_config is None:
            raise BrowserImageGenerationError("browser MCP is not configured")
        try:
            if not self.config.driver_script_path.is_file() or self.config.driver_script_path.is_symlink():
                raise BrowserImageGenerationError("browser driver is unavailable")
        except OSError:
            raise BrowserImageGenerationError("browser driver is unavailable") from None
        kwargs: dict[str, Any] = {}
        if self._process_factory is not None:
            kwargs["process_factory"] = self._process_factory
        if request_meta is not None:
            kwargs["request_meta"] = request_meta
        try:
            return self._session_factory(self.config.mcp_config, **kwargs)
        except TypeError:
            # A narrow one-argument fake session remains a useful test seam;
            # the production McpStdioSession always accepts request_meta.
            if self._session_factory is McpStdioSession and request_meta is not None:
                raise
            return self._session_factory(self.config.mcp_config)

    async def _bootstrap_cua(self, session: McpStdioSession) -> str | None:
        try:
            raw = await session.call_tool("js", {"code": "await cua.getState()"})
        except BrowserMcpError:
            raise
        except (OSError, ValueError, TypeError, KeyError, RuntimeError):
            raise BrowserImageGenerationError("browser session discovery failed") from None
        if isinstance(raw, Mapping) and raw.get("isError") is True:
            raise BrowserImageGenerationError("browser session discovery failed")
        return BrowserImageProvider._browser_id_from_state(raw, requested=self.config.browser_id)

    async def _load_driver(self, session: McpStdioSession) -> None:
        """Evaluate the fixed driver source once in the persistent JS REPL."""

        try:
            path = self.config.driver_script_path
            if not path.is_file() or path.is_symlink():
                raise BrowserImageGenerationError("browser driver is unavailable")
            if path.stat().st_size > BROWSER_DRIVER_MAX_BYTES:
                raise BrowserImageGenerationError("browser driver is too large")
            source = path.read_text(encoding="utf-8")
        except BrowserImageGenerationError:
            raise
        except (OSError, UnicodeError):
            raise BrowserImageGenerationError("browser driver is unavailable") from None
        if "var studioBrowserImage" not in source:
            raise BrowserImageGenerationError("browser driver protocol is invalid")
        try:
            raw = await session.call_tool("js", {"code": source})
        except BrowserMcpError:
            raise
        except (OSError, ValueError, TypeError, KeyError, RuntimeError):
            raise BrowserImageGenerationError("browser driver load failed") from None
        if isinstance(raw, Mapping) and raw.get("isError") is True:
            raise BrowserImageGenerationError("browser driver load failed")

    @staticmethod
    def _browser_id_from_state(raw: Any, *, requested: str = BROWSER_DEFAULT_BROWSER_ID) -> str | None:
        """Select the configured browser id from CUA's private state result.

        Only the opaque browser id and family are inspected.  Tabs, URLs,
        page content, extension metadata, and any credential-bearing fields
        are discarded immediately.
        """

        candidates: list[Any] = []
        if isinstance(raw, Mapping):
            content = raw.get("content")
            if isinstance(content, Sequence) and not isinstance(content, (str, bytes, bytearray)):
                candidates.extend(item.get("text") for item in content if isinstance(item, Mapping))
            candidates.extend((raw.get("structuredContent"), raw.get("result")))
        elif isinstance(raw, str):
            candidates.append(raw)
        requested = requested.lower()
        for candidate in candidates:
            value: Any = candidate
            if isinstance(candidate, str):
                try:
                    value = json.loads(candidate.strip())
                except json.JSONDecodeError:
                    continue
            if not isinstance(value, Mapping):
                continue
            browsers = value.get("browsers")
            if not isinstance(browsers, Sequence) or isinstance(browsers, (str, bytes, bytearray)):
                continue
            for browser in browsers:
                if not isinstance(browser, Mapping):
                    continue
                browser_id = browser.get("id")
                if not isinstance(browser_id, str) or not browser_id or ".." in browser_id:
                    continue
                family = str(browser.get("family") or browser.get("name") or "").lower()
                if requested == browser_id.lower() or requested in family:
                    return browser_id
        return None

    def _stage_job(
        self,
        request: ImageGenerationProviderRequest,
        run_id: str,
        correlation_id: str,
    ) -> tuple[Path, tuple[Path, ...]]:
        try:
            self.config.job_root.mkdir(parents=True, exist_ok=True)
            job_dir = Path(tempfile.mkdtemp(prefix=f"{run_id}_{correlation_id[-8:]}_", dir=self.config.job_root))
            input_dir = job_dir / "input"
            output_dir = job_dir / "output"
            input_dir.mkdir()
            output_dir.mkdir()
            source_paths: list[Path] = []
            for index, image in enumerate(request.input_images):
                if len(image.data) > IMAGE_INPUT_MAX_BYTES:
                    raise BrowserImageGenerationError("browser image input exceeds the byte limit")
                if sha256(image.data).hexdigest() != image.checksum:
                    raise BrowserImageGenerationError("browser image input checksum does not match CAS bytes")
                if image.mime_type not in _ALLOWED_IMAGE_MIME_TYPES:
                    raise BrowserImageGenerationError("browser image input format is unsupported")
                suffix = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}[image.mime_type]
                path = input_dir / f"source_{index:03d}{suffix}"
                with path.open("xb") as handle:
                    handle.write(image.data)
                    handle.flush()
                    os.fsync(handle.fileno())
                source_paths.append(path)
            return job_dir, tuple(source_paths)
        except BrowserImageGenerationError:
            if "job_dir" in locals():
                shutil.rmtree(job_dir, ignore_errors=True)
            raise
        except (OSError, ValueError):
            if "job_dir" in locals():
                shutil.rmtree(job_dir, ignore_errors=True)
            raise BrowserImageGenerationError("browser image input staging failed") from None

    async def _maybe_capture_diagnostic(
        self,
        session: McpStdioSession | None,
        job_dir: Path | None,
        journal: BrowserGenerationJournal,
        record: dict[str, Any],
        phase: str,
    ) -> None:
        """Best-effort public driver diagnosis before tab cleanup.

        Diagnostics are deliberately separate from generated output. The
        driver may emit one MCP screenshot plus boolean API availability; raw
        DOM, prompt, URLs, and transport error text are never retained.
        """

        if session is None or not session.started or job_dir is None or phase not in {"prepare", "submit_sent", "submitted", "polling", "downloading"}:
            return
        record["diagnostic_attempted"] = True
        try:
            raw = await asyncio.wait_for(
                self._call_driver_raw(session, phase="diagnose", job_dir=job_dir, args={}),
                timeout=min(15.0, self.config.timeout_seconds),
            )
            payload = _driver_payload(raw, phase="diagnose")
            image = _extract_diagnostic_image(raw)
            if image is not None:
                _, mime_type, width, height = _decode_image_bytes(image)
                relative, checksum = journal.persist_diagnostic_image(record["run_id"], image)
                record.update(
                    {
                        "diagnostic_available": True,
                        "diagnostic_file": relative,
                        "diagnostic_checksum": checksum,
                        "diagnostic_mime_type": mime_type,
                        "diagnostic_width": width,
                        "diagnostic_height": height,
                    }
                )
            api = payload.get("api")
            if isinstance(api, Mapping):
                allowed_api_keys = {
                    "locatorEvaluate",
                    "pageEvaluate",
                    "clipboardRead",
                    "clipboardWriteText",
                    "screenshot",
                }
                api_projection = {
                    key: value
                    for key, value in api.items()
                    if key in allowed_api_keys and isinstance(value, bool)
                }
                if api_projection:
                    record["diagnostic_api"] = api_projection
            diagnostic_failure = payload.get("prepareFailure") if phase == "prepare" else payload.get("failure")
            if isinstance(diagnostic_failure, Mapping):
                diagnostic_code, diagnostic_subphase, diagnostic_name, diagnostic_error_code = _driver_error_fields(
                    {"failure": diagnostic_failure},
                    phase,
                )
                record.update(
                    {
                        "diagnostic_safe_error_code": diagnostic_code,
                        "diagnostic_failure_subphase": diagnostic_subphase,
                        "diagnostic_error_name": diagnostic_name,
                        "diagnostic_error_code": diagnostic_error_code,
                    }
                )
        except (
            BrowserMcpError,
            BrowserImageGenerationError,
            OSError,
            ValueError,
            TypeError,
            TimeoutError,
        ):
            return

    @staticmethod
    def _prepare_reentry_allowed(payload: Mapping[str, Any]) -> bool:
        if _state(payload) != "running" or payload.get("phase") not in {"dismiss-overlay", "overlay_dismissed", "awaiting_dom"}:
            return False
        attempted = payload.get("submissionAttempted")
        return attempted is None or attempted is False

    @staticmethod
    def _submit_reentry_allowed(payload: Mapping[str, Any]) -> bool:
        if _state(payload) != "running" or payload.get("phase") not in {"dismiss-overlay", "overlay_dismissed", "awaiting_dom"}:
            return False
        # A second submit is safe only when the driver explicitly reports that
        # the same prompt is still unsent. Missing/ambiguous evidence remains
        # an unknown external submission and is never resent.
        marker = payload.get("submissionAttempted")
        if marker is not None:
            return marker is False
        marker = payload.get("submitted")
        if marker is None:
            marker = payload.get("submissionSent")
        if marker is None:
            marker = payload.get("promptSent")
        return marker is False

    async def _prepare_until_ready(
        self,
        session: McpStdioSession,
        *,
        phase: str,
        job_dir: Path,
        args: Mapping[str, Any],
    ) -> dict[str, Any]:
        while True:
            payload = await self._call_driver(session, phase=phase, job_dir=job_dir, args=args)
            if _state(payload) in {"ready", "prepared"}:
                return payload
            if not self._prepare_reentry_allowed(payload):
                return payload
            await asyncio.sleep(0)

    async def _submit_until_ack(
        self,
        session: McpStdioSession,
        *,
        phase: str,
        job_dir: Path,
        args: Mapping[str, Any],
    ) -> dict[str, Any]:
        while True:
            payload = await self._call_driver(session, phase=phase, job_dir=job_dir, args=args)
            if _state(payload) in {"submitted", "complete", "completed", "succeeded", "success"}:
                return payload
            if (
                _state(payload) == "running"
                and payload.get("phase") == "submit-observation"
                and payload.get("submissionAttempted") is True
            ):
                # The driver already attempted the UI send. Future calls to
                # this phase would be another submit; hand control to the
                # read-only poll phase instead.
                return payload
            if not self._submit_reentry_allowed(payload):
                if _state(payload) == "running":
                    raise BrowserGenerationNeedsAttention(
                        "browser submission outcome is unknown; reconcile the Run before retrying",
                        code="driver_api_unavailable",
                        cause="driver",
                        phase="submit",
                        subphase="submit.ambiguous_state",
                    )
                return payload
            await asyncio.sleep(0)

    async def _call_driver(
        self,
        session: McpStdioSession,
        *,
        phase: str,
        job_dir: Path | None,
        args: Mapping[str, Any],
    ) -> dict[str, Any]:
        raw = await self._call_driver_raw(session, phase=phase, job_dir=job_dir, args=args)
        return _driver_payload(raw, phase=phase)

    async def _call_driver_raw(
        self,
        session: McpStdioSession,
        *,
        phase: str,
        job_dir: Path | None,
        args: Mapping[str, Any],
    ) -> Any:
        del job_dir
        if phase not in {"prepare", "submit", "poll", "download", "cancel", "cleanup", "diagnose"}:
            raise BrowserImageGenerationError("browser driver phase is invalid", code="reference_error", cause="driver", phase=phase)
        if phase == "diagnose" and args:
            raise BrowserImageGenerationError("browser driver phase is invalid")
        if phase != "prepare" and phase == "submit" and set(args) != {"prompt"}:
            raise BrowserImageGenerationError("browser submit arguments are invalid")
        if phase in {"poll", "download", "cancel", "cleanup", "diagnose"} and args:
            raise BrowserImageGenerationError("browser driver arguments are invalid")
        code = self._driver_code(phase, args)
        try:
            raw = await session.call_tool("js", {"code": code})
        except BrowserMcpError:
            raise
        except asyncio.CancelledError:
            raise
        except (OSError, ValueError, TypeError, KeyError, RuntimeError):
            raise BrowserImageGenerationError("browser driver call failed", code="driver_api_unavailable", cause="mcp_transport", phase=phase) from None
        return raw

    def _driver_code(self, phase: str, args: Mapping[str, Any]) -> str:
        # JSON encoding keeps request arguments data in the fixed JS
        # template; no user string becomes executable JavaScript.
        encoded_args = json.dumps(dict(args), ensure_ascii=False, separators=(",", ":"))
        marker = json.dumps(BROWSER_DRIVER_MARKER, ensure_ascii=False)
        protocol = json.dumps(BROWSER_DRIVER_PROTOCOL, ensure_ascii=False)
        phase_literal = json.dumps(phase, ensure_ascii=False)
        return (
            f"if (!studioBrowserImage || typeof studioBrowserImage[{phase_literal}] !== \"function\") throw new Error(\"browser driver phase unavailable\");\n"
            f"const __value = await studioBrowserImage[{phase_literal}]({encoded_args});\n"
            f"nodeRepl.write({marker} + JSON.stringify({{protocol:{protocol},phase:{phase_literal},value:__value}}));"
        )

    async def _poll_until_complete(
        self,
        session: McpStdioSession,
        job_dir: Path,
        record: dict[str, Any],
        journal: BrowserGenerationJournal,
    ) -> dict[str, Any]:
        deadline = asyncio.get_running_loop().time() + min(self.config.timeout_seconds, BROWSER_MAX_POLL_SECONDS)
        while True:
            payload = await self._call_driver(session, phase="poll", job_dir=job_dir, args={})
            state = _state(payload)
            if state in {"complete", "completed", "downloaded", "succeeded", "success"}:
                return payload
            if state in {"failed", "error", "cancelled", "canceled", "closed", "unknown"}:
                if state == "unknown":
                    error_code, subphase, error_name, driver_code = _driver_error_fields(payload, "polling")
                    error = BrowserGenerationNeedsAttention(
                        "browser submission outcome is unknown; reconcile the Run before retrying",
                        code=error_code,
                        cause="driver",
                        phase="polling",
                        subphase=subphase,
                        driver_error_name=error_name,
                        driver_error_code=driver_code,
                    )
                    _journal_failure(record, journal, error, "polling", state="unknown_submission")
                    raise error
                error_code, subphase, error_name, driver_code = _driver_error_fields(payload, "polling")
                error = BrowserImageGenerationError(
                    "browser image generation failed",
                    code=error_code,
                    cause="driver",
                    phase="polling",
                    subphase=subphase,
                    driver_error_name=error_name,
                    driver_error_code=driver_code,
                )
                _journal_failure(record, journal, error, "polling", state="failed")
                raise error
            if asyncio.get_running_loop().time() >= deadline:
                error = BrowserGenerationNeedsAttention(
                    "browser submission outcome is unknown; reconcile the Run before retrying",
                    code="locator_timeout",
                    cause="timeout",
                    phase="polling",
                )
                _journal_failure(record, journal, error, "polling", state="unknown_submission")
                raise error
            await asyncio.sleep(0 if self._continue_immediately(payload) else self.config.poll_interval_seconds)

    async def _download_until_ready(
        self,
        session: McpStdioSession,
        job_dir: Path,
        output_dir: Path,
    ) -> tuple[bytes, str, int, int]:
        """Read the driver's generated image after asynchronous UI copy.

        Browser clipboard/image-copy operations can acknowledge the click
        before the image is available.  The driver reports ``running`` for
        that short window; retrying this download phase never resubmits the
        prompt and remains bounded by the Run timeout.
        """

        deadline = asyncio.get_running_loop().time() + min(self.config.timeout_seconds, BROWSER_MAX_POLL_SECONDS)
        while True:
            raw = await self._call_driver_raw(session, phase="download", job_dir=job_dir, args={})
            payload = _driver_payload(raw, phase="download")
            state = _state(payload)
            if state in {"failed", "error", "cancelled", "canceled", "closed", "unknown"}:
                error_code, subphase, error_name, driver_code = _driver_error_fields(payload, "downloading")
                error = BrowserImageGenerationError(
                    "browser image download failed",
                    code=error_code,
                    cause="driver",
                    phase="downloading",
                    subphase=subphase,
                    driver_error_name=error_name,
                    driver_error_code=driver_code,
                )
                if state == "unknown":
                    error = BrowserGenerationNeedsAttention(
                        "browser image output outcome is unknown; reconcile the Run before retrying",
                        code=error.failure_code,
                        cause=error.failure_cause,
                        phase="downloading",
                        subphase=error.failure_subphase,
                        driver_error_name=error.driver_error_name,
                        driver_error_code=error.driver_error_code,
                    )
                raise error
            if state in {"running", "downloading", "submitted", "complete", "completed", "success", "succeeded", "downloaded"}:
                try:
                    return self._download_output(payload, output_dir)
                except BrowserImageGenerationError:
                    media_result = _download_media_result(raw, payload)
                    if media_result is not None:
                        return media_result
                    if state not in {"running", "downloading", "submitted"}:
                        raise
            else:
                try:
                    return self._download_output(payload, output_dir)
                except BrowserImageGenerationError:
                    media_result = _download_media_result(raw, payload)
                    if media_result is not None:
                        return media_result
                    raise
            if asyncio.get_running_loop().time() >= deadline:
                raise BrowserGenerationNeedsAttention(
                    "browser image output did not become available; reconcile the Run before retrying",
                    code="locator_timeout",
                    cause="timeout",
                    phase="downloading",
                )
            await asyncio.sleep(0 if self._continue_immediately(payload) else self.config.poll_interval_seconds)

    @staticmethod
    def _generation_id(payload: Mapping[str, Any], fallback: str) -> str:
        for key in ("providerGenerationId", "generationId", "submissionId", "jobId", "tabId"):
            value = payload.get(key)
            if isinstance(value, str) and _SAFE_GENERATION_ID.fullmatch(value) and ".." not in value:
                return value
        return fallback

    @staticmethod
    def _continue_immediately(payload: Mapping[str, Any]) -> bool:
        return payload.get("continueImmediately") is True and payload.get("phase") == "dismiss-overlay"

    @staticmethod
    def _download_output(payload: Mapping[str, Any], output_dir: Path) -> tuple[bytes, str, int, int]:
        # Driver output is restricted to generated image bytes or a path that
        # resolves inside this exact worker-created output directory.  URL,
        # data URL, and arbitrary filesystem results are rejected.
        declared_mime: str | None = None
        data: bytes | None = None
        encoded_value: Any = payload.get("base64")
        if encoded_value is None:
            encoded_value = payload.get("bytesBase64", payload.get("dataBase64"))
        if encoded_value is None and isinstance(payload.get("image"), Mapping):
            encoded_value = payload["image"].get("base64")
            if isinstance(payload["image"].get("mimeType"), str):
                declared_mime = payload["image"]["mimeType"]
        if isinstance(encoded_value, str):
            encoded = encoded_value
            if len(encoded) > BROWSER_OUTPUT_MAX_BASE64_CHARS:
                raise BrowserImageGenerationError("browser image output exceeds the byte limit")
            try:
                data = base64.b64decode(encoded, validate=True)
            except (ValueError, TypeError):
                raise BrowserImageGenerationError("browser image output encoding is invalid") from None
            acquisition = payload.get("acquisition")
            if acquisition is not None and acquisition not in {"clipboard-image", "download", "generated-image"}:
                raise BrowserImageGenerationError("browser image output acquisition is invalid")
            if isinstance(payload.get("mimeType"), str):
                declared_mime = payload["mimeType"]
        outputs = payload.get("outputs")
        if data is None and isinstance(outputs, Sequence) and not isinstance(outputs, (str, bytes, bytearray)):
            if len(outputs) != 1 or not isinstance(outputs[0], Mapping):
                raise BrowserImageGenerationError("browser image output cardinality is invalid")
            item = outputs[0]
            acquisition = item.get("acquisition")
            if acquisition not in {"clipboard-image", "download", "generated-image"}:
                raise BrowserImageGenerationError("browser image output acquisition is invalid")
            path_value = item.get("path")
            if not isinstance(path_value, str) or not path_value or "\x00" in path_value:
                raise BrowserImageGenerationError("browser image output path is invalid")
            if (
                path_value.startswith(("//", "\\\\"))
                or (_URL_SCHEME.match(path_value) and not _WINDOWS_ABSOLUTE_PATH.match(path_value))
            ):
                raise BrowserImageGenerationError("browser image output URL is not accepted")
            candidate = Path(path_value)
            if not candidate.is_absolute():
                candidate = output_dir / candidate
            data = _read_bounded_output_file(candidate, output_dir)
            if isinstance(item.get("mimeType"), str):
                declared_mime = item["mimeType"]
        if data is None:
            raise BrowserImageGenerationError("browser driver returned no generated image")
        if declared_mime is not None and declared_mime not in _ALLOWED_IMAGE_MIME_TYPES:
            raise BrowserImageGenerationError("browser image output MIME type is unsupported")
        return _decode_image_bytes(data, declared_mime=declared_mime)

    async def cancel(self, generation_id: str | None) -> None:
        """Best-effort targeted cancellation through the browser driver."""

        if generation_id is not None and (not isinstance(generation_id, str) or not _SAFE_GENERATION_ID.fullmatch(generation_id)):
            return
        active = next(iter(self._active.values()), None)
        if active is None or not active.session.started:
            return
        try:
            await asyncio.wait_for(
                self._call_driver(active.session, phase="cancel", job_dir=None, args={}),
                timeout=min(10.0, self.config.timeout_seconds),
            )
            active.record.update({"state": "cancel_requested"})
            active.journal.write(active.record)
        except (TimeoutError, BrowserMcpError, BrowserImageGenerationError):
            return


class ChatGPTBrowserImageProvider(BrowserImageProvider):
    def __init__(self, config: BrowserImageProviderConfig | None = None, **kwargs: Any) -> None:
        if config is None:
            super().__init__(provider_id=CHATGPT_BROWSER_PROVIDER_ID, model_id=CHATGPT_BROWSER_MODEL_ID, **kwargs)
        else:
            super().__init__(config, **kwargs)


class GeminiBrowserImageProvider(BrowserImageProvider):
    def __init__(self, config: BrowserImageProviderConfig | None = None, **kwargs: Any) -> None:
        if config is None:
            super().__init__(provider_id=GEMINI_BROWSER_PROVIDER_ID, model_id=GEMINI_BROWSER_MODEL_ID, **kwargs)
        else:
            super().__init__(config, **kwargs)


BrowserImageGenerationProvider = BrowserImageProvider
BrowserImageConfig = BrowserImageProviderConfig
BrowserImageRetryDisposition = BrowserRetryDisposition
BrowserRetryStatus = BrowserRetryDisposition
ChatGPTWebImageProvider = ChatGPTBrowserImageProvider
NanoBananaWebImageProvider = GeminiBrowserImageProvider


__all__ = [
    "BROWSER_DRIVER_MARKER",
    "BROWSER_DRIVER_MAX_BYTES",
    "BROWSER_DRIVER_PROTOCOL",
    "BROWSER_MAX_DIMENSION",
    "BROWSER_MAX_PIXELS",
    "BROWSER_OUTPUT_MAX_BASE64_CHARS",
    "CHATGPT_BROWSER_MODEL_ID",
    "CHATGPT_BROWSER_PROVIDER_ID",
    "DEFAULT_BROWSER_DRIVER_PATH",
    "DEFAULT_BROWSER_JOB_ROOT",
    "DEFAULT_BROWSER_JOURNAL_ROOT",
    "GEMINI_BROWSER_MODEL_ID",
    "GEMINI_BROWSER_PROVIDER_ID",
    "BrowserGenerationAlreadyCompleted",
    "BrowserGenerationJournal",
    "BrowserGenerationNeedsAttention",
    "BrowserGenerationReconciliationRequired",
    "BrowserImageConfig",
    "BrowserImageGenerationError",
    "BrowserImageGenerationProvider",
    "BrowserImageProvider",
    "BrowserImageProviderConfig",
    "BrowserImageRetryDisposition",
    "BrowserRetryDisposition",
    "BrowserRetryStatus",
    "ChatGPTBrowserImageProvider",
    "ChatGPTWebImageProvider",
    "GeminiBrowserImageProvider",
    "NanoBananaWebImageProvider",
    "read_browser_generation_replay",
    "read_browser_generation_retry_status",
]
