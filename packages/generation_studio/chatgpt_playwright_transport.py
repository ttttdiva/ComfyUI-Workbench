"""Workbench-owned Playwright transport for ChatGPT Web image runs.

The generic browser provider still owns the Gemini CUA/MCP lane.  This module
owns only the ChatGPT Web transport boundary: a dedicated persistent profile,
one headed Playwright context, safe UI observations, attachment upload, and
download-event based image acquisition.  Durable Run journaling and the
remote-image/CAS lifecycle remain in the existing provider boundary.

The Playwright import is lazy so source-tree unit tests can run on machines
that do not have a browser package installed.  Runtime status reports that
condition as unavailable; it never reports a fake successful generation.
"""

from __future__ import annotations

import asyncio
import importlib.util
import math
import os
import re
import shutil
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .browser_image_provider import (
    BROWSER_DEFAULT_TIMEOUT_SECONDS,
    IMAGE_OUTPUT_MAX_BYTES,
    BrowserGenerationJournal,
    BrowserGenerationNeedsAttention,
    BrowserImageGenerationError,
    _BrowserInterprocessLock,
    _canonical_request_digest,
    _decode_image_bytes,
    _journal_failure,
    _needs_attention_error,
    _needs_attention_from_record,
    _pair_lock,
    _safe_id,
)
from .browser_image_provider import (
    BrowserImageProvider as _DurableBrowserImageProvider,
)
from .image_provider import ImageGenerationProviderRequest, ImageGenerationProviderResult

CHATGPT_BROWSER_PROVIDER_ID = "chatgpt_browser"
CHATGPT_BROWSER_MODEL_ID = "chatgpt-web-images"
CHATGPT_HOME_URL = "https://chatgpt.com/"
_CONVERSATION_PATH = re.compile(r"^/c/[A-Za-z0-9][A-Za-z0-9_.:-]{0,191}/?$")
_SAFE_PROFILE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_ALLOWED_MIME_TYPES = frozenset({"image/png", "image/jpeg", "image/webp"})
_SEND_BUTTON_SELECTOR = (
    "button[data-testid='send-button'], "
    "button#composer-submit-button, "
    "button[aria-label='Send prompt'], "
    "button[aria-label='Send message'], "
    "button[aria-label='送信'], "
    "button[aria-label='プロンプトを送信する']"
)
_PLAYWRIGHT_ENV_ALLOWLIST = frozenset(
    {
        "PATH",
        "PATHEXT",
        "SystemRoot",
        "SYSTEMROOT",
        "WINDIR",
        "COMSPEC",
        "SYSTEMDRIVE",
        "OS",
        "USERPROFILE",
        "HOMEDRIVE",
        "HOMEPATH",
        "APPDATA",
        "LOCALAPPDATA",
        "PROGRAMDATA",
        "TEMP",
        "TMP",
        "LANG",
        "LC_ALL",
        "PYTHONIOENCODING",
        "PYTHON_DOTENV_DISABLED",
    }
)
_PROFILE_LOCKS: dict[str, asyncio.Lock] = {}
_PROFILE_LOCKS_GUARD = asyncio.Lock()


class ChatGPTPlaywrightUnavailable(BrowserImageGenerationError):
    """The Workbench Playwright lane cannot be started in this environment."""


class ChatGPTPlaywrightConfigError(BrowserImageGenerationError):
    """A server-owned Playwright configuration is invalid."""


@dataclass(frozen=True)
class ChatGPTPlaywrightConfig:
    """Trusted server configuration for the ChatGPT browser lane."""

    profile_dir: Path
    job_root: Path
    journal_root: Path
    executable_path: Path | None = None
    timeout_seconds: float = BROWSER_DEFAULT_TIMEOUT_SECONDS
    poll_interval_seconds: float = 0.5

    def __post_init__(self) -> None:
        profile = Path(self.profile_dir)
        job_root = Path(self.job_root)
        journal_root = Path(self.journal_root)
        if (
            not profile.is_absolute()
            or not job_root.is_absolute()
            or not journal_root.is_absolute()
        ):
            raise ChatGPTPlaywrightConfigError(
                "ChatGPT browser paths must be absolute", code="reference_error", cause="provider"
            )
        if "aoitalk" in str(profile).casefold():
            raise ChatGPTPlaywrightConfigError(
                "ChatGPT browser profile is not Workbench-owned",
                code="reference_error",
                cause="provider",
            )
        if profile.name and not _SAFE_PROFILE_NAME.fullmatch(profile.name):
            raise ChatGPTPlaywrightConfigError(
                "ChatGPT browser profile name is invalid", code="reference_error", cause="provider"
            )
        if profile.exists() and profile.is_symlink():
            raise ChatGPTPlaywrightConfigError(
                "ChatGPT browser profile must not be a symlink",
                code="reference_error",
                cause="provider",
            )
        if isinstance(self.timeout_seconds, bool) or not isinstance(
            self.timeout_seconds, (int, float)
        ):
            raise ChatGPTPlaywrightConfigError(
                "ChatGPT browser timeout is invalid", code="reference_error", cause="provider"
            )
        timeout = float(self.timeout_seconds)
        if not math.isfinite(timeout) or timeout < 1 or timeout > BROWSER_DEFAULT_TIMEOUT_SECONDS:
            raise ChatGPTPlaywrightConfigError(
                "ChatGPT browser timeout is invalid", code="reference_error", cause="provider"
            )
        if isinstance(self.poll_interval_seconds, bool) or not isinstance(
            self.poll_interval_seconds, (int, float)
        ):
            raise ChatGPTPlaywrightConfigError(
                "ChatGPT browser poll interval is invalid", code="reference_error", cause="provider"
            )
        poll = float(self.poll_interval_seconds)
        if not math.isfinite(poll) or poll < 0.01 or poll > 30:
            raise ChatGPTPlaywrightConfigError(
                "ChatGPT browser poll interval is invalid", code="reference_error", cause="provider"
            )
        executable = self.executable_path
        if executable is not None:
            executable = Path(executable)
            if not executable.is_absolute() or executable.is_symlink():
                raise ChatGPTPlaywrightConfigError(
                    "ChatGPT browser executable is invalid",
                    code="reference_error",
                    cause="provider",
                )
            object.__setattr__(self, "executable_path", executable)
        object.__setattr__(self, "profile_dir", profile)
        object.__setattr__(self, "job_root", job_root)
        object.__setattr__(self, "journal_root", journal_root)
        object.__setattr__(self, "timeout_seconds", timeout)
        object.__setattr__(self, "poll_interval_seconds", poll)

    @classmethod
    def from_trusted_config(
        cls,
        *,
        provider_id: str = CHATGPT_BROWSER_PROVIDER_ID,
        model_id: str = CHATGPT_BROWSER_MODEL_ID,
        job_root: Path | None = None,
        journal_root: Path | None = None,
    ) -> ChatGPTPlaywrightConfig:
        if (provider_id, model_id) != (CHATGPT_BROWSER_PROVIDER_ID, CHATGPT_BROWSER_MODEL_ID):
            raise ChatGPTPlaywrightConfigError(
                "ChatGPT browser provider/model is invalid",
                code="reference_error",
                cause="provider",
            )
        repo_root = Path(__file__).resolve().parents[2]
        local_appdata = Path(os.environ.get("LOCALAPPDATA") or Path.home())
        raw_profile = os.environ.get("GENERATION_STUDIO_CHATGPT_PLAYWRIGHT_PROFILE_DIR", "").strip()
        profile = (
            Path(raw_profile)
            if raw_profile
            else local_appdata / "ComfyUI-Workbench" / "generation-studio" / "chatgpt-web-profile"
        )
        trusted_root = (local_appdata / "ComfyUI-Workbench").resolve()
        try:
            profile.resolve().relative_to(trusted_root)
        except (OSError, ValueError):
            raise ChatGPTPlaywrightConfigError(
                "ChatGPT browser profile is outside the Workbench-owned root",
                code="reference_error",
                cause="provider",
            ) from None
        return cls(
            profile_dir=profile,
            job_root=job_root or repo_root / "runtime" / "generation-studio" / "browser-jobs",
            journal_root=journal_root
            or repo_root / "runtime" / "generation-studio" / "browser-journal",
        )

    def _existing_profile_parent(self) -> Path | None:
        candidate = self.profile_dir.parent
        while candidate != candidate.parent:
            if candidate.exists():
                return candidate
            candidate = candidate.parent
        return candidate if candidate.exists() else None

    def executable(self) -> Path | None:
        if self.executable_path is not None:
            return (
                self.executable_path
                if self.executable_path.is_file() and not self.executable_path.is_symlink()
                else None
            )
        candidates: list[Path] = []
        for env_name in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
            root = os.environ.get(env_name)
            if not root:
                continue
            base = Path(root)
            candidates.extend(
                (
                    base / "Google" / "Chrome" / "Application" / "chrome.exe",
                    base / "Microsoft" / "Edge" / "Application" / "msedge.exe",
                )
            )
        for candidate in candidates:
            try:
                if candidate.is_file() and not candidate.is_symlink():
                    return candidate
            except OSError:
                continue
        return None

    def status(self) -> dict[str, Any]:
        """Return only secret-free runtime capability facts."""

        if importlib.util.find_spec("playwright") is None:
            return {
                "available": False,
                "reason_code": "browser_unavailable",
                "browser_ready": False,
            }
        executable = self.executable()
        parent = self._existing_profile_parent()
        if executable is None or parent is None or not os.access(parent, os.W_OK):
            return {
                "available": False,
                "reason_code": "browser_unavailable",
                "browser_ready": False,
            }
        return {"available": True, "server_ready": True, "tools_ready": True, "browser_ready": True}


@dataclass(frozen=True)
class ChatGPTPlaywrightJob:
    run_id: str
    prompt: str
    input_paths: tuple[Path, ...]
    input_checksums: tuple[str, ...]
    output_path: Path
    conversation_url: str | None = None
    baseline_image_keys: tuple[str, ...] = ()
    observe_only: bool = False


@dataclass(frozen=True)
class ChatGPTPlaywrightArtifact:
    image_bytes: bytes
    mime_type: str
    width: int
    height: int
    checksum: str
    conversation_url: str | None


def _playwright_env() -> dict[str, str]:
    env = {key: value for key in _PLAYWRIGHT_ENV_ALLOWLIST if (value := os.environ.get(key))}
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHON_DOTENV_DISABLED"] = "1"
    return env


def _validate_conversation_url(value: str | None) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or len(value) > 512:
        raise ChatGPTPlaywrightConfigError(
            "ChatGPT conversation URL is invalid", code="reference_error", cause="provider"
        )
    parsed = urlsplit(value)
    if (
        parsed.scheme != "https"
        or parsed.netloc.casefold() != "chatgpt.com"
        or parsed.query
        or parsed.fragment
        or not _CONVERSATION_PATH.fullmatch(parsed.path)
    ):
        raise ChatGPTPlaywrightConfigError(
            "ChatGPT conversation URL is invalid", code="reference_error", cause="provider"
        )
    return f"https://chatgpt.com{parsed.path.rstrip('/')}"


async def _profile_lock(profile_dir: Path) -> asyncio.Lock:
    key = str(profile_dir).casefold()
    lock = _PROFILE_LOCKS.get(key)
    if lock is not None:
        return lock
    async with _PROFILE_LOCKS_GUARD:
        return _PROFILE_LOCKS.setdefault(key, asyncio.Lock())


class ChatGPTPlaywrightTransport:
    """One ChatGPT Web operation backed by one persistent browser context."""

    def __init__(
        self,
        config: ChatGPTPlaywrightConfig,
        *,
        playwright_factory: Any | None = None,
        profile_lock: _BrowserInterprocessLock | None = None,
        conversation_url_callback: Any | None = None,
    ) -> None:
        self.config = config
        self._playwright_factory = playwright_factory
        self._conversation_url_callback = conversation_url_callback
        self._playwright: Any = None
        self._context: Any = None
        self._page: Any = None
        self._overlay_watcher_task: asyncio.Task[Any] | None = None
        self._overlay_dismiss_lock = asyncio.Lock()
        self._profile_async_lock: asyncio.Lock | None = None
        self._profile_file_lock: _BrowserInterprocessLock | None = profile_lock
        self._owns_profile_file_lock = profile_lock is None
        self._job: ChatGPTPlaywrightJob | None = None
        self._composer_scope: Any | None = None
        self._baseline_users: tuple[tuple[str | None, str], ...] = ()
        self._baseline_images: frozenset[str] = frozenset()
        self._selected_image_state: dict[str, Any] | None = None
        self._submission_clicked = False
        self._submission_observed = False
        self._cancel_clicked = False
        self._closed = False
        self._conversation_url: str | None = None

    @property
    def provider_id(self) -> str:
        return CHATGPT_BROWSER_PROVIDER_ID

    @property
    def model_id(self) -> str:
        return CHATGPT_BROWSER_MODEL_ID

    @property
    def conversation_url(self) -> str | None:
        return self._conversation_url

    @property
    def submission_clicked(self) -> bool:
        return self._submission_clicked

    @property
    def baseline_image_keys(self) -> tuple[str, ...]:
        return tuple(sorted(self._baseline_images))

    async def start(self) -> None:
        if self._context is not None:
            return
        self._profile_async_lock = await _profile_lock(self.config.profile_dir)
        await self._profile_async_lock.acquire()
        try:
            self.config.profile_dir.parent.mkdir(parents=True, exist_ok=True)
            if self.config.profile_dir.exists() and self.config.profile_dir.is_symlink():
                raise ChatGPTPlaywrightConfigError(
                    "ChatGPT browser profile must not be a symlink",
                    code="reference_error",
                    cause="provider",
                )
            self.config.profile_dir.mkdir(parents=True, exist_ok=True)
            if self._profile_file_lock is None:
                self._profile_file_lock = _BrowserInterprocessLock(
                    self.config.profile_dir.parent / ".chatgpt-playwright.lock",
                    timeout=self.config.timeout_seconds,
                )
                await self._profile_file_lock.acquire()
            factory = self._playwright_factory
            if factory is None:
                try:
                    from playwright.async_api import async_playwright
                except ModuleNotFoundError:
                    raise ChatGPTPlaywrightUnavailable(
                        "ChatGPT Playwright runtime is unavailable",
                        code="browser_unavailable",
                        cause="provider",
                        phase="prepare",
                    ) from None
                factory = async_playwright
            self._playwright = await factory().start()
            options: dict[str, Any] = {
                "headless": False,
                "env": _playwright_env(),
                "ignore_default_args": ["--enable-automation"],
                "args": ["--disable-blink-features=AutomationControlled"],
            }
            executable = self.config.executable()
            if executable is not None:
                options["executable_path"] = str(executable)
            self._context = await self._playwright.chromium.launch_persistent_context(
                str(self.config.profile_dir), **options
            )
            pages = getattr(self._context, "pages", ())
            self._page = pages[0] if pages else await self._context.new_page()
            self._overlay_watcher_task = asyncio.create_task(
                self._watch_request_overlays(),
                name="chatgpt-request-overlay-watcher",
            )
        except BaseException:
            await self.close()
            raise

    def _require_page(self) -> Any:
        if self._page is None:
            raise BrowserImageGenerationError(
                "ChatGPT browser page is not started",
                code="browser_unavailable",
                cause="provider",
                phase="prepare",
            )
        return self._page

    async def prepare(self, job: ChatGPTPlaywrightJob) -> dict[str, Any]:
        await self.start()
        self._job = job
        page = self._require_page()
        target = _validate_conversation_url(job.conversation_url) or CHATGPT_HOME_URL
        current_url = str(getattr(page, "url", "") or "")
        if current_url.rstrip("/") != target.rstrip("/"):
            await page.goto(target, wait_until="domcontentloaded")
        await self._dismiss_request_overlays()
        if job.conversation_url is None:
            await self._ensure_chat_mode()
        await self._detect_human_boundary()
        composer = await self._find_composer()
        if composer is None:
            raise BrowserImageGenerationError(
                "ChatGPT composer is unavailable",
                code="browser_composer_unavailable",
                cause="driver",
                phase="prepare",
            )
        self._composer_scope = await self._resolve_composer_scope(composer)
        self._baseline_users = await self._snapshot_messages("user")
        self._baseline_images = frozenset(
            job.baseline_image_keys or await self._snapshot_image_keys()
        )
        if job.input_paths and not job.observe_only:
            await self._upload_attachments(job.input_paths, job.input_checksums)
        self._conversation_url = self._validated_current_conversation_url()
        return {"state": "ready", "conversation_url": self._conversation_url}

    async def submit_once(self, prompt: str) -> dict[str, Any]:
        if self._job is None:
            raise BrowserImageGenerationError(
                "ChatGPT browser is not prepared",
                code="browser_not_prepared",
                cause="driver",
                phase="submit",
            )
        if self._submission_clicked:
            raise BrowserGenerationNeedsAttention(
                "ChatGPT submission was already attempted",
                code="unknown_failure",
                cause="driver",
                phase="submit",
            )
        composer = await self._find_composer()
        if composer is None:
            raise BrowserImageGenerationError(
                "ChatGPT composer is unavailable",
                code="browser_composer_unavailable",
                cause="driver",
                phase="submit",
            )
        await self._dismiss_request_overlays()
        await self._fill_composer(composer, prompt)
        await self._dismiss_request_overlays()
        await self._detect_human_boundary()
        await self._verify_composer_text(composer, prompt)
        await self._verify_chat_mode()
        button = await self._find_send_button()
        if button is None:
            raise BrowserImageGenerationError(
                "ChatGPT send button is unavailable",
                code="browser_composer_unavailable",
                cause="driver",
                phase="submit",
            )
        # Repeat the guard after the first button lookup so a late overlay,
        # mode change, or composer mutation cannot reach the send action.
        await self._dismiss_request_overlays()
        await self._detect_human_boundary()
        await self._verify_composer_text(composer, prompt)
        await self._verify_chat_mode()
        button = await self._find_send_button()
        if button is None:
            raise BrowserImageGenerationError(
                "ChatGPT send button is unavailable",
                code="browser_composer_unavailable",
                cause="driver",
                phase="submit",
            )
        self._submission_clicked = True
        try:
            composer_press = getattr(composer, "press", None)
            if callable(composer_press):
                # ChatGPT's contenteditable submit handler is keyboard-driven
                # even when the visible submit button is enabled.  A forced
                # pointer click can be swallowed by the page root, while
                # Enter on the already verified composer submits the same
                # prompt without introducing a second retry path.
                await composer_press("Enter")
            else:
                keyboard = getattr(self._require_page(), "keyboard", None)
                keyboard_press = getattr(keyboard, "press", None)
                if callable(keyboard_press):
                    await keyboard_press("Enter")
                else:
                    await self._click(button)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            raise BrowserGenerationNeedsAttention(
                "ChatGPT send result is ambiguous",
                code="driver_api_unavailable",
                cause="driver",
                phase="submit",
            ) from exc
        self._conversation_url = (
            self._validated_current_conversation_url() or self._conversation_url
        )
        if self._conversation_url is not None and self._conversation_url_callback is not None:
            try:
                callback_result = self._conversation_url_callback(self._conversation_url)
                if asyncio.iscoroutine(callback_result):
                    await callback_result
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                raise BrowserGenerationNeedsAttention(
                    "ChatGPT conversation URL could not be journaled after send",
                    code="driver_api_unavailable",
                    cause="driver",
                    phase="submit",
                ) from exc
        await self._wait_for_user_message(prompt)
        self._submission_observed = True
        self._conversation_url = (
            self._validated_current_conversation_url() or self._conversation_url
        )
        return {
            "state": "submitted",
            "conversation_url": self._conversation_url,
            "submissionId": self._conversation_url or self._job.run_id,
        }

    async def observe_existing(self, prompt: str) -> dict[str, Any]:
        """Observe an already submitted turn without any send operation."""

        if self._job is None or not self._job.observe_only:
            raise BrowserImageGenerationError(
                "ChatGPT observe-only mode is not enabled",
                code="reference_error",
                cause="driver",
                phase="polling",
            )
        page = self._require_page()
        expected = " ".join(prompt.split())
        locator = page.locator("main [data-message-author-role='user']")
        count = await self._count(locator)
        for index in range(count):
            candidate = self._nth(locator, index)
            if candidate is None:
                continue
            _, text = await self._snapshot_message(candidate)
            if expected and expected in " ".join(text.split()):
                if self._job.input_paths and not await self._message_has_attachments(candidate):
                    continue
                self._submission_observed = True
                return {"state": "submitted", "conversation_url": self._conversation_url}
        raise BrowserGenerationNeedsAttention(
            "ChatGPT submitted user message was not observed",
            code="locator_timeout",
            cause="timeout",
            phase="polling",
        )

    async def poll(self) -> dict[str, Any]:
        if not self._submission_observed:
            raise BrowserImageGenerationError(
                "ChatGPT submission was not observed",
                code="browser_not_submitted",
                cause="driver",
                phase="polling",
            )
        await self._dismiss_request_overlays()
        await self._detect_human_boundary()
        if await self._stop_button_visible():
            return {"state": "running", "phase": "generation"}
        candidates = await self._generated_image_candidates()
        if len(candidates) == 1:
            return {"state": "complete", "conversation_url": self._conversation_url}
        if len(candidates) > 1:
            return {
                "state": "failed",
                "code": "output_cardinality_invalid",
                "phase": "generated-image",
            }
        return {"state": "running", "phase": "awaiting-generated-image"}

    async def acquire(self) -> ChatGPTPlaywrightArtifact:
        if self._job is None:
            raise BrowserImageGenerationError(
                "ChatGPT browser is not prepared",
                code="browser_not_prepared",
                cause="driver",
                phase="downloading",
            )
        candidates = await self._generated_image_candidates()
        if len(candidates) != 1:
            code = (
                "browser_generated_image_missing"
                if not candidates
                else "output_cardinality_invalid"
            )
            raise BrowserImageGenerationError(
                "ChatGPT generated image is not uniquely identifiable",
                code=code,
                cause="driver",
                phase="downloading",
            )
        page = self._require_page()
        candidate = candidates[0]
        self._selected_image_state = await self._image_state(candidate)
        if self._selected_image_state is None:
            raise BrowserImageGenerationError(
                "ChatGPT generated image state is unavailable",
                code="browser_generated_image_missing",
                cause="driver",
                phase="downloading",
            )
        card = await self._image_card_scope(candidate)
        if card is None:
            raise BrowserImageGenerationError(
                "ChatGPT generated image container is unavailable",
                code="browser_generated_image_missing",
                cause="driver",
                phase="downloading",
            )
        share = await self._unique_visible(
            card.get_by_role(
                "button",
                name=re.compile(r"^(?:この画像を共有する|Share this image)$", re.IGNORECASE),
            )
        )
        if share is None:
            raise BrowserImageGenerationError(
                "ChatGPT image detail control is unavailable",
                code="browser_generated_image_missing",
                cause="driver",
                phase="downloading",
            )
        try:
            await self._click(share)
            await self._dismiss_request_overlays()
            dialog = await self._unique_visible(page.get_by_role("dialog"))
            if dialog is None:
                raise BrowserImageGenerationError(
                    "ChatGPT image detail dialog is unavailable",
                    code="browser_download_failed",
                    cause="driver",
                    phase="downloading",
                )
            dialog_image = await self._matching_dialog_image(dialog, self._selected_image_state)
            if dialog_image is None:
                raise BrowserImageGenerationError(
                    "ChatGPT image detail does not match the generated image",
                    code="browser_image_dimensions_mismatch",
                    cause="driver",
                    phase="downloading",
                )
            download_button = await self._unique_visible(
                dialog.get_by_role(
                    "button", name=re.compile(r"^(?:Download|ダウンロード|保存)$", re.IGNORECASE)
                )
            )
            if download_button is None:
                download_button = await self._unique_visible(
                    dialog.get_by_role(
                        "link", name=re.compile(r"^(?:Download|ダウンロード|保存)$", re.IGNORECASE)
                    )
                )
            if download_button is None:
                raise BrowserImageGenerationError(
                    "ChatGPT download control is unavailable",
                    code="browser_download_failed",
                    cause="driver",
                    phase="downloading",
                )
            if not hasattr(page, "expect_download"):
                raise ChatGPTPlaywrightUnavailable(
                    "ChatGPT Playwright download event is unavailable",
                    code="browser_download_failed",
                    cause="driver",
                    phase="downloading",
                )
            async with page.expect_download(
                timeout=int(min(self.config.timeout_seconds, 30) * 1000)
            ) as download_info:
                await self._click(download_button)
            download = await download_info.value
            await download.save_as(str(self._job.output_path))
        except BrowserImageGenerationError:
            raise
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            raise BrowserImageGenerationError(
                "ChatGPT generated image download failed",
                code="browser_download_failed",
                cause="driver",
                phase="downloading",
            ) from exc
        data = self._read_output_file(self._job.output_path)
        image_bytes, mime_type, width, height = _decode_image_bytes(data)
        if self._selected_image_state is not None and (
            width != self._selected_image_state.get("width")
            or height != self._selected_image_state.get("height")
        ):
            raise BrowserImageGenerationError(
                "ChatGPT downloaded image dimensions do not match the visible image",
                code="browser_image_dimensions_mismatch",
                cause="output_validation",
                phase="downloading",
            )
        return ChatGPTPlaywrightArtifact(
            image_bytes=image_bytes,
            mime_type=mime_type,
            width=width,
            height=height,
            checksum=sha256(image_bytes).hexdigest(),
            conversation_url=self._conversation_url,
        )

    async def cancel(self) -> None:
        if self._cancel_clicked or self._page is None:
            return
        self._cancel_clicked = True
        try:
            stop = await self._find_stop_button()
            if stop is not None:
                await self._click(stop)
        except Exception:
            return

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        overlay_watcher = self._overlay_watcher_task
        self._overlay_watcher_task = None
        if overlay_watcher is not None:
            overlay_watcher.cancel()
            try:
                await overlay_watcher
            except BaseException:
                pass
        context, playwright = self._context, self._playwright
        self._context = None
        self._page = None
        self._playwright = None
        try:
            if context is not None:
                await context.close()
        except BaseException:
            pass
        try:
            if playwright is not None:
                await playwright.stop()
        except BaseException:
            pass
        if self._owns_profile_file_lock and self._profile_file_lock is not None:
            await self._profile_file_lock.release()
            self._profile_file_lock = None
        if self._profile_async_lock is not None and self._profile_async_lock.locked():
            self._profile_async_lock.release()
        self._profile_async_lock = None

    async def _detect_human_boundary(self) -> None:
        page = self._require_page()
        current = str(getattr(page, "url", "") or "").casefold()
        if any(marker in current for marker in ("/auth/", "challenge", "captcha")):
            raise BrowserImageGenerationError(
                "ChatGPT requires human browser action",
                code="browser_human_verification_required",
                cause="driver",
                phase="prepare",
            )
        for selector in (
            "input[id^='cf-chl-widget-']",
            "#challenge-running",
            "#cf-challenge-running",
            "iframe[src*='challenges.cloudflare.com']",
        ):
            if await self._first_visible(page.locator(selector)) is not None:
                raise BrowserImageGenerationError(
                    "ChatGPT requires human browser action",
                    code="browser_human_verification_required",
                    cause="driver",
                    phase="prepare",
                )
        login = page.get_by_role("link", name=re.compile(r"^(?:Log in|ログイン)$", re.IGNORECASE))
        if await self._first_visible(login) is None:
            login = page.get_by_role(
                "button", name=re.compile(r"^(?:Log in|ログイン)$", re.IGNORECASE)
            )
        if await self._first_visible(login) is None:
            login = page.locator("a[href*='/auth/login'], button[data-testid*='login']")
        if await self._first_visible(login) is not None:
            raise BrowserImageGenerationError(
                "ChatGPT login is required",
                code="browser_login_required",
                cause="driver",
                phase="prepare",
            )

    async def _ensure_chat_mode(self) -> None:
        """Keep new Workbench submissions in Chat mode rather than Work."""

        deadline = time.monotonic() + min(self.config.timeout_seconds, 15.0)
        while time.monotonic() < deadline:
            await self._dismiss_request_overlays()
            chat_visible, work_visible = await self._chat_mode_controls()
            if len(chat_visible) != 1 or len(work_visible) != 1:
                # The mode switch is mounted asynchronously on the home page.
                # Never select Work while waiting for the Chat control.
                await asyncio.sleep(min(self.config.poll_interval_seconds, 0.25))
                continue
            chat, work = chat_visible[0], work_visible[0]
            chat_selected, work_selected = await self._read_chat_mode(chat, work)
            if chat_selected and not work_selected:
                return
            if chat_selected == work_selected:
                raise BrowserImageGenerationError(
                    "ChatGPT Chat/Work mode state is ambiguous",
                    code="browser_composer_unavailable",
                    cause="driver",
                    phase="prepare",
                )
            await self._click(chat)
            selected_deadline = time.monotonic() + min(self.config.timeout_seconds, 5.0)
            while time.monotonic() < selected_deadline:
                await self._dismiss_request_overlays()
                chat_visible, work_visible = await self._chat_mode_controls()
                if len(chat_visible) == 1 and len(work_visible) == 1:
                    chat_selected, work_selected = await self._read_chat_mode(
                        chat_visible[0], work_visible[0]
                    )
                else:
                    chat_selected, work_selected = False, True
                if chat_selected and not work_selected:
                    return
                await asyncio.sleep(min(self.config.poll_interval_seconds, 0.25))
            break
        raise BrowserImageGenerationError(
            "ChatGPT Chat mode could not be selected",
            code="browser_composer_unavailable",
            cause="driver",
            phase="prepare",
        )

    async def _verify_chat_mode(self) -> None:
        chat_visible, work_visible = await self._chat_mode_controls()
        if len(chat_visible) != 1 or len(work_visible) != 1:
            raise BrowserImageGenerationError(
                "ChatGPT Chat/Work mode controls are ambiguous",
                code="browser_composer_unavailable",
                cause="driver",
                phase="submit",
            )
        chat_selected, work_selected = await self._read_chat_mode(
            chat_visible[0], work_visible[0]
        )
        if not chat_selected or work_selected:
            raise BrowserImageGenerationError(
                "ChatGPT is not in Chat mode",
                code="browser_composer_unavailable",
                cause="driver",
                phase="submit",
            )

    async def _chat_mode_controls(self) -> tuple[list[Any], list[Any]]:
        page = self._require_page()
        chat = page.get_by_role(
            "radio",
            name=re.compile(r"^(?:Chat|チャット)$", re.IGNORECASE),
        )
        work = page.get_by_role(
            "radio",
            name=re.compile(r"^(?:Work|作業)$", re.IGNORECASE),
        )
        return await self._visible_locators(chat), await self._visible_locators(work)

    @staticmethod
    async def _read_chat_mode(chat: Any, work: Any) -> tuple[bool, bool]:
        try:
            chat_checked = await chat.get_attribute("aria-checked")
            chat_state = await chat.get_attribute("data-state")
            work_checked = await work.get_attribute("aria-checked")
            work_state = await work.get_attribute("data-state")
        except Exception as exc:
            raise BrowserImageGenerationError(
                "ChatGPT Chat/Work mode state could not be verified",
                code="browser_composer_unavailable",
                cause="driver",
                phase="prepare",
            ) from exc
        values = (chat_checked, chat_state, work_checked, work_state)
        if any(value is None for value in values):
            raise BrowserImageGenerationError(
                "ChatGPT Chat/Work mode state is incomplete",
                code="browser_composer_unavailable",
                cause="driver",
                phase="prepare",
            )
        chat_checked_value = str(chat_checked).casefold()
        chat_state_value = str(chat_state).casefold()
        work_checked_value = str(work_checked).casefold()
        work_state_value = str(work_state).casefold()
        if (
            chat_checked_value not in {"true", "false"}
            or work_checked_value not in {"true", "false"}
            or chat_state_value not in {"on", "off"}
            or work_state_value not in {"on", "off"}
        ):
            raise BrowserImageGenerationError(
                "ChatGPT Chat/Work mode state has an unknown value",
                code="browser_composer_unavailable",
                cause="driver",
                phase="prepare",
            )
        chat_selected = (
            chat_checked_value == "true" and chat_state_value == "on"
        )
        work_selected = (
            work_checked_value == "true" and work_state_value == "on"
        )
        chat_consistent = (chat_checked_value == "true") == (chat_state_value == "on")
        work_consistent = (work_checked_value == "true") == (work_state_value == "on")
        if not chat_consistent or not work_consistent:
            raise BrowserImageGenerationError(
                "ChatGPT Chat/Work mode state is contradictory",
                code="browser_composer_unavailable",
                cause="driver",
                phase="prepare",
            )
        return chat_selected, work_selected

    async def _dismiss_request_overlays(self) -> None:
        async with self._overlay_dismiss_lock:
            await self._dismiss_request_overlays_locked()

    async def _dismiss_request_overlays_locked(self) -> None:
        page = self._require_page()
        deadline = time.monotonic() + self.config.timeout_seconds
        while time.monotonic() < deadline:
            target = None
            for selector in ("[role='dialog']", "dialog", "[aria-modal='true']"):
                locator = page.locator(selector)
                count = await self._count(locator)
                for index in range(count):
                    candidate = self._nth(locator, index)
                    if candidate is None or not await self._is_visible(candidate):
                        continue
                    heading = candidate.get_by_role(
                        "heading",
                        name=re.compile(
                            r"^(?:リクエストが多すぎます|Too many requests)$",
                            re.IGNORECASE,
                        ),
                        exact=True,
                    )
                    if await self._count(heading) < 1:
                        continue
                    button = candidate.get_by_role(
                        "button",
                        name=re.compile(r"^(?:了解|Got it)$", re.IGNORECASE),
                        exact=True,
                    )
                    if await self._first_visible(button) is None:
                        raise BrowserImageGenerationError(
                            "ChatGPT request overlay cannot be dismissed",
                            code="browser_composer_unavailable",
                            cause="driver",
                            phase="prepare",
                        )
                    target = (candidate, button)
                    break
                if target is not None:
                    break
            if target is None:
                return
            candidate, button = target
            # The rate overlay can still be animating when its button enters
            # the DOM.  Pressing Enter on the exact button is equivalent to a
            # user activating 「了解」/"Got it" and avoids waiting on a stale
            # hit-test target.  Keep a forced click fallback for locator
            # implementations that do not expose keyboard activation.
            pressed = False
            press = getattr(button, "press", None)
            if callable(press):
                try:
                    await press("Enter")
                    pressed = True
                except Exception:
                    pass
            if not pressed:
                await self._click(button)
            try:
                await candidate.wait_for(state="hidden", timeout=2_000)
            except Exception:
                if await self._is_visible(candidate):
                    # A new instance may be mounted immediately after the
                    # first dismissal.  Loop back and activate that exact
                    # button as well; never classify this dismiss-only dialog
                    # as a provider failure.
                    continue

    async def _watch_request_overlays(self) -> None:
        """Dismiss the known rate overlay whenever it appears on the page."""

        while not self._closed and self._page is not None:
            try:
                await self._dismiss_request_overlays()
            except asyncio.CancelledError:
                raise
            except Exception:
                # The overlay can be between DOM insertion and hydration, or
                # the page can be closing.  Keep watching so a transient
                # watcher observation never changes the run's journal state.
                pass
            await asyncio.sleep(0.05)

    async def _find_composer(self) -> Any | None:
        page = self._require_page()
        selectors = (
            "#prompt-textarea",
            "main [contenteditable='true'][role='textbox']",
            "textarea[placeholder*='Message']",
            "textarea[placeholder*='メッセージ']",
        )
        # ChatGPTのSPAはdomcontentloaded後にcomposerを描画することがある。
        # 初回ログイン直後の一時的な未描画を「ログイン失敗」と誤認しない。
        deadline = time.monotonic() + min(self.config.timeout_seconds, 15.0)
        while True:
            for selector in selectors:
                candidate = await self._first_visible(page.locator(selector))
                if candidate is not None:
                    return candidate
            candidate = await self._first_visible(
                page.get_by_role(
                    "textbox", name=re.compile(r"ChatGPT とチャットする|Message", re.IGNORECASE)
                )
            )
            if candidate is not None:
                return candidate
            if time.monotonic() >= deadline:
                return None
            await asyncio.sleep(min(self.config.poll_interval_seconds, 0.25))

    async def _find_send_button(self) -> Any | None:
        page = self._require_page()
        css_candidates = page.locator(_SEND_BUTTON_SELECTOR)
        role_candidates = page.get_by_role(
            "button",
            name=re.compile(
                r"^(?:Send prompt|Send message|送信|プロンプトを送信する)$", re.IGNORECASE
            ),
        )
        union = getattr(css_candidates, "or_", None)
        if callable(union):
            visible = await self._visible_locators(union(role_candidates))
        else:
            visible = await self._unique_visible_locators(
                (css_candidates, role_candidates)
            )
        if len(visible) != 1:
            return None
        candidate = visible[0]
        return candidate if await self._is_enabled(candidate) else None

    async def _find_stop_button(self) -> Any | None:
        page = self._require_page()
        for selector in ("button[data-testid='stop-button']",):
            candidate = await self._first_visible(page.locator(selector))
            if candidate is not None:
                return candidate
        return await self._first_visible(
            page.get_by_role(
                "button",
                name=re.compile(
                    r"^(?:Stop streaming|Stop generating|応答を停止|生成を停止)$", re.IGNORECASE
                ),
            )
        )

    async def _stop_button_visible(self) -> bool:
        return await self._find_stop_button() is not None

    async def _fill_composer(self, composer: Any, prompt: str) -> None:
        page = self._require_page()
        focus = getattr(composer, "focus", None)
        keyboard = getattr(page, "keyboard", None)
        if callable(focus) and keyboard is not None:
            try:
                await focus()
                await keyboard.press("Control+A")
                await keyboard.press("Backspace")
                await keyboard.insert_text(prompt)
                await self._verify_composer_text(composer, prompt)
                return
            except BrowserImageGenerationError:
                raise
            except Exception as exc:
                raise BrowserImageGenerationError(
                    "ChatGPT composer input failed",
                    code="browser_composer_unavailable",
                    cause="driver",
                    phase="submit",
                ) from exc
        try:
            await composer.fill(prompt)
        except Exception:
            await self._click(composer)
            await page.keyboard.insert_text(prompt)
        await self._verify_composer_text(composer, prompt)

    async def _verify_composer_text(self, composer: Any, prompt: str) -> None:
        try:
            getter = getattr(composer, "text_content", None)
            if not callable(getter):
                getter = getattr(composer, "inner_text", None)
            if not callable(getter):
                raise TypeError("composer text cannot be read")
            observed = " ".join(str(await getter() or "").split())
        except Exception as exc:
            raise BrowserImageGenerationError(
                "ChatGPT composer text could not be verified",
                code="browser_composer_unavailable",
                cause="driver",
                phase="submit",
            ) from exc
        if observed != " ".join(prompt.split()):
            raise BrowserImageGenerationError(
                "ChatGPT composer text could not be verified",
                code="browser_composer_unavailable",
                cause="driver",
                phase="submit",
            )

    async def _upload_attachments(self, paths: Sequence[Path], checksums: Sequence[str]) -> None:
        page = self._require_page()
        if len(paths) != len(checksums):
            raise BrowserImageGenerationError(
                "ChatGPT attachment metadata is invalid",
                code="input_invalid",
                cause="input_validation",
                phase="prepare",
            )
        root = self.config.job_root.resolve()
        resolved: list[str] = []
        for path, expected in zip(paths, checksums, strict=True):
            candidate = Path(path)
            try:
                real = candidate.resolve(strict=True)
            except OSError:
                raise BrowserImageGenerationError(
                    "ChatGPT attachment is unavailable",
                    code="input_invalid",
                    cause="input_validation",
                    phase="prepare",
                ) from None
            if (
                not real.is_file()
                or not real.is_relative_to(root)
                or not re.fullmatch(r"[a-f0-9]{64}", str(expected))
            ):
                raise BrowserImageGenerationError(
                    "ChatGPT attachment path is invalid",
                    code="input_invalid",
                    cause="input_validation",
                    phase="prepare",
                )
            if sha256(real.read_bytes()).hexdigest() != expected:
                raise BrowserImageGenerationError(
                    "ChatGPT attachment checksum is invalid",
                    code="input_invalid",
                    cause="input_validation",
                    phase="prepare",
                )
            resolved.append(str(real))
        attach = await self._first_visible(
            page.get_by_role(
                "button",
                name=re.compile(
                    r"^(?:Attach files|Add photos & files|ファイルを添付|写真やファイルを追加)$",
                    re.IGNORECASE,
                ),
            )
        )
        if attach is None:
            raise BrowserImageGenerationError(
                "ChatGPT attachment control is unavailable",
                code="browser_file_upload_not_allowed",
                cause="driver",
                phase="prepare",
            )
        composer_scope = self._composer_scope
        if composer_scope is None or composer_scope is page:
            raise BrowserImageGenerationError(
                "ChatGPT composer container is unavailable",
                code="browser_file_upload_not_allowed",
                cause="driver",
                phase="prepare",
            )
        baseline_preview = await self._attachment_preview_keys(composer_scope)
        chooser = None
        try:
            async with page.expect_file_chooser(timeout=1_500) as chooser_info:
                await self._click(attach)
            chooser = await chooser_info.value
        except Exception as first_error:
            upload = await self._first_visible(
                page.get_by_role(
                    "menuitem",
                    name=re.compile(
                        r"^(?:Upload from computer|Upload files|コンピューターからアップロード|"
                        r"ファイルをアップロード)$",
                        re.IGNORECASE,
                    ),
                )
            )
            if upload is None:
                raise BrowserImageGenerationError(
                    "ChatGPT upload menu is unavailable",
                    code="browser_file_upload_not_allowed",
                    cause="driver",
                    phase="prepare",
                ) from first_error
            try:
                async with page.expect_file_chooser(timeout=10_000) as chooser_info:
                    await self._click(upload)
                chooser = await chooser_info.value
            except Exception as exc:
                raise BrowserImageGenerationError(
                    "ChatGPT file chooser is unavailable",
                    code="browser_file_upload_not_allowed",
                    cause="driver",
                    phase="prepare",
                ) from exc
        try:
            await chooser.set_files(resolved)
        except Exception as exc:
            raise BrowserImageGenerationError(
                "ChatGPT attachment upload failed",
                code="browser_file_upload_not_allowed",
                cause="driver",
                phase="prepare",
            ) from exc
        if not await self._attachment_preview_visible(
            composer_scope, len(resolved), baseline_preview
        ):
            raise BrowserImageGenerationError(
                "ChatGPT attachment preview was not observed",
                code="browser_file_upload_not_allowed",
                cause="driver",
                phase="prepare",
            )

    async def _attachment_preview_visible(
        self, scope: Any, expected: int, baseline: set[str]
    ) -> bool:
        selectors = (
            "[data-testid*='attachment']",
            "[data-testid*='file']",
            "button[aria-label*='Remove']",
            "button[aria-label*='削除']",
            "main [data-message-author-role='user'] img",
        )
        deadline = time.monotonic() + min(self.config.timeout_seconds, 15)
        while time.monotonic() < deadline:
            current = await self._attachment_preview_keys(scope, selectors=selectors)
            if len(current - baseline) >= expected:
                return True
            await asyncio.sleep(min(self.config.poll_interval_seconds, 0.25))
        return False

    async def _attachment_preview_keys(
        self, scope: Any, *, selectors: Sequence[str] | None = None
    ) -> set[str]:
        selected = selectors or (
            "[data-testid*='attachment']",
            "[data-testid*='file']",
            "button[aria-label*='Remove']",
            "button[aria-label*='削除']",
            "img",
        )
        result: set[str] = set()
        for selector in selected:
            locator = scope.locator(selector)
            count = await self._count(locator)
            for index in range(count):
                candidate = self._nth(locator, index)
                if candidate is None or not await self._is_visible(candidate):
                    continue
                values: list[str] = []
                for attribute in ("data-testid", "aria-label", "src", "alt"):
                    try:
                        value = await candidate.get_attribute(attribute)
                    except Exception:
                        value = None
                    if isinstance(value, str) and value:
                        values.append(value[:512])
                if values:
                    result.add(sha256("|".join(values).encode("utf-8")).hexdigest())
            # Prefer one selector that represents the physical attachment
            # wrapper.  Unioning image/wrapper/remove-button selectors would
            # count one uploaded file multiple times.
            if result:
                return result
        return result

    async def _wait_for_user_message(self, prompt: str) -> None:
        page = self._require_page()
        deadline = time.monotonic() + min(self.config.timeout_seconds, 30)
        expected = " ".join(prompt.split())
        while time.monotonic() < deadline:
            await self._dismiss_request_overlays()
            await self._detect_human_boundary()
            locator = page.locator("main [data-message-author-role='user']")
            count = await self._count(locator)
            for index in range(count):
                candidate = self._nth(locator, index)
                if candidate is None:
                    continue
                item = await self._snapshot_message(candidate)
                if item in self._baseline_users:
                    continue
                _, text = item
                if not expected or expected not in " ".join(text.split()):
                    raise BrowserGenerationNeedsAttention(
                        "ChatGPT user message does not match the submitted prompt",
                        code="output_invalid",
                        cause="driver",
                        phase="submit",
                    )
                if (
                    self._job is not None
                    and self._job.input_paths
                    and not await self._message_has_attachments(candidate)
                ):
                    continue
                return
            await asyncio.sleep(min(self.config.poll_interval_seconds, 0.25))
        raise BrowserGenerationNeedsAttention(
            "ChatGPT user message was not observed after send",
            code="locator_timeout",
            cause="timeout",
            phase="submit",
        )

    async def _message_has_attachments(self, message: Any) -> bool:
        if self._job is None:
            return False
        observed = 0
        for selector in ("img", "[data-testid*='attachment']", "a[href^='blob:']"):
            observed = max(observed, await self._count(message.locator(selector)))
        return observed >= len(self._job.input_paths)

    async def _snapshot_message(self, candidate: Any) -> tuple[str | None, str]:
        try:
            text = str(await candidate.inner_text()).strip()
        except Exception:
            text = ""
        try:
            message_id = await candidate.get_attribute("data-message-id")
        except Exception:
            message_id = None
        return message_id, text

    async def _snapshot_messages(self, role: str) -> tuple[tuple[str | None, str], ...]:
        page = self._require_page()
        locator = page.locator(f"main [data-message-author-role='{role}']")
        count = await self._count(locator)
        result: list[tuple[str | None, str]] = []
        for index in range(count):
            candidate = self._nth(locator, index)
            if candidate is None:
                continue
            try:
                text = str(await candidate.inner_text()).strip()
            except Exception:
                text = ""
            try:
                message_id = await candidate.get_attribute("data-message-id")
            except Exception:
                message_id = None
            result.append((message_id, text))
        return tuple(result)

    async def _snapshot_image_keys(self) -> tuple[str, ...]:
        page = self._require_page()
        locator = page.locator("main img")
        count = await self._count(locator)
        result: list[str] = []
        for index in range(count):
            candidate = self._nth(locator, index)
            if candidate is None or not await self._is_visible(candidate):
                continue
            key = await self._image_key(candidate)
            if key:
                result.append(key)
        return tuple(result)

    async def _generated_image_candidates(self) -> list[Any]:
        page = self._require_page()
        locator = page.locator("main img")
        count = await self._count(locator)
        result: list[Any] = []
        seen: set[str] = set()
        for index in range(count):
            candidate = self._nth(locator, index)
            if candidate is None:
                continue
            state = await self._image_state(candidate)
            if (
                state is None
                or state.get("user") is True
                or state.get("complete") is not True
                or state.get("visible") is not True
            ):
                continue
            if int(state.get("width") or 0) < 256 or int(state.get("height") or 0) < 256:
                continue
            key = await self._image_key(candidate)
            if not key or key in self._baseline_images or key in seen:
                continue
            alt = str(state.get("alt") or "")
            if alt and not re.search(r"generated|image|生成|画像", alt, re.IGNORECASE):
                continue
            seen.add(key)
            result.append(candidate)
        return result

    async def _image_card_scope(self, candidate: Any) -> Any | None:
        share_name = re.compile(r"^(?:この画像を共有する|Share this image)$", re.IGNORECASE)
        for selector in (
            "xpath=ancestor::*[.//button[contains(@aria-label,'Share this image') "
            "or contains(@aria-label,'この画像を共有する')]][1]",
            "xpath=ancestor::*[.//button][1]",
            "xpath=ancestor::*[self::article or @data-testid='conversation-turn'][1]",
            "xpath=ancestor::*[@data-message-author-role='assistant'][1]",
        ):
            try:
                scope = candidate.locator(selector)
                if (
                    await self._count(scope) == 1
                    and await self._unique_visible(scope.get_by_role("button", name=share_name))
                    is not None
                ):
                    return scope
            except Exception:
                continue
        return None

    async def _resolve_composer_scope(self, composer: Any) -> Any:
        for selector in (
            "xpath=ancestor::form[1]",
            "xpath=ancestor::*[@data-testid='composer' or @data-testid='chat-input'][1]",
            "xpath=..",
        ):
            try:
                scope = composer.locator(selector)
                if await self._count(scope) == 1:
                    return scope
            except Exception:
                continue
        return self._require_page()

    async def _image_state(self, locator: Any) -> dict[str, Any] | None:
        try:
            value = await locator.evaluate(
                """el => ({
                    user: !!el.closest('[data-message-author-role="user"]'),
                    complete: !!el.complete,
                    width: Number(el.naturalWidth || 0),
                    height: Number(el.naturalHeight || 0),
                    visible: el.getBoundingClientRect().width > 0 &&
                        el.getBoundingClientRect().height > 0,
                    source: el.currentSrc || el.src || '',
                    alt: el.getAttribute('alt') || ''
                })"""
            )
            if isinstance(value, Mapping):
                return dict(value)
        except Exception:
            pass
        if not await self._is_visible(locator):
            return None
        try:
            source = await locator.get_attribute("src") or ""
            alt = await locator.get_attribute("alt") or ""
        except Exception:
            source, alt = "", ""
        return {
            "user": False,
            "complete": True,
            "width": 0,
            "height": 0,
            "visible": True,
            "source": source,
            "alt": alt,
        }

    async def _matching_dialog_image(self, dialog: Any, expected: Mapping[str, Any]) -> Any | None:
        images = dialog.get_by_role("img")
        count = await self._count(images)
        matches: list[Any] = []
        expected_source = str(expected.get("source") or "")
        expected_width = int(expected.get("width") or 0)
        expected_height = int(expected.get("height") or 0)
        for index in range(count):
            candidate = self._nth(images, index)
            if candidate is None:
                continue
            state = await self._image_state(candidate)
            if state is None:
                continue
            if (
                str(state.get("source") or "") == expected_source
                and int(state.get("width") or 0) == expected_width
                and int(state.get("height") or 0) == expected_height
            ):
                matches.append(candidate)
        return matches[0] if len(matches) == 1 else None

    async def _image_key(self, locator: Any) -> str:
        state = await self._image_state(locator)
        if state is None:
            return ""
        source = str(state.get("source") or "")
        if not source:
            return ""
        material = (
            f"{source}|{int(state.get('width') or 0)}x{int(state.get('height') or 0)}|"
            f"{state.get('alt') or ''}"
        )
        return f"image:{sha256(material.encode('utf-8')).hexdigest()}"

    def _validated_current_conversation_url(self) -> str | None:
        page = self._require_page()
        raw = str(getattr(page, "url", "") or "")
        try:
            return _validate_conversation_url(raw)
        except ChatGPTPlaywrightConfigError:
            return None

    @staticmethod
    def _read_output_file(path: Path) -> bytes:
        try:
            if not path.is_file() or path.is_symlink():
                raise BrowserImageGenerationError(
                    "ChatGPT output file is unavailable",
                    code="output_file_unavailable",
                    cause="output_validation",
                    phase="downloading",
                )
            size = path.stat().st_size
            if size < 1 or size > IMAGE_OUTPUT_MAX_BYTES:
                raise BrowserImageGenerationError(
                    "ChatGPT output file is too large",
                    code="output_size_exceeded",
                    cause="output_validation",
                    phase="downloading",
                )
            data = path.read_bytes()
        except BrowserImageGenerationError:
            raise
        except OSError as exc:
            raise BrowserImageGenerationError(
                "ChatGPT output file is unavailable",
                code="output_file_unavailable",
                cause="output_validation",
                phase="downloading",
            ) from exc
        return data

    @staticmethod
    async def _count(locator: Any) -> int:
        try:
            return int(await locator.count())
        except Exception:
            return 0

    @staticmethod
    def _nth(locator: Any, index: int) -> Any | None:
        try:
            return locator.first if index == 0 else locator.nth(index)
        except Exception:
            return None

    @staticmethod
    async def _is_visible(locator: Any) -> bool:
        try:
            return bool(await locator.is_visible())
        except Exception:
            return False

    @staticmethod
    async def _is_enabled(locator: Any) -> bool:
        try:
            return bool(await locator.is_enabled())
        except Exception:
            return False

    @staticmethod
    async def _click(locator: Any) -> None:
        click = getattr(locator, "click", None)
        if not callable(click):
            raise TypeError("locator does not expose click")
        try:
            await click(force=True)
        except TypeError:
            # The narrow test doubles and older locator adapters do not
            # accept Playwright's force option.
            await click()

    async def _visible_locators(self, locator: Any) -> list[Any]:
        count = await self._count(locator)
        visible: list[Any] = []
        for index in range(count):
            candidate = self._nth(locator, index)
            if candidate is not None and await self._is_visible(candidate):
                visible.append(candidate)
        return visible

    async def _unique_visible_locators(self, locators: Sequence[Any]) -> list[Any]:
        visible: list[Any] = []
        identities: set[str] = set()
        for locator in locators:
            for candidate in await self._visible_locators(locator):
                identity = await self._locator_identity(candidate)
                if identity is None:
                    visible.append(candidate)
                    continue
                if identity not in identities:
                    identities.add(identity)
                    visible.append(candidate)
        return visible

    @staticmethod
    async def _locator_identity(locator: Any) -> str | None:
        try:
            value = await locator.evaluate(
                """el => {
                    const path = [];
                    let node = el;
                    while (node && node.nodeType === 1) {
                        let index = 0;
                        let sibling = node;
                        while ((sibling = sibling.previousElementSibling) !== null) {
                            index += 1;
                        }
                        path.push(`${node.tagName.toLowerCase()}:${index}`);
                        node = node.parentElement;
                    }
                    return path.reverse().join('/');
                }"""
            )
            if isinstance(value, str) and value:
                return value
        except Exception:
            pass
        # Keep the test double path deterministic without exposing any
        # production DOM or browser data in the transport.
        items = getattr(locator, "items", None)
        if isinstance(items, list) and len(items) == 1:
            return f"test-double:{id(items[0])}"
        return None

    async def _first_visible(self, locator: Any) -> Any | None:
        count = await self._count(locator)
        for index in range(count):
            candidate = self._nth(locator, index)
            if candidate is not None and await self._is_visible(candidate):
                return candidate
        return None

    async def _unique_visible(self, locator: Any) -> Any | None:
        count = await self._count(locator)
        visible: list[Any] = []
        for index in range(count):
            candidate = self._nth(locator, index)
            if candidate is not None and await self._is_visible(candidate):
                visible.append(candidate)
        return visible[0] if len(visible) == 1 else None


class ChatGPTPlaywrightImageProvider:
    """Provider wrapper that reuses the existing durable browser journal."""

    def __init__(
        self,
        config: ChatGPTPlaywrightConfig | None = None,
        *,
        transport_factory: Any | None = None,
    ) -> None:
        self.config = config or ChatGPTPlaywrightConfig.from_trusted_config()
        self._transport_factory = transport_factory or ChatGPTPlaywrightTransport
        self._active: dict[str, ChatGPTPlaywrightTransport] = {}

    @property
    def provider_id(self) -> str:
        return CHATGPT_BROWSER_PROVIDER_ID

    @property
    def model_id(self) -> str:
        return CHATGPT_BROWSER_MODEL_ID

    async def status(self) -> dict[str, Any]:
        return self.config.status()

    async def preflight(self) -> dict[str, Any]:
        return await self.status()

    async def generate(
        self, request: ImageGenerationProviderRequest
    ) -> ImageGenerationProviderResult:
        if request.run_id is None:
            raise BrowserImageGenerationError(
                "browser image generation requires a durable Run id",
                code="reference_error",
                cause="provider",
                phase="created",
            )
        run_id = _safe_id(
            request.run_id, field_name="run id", pattern=re.compile(r"^run_[A-Za-z0-9_-]{8,160}$")
        )
        try:
            return await asyncio.wait_for(
                self._generate_locked(request, run_id), timeout=self.config.timeout_seconds
            )
        except TimeoutError:
            record = BrowserGenerationJournal(self.config.journal_root).read(run_id)
            if record and record.get("state") in {
                "submit_sent",
                "submitted",
                "unknown_submission",
                "polling",
                "downloading",
            }:
                raise _needs_attention_from_record(record) from None
            raise BrowserImageGenerationError(
                "ChatGPT browser image generation timed out",
                code="locator_timeout",
                cause="timeout",
            ) from None

    async def reconcile_existing_run(
        self, request: ImageGenerationProviderRequest
    ) -> ImageGenerationProviderResult:
        """Recover a known ChatGPT turn without enabling another send.

        This is an explicit worker/operator seam.  Ordinary Run retry remains
        fail-closed for uncertain browser submissions; callers must choose
        this method deliberately after verifying the durable conversation URL.
        """

        if request.run_id is None:
            raise BrowserImageGenerationError(
                "browser reconciliation requires a durable Run id",
                code="reference_error",
                cause="provider",
                phase="created",
            )
        run_id = _safe_id(
            request.run_id,
            field_name="run id",
            pattern=re.compile(r"^run_[A-Za-z0-9_-]{8,160}$"),
        )
        profile_lock = _BrowserInterprocessLock(
            self.config.profile_dir.parent / ".chatgpt-playwright.lock",
            timeout=self.config.timeout_seconds,
        )
        async with profile_lock:
            return await asyncio.wait_for(
                self._reconcile_pair_locked(request, run_id, profile_lock),
                timeout=self.config.timeout_seconds,
            )

    async def _generate_locked(
        self, request: ImageGenerationProviderRequest, run_id: str
    ) -> ImageGenerationProviderResult:
        profile_lock = _BrowserInterprocessLock(
            self.config.profile_dir.parent / ".chatgpt-playwright.lock",
            timeout=self.config.timeout_seconds,
        )
        async with profile_lock:
            return await self._generate_pair_locked(request, run_id, profile_lock)

    async def _generate_pair_locked(
        self,
        request: ImageGenerationProviderRequest,
        run_id: str,
        profile_lock: _BrowserInterprocessLock,
    ) -> ImageGenerationProviderResult:
        lock = await _pair_lock((self.provider_id, self.model_id))
        async with lock:
            journal = BrowserGenerationJournal(self.config.journal_root)
            digest = _canonical_request_digest(request)
            existing = journal.read(run_id)
            if existing is not None:
                identity = (
                    existing.get("provider_id"),
                    existing.get("model_id"),
                    existing.get("request_digest"),
                )
                if identity != (self.provider_id, self.model_id, digest):
                    raise BrowserGenerationNeedsAttention(
                        "browser Run journal does not match the request",
                        code="journal_invalid",
                        cause="journal",
                        phase="created",
                    )
                state = existing.get("state")
                if state in {"downloaded", "succeeded"}:
                    return _DurableBrowserImageProvider._replay_completed(journal, existing, run_id)
                if state in {
                    "submit_sent",
                    "submitted",
                    "unknown_submission",
                    "polling",
                    "downloading",
                    "cancel_requested",
                } or (state == "failed" and existing.get("external_submission_started") is True):
                    raise _needs_attention_from_record(existing)
            correlation_id = (
                str(existing.get("correlation_id"))
                if existing and isinstance(existing.get("correlation_id"), str)
                else (
                    f"bgj_{sha256(f'{run_id}:{self.provider_id}:{self.model_id}'.encode()).hexdigest()[:32]}"
                )
            )
            record: dict[str, Any] = {
                "version": 1,
                "run_id": run_id,
                "provider_id": self.provider_id,
                "model_id": self.model_id,
                "request_digest": digest,
                "correlation_id": correlation_id,
                "transport": "playwright",
                "state": "created",
                "external_submission_started": False,
            }
            journal.write(record)
            job_dir: Path | None = None
            transport: ChatGPTPlaywrightTransport | None = None
            current_phase = "created"
            try:
                job_dir, input_paths = self._stage_job(request, run_id, correlation_id)
                output_path = job_dir / "output" / "generated-0.png"

                async def record_conversation_url(value: str) -> None:
                    record["conversation_url"] = value
                    journal.write(record)

                transport = self._transport_factory(
                    self.config,
                    profile_lock=profile_lock,
                    conversation_url_callback=record_conversation_url,
                )
                self._active[run_id] = transport
                job = ChatGPTPlaywrightJob(
                    run_id=run_id,
                    prompt=request.prompt,
                    input_paths=input_paths,
                    input_checksums=tuple(item.checksum for item in request.input_images),
                    output_path=output_path,
                    conversation_url=existing.get("conversation_url") if existing else None,
                    baseline_image_keys=tuple(
                        item
                        for item in (existing.get("baseline_image_keys", ()) if existing else ())
                        if isinstance(item, str) and re.fullmatch(r"image:[a-f0-9]{64}", item)
                    ),
                )
                prepared = await transport.prepare(job)
                record.update({"state": "prepared"})
                if isinstance(prepared.get("conversation_url"), str):
                    record["conversation_url"] = prepared["conversation_url"]
                record["baseline_image_keys"] = list(getattr(transport, "baseline_image_keys", ()))
                journal.write(record)
                current_phase = "submit_sent"
                record.update({"state": "submit_sent", "external_submission_started": True})
                journal.write(record)
                submitted = await transport.submit_once(request.prompt)
                record.update(
                    {
                        "state": "submitted",
                        "provider_generation_id": self._generation_id(submitted, correlation_id),
                    }
                )
                if isinstance(submitted.get("conversation_url"), str):
                    record["conversation_url"] = submitted["conversation_url"]
                journal.write(record)
                current_phase = "polling"
                record["state"] = "polling"
                journal.write(record)
                await self._poll_until_complete(transport, record, journal)
                current_phase = "downloading"
                record["state"] = "downloading"
                journal.write(record)
                artifact = await transport.acquire()
                journal.persist_output(run_id, artifact.image_bytes)
                record.update(
                    {
                        "state": "downloaded",
                        "output_checksum": artifact.checksum,
                        "mime_type": artifact.mime_type,
                        "width": artifact.width,
                        "height": artifact.height,
                    }
                )
                journal.write(record)
                record["state"] = "succeeded"
                journal.write(record)
                return ImageGenerationProviderResult(
                    image_bytes=artifact.image_bytes,
                    mime_type=artifact.mime_type,
                    width=artifact.width,
                    height=artifact.height,
                    provider_generation_id=record.get("provider_generation_id"),
                )
            except asyncio.CancelledError:
                if current_phase in {"submit_sent", "submitted", "polling", "downloading"}:
                    _journal_failure(
                        record,
                        journal,
                        asyncio.CancelledError(),
                        current_phase,
                        state="unknown_submission",
                    )
                raise
            except BrowserGenerationNeedsAttention as exc:
                _journal_failure(
                    record,
                    journal,
                    exc,
                    current_phase,
                    state="unknown_submission"
                    if current_phase in {"submit_sent", "submitted", "polling", "downloading"}
                    else "failed",
                )
                raise
            except BrowserImageGenerationError as exc:
                if current_phase in {"submit_sent", "submitted", "polling", "downloading"}:
                    attention = _needs_attention_error(exc, current_phase)
                    _journal_failure(
                        record, journal, attention, current_phase, state="unknown_submission"
                    )
                    raise attention from None
                _journal_failure(record, journal, exc, current_phase, state="failed")
                raise
            except (OSError, ValueError, TypeError, RuntimeError) as exc:
                if current_phase in {"submit_sent", "submitted", "polling", "downloading"}:
                    attention = _needs_attention_error(exc, current_phase)
                    _journal_failure(
                        record, journal, attention, current_phase, state="unknown_submission"
                    )
                    raise attention from None
                failure = BrowserImageGenerationError(
                    "ChatGPT browser image generation failed",
                    code="unknown_failure",
                    cause="provider",
                    phase=current_phase,
                )
                _journal_failure(record, journal, failure, current_phase, state="failed")
                raise failure from exc
            finally:
                if transport is not None:
                    try:
                        if (
                            current_phase in {"submit_sent", "submitted", "polling", "downloading"}
                            and record.get("state") != "succeeded"
                        ):
                            await asyncio.shield(transport.cancel())
                    except BaseException:
                        pass
                    try:
                        await asyncio.shield(transport.close())
                    except BaseException:
                        pass
                self._active.pop(run_id, None)
                if job_dir is not None:
                    shutil.rmtree(job_dir, ignore_errors=True)

    async def _reconcile_pair_locked(
        self,
        request: ImageGenerationProviderRequest,
        run_id: str,
        profile_lock: _BrowserInterprocessLock,
    ) -> ImageGenerationProviderResult:
        lock = await _pair_lock((self.provider_id, self.model_id))
        async with lock:
            journal = BrowserGenerationJournal(self.config.journal_root)
            digest = _canonical_request_digest(request)
            existing = journal.read(run_id)
            if existing is None:
                raise BrowserGenerationNeedsAttention(
                    "browser reconciliation journal is missing",
                    code="journal_invalid",
                    cause="journal",
                    phase="created",
                )
            if (
                existing.get("provider_id"),
                existing.get("model_id"),
                existing.get("request_digest"),
            ) != (self.provider_id, self.model_id, digest):
                raise BrowserGenerationNeedsAttention(
                    "browser reconciliation journal does not match the request",
                    code="journal_invalid",
                    cause="journal",
                    phase="created",
                )
            if existing.get("state") in {"downloaded", "succeeded"}:
                return _DurableBrowserImageProvider._replay_completed(journal, existing, run_id)
            if existing.get("state") not in {
                "submit_sent",
                "submitted",
                "unknown_submission",
                "polling",
                "downloading",
            }:
                raise BrowserGenerationNeedsAttention(
                    "browser Run is not eligible for observe-only reconciliation",
                    code="journal_invalid",
                    cause="journal",
                    phase="created",
                )
            conversation_url = existing.get("conversation_url")
            if not isinstance(conversation_url, str):
                raise BrowserGenerationNeedsAttention(
                    "browser Run has no durable conversation URL",
                    code="journal_invalid",
                    cause="journal",
                    phase="created",
                )
            correlation_id = str(existing.get("correlation_id") or "reconcile")
            record = dict(existing)
            record["reconcile_attempted"] = True
            journal.write(record)
            job_dir: Path | None = None
            transport: ChatGPTPlaywrightTransport | None = None
            current_phase = "polling"
            try:
                job_dir, input_paths = self._stage_job(request, run_id, correlation_id)
                transport = self._transport_factory(self.config, profile_lock=profile_lock)
                self._active[run_id] = transport
                job = ChatGPTPlaywrightJob(
                    run_id=run_id,
                    prompt=request.prompt,
                    input_paths=input_paths,
                    input_checksums=tuple(item.checksum for item in request.input_images),
                    output_path=job_dir / "output" / "generated-0.png",
                    conversation_url=conversation_url,
                    baseline_image_keys=tuple(
                        item
                        for item in existing.get("baseline_image_keys", ())
                        if isinstance(item, str) and re.fullmatch(r"image:[a-f0-9]{64}", item)
                    ),
                    observe_only=True,
                )
                await transport.prepare(job)
                await transport.observe_existing(request.prompt)
                record["state"] = "polling"
                journal.write(record)
                await self._poll_until_complete(transport, record, journal)
                current_phase = "downloading"
                record["state"] = "downloading"
                journal.write(record)
                artifact = await transport.acquire()
                journal.persist_output(run_id, artifact.image_bytes)
                record.update(
                    {
                        "state": "downloaded",
                        "output_checksum": artifact.checksum,
                        "mime_type": artifact.mime_type,
                        "width": artifact.width,
                        "height": artifact.height,
                    }
                )
                journal.write(record)
                record["state"] = "succeeded"
                journal.write(record)
                return ImageGenerationProviderResult(
                    image_bytes=artifact.image_bytes,
                    mime_type=artifact.mime_type,
                    width=artifact.width,
                    height=artifact.height,
                    provider_generation_id=existing.get("provider_generation_id"),
                )
            except BrowserGenerationNeedsAttention as exc:
                _journal_failure(record, journal, exc, current_phase, state="unknown_submission")
                raise
            except BrowserImageGenerationError as exc:
                attention = _needs_attention_error(exc, current_phase)
                _journal_failure(
                    record, journal, attention, current_phase, state="unknown_submission"
                )
                raise attention from None
            finally:
                if transport is not None:
                    try:
                        await asyncio.shield(transport.close())
                    except BaseException:
                        pass
                self._active.pop(run_id, None)
                if job_dir is not None:
                    shutil.rmtree(job_dir, ignore_errors=True)

    async def _poll_until_complete(
        self,
        transport: ChatGPTPlaywrightTransport,
        record: dict[str, Any],
        journal: BrowserGenerationJournal,
    ) -> dict[str, Any]:
        deadline = asyncio.get_running_loop().time() + min(self.config.timeout_seconds, 10 * 60.0)
        while True:
            payload = await transport.poll()
            state = str(payload.get("state") or "").lower()
            if state in {"complete", "completed", "succeeded", "success"}:
                return payload
            if state in {"failed", "error", "cancelled", "canceled", "closed"}:
                error = BrowserImageGenerationError(
                    "ChatGPT browser image generation failed",
                    code=str(payload.get("code") or "unknown_failure"),
                    cause="driver",
                    phase="polling",
                )
                _journal_failure(record, journal, error, "polling", state="failed")
                raise error
            if asyncio.get_running_loop().time() >= deadline:
                error = BrowserGenerationNeedsAttention(
                    "ChatGPT browser generation outcome is unknown",
                    code="locator_timeout",
                    cause="timeout",
                    phase="polling",
                )
                _journal_failure(record, journal, error, "polling", state="unknown_submission")
                raise error
            await asyncio.sleep(self.config.poll_interval_seconds)

    @staticmethod
    def _generation_id(payload: Mapping[str, Any], fallback: str) -> str:
        for key in ("submissionId", "generationId", "conversation_url"):
            value = payload.get(key)
            if isinstance(value, str) and value and len(value) <= 160:
                return value.replace("/", "_")
        return fallback

    def _stage_job(
        self, request: ImageGenerationProviderRequest, run_id: str, correlation_id: str
    ) -> tuple[Path, tuple[Path, ...]]:
        self.config.job_root.mkdir(parents=True, exist_ok=True)
        job_dir = Path(
            __import__("tempfile").mkdtemp(
                prefix=f"{run_id}_{correlation_id[-8:]}_", dir=self.config.job_root
            )
        )
        input_dir = job_dir / "input"
        output_dir = job_dir / "output"
        input_dir.mkdir()
        output_dir.mkdir()
        try:
            paths: list[Path] = []
            for index, image in enumerate(request.input_images):
                suffix = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}.get(
                    image.mime_type
                )
                if suffix is None:
                    raise BrowserImageGenerationError(
                        "browser image input format is unsupported",
                        code="input_invalid",
                        cause="input_validation",
                        phase="prepare",
                    )
                path = input_dir / f"source_{index:03d}{suffix}"
                path.write_bytes(image.data)
                if sha256(path.read_bytes()).hexdigest() != image.checksum:
                    raise BrowserImageGenerationError(
                        "browser image input checksum is invalid",
                        code="input_invalid",
                        cause="input_validation",
                        phase="prepare",
                    )
                paths.append(path)
            return job_dir, tuple(paths)
        except BaseException:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise

    async def cancel(self, generation_id: str | None) -> None:
        del generation_id
        active = next(iter(self._active.values()), None)
        if active is not None:
            await active.cancel()


# Compatibility spellings used by the worker's additive provider loader.
BrowserImageProviderConfig = ChatGPTPlaywrightConfig
BrowserImageConfig = ChatGPTPlaywrightConfig
BrowserProvider = ChatGPTPlaywrightImageProvider
BrowserImageProvider = ChatGPTPlaywrightImageProvider


__all__ = [
    "CHATGPT_BROWSER_MODEL_ID",
    "CHATGPT_BROWSER_PROVIDER_ID",
    "BrowserImageConfig",
    "BrowserImageProvider",
    "BrowserImageProviderConfig",
    "ChatGPTPlaywrightArtifact",
    "ChatGPTPlaywrightConfig",
    "ChatGPTPlaywrightConfigError",
    "ChatGPTPlaywrightImageProvider",
    "ChatGPTPlaywrightJob",
    "ChatGPTPlaywrightTransport",
    "ChatGPTPlaywrightUnavailable",
]
