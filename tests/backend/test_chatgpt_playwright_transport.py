from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from generation_studio.browser_image_provider import (
    BrowserGenerationJournal,
    BrowserGenerationNeedsAttention,
    BrowserImageGenerationError,
    _canonical_request_digest,
)
from generation_studio.chatgpt_playwright_transport import (
    CHATGPT_BROWSER_MODEL_ID,
    CHATGPT_BROWSER_PROVIDER_ID,
    ChatGPTPlaywrightArtifact,
    ChatGPTPlaywrightConfig,
    ChatGPTPlaywrightConfigError,
    ChatGPTPlaywrightImageProvider,
    ChatGPTPlaywrightJob,
    ChatGPTPlaywrightTransport,
)
from generation_studio.image_provider import ImageGenerationProviderRequest


def _png() -> bytes:
    from io import BytesIO

    stream = BytesIO()
    Image.new("RGBA", (4, 3), (20, 40, 60, 255)).save(stream, format="PNG")
    return stream.getvalue()


def _config(tmp_path: Path) -> ChatGPTPlaywrightConfig:
    return ChatGPTPlaywrightConfig(
        profile_dir=tmp_path / "profile",
        job_root=tmp_path / "jobs",
        journal_root=tmp_path / "journal",
        poll_interval_seconds=0.01,
        timeout_seconds=5,
    )


class _FakeLocator:
    def __init__(self, page: _FakePage, items: list[_FakeElement] | None = None) -> None:
        self.page = page
        self.items = items or []

    @property
    def first(self) -> _FakeLocator:
        return _FakeLocator(self.page, self.items[:1])

    def nth(self, index: int) -> _FakeLocator:
        return _FakeLocator(self.page, self.items[index : index + 1])

    async def count(self) -> int:
        return len(self.items)

    async def is_visible(self) -> bool:
        return bool(self.items and self.items[0].visible)

    async def is_enabled(self) -> bool:
        if getattr(self.page, "raise_on_enabled", False):
            raise RuntimeError("enabled state unavailable")
        return bool(self.items and self.items[0].enabled)

    async def click(self) -> None:
        if not self.items:
            raise RuntimeError("no element")
        await self.items[0].click()

    async def fill(self, value: str) -> None:
        if not self.items:
            raise RuntimeError("no element")
        self.items[0].value = value

    async def inner_text(self) -> str:
        return self.items[0].text if self.items else ""

    async def text_content(self) -> str:
        if not self.items:
            return ""
        return self.items[0].value if self.items[0].role == "textbox" else self.items[0].text

    async def focus(self) -> None:
        if self.items:
            self.items[0].focused = True

    async def get_attribute(self, name: str) -> str | None:
        return self.items[0].attributes.get(name) if self.items else None

    async def evaluate(self, script: str) -> Any:
        del script
        if not self.items:
            raise RuntimeError("no element")
        return self.items[0].image_state

    def get_by_role(self, role: str, name: Any = None, exact: bool = False) -> _FakeLocator:
        return _FakeLocator(
            self.page,
            [
                item
                for element in self.items
                for item in element.children
                if item.matches(role, name, exact)
            ],
        )

    async def wait_for(self, *, state: str, timeout: int) -> None:
        del timeout
        if state == "hidden" and self.items and self.items[0].visible:
            raise RuntimeError("still visible")


class _FakeElement:
    def __init__(
        self,
        page: _FakePage,
        *,
        role: str,
        name: str = "",
        text: str = "",
        attributes: dict[str, str] | None = None,
    ) -> None:
        self.page = page
        self.role = role
        self.name = name
        self.text = text
        self.attributes = attributes or {}
        self.visible = True
        self.enabled = True
        self.children: list[_FakeElement] = []
        self.value = ""
        self.focused = False
        self.selected = False
        self.on_click: Any | None = None
        self.image_state: dict[str, Any] = {
            "user": False,
            "complete": True,
            "width": 0,
            "height": 0,
            "visible": True,
            "source": "",
            "alt": "",
        }

    def matches(self, role: str, name: Any, exact: bool) -> bool:
        if self.role != role:
            return False
        if name is None:
            return True
        if hasattr(name, "search"):
            return bool(name.search(self.name))
        return self.name == name if exact else str(name).casefold() in self.name.casefold()

    async def click(self) -> None:
        if self.on_click is not None:
            result = self.on_click()
            if asyncio.iscoroutine(result):
                await result


class _FakeChooser:
    def __init__(self, page: _FakePage) -> None:
        self.page = page
        self.files: list[str] = []

    async def set_files(self, files: list[str]) -> None:
        self.files = files
        self.page.preview_count = len(files)


class _FakeKeyboard:
    def __init__(self, page: _FakePage) -> None:
        self.page = page
        self.enter_count = 0

    async def press(self, key: str) -> None:
        if key == "Control+A":
            self.page.composer.selected = True
        elif key == "Backspace" and self.page.composer.selected:
            self.page.composer.value = ""
            self.page.composer.selected = False
        elif key == "Enter":
            self.enter_count += 1
            await self.page._send()

    async def insert_text(self, value: str) -> None:
        if self.page.composer.selected:
            self.page.composer.value = value
            self.page.composer.selected = False
        else:
            self.page.composer.value += value


class _FakeDownload:
    def __init__(self, data: bytes) -> None:
        self.data = data

    async def save_as(self, path: str) -> None:
        Path(path).write_bytes(self.data)


class _EventContext:
    def __init__(self, value: Any) -> None:
        self.value = value

    async def __aenter__(self) -> _EventContext:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb


class _FakePage:
    def __init__(
        self,
        *,
        ambiguous_send: bool = False,
        overlay_heading: str = "リクエストが多すぎます",
        overlay_button: str = "了解",
        overlay_reappear: int = 0,
        send_count: int = 1,
        raise_on_enabled: bool = False,
        disjoint_send: bool = False,
        mode_switch: bool = True,
        chat_mode: str = "chat",
    ) -> None:
        self.url = "https://chatgpt.com/"
        self.modal = _FakeElement(self, role="dialog", text=overlay_heading)
        heading = _FakeElement(self, role="heading", name=overlay_heading)
        dismiss = _FakeElement(self, role="button", name=overlay_button)
        self.overlay_reappear = overlay_reappear
        self.dismiss_clicks = 0

        def dismiss_overlay() -> None:
            self.dismiss_clicks += 1
            if self.overlay_reappear:
                self.overlay_reappear -= 1
                self.modal.visible = True
            else:
                self.modal.visible = False

        dismiss.on_click = dismiss_overlay
        self.modal.children = [heading, dismiss]
        self.composer = _FakeElement(self, role="textbox", name="ChatGPT とチャットする")
        self.keyboard = _FakeKeyboard(self)
        self.send_count = send_count
        self.send_buttons = [
            _FakeElement(self, role="button", name="プロンプトを送信する")
            for _ in range(send_count)
        ]
        self.send = self.send_buttons[0]
        self.ambiguous_send = ambiguous_send
        self.raise_on_enabled = raise_on_enabled
        self.role_send = (
            _FakeElement(self, role="button", name="プロンプトを送信する")
            if disjoint_send
            else self.send
        )
        self.role_send_buttons = (
            [self.role_send] if disjoint_send else self.send_buttons
        )
        for button in (*self.send_buttons, self.role_send):
            button.on_click = self._send
        self.chat_radio: _FakeElement | None = None
        self.work_radio: _FakeElement | None = None
        if mode_switch:
            self.chat_radio = _FakeElement(
                self,
                role="radio",
                name="Chat",
                attributes={
                    "aria-checked": "true" if chat_mode == "chat" else "false",
                    "data-state": "on" if chat_mode == "chat" else "off",
                },
            )
            self.work_radio = _FakeElement(
                self,
                role="radio",
                name="Work",
                attributes={
                    "aria-checked": "true" if chat_mode == "work" else "false",
                    "data-state": "on" if chat_mode == "work" else "off",
                },
            )

            def choose_chat() -> None:
                self.chat_radio.attributes.update({"aria-checked": "true", "data-state": "on"})
                self.work_radio.attributes.update({"aria-checked": "false", "data-state": "off"})

            self.chat_radio.on_click = choose_chat
        self.users: list[_FakeElement] = []
        self.images: list[_FakeElement] = []
        self.preview_count = 0
        self.send.on_click = self._send

    def locator(self, selector: str) -> _FakeLocator:
        if selector in {"[role='dialog']", "dialog", "[aria-modal='true']"}:
            return _FakeLocator(self, [self.modal])
        if selector in {"#prompt-textarea", "main [contenteditable='true'][role='textbox']"}:
            return _FakeLocator(self, [self.composer])
        if (
            selector in {"button#composer-submit-button", "button[data-testid='send-button']"}
            or "button[data-testid='send-button']" in selector
            or "button#composer-submit-button" in selector
        ):
            return _FakeLocator(self, self.send_buttons)
        if selector == "main [data-message-author-role='user']":
            return _FakeLocator(self, self.users)
        if selector in {
            "main [data-message-author-role='assistant'] img",
            "main img",
        }:
            return _FakeLocator(self, self.images)
        if (
            "attachment" in selector
            or "file" in selector
            or "Remove" in selector
            or "削除" in selector
        ):
            return _FakeLocator(self, [self.composer] * self.preview_count)
        return _FakeLocator(self)

    def get_by_role(self, role: str, name: Any = None, exact: bool = False) -> _FakeLocator:
        items: list[_FakeElement]
        if role == "dialog":
            items = [self.modal]
        elif role == "radio":
            items = [item for item in (self.chat_radio, self.work_radio) if item is not None]
        elif role == "textbox":
            items = [self.composer]
        elif role == "button":
            items = self.role_send_buttons
        else:
            items = []
        return _FakeLocator(self, [item for item in items if item.matches(role, name, exact)])

    async def goto(self, target: str, *, wait_until: str) -> None:
        del wait_until
        self.url = target

    async def title(self) -> str:
        return "ChatGPT"

    @asynccontextmanager
    async def expect_file_chooser(self, *, timeout: int) -> Any:
        del timeout
        yield type("ChooserInfo", (), {"value": _FakeChooser(self)})()

    @asynccontextmanager
    async def expect_download(self, *, timeout: int) -> Any:
        del timeout
        yield type("DownloadInfo", (), {"value": _FakeDownload(_png())})()

    async def _send(self) -> None:
        if self.ambiguous_send:
            raise RuntimeError("send response lost")
        self.users.append(
            _FakeElement(
                self, role="generic", text=self.composer.value, attributes={"data-message-id": "u1"}
            )
        )
        self.url = "https://chatgpt.com/c/test-conversation"


class _FakePlaywrightRuntime:
    def __init__(self) -> None:
        self.options: dict[str, Any] | None = None
        self.chromium = self
        self.pages: list[_FakePage] = []

    async def start(self) -> _FakePlaywrightRuntime:
        return self

    async def launch_persistent_context(
        self, user_data_dir: str, **kwargs: Any
    ) -> _FakePlaywrightRuntime:
        self.options = {"user_data_dir": user_data_dir, **kwargs}
        return self

    async def new_page(self) -> _FakePage:
        page = _FakePage()
        self.pages.append(page)
        return page

    async def close(self) -> None:
        return

    async def stop(self) -> None:
        return


def _attach_transport(transport: ChatGPTPlaywrightTransport, page: _FakePage) -> None:
    transport._context = object()
    transport._page = page
    transport._closed = False


@pytest.mark.asyncio
async def test_request_overlay_is_dismissed_and_send_is_observed_once(tmp_path: Path) -> None:
    config = _config(tmp_path)
    page = _FakePage()
    transport = ChatGPTPlaywrightTransport(config)
    _attach_transport(transport, page)
    job = ChatGPTPlaywrightJob("run_chatgpt_01", "make a chair", (), (), tmp_path / "output.png")

    prepared = await transport.prepare(job)
    assert prepared["state"] == "ready"
    assert page.modal.visible is False
    submitted = await transport.submit_once("make a chair")

    assert submitted["state"] == "submitted"
    assert transport.submission_clicked is True
    assert page.keyboard.enter_count == 1
    assert len(page.users) == 1
    with pytest.raises(BrowserGenerationNeedsAttention):
        await transport.submit_once("make a chair")


@pytest.mark.asyncio
async def test_contenteditable_draft_is_replaced_before_send(tmp_path: Path) -> None:
    transport = ChatGPTPlaywrightTransport(_config(tmp_path))
    page = _FakePage()
    page.composer.value = "old unsent draft"
    _attach_transport(transport, page)
    await transport.prepare(
        ChatGPTPlaywrightJob(
            "run_chatgpt_replace_draft",
            "new exact prompt",
            (),
            (),
            tmp_path / "output.png",
        )
    )

    await transport.submit_once("new exact prompt")

    assert page.composer.value == "new exact prompt"
    assert len(page.users) == 1
    assert page.users[0].text == "new exact prompt"


@pytest.mark.asyncio
async def test_composer_mismatch_does_not_send(tmp_path: Path) -> None:
    transport = ChatGPTPlaywrightTransport(_config(tmp_path))
    page = _FakePage()

    async def insert_wrong(value: str) -> None:
        page.composer.value = f"wrong prefix {value}"

    page.keyboard.insert_text = insert_wrong
    _attach_transport(transport, page)
    await transport.prepare(
        ChatGPTPlaywrightJob(
            "run_chatgpt_reject_mismatch",
            "new exact prompt",
            (),
            (),
            tmp_path / "output.png",
        )
    )

    with pytest.raises(BrowserImageGenerationError):
        await transport.submit_once("new exact prompt")

    assert transport.submission_clicked is False
    assert page.users == []


@pytest.mark.asyncio
async def test_english_request_overlay_is_dismissed(tmp_path: Path) -> None:
    transport = ChatGPTPlaywrightTransport(_config(tmp_path))
    page = _FakePage(overlay_heading="Too many requests", overlay_button="Got it")
    _attach_transport(transport, page)

    await transport.prepare(
        ChatGPTPlaywrightJob(
            "run_chatgpt_english_overlay",
            "make a chair",
            (),
            (),
            tmp_path / "output.png",
        )
    )

    assert page.modal.visible is False


@pytest.mark.asyncio
async def test_request_overlay_watcher_dismisses_late_overlay(tmp_path: Path) -> None:
    transport = ChatGPTPlaywrightTransport(_config(tmp_path))
    page = _FakePage(overlay_heading="Too many requests", overlay_button="Got it")
    _attach_transport(transport, page)
    watcher = asyncio.create_task(transport._watch_request_overlays())
    try:
        await asyncio.sleep(0.05)
        assert page.modal.visible is False
    finally:
        transport._closed = True
        watcher.cancel()
        with pytest.raises(asyncio.CancelledError):
            await watcher


@pytest.mark.asyncio
async def test_request_overlay_is_dismissed_again_after_remount(tmp_path: Path) -> None:
    transport = ChatGPTPlaywrightTransport(_config(tmp_path))
    page = _FakePage(
        overlay_heading="Too many requests",
        overlay_button="Got it",
        overlay_reappear=1,
    )
    _attach_transport(transport, page)

    await transport._dismiss_request_overlays()

    assert page.modal.visible is False
    assert page.dismiss_clicks == 2


@pytest.mark.asyncio
async def test_new_submission_selects_chat_mode(tmp_path: Path) -> None:
    transport = ChatGPTPlaywrightTransport(_config(tmp_path))
    page = _FakePage(mode_switch=True, chat_mode="work")
    _attach_transport(transport, page)

    await transport._ensure_chat_mode()

    assert page.chat_radio is not None
    assert page.work_radio is not None
    assert page.chat_radio.attributes["aria-checked"] == "true"
    assert page.work_radio.attributes["aria-checked"] == "false"


@pytest.mark.asyncio
async def test_chat_work_guard_rejects_ambiguous_states(tmp_path: Path) -> None:
    cases = ("both_selected", "work_missing", "contradictory", "unknown")
    for case in cases:
        transport = ChatGPTPlaywrightTransport(_config(tmp_path))
        page = _FakePage(mode_switch=True)
        assert page.chat_radio is not None
        assert page.work_radio is not None
        if case == "both_selected":
            page.work_radio.attributes.update({"aria-checked": "true", "data-state": "on"})
        elif case == "work_missing":
            page.work_radio = None
        elif case == "contradictory":
            page.chat_radio.attributes.update({"aria-checked": "true", "data-state": "off"})
        else:
            page.work_radio.attributes.update({"aria-checked": "unknown", "data-state": "unknown"})
        _attach_transport(transport, page)

        with pytest.raises(BrowserImageGenerationError):
            await transport._verify_chat_mode()


@pytest.mark.asyncio
async def test_submit_rejects_mode_change_before_enter(tmp_path: Path) -> None:
    transport = ChatGPTPlaywrightTransport(_config(tmp_path))
    page = _FakePage(mode_switch=True)
    _attach_transport(transport, page)
    await transport.prepare(
        ChatGPTPlaywrightJob(
            "run_chatgpt_mode_changed",
            "new exact prompt",
            (),
            (),
            tmp_path / "output.png",
        )
    )
    assert page.chat_radio is not None
    assert page.work_radio is not None
    page.chat_radio.attributes.update({"aria-checked": "false", "data-state": "off"})
    page.work_radio.attributes.update({"aria-checked": "true", "data-state": "on"})

    with pytest.raises(BrowserImageGenerationError):
        await transport.submit_once("new exact prompt")

    assert page.keyboard.enter_count == 0
    assert page.users == []


@pytest.mark.asyncio
async def test_send_requires_one_visible_enabled_button(tmp_path: Path) -> None:
    for page in (
        _FakePage(send_count=2),
        _FakePage(raise_on_enabled=True),
        _FakePage(disjoint_send=True),
    ):
        transport = ChatGPTPlaywrightTransport(_config(tmp_path))
        _attach_transport(transport, page)
        await transport.prepare(
            ChatGPTPlaywrightJob(
                "run_chatgpt_send_guard",
                "new exact prompt",
                (),
                (),
                tmp_path / "output.png",
            )
        )

        with pytest.raises(BrowserImageGenerationError):
            await transport.submit_once("new exact prompt")
        assert transport.submission_clicked is False
        assert page.users == []


@pytest.mark.asyncio
async def test_send_rechecks_human_boundary_after_composer_fill(tmp_path: Path) -> None:
    transport = ChatGPTPlaywrightTransport(_config(tmp_path))
    page = _FakePage()
    _attach_transport(transport, page)
    checks = 0

    async def boundary_after_fill() -> None:
        nonlocal checks
        checks += 1
        if checks >= 2:
            raise BrowserImageGenerationError(
                "human boundary appeared",
                code="browser_human_verification_required",
                cause="driver",
                phase="submit",
            )

    transport._detect_human_boundary = boundary_after_fill
    await transport.prepare(
        ChatGPTPlaywrightJob(
            "run_chatgpt_boundary_guard",
            "new exact prompt",
            (),
            (),
            tmp_path / "output.png",
        )
    )

    with pytest.raises(BrowserImageGenerationError):
        await transport.submit_once("new exact prompt")
    assert checks == 2
    assert transport.submission_clicked is False
    assert page.users == []


@pytest.mark.asyncio
async def test_ambiguous_send_marks_attempt_without_retry(tmp_path: Path) -> None:
    transport = ChatGPTPlaywrightTransport(_config(tmp_path))
    page = _FakePage(ambiguous_send=True)
    _attach_transport(transport, page)
    await transport.prepare(
        ChatGPTPlaywrightJob("run_chatgpt_02", "make a chair", (), (), tmp_path / "output.png")
    )

    with pytest.raises(BrowserGenerationNeedsAttention):
        await transport.submit_once("make a chair")
    assert transport.submission_clicked is True


@pytest.mark.asyncio
async def test_launch_options_match_aoi_talk_without_custom_headers(tmp_path: Path) -> None:
    runtime = _FakePlaywrightRuntime()
    transport = ChatGPTPlaywrightTransport(_config(tmp_path), playwright_factory=lambda: runtime)

    await transport.start()
    try:
        assert runtime.options is not None
        assert runtime.options["headless"] is False
        assert runtime.options["ignore_default_args"] == ["--enable-automation"]
        assert runtime.options["args"] == ["--disable-blink-features=AutomationControlled"]
        assert "extra_http_headers" not in runtime.options
        assert "user_agent" not in runtime.options
    finally:
        await transport.close()


def test_profile_and_conversation_guards(tmp_path: Path) -> None:
    with pytest.raises(ChatGPTPlaywrightConfigError):
        ChatGPTPlaywrightConfig(
            profile_dir=tmp_path / "AoiTalk" / "profile",
            job_root=tmp_path / "jobs",
            journal_root=tmp_path / "journal",
        )
    with pytest.raises(ChatGPTPlaywrightConfigError):
        from generation_studio.chatgpt_playwright_transport import (
            _validate_conversation_url,
        )

        _validate_conversation_url("https://evil.example/c/secret")


@pytest.mark.asyncio
async def test_generated_image_discovery_handles_image_cards_outside_assistant_role(
    tmp_path: Path,
) -> None:
    transport = ChatGPTPlaywrightTransport(_config(tmp_path))
    page = _FakePage()
    old_user = _FakeElement(page, role="img", name="uploaded")
    old_user.image_state = {
        "user": True,
        "complete": True,
        "width": 512,
        "height": 512,
        "visible": True,
        "source": "blob:old-user",
        "alt": "uploaded image",
    }
    generated = _FakeElement(page, role="img", name="Generated image")
    generated.image_state = {
        "user": False,
        "complete": True,
        "width": 512,
        "height": 512,
        "visible": True,
        "source": "https://chatgpt.com/generated/new",
        "alt": "Generated image",
    }
    page.images = [old_user, generated]
    _attach_transport(transport, page)

    candidates = await transport._generated_image_candidates()
    assert len(candidates) == 1
    assert candidates[0].items[0] is generated


def test_worker_registry_routes_chatgpt_to_playwright_and_gemini_to_mcp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from apps.worker.main import _build_image_provider_registry
    from generation_studio.browser_image_provider import BrowserImageProvider

    monkeypatch.setenv("GENERATION_STUDIO_IMAGE_PROVIDER_ID", "chatgpt_browser")
    registry, selected = _build_image_provider_registry()

    assert isinstance(selected, ChatGPTPlaywrightImageProvider)
    assert not isinstance(selected, BrowserImageProvider)
    assert isinstance(registry.resolve("gemini_browser", "nano-banana-web"), BrowserImageProvider)


@pytest.mark.asyncio
async def test_provider_replays_downloaded_result_without_second_transport_submit(
    tmp_path: Path,
) -> None:
    data = _png()

    class StubTransport:
        submits = 0

        def __init__(self, config: ChatGPTPlaywrightConfig, **kwargs: Any) -> None:
            self.config = config
            del kwargs

        async def prepare(self, job: ChatGPTPlaywrightJob) -> dict[str, Any]:
            self.job = job
            return {"state": "ready", "conversation_url": "https://chatgpt.com/c/replay"}

        async def submit_once(self, prompt: str) -> dict[str, Any]:
            del prompt
            type(self).submits += 1
            return {
                "state": "submitted",
                "conversation_url": "https://chatgpt.com/c/replay",
                "submissionId": "submission-1",
            }

        async def poll(self) -> dict[str, Any]:
            return {"state": "complete"}

        async def acquire(self) -> ChatGPTPlaywrightArtifact:
            return ChatGPTPlaywrightArtifact(
                data, "image/png", 4, 3, sha256(data).hexdigest(), "https://chatgpt.com/c/replay"
            )

        async def cancel(self) -> None:
            return

        async def close(self) -> None:
            return

    config = _config(tmp_path)
    provider = ChatGPTPlaywrightImageProvider(config, transport_factory=StubTransport)
    request = ImageGenerationProviderRequest(run_id="run_chatgpt_replay", prompt="make a chair")
    first = await provider.generate(request)
    second = await provider.generate(request)
    assert first.image_bytes == second.image_bytes == data
    assert StubTransport.submits == 1
    assert provider.provider_id == CHATGPT_BROWSER_PROVIDER_ID
    assert provider.model_id == CHATGPT_BROWSER_MODEL_ID


@pytest.mark.asyncio
async def test_explicit_reconcile_observes_existing_turn_without_submit(tmp_path: Path) -> None:
    data = _png()
    request = ImageGenerationProviderRequest(
        run_id="run_chatgpt_reconcile", prompt="recover this turn"
    )
    journal = BrowserGenerationJournal(tmp_path / "journal")
    journal.write(
        {
            "version": 1,
            "run_id": request.run_id,
            "provider_id": CHATGPT_BROWSER_PROVIDER_ID,
            "model_id": CHATGPT_BROWSER_MODEL_ID,
            "request_digest": _canonical_request_digest(request),
            "correlation_id": "bgj_reconcile",
            "state": "submitted",
            "external_submission_started": True,
            "conversation_url": "https://chatgpt.com/c/reconcile",
            "baseline_image_keys": [],
        }
    )

    class ObserveOnlyTransport:
        submits = 0

        def __init__(self, config: ChatGPTPlaywrightConfig, **kwargs: Any) -> None:
            self.config = config
            self.job: ChatGPTPlaywrightJob | None = None
            del kwargs

        async def prepare(self, job: ChatGPTPlaywrightJob) -> dict[str, Any]:
            assert job.observe_only is True
            self.job = job
            return {"state": "ready", "conversation_url": job.conversation_url}

        async def observe_existing(self, prompt: str) -> dict[str, Any]:
            assert prompt == request.prompt
            return {"state": "submitted"}

        async def poll(self) -> dict[str, Any]:
            return {"state": "complete"}

        async def acquire(self) -> ChatGPTPlaywrightArtifact:
            return ChatGPTPlaywrightArtifact(
                data,
                "image/png",
                4,
                3,
                sha256(data).hexdigest(),
                "https://chatgpt.com/c/reconcile",
            )

        async def close(self) -> None:
            return

    provider = ChatGPTPlaywrightImageProvider(
        _config(tmp_path), transport_factory=ObserveOnlyTransport
    )
    result = await provider.reconcile_existing_run(request)
    assert result.image_bytes == data
    assert ObserveOnlyTransport.submits == 0
    assert journal.read(request.run_id)["state"] == "succeeded"
