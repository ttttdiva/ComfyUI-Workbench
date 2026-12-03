"""Browser image provider transport contracts."""

from __future__ import annotations

import base64
import json
import re
import sys
from pathlib import Path

import pytest
from PIL import Image

from generation_studio.browser_image_provider import (
    BROWSER_DRIVER_MARKER,
    BROWSER_DRIVER_PROTOCOL,
    CHATGPT_BROWSER_MODEL_ID,
    CHATGPT_BROWSER_PROVIDER_ID,
    DEFAULT_BROWSER_DRIVER_PATH,
    BrowserGenerationJournal,
    BrowserGenerationNeedsAttention,
    BrowserImageGenerationError,
    BrowserImageProvider,
    BrowserImageProviderConfig,
    _canonical_request_digest,
    _download_media_result,
    read_browser_generation_retry_status,
)
from generation_studio.browser_mcp_runtime import (
    BrowserMcpConfigError,
    BrowserMcpError,
    BrowserMcpServerConfig,
    McpStdioSession,
    load_trusted_cua_config,
)
from generation_studio.image_provider import ImageGenerationProviderRequest, ImageInput


def _png() -> bytes:
    from io import BytesIO

    stream = BytesIO()
    Image.new("RGBA", (3, 2), (20, 40, 60, 255)).save(stream, format="PNG")
    return stream.getvalue()


def _request(*, run_id: str = "run_browser_01") -> ImageGenerationProviderRequest:
    data = _png()
    return ImageGenerationProviderRequest(
        run_id=run_id,
        prompt="a quiet room",
        input_images=(
            ImageInput(
                asset_id="ast_browser01",
                checksum=__import__("hashlib").sha256(data).hexdigest(),
                mime_type="image/png",
                data=data,
            ),
        ),
    )


class FakeSession:
    def __init__(self, *, submit_error: bool = False, prepare_error: bool = False, prepare_reentrant: bool = False, submit_reentrant: bool = False, modern_protocol: bool = False, ambiguous_submit: bool = False, nested_failure: bool = False, poll_error: bool = False, poll_error_code: str | None = None, poll_overlay: bool = False, download_error_code: str | None = None, media_download: bool = False, media_acquisition: str = "clipboard-image", download_running: bool = False, download_overlay: bool = False, invalid_download: bool = False, diagnostic: bool = False) -> None:
        self.started = False
        self.calls: list[tuple[str, str]] = []
        self.submit_error = submit_error
        self.prepare_error = prepare_error
        self.prepare_reentrant = prepare_reentrant
        self.submit_reentrant = submit_reentrant
        self.modern_protocol = modern_protocol
        self.ambiguous_submit = ambiguous_submit
        self.nested_failure = nested_failure
        self.poll_error = poll_error
        self.poll_error_code = poll_error_code
        self.poll_overlay = poll_overlay
        self.download_error_code = download_error_code
        self.media_download = media_download
        self.media_acquisition = media_acquisition
        self.download_running = download_running
        self.download_overlay = download_overlay
        self.invalid_download = invalid_download
        self.diagnostic = diagnostic
        self.download_calls = 0
        self.poll_calls = 0
        self.prepare_calls = 0
        self.submit_calls = 0

    async def start(self) -> None:
        self.started = True

    async def close(self) -> None:
        self.started = False

    async def call_tool(self, name: str, arguments: dict[str, str]) -> object:
        assert name == "js"
        code = arguments["code"]
        if code == "await cua.getState()":
            return {"content": [{"type": "text", "text": "browser-state"}]}
        if "var studioBrowserImage" in code:
            return {"content": []}
        match = re.search(r'phase:"([a-z]+)"', code)
        assert match is not None
        phase = match.group(1)
        self.calls.append((phase, code))
        if phase == "submit" and self.submit_error:
            raise BrowserMcpError("transport lost")
        if phase == "download":
            self.download_calls += 1
            if self.download_overlay and self.download_calls == 1:
                value = {"state": "running", "phase": "dismiss-overlay", "continueImmediately": True}
                return {
                    "content": [
                        {
                            "type": "text",
                            "text": BROWSER_DRIVER_MARKER
                            + json.dumps(
                                {"protocol": BROWSER_DRIVER_PROTOCOL, "phase": phase, "value": value},
                                separators=(",", ":"),
                            ),
                        }
                    ]
                }
            if self.media_download:
                media = _png()
                value = {
                    "state": "downloaded",
                    "mimeType": "image/png",
                    "acquisition": self.media_acquisition,
                    "width": 3,
                    "height": 2,
                    "sha256": __import__("hashlib").sha256(media).hexdigest(),
                    "byteLength": len(media),
                }
                return {
                    "content": [
                        {"type": "image", "data": base64.b64encode(media).decode("ascii"), "mimeType": "image/png"},
                        {
                            "type": "text",
                            "text": BROWSER_DRIVER_MARKER
                            + json.dumps(
                                {"protocol": BROWSER_DRIVER_PROTOCOL, "phase": phase, "value": value},
                                separators=(",", ":"),
                            ),
                        },
                    ]
                }
            if self.download_error_code is not None:
                value = {
                    "state": "failed",
                    "code": self.download_error_code,
                    "subphase": "download.write_output",
                    "errorName": "Error",
                    "errorCode": self.download_error_code,
                }
                if self.nested_failure:
                    value = {
                        "state": "failed",
                        "code": self.download_error_code,
                        "failure": {
                            "subphase": "download.output_result",
                            "errorName": "Error",
                            "errorCode": "EPERM",
                        },
                    }
                return {
                    "content": [
                        {
                            "type": "text",
                            "text": BROWSER_DRIVER_MARKER
                            + json.dumps(
                                {"protocol": BROWSER_DRIVER_PROTOCOL, "phase": phase, "value": value},
                                separators=(",", ":"),
                            ),
                        }
                    ]
                }
            if self.download_running and self.download_calls == 1:
                value: dict[str, object] = {"state": "running", "phase": "image-copy"}
            else:
                value = {
                    "state": "downloaded",
                    "outputs": [
                        {
                            "path": "C:/outside/generated-0.png" if self.invalid_download else "generated-0.png",
                            "mimeType": "image/png",
                            "acquisition": "clipboard-image",
                        }
                    ],
                }
                if not self.invalid_download:
                    output_dir_match = re.search(r'"outputDir":"([^"]+)"', self.calls[0][1])
                    assert output_dir_match is not None
                    output_dir = Path(json.loads(f'"{output_dir_match.group(1)}"'))
                    output_dir.mkdir(parents=True, exist_ok=True)
                    (output_dir / "generated-0.png").write_bytes(_png())
        elif phase == "prepare":
            self.prepare_calls += 1
            value = {"state": "failed", "code": "locator_timeout", "subphase": "prepare.menu_control"} if self.prepare_error else {"state": "ready", "tabId": "tab_test"}
            if self.prepare_reentrant and self.prepare_calls == 1:
                value = {"state": "running", "phase": "dismiss-overlay", "continueImmediately": True, "submissionAttempted": False} if self.modern_protocol else {"state": "running", "phase": "overlay_dismissed"}
            if self.prepare_error and self.nested_failure:
                value = {
                    "state": "failed",
                    "code": "browser_prepare_failed",
                    "failure": {
                        "subphase": "prepare.menu_control",
                        "errorName": "TimeoutError",
                        "errorCode": "unclassified",
                    },
                }
        elif phase == "submit":
            self.submit_calls += 1
            if self.ambiguous_submit:
                value = {"state": "running", "phase": "overlay_dismissed"}
            elif self.submit_reentrant and self.submit_calls == 1:
                value = {"state": "running", "phase": "dismiss-overlay", "continueImmediately": True, "submissionAttempted": False} if self.modern_protocol else {"state": "running", "phase": "overlay_dismissed", "submitted": False}
            elif self.submit_reentrant and self.modern_protocol and self.submit_calls == 2:
                value = {"state": "running", "phase": "submit-observation", "submissionAttempted": True}
            else:
                value = {"state": "submitted", "submissionId": "submission_test"}
        elif phase == "poll":
            self.poll_calls += 1
            value = {"state": "running", "phase": "dismiss-overlay", "continueImmediately": True} if self.poll_overlay and self.poll_calls == 1 else {"state": "failed" if self.poll_error else "complete"}
            if self.poll_error_code is not None:
                value["code"] = self.poll_error_code
        elif phase == "diagnose" and self.diagnostic:
            value = {"state": "diagnostic", "api": {"screenshot": True, "locatorEvaluate": True}}
            if self.prepare_error:
                value["prepareFailure"] = {
                    "subphase": "prepare.menu_control",
                    "errorName": "TimeoutError",
                    "errorCode": "unclassified",
                }
            return {
                "content": [
                    {"type": "image", "data": base64.b64encode(_png()).decode("ascii"), "mimeType": "image/png"},
                    {
                        "type": "text",
                        "text": BROWSER_DRIVER_MARKER
                        + json.dumps(
                            {"protocol": BROWSER_DRIVER_PROTOCOL, "phase": phase, "value": value},
                            separators=(",", ":"),
                        ),
                    },
                ]
            }
        else:
            value = {"state": "closed" if phase == "cleanup" else "cancelled"}
        return {
            "content": [
                {
                    "type": "text",
                    "text": BROWSER_DRIVER_MARKER
                    + json.dumps(
                        {"protocol": BROWSER_DRIVER_PROTOCOL, "phase": phase, "value": value},
                        separators=(",", ":"),
                    ),
                }
            ]
        }


def _provider(tmp_path: Path, session: FakeSession) -> BrowserImageProvider:
    mcp = BrowserMcpServerConfig(command=sys.executable, args=(str(Path(__file__).resolve()),), env={})
    config = BrowserImageProviderConfig(
        provider_id=CHATGPT_BROWSER_PROVIDER_ID,
        model_id=CHATGPT_BROWSER_MODEL_ID,
        mcp_config=mcp,
        driver_script_path=DEFAULT_BROWSER_DRIVER_PATH,
        job_root=tmp_path / "jobs",
        journal_root=tmp_path / "journal",
        timeout_seconds=10,
        poll_interval_seconds=0.001,
    )
    return BrowserImageProvider(config, session_factory=lambda _config: session)


@pytest.mark.asyncio
async def test_browser_provider_uses_fixed_phases_and_actual_dimensions(tmp_path: Path) -> None:
    session = FakeSession(download_running=True)
    provider = _provider(tmp_path, session)

    result = await provider.generate(_request())

    assert result.mime_type == "image/png"
    assert (result.width, result.height) == (3, 2)
    assert [phase for phase, _ in session.calls] == [
        "prepare",
        "submit",
        "poll",
        "download",
        "download",
        "cleanup",
    ]
    journal = json.loads((tmp_path / "journal" / "run_browser_01.json").read_text(encoding="utf-8"))
    assert journal["state"] == "succeeded"
    assert "a quiet room" not in (tmp_path / "journal" / "run_browser_01.json").read_text(encoding="utf-8")
    assert not list((tmp_path / "jobs").iterdir())

    replay = await provider.generate(_request())
    assert replay.image_bytes == result.image_bytes
    assert len(session.calls) == 6


@pytest.mark.asyncio
async def test_browser_overlay_reentry_retries_only_same_session_safe_phases(tmp_path: Path) -> None:
    session = FakeSession(prepare_reentrant=True, submit_reentrant=True)
    provider = _provider(tmp_path, session)

    result = await provider.generate(_request(run_id="run_browser_overlay_reentry"))

    assert result.mime_type == "image/png"
    assert session.prepare_calls == 2
    assert session.submit_calls == 2
    assert [phase for phase, _ in session.calls].count("submit") == 2


@pytest.mark.asyncio
async def test_browser_modern_dismiss_and_submit_observation_never_resubmits(tmp_path: Path) -> None:
    session = FakeSession(prepare_reentrant=True, submit_reentrant=True, modern_protocol=True)
    provider = _provider(tmp_path, session)

    result = await provider.generate(_request(run_id="run_browser_modern_observation"))

    assert result.mime_type == "image/png"
    assert session.prepare_calls == 2
    # First submit dismisses the overlay, second observes the already-attempted
    # send; the transport does not issue a third UI submit.
    assert session.submit_calls == 2
    assert [phase for phase, _ in session.calls].count("submit") == 2


@pytest.mark.asyncio
async def test_browser_ambiguous_running_submit_is_never_resent(tmp_path: Path) -> None:
    session = FakeSession(ambiguous_submit=True)
    provider = _provider(tmp_path, session)

    with pytest.raises(BrowserGenerationNeedsAttention):
        await provider.generate(_request(run_id="run_browser_overlay_ambiguous"))
    assert session.submit_calls == 1
    journal = json.loads((tmp_path / "journal" / "run_browser_overlay_ambiguous.json").read_text(encoding="utf-8"))
    assert journal["state"] == "unknown_submission"


@pytest.mark.asyncio
async def test_browser_continue_immediately_overlay_skips_poll_interval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = FakeSession(poll_overlay=True, download_overlay=True)
    provider = _provider(tmp_path, session)
    from generation_studio import browser_image_provider as browser_module

    waits: list[float] = []

    async def record_wait(delay: float) -> None:
        waits.append(delay)

    monkeypatch.setattr(browser_module.asyncio, "sleep", record_wait)
    result = await provider.generate(_request(run_id="run_browser_overlay_wait"))

    assert result.mime_type == "image/png"
    assert waits and all(delay == 0 for delay in waits)


@pytest.mark.asyncio
async def test_browser_submit_response_loss_is_unknown_and_never_resent(tmp_path: Path) -> None:
    session = FakeSession(submit_error=True)
    provider = _provider(tmp_path, session)

    with pytest.raises(BrowserImageGenerationError):
        await provider.generate(_request(run_id="run_browser_loss"))
    journal = json.loads((tmp_path / "journal" / "run_browser_loss.json").read_text(encoding="utf-8"))
    assert journal["state"] == "unknown_submission"
    assert journal["safe_error_code"] == "driver_api_unavailable"
    assert journal["failure_phase"] == "submit_sent"
    assert journal["cause_type"] == "mcp_transport"
    assert [phase for phase, _ in session.calls].count("submit") == 1

    with pytest.raises(BrowserGenerationNeedsAttention):
        await provider.generate(_request(run_id="run_browser_loss"))
    assert [phase for phase, _ in session.calls].count("submit") == 1


@pytest.mark.asyncio
async def test_browser_output_failure_after_submit_is_unknown_and_never_resent(tmp_path: Path) -> None:
    session = FakeSession(invalid_download=True, diagnostic=True)
    provider = _provider(tmp_path, session)

    with pytest.raises(BrowserGenerationNeedsAttention):
        await provider.generate(_request(run_id="run_browser_output_loss"))
    journal = json.loads((tmp_path / "journal" / "run_browser_output_loss.json").read_text(encoding="utf-8"))
    assert journal["state"] == "unknown_submission"
    assert journal["safe_error_code"] == "output_invalid"
    assert journal["failure_phase"] == "downloading"
    assert journal["cause_type"] == "output_validation"
    diagnostic = tmp_path / "journal" / "diagnostics" / "run_browser_output_loss.image"
    assert diagnostic.is_file()
    assert not list((tmp_path / "jobs").glob("**/browser-diagnostic.png"))
    assert [phase for phase, _ in session.calls].count("submit") == 1

    with pytest.raises(BrowserGenerationNeedsAttention):
        await provider.generate(_request(run_id="run_browser_output_loss"))
    assert [phase for phase, _ in session.calls].count("submit") == 1


@pytest.mark.asyncio
async def test_browser_explicit_post_submit_failure_is_fenced_from_resend(tmp_path: Path) -> None:
    session = FakeSession(poll_error=True)
    provider = _provider(tmp_path, session)

    with pytest.raises(BrowserGenerationNeedsAttention):
        await provider.generate(_request(run_id="run_browser_poll_error"))
    journal = json.loads((tmp_path / "journal" / "run_browser_poll_error.json").read_text(encoding="utf-8"))
    assert journal["state"] == "unknown_submission"
    assert journal["external_submission_started"] is True

    with pytest.raises(BrowserGenerationNeedsAttention):
        await provider.generate(_request(run_id="run_browser_poll_error"))
    assert [phase for phase, _ in session.calls].count("submit") == 1


@pytest.mark.asyncio
async def test_browser_driver_code_is_retained_as_safe_error_code(tmp_path: Path) -> None:
    session = FakeSession(poll_error=True, poll_error_code="browser_rate_limited", diagnostic=True)
    provider = _provider(tmp_path, session)

    with pytest.raises(BrowserImageGenerationError):
        await provider.generate(_request(run_id="run_browser_rate_limit"))
    journal = json.loads((tmp_path / "journal" / "run_browser_rate_limit.json").read_text(encoding="utf-8"))
    assert journal["safe_error_code"] == "browser_rate_limited"
    assert journal["failure_phase"] == "polling"
    assert journal["cause_type"] == "driver"


@pytest.mark.asyncio
async def test_downloaded_checkpoint_replays_when_final_success_write_is_lost(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = FakeSession()
    provider = _provider(tmp_path, session)
    from generation_studio import browser_image_provider as browser_module

    original_write = browser_module.BrowserGenerationJournal.write

    def fail_final_write(journal: object, record: dict[str, object]) -> None:
        if record.get("state") == "succeeded":
            raise BrowserImageGenerationError("simulated final journal write loss")
        original_write(journal, record)  # type: ignore[arg-type]

    monkeypatch.setattr(browser_module.BrowserGenerationJournal, "write", fail_final_write)
    result = await provider.generate(_request(run_id="run_browser_final_write_loss"))
    journal_path = tmp_path / "journal" / "run_browser_final_write_loss.json"
    journal = json.loads(journal_path.read_text(encoding="utf-8"))
    assert journal["state"] == "downloaded"
    assert result.width == 3 and result.height == 2

    replay = await provider.generate(_request(run_id="run_browser_final_write_loss"))
    assert replay.image_bytes == result.image_bytes
    assert [phase for phase, _ in session.calls].count("submit") == 1


@pytest.mark.asyncio
async def test_read_only_retry_projection_checks_run_provider_model_and_digest(tmp_path: Path) -> None:
    session = FakeSession()
    provider = _provider(tmp_path, session)
    request = _request(run_id="run_browser_projection")
    await provider.generate(request)
    digest = _canonical_request_digest(request)
    journal = BrowserGenerationJournal(tmp_path / "journal")
    before = (tmp_path / "journal" / "run_browser_projection.json").read_text(encoding="utf-8")

    projection = journal.read_replay_projection(
        request.run_id,
        provider_id=provider.provider_id,
        model_id=provider.model_id,
        request_digest=digest,
    )
    assert projection is not None
    assert projection.image_bytes == _png()
    assert projection.as_dict()["replayable"] is True
    assert "image_bytes" not in projection.as_dict()
    assert (tmp_path / "journal" / "run_browser_projection.json").read_text(encoding="utf-8") == before

    admission = read_browser_generation_retry_status(
        request.run_id,
        provider.provider_id,
        provider.model_id,
        journal_root=tmp_path / "journal",
    )
    assert admission.decision == "replayable"
    assert admission.digest_verified is False
    assert admission.replay_candidate is not None
    assert "image_bytes" not in admission.as_dict()

    verified_admission = read_browser_generation_retry_status(
        request.run_id,
        provider.provider_id,
        provider.model_id,
        digest,
        journal_root=tmp_path / "journal",
    )
    assert verified_admission.decision == "replayable"
    assert verified_admission.digest_verified is True

    with pytest.raises(BrowserImageGenerationError):
        journal.read_replay_projection(
            request.run_id,
            provider_id="gemini_browser",
            model_id="nano-banana-web",
            request_digest=digest,
        )


def test_browser_driver_code_is_fixed_public_js_shape(tmp_path: Path) -> None:
    session = FakeSession()
    provider = _provider(tmp_path, session)
    code = provider._driver_code("submit", {"prompt": "quoted \"prompt\""})
    assert 'nodeRepl.write("STUDIO_BROWSER_IMAGE:"' in code
    assert 'studioBrowserImage["submit"]' in code
    assert '"prompt":"quoted \\"prompt\\""' in code
    assert "cookie" not in code.lower()
    assert "api_key" not in code.lower()


def test_trusted_mcp_loader_rejects_unapproved_environment(tmp_path: Path) -> None:
    launch = tmp_path / "launch.mjs"
    launch.write_text("", encoding="utf-8")
    config = tmp_path / "mcp.json"
    config.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "cua_repl": {
                        "command": sys.executable,
                        "args": [str(launch)],
                        "env": {"UNTRUSTED_SECRET": "should-not-pass"},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(BrowserMcpConfigError):
        load_trusted_cua_config(config_path=config)


def test_browser_output_accepts_drive_absolute_path_inside_worker_root(tmp_path: Path) -> None:
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    image_path = output_dir / "generated.png"
    image_path.write_bytes(_png())
    result = BrowserImageProvider._download_output(
        {
            "state": "downloaded",
            "outputs": [{"path": str(image_path), "mimeType": "image/png", "acquisition": "clipboard-image"}],
        },
        output_dir,
    )
    assert result[1:] == ("image/png", 3, 2)


@pytest.mark.asyncio
async def test_browser_failed_download_preserves_driver_safe_code(tmp_path: Path) -> None:
    session = FakeSession(download_error_code="browser_image_copy_unavailable")
    provider = _provider(tmp_path, session)

    with pytest.raises(BrowserGenerationNeedsAttention):
        await provider.generate(_request(run_id="run_browser_download_error"))
    journal = json.loads((tmp_path / "journal" / "run_browser_download_error.json").read_text(encoding="utf-8"))
    assert journal["safe_error_code"] == "browser_image_copy_unavailable"
    assert journal["failure_phase"] == "downloading"
    assert journal["failure_subphase"] == "download.write_output"
    assert journal["driver_error_name"] == "Error"
    assert journal["driver_error_code"] == "browser_image_copy_unavailable"


@pytest.mark.asyncio
async def test_browser_prepare_failure_captures_diagnostic_when_tab_exists(tmp_path: Path) -> None:
    session = FakeSession(prepare_error=True, diagnostic=True)
    provider = _provider(tmp_path, session)

    with pytest.raises(BrowserImageGenerationError):
        await provider.generate(_request(run_id="run_browser_prepare_failure"))
    journal = json.loads((tmp_path / "journal" / "run_browser_prepare_failure.json").read_text(encoding="utf-8"))
    assert journal["state"] == "failed"
    assert journal["safe_error_code"] == "locator_timeout"
    assert journal["failure_phase"] == "prepare"
    assert journal["diagnostic_available"] is True
    assert (tmp_path / "journal" / "diagnostics" / "run_browser_prepare_failure.image").is_file()


@pytest.mark.asyncio
async def test_browser_nested_prepare_failure_fields_are_retained(tmp_path: Path) -> None:
    session = FakeSession(prepare_error=True, nested_failure=True, diagnostic=True)
    provider = _provider(tmp_path, session)

    with pytest.raises(BrowserImageGenerationError):
        await provider.generate(_request(run_id="run_browser_nested_prepare"))
    journal = json.loads((tmp_path / "journal" / "run_browser_nested_prepare.json").read_text(encoding="utf-8"))
    assert journal["safe_error_code"] == "browser_prepare_failed"
    assert journal["failure_subphase"] == "prepare.menu_control"
    assert journal["driver_error_name"] == "TimeoutError"
    assert journal["driver_error_code"] == "unclassified"
    assert journal["diagnostic_failure_subphase"] == "prepare.menu_control"
    assert journal["diagnostic_error_name"] == "TimeoutError"


@pytest.mark.asyncio
async def test_browser_nested_download_failure_fields_are_retained(tmp_path: Path) -> None:
    session = FakeSession(download_error_code="browser_download_failed", nested_failure=True)
    provider = _provider(tmp_path, session)

    with pytest.raises(BrowserGenerationNeedsAttention):
        await provider.generate(_request(run_id="run_browser_nested_download"))
    journal = json.loads((tmp_path / "journal" / "run_browser_nested_download.json").read_text(encoding="utf-8"))
    assert journal["safe_error_code"] == "browser_download_failed"
    assert journal["failure_subphase"] == "download.output_result"
    assert journal["driver_error_name"] == "Error"
    assert journal["driver_error_code"] == "EPERM"


@pytest.mark.asyncio
async def test_browser_download_accepts_mcp_image_content_with_small_receipt(tmp_path: Path) -> None:
    session = FakeSession(media_download=True)
    provider = _provider(tmp_path, session)

    result = await provider.generate(_request(run_id="run_browser_mcp_media"))
    assert result.mime_type == "image/png"
    assert (result.width, result.height) == (3, 2)
    assert result.image_bytes == _png()


@pytest.mark.asyncio
async def test_browser_download_accepts_page_asset_mcp_image_content(tmp_path: Path) -> None:
    session = FakeSession(media_download=True, media_acquisition="generated-image")
    provider = _provider(tmp_path, session)

    result = await provider.generate(_request(run_id="run_browser_page_asset_media"))
    assert result.mime_type == "image/png"
    assert (result.width, result.height) == (3, 2)
    assert result.image_bytes == _png()


@pytest.mark.asyncio
async def test_browser_download_rejects_mcp_image_checksum_mismatch(tmp_path: Path) -> None:
    session = FakeSession(media_download=True)
    provider = _provider(tmp_path, session)
    original = session.call_tool

    async def mismatched(name: str, arguments: dict[str, str]) -> object:
        raw = await original(name, arguments)
        if "phase:\"download\"" not in arguments["code"]:
            return raw
        for item in raw["content"]:  # type: ignore[index]
            if item.get("type") == "text":
                item["text"] = item["text"].replace(__import__("hashlib").sha256(_png()).hexdigest(), "0" * 64)
        return raw

    session.call_tool = mismatched  # type: ignore[method-assign]
    with pytest.raises(BrowserGenerationNeedsAttention):
        await provider.generate(_request(run_id="run_browser_mcp_media_bad_checksum"))
    journal = json.loads((tmp_path / "journal" / "run_browser_mcp_media_bad_checksum.json").read_text(encoding="utf-8"))
    assert journal["safe_error_code"] == "output_checksum_mismatch"


def _media_receipt() -> tuple[dict[str, object], dict[str, object]]:
    media = _png()
    raw = {"content": [{"type": "image", "data": base64.b64encode(media).decode("ascii"), "mimeType": "image/png"}]}
    receipt = {
        "state": "downloaded",
        "mimeType": "image/png",
        "acquisition": "clipboard-image",
        "width": 3,
        "height": 2,
        "byteLength": len(media),
        "sha256": __import__("hashlib").sha256(media).hexdigest(),
    }
    return raw, receipt


@pytest.mark.parametrize("missing", ("state", "mimeType", "acquisition", "width", "height", "byteLength", "sha256"))
def test_browser_mcp_media_receipt_requires_all_fields(missing: str) -> None:
    raw, receipt = _media_receipt()
    receipt.pop(missing)
    with pytest.raises(BrowserImageGenerationError) as error:
        _download_media_result(raw, receipt)
    assert error.value.safe_error_code in {"output_receipt_invalid", "output_state_invalid", "output_acquisition_invalid"}


@pytest.mark.parametrize(
    ("field", "value"),
    (("state", 1), ("mimeType", True), ("acquisition", 1), ("width", "3"), ("height", False), ("byteLength", "x"), ("sha256", 0)),
)
def test_browser_mcp_media_receipt_rejects_type_tampering(field: str, value: object) -> None:
    raw, receipt = _media_receipt()
    receipt[field] = value
    with pytest.raises(BrowserImageGenerationError) as error:
        _download_media_result(raw, receipt)
    assert error.value.safe_error_code in {"output_receipt_invalid", "output_state_invalid", "output_acquisition_invalid", "output_mime_mismatch"}


@pytest.mark.asyncio
async def test_browser_journal_digest_mismatch_is_needs_attention(tmp_path: Path) -> None:
    session = FakeSession()
    provider = _provider(tmp_path, session)
    request = _request(run_id="run_browser_digest_mismatch")
    journal = BrowserGenerationJournal(tmp_path / "journal")
    journal.write(
        {
            "run_id": request.run_id,
            "provider_id": provider.provider_id,
            "model_id": provider.model_id,
            "request_digest": "0" * 64,
            "state": "failed",
            "external_submission_started": False,
        }
    )
    with pytest.raises(BrowserGenerationNeedsAttention) as error:
        await provider.generate(request)
    assert error.value.safe_error_code == "journal_invalid"
    assert error.value.failure_cause == "journal"
    assert error.value.failure_phase == "created"


def test_mcp_server_config_rejects_non_absolute_command() -> None:
    with pytest.raises(BrowserMcpConfigError):
        BrowserMcpServerConfig(command="node", args=("launch.mjs",), env={})


@pytest.mark.asyncio
async def test_mcp_child_receives_only_own_turn_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, str] = {}

    class Process:
        stdin = None
        stdout = None
        returncode = 1

        def terminate(self) -> None:
            return

        async def wait(self) -> int:
            return self.returncode

    async def factory(*_args: object, **kwargs: object) -> Process:
        captured.update(kwargs["env"] if isinstance(kwargs.get("env"), dict) else {})
        return Process()

    config = BrowserMcpServerConfig(command=sys.executable, args=(str(Path(__file__).resolve()),), env={})
    session = McpStdioSession(
        config,
        process_factory=factory,
        request_meta={"session_id": "ses_worker_meta_01", "turn_id": "turn_worker_meta_01"},
    )
    with pytest.raises(BrowserMcpError):
        await session.start()
    metadata = json.loads(captured["NODE_REPL_REQUEST_META"])
    assert set(metadata) == {"x-codex-turn-metadata"}
    assert json.loads(metadata["x-codex-turn-metadata"]) == {
        "session_id": "ses_worker_meta_01",
        "turn_id": "turn_worker_meta_01",
    }
