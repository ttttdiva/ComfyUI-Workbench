from __future__ import annotations

import asyncio
import base64
import json
import traceback

import pytest

from generation_studio.image_provider import (
    ImageGenerationProviderError,
    ImageGenerationProviderRequest,
    VercelAiGatewayConfig,
    VercelAiGatewayImageProvider,
)


class _FakeProcess:
    returncode = 0

    def __init__(self, stdout: bytes) -> None:
        self.stdout = stdout
        self.payload: bytes | None = None

    async def communicate(self, payload: bytes | None = None) -> tuple[bytes, bytes]:
        self.payload = payload
        return self.stdout, b""

    def kill(self) -> None:
        self.returncode = -9


@pytest.mark.asyncio
async def test_node_driver_gets_runtime_allowlist_and_only_gateway_secret(monkeypatch, caplog) -> None:
    gateway_key = "gateway-key-for-child-7d7b"
    sentinel = "worker-secret-must-not-cross-boundary-5a8f"
    monkeypatch.setenv("AI_GATEWAY_API_KEY", gateway_key)
    for name in (
        "DEEPINFRA_API_KEY",
        "GENERATION_STUDIO_DATABASE_URL",
        "DATABASE_URL",
        "PGPASSWORD",
        "GENERATION_STUDIO_TOKEN_PEPPER",
        "TOKEN_PEPPER",
        "GENERATION_STUDIO_BOOTSTRAP_TOKEN",
        "BOOTSTRAP_TOKEN",
        "GENERATION_STUDIO_WORKER_ID",
        "GENERATION_STUDIO_SESSION_ID",
        "WORKER_ID",
        "OPENAI_API_KEY",
        "AWS_SECRET_ACCESS_KEY",
        "NODE_OPTIONS",
        "NODE_PATH",
    ):
        monkeypatch.setenv(name, sentinel)

    runtime_values = {
        "PATH": "runtime-path",
        "PATHEXT": ".COM;.EXE",
        "SystemRoot": "C:\\Windows",
        "WINDIR": "C:\\Windows",
        "TEMP": "C:\\Temp",
        "TMP": "C:\\Temp",
        "NODE_EXTRA_CA_CERTS": "C:\\certs\\gateway.pem",
        "SSL_CERT_FILE": "C:\\certs\\ca.pem",
        "SSL_CERT_DIR": "C:\\certs",
        "HTTP_PROXY": "http://proxy.invalid:8080",
        "HTTPS_PROXY": "https://proxy.invalid:8443",
        "ALL_PROXY": "https://proxy.invalid:8443",
        "NO_PROXY": "localhost,127.0.0.1",
    }
    for name, value in runtime_values.items():
        monkeypatch.setenv(name, value)

    response = {
        "ok": True,
        "image": {"base64": base64.b64encode(b"safe-image").decode("ascii"), "mime": "image/png"},
    }
    captured: dict[str, object] = {}
    process = _FakeProcess(json.dumps(response).encode("utf-8"))

    async def fake_create_subprocess_exec(*args, **kwargs):  # type: ignore[no-untyped-def]
        captured["args"] = args
        captured["kwargs"] = kwargs
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
    provider = VercelAiGatewayImageProvider(VercelAiGatewayConfig(driver_path="driver"))
    result = await provider.generate(ImageGenerationProviderRequest(prompt="safe image"))

    child_env = captured["kwargs"]["env"]  # type: ignore[index]
    assert child_env["AI_GATEWAY_API_KEY"] == gateway_key
    for name in ("PATH", "PATHEXT", "SystemRoot", "WINDIR", "TEMP", "TMP"):
        assert child_env[name] == runtime_values[name]
    for name in (
        "NODE_EXTRA_CA_CERTS",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
    ):
        assert name not in child_env
    for name in (
        "DEEPINFRA_API_KEY",
        "GENERATION_STUDIO_DATABASE_URL",
        "DATABASE_URL",
        "PGPASSWORD",
        "GENERATION_STUDIO_TOKEN_PEPPER",
        "TOKEN_PEPPER",
        "GENERATION_STUDIO_BOOTSTRAP_TOKEN",
        "BOOTSTRAP_TOKEN",
        "GENERATION_STUDIO_WORKER_ID",
        "GENERATION_STUDIO_SESSION_ID",
        "WORKER_ID",
        "OPENAI_API_KEY",
        "AWS_SECRET_ACCESS_KEY",
        "NODE_OPTIONS",
        "NODE_PATH",
        "NODE_EXTRA_CA_CERTS",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
    ):
        assert name not in child_env
    assert sentinel not in repr(child_env)
    assert sentinel not in caplog.text
    assert result.image_bytes == b"safe-image"


@pytest.mark.asyncio
async def test_driver_launch_failure_and_malformed_output_do_not_expose_secret(monkeypatch, caplog) -> None:
    sentinel = "driver-error-secret-9f13"
    monkeypatch.setenv("AI_GATEWAY_API_KEY", sentinel)
    provider = VercelAiGatewayImageProvider(VercelAiGatewayConfig(driver_path="driver"))
    request = ImageGenerationProviderRequest(prompt="redaction check")

    async def failing_create_subprocess_exec(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise OSError(f"spawn failed with {sentinel}")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", failing_create_subprocess_exec)
    with pytest.raises(ImageGenerationProviderError) as raised:
        await provider.generate(request)
    launch_traceback = "".join(traceback.format_exception(raised.value))
    assert str(raised.value) == "image provider driver unavailable"
    assert raised.value.__cause__ is None
    assert sentinel not in launch_traceback
    assert sentinel not in caplog.text

    process = _FakeProcess(sentinel.encode("utf-8"))

    async def malformed_create_subprocess_exec(*args, **kwargs):  # type: ignore[no-untyped-def]
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", malformed_create_subprocess_exec)
    with pytest.raises(ImageGenerationProviderError) as malformed:
        await provider.generate(request)
    malformed_traceback = "".join(traceback.format_exception(malformed.value))
    assert str(malformed.value) == "image provider returned invalid output"
    assert malformed.value.__cause__ is None
    assert sentinel not in malformed_traceback
    assert sentinel not in caplog.text
