"""公式Qwen-Image-2.1を、秘密情報を渡さないローカル子プロセスで実行する。"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import inspect
import io
import json
import logging
import os
import subprocess
import sys
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from PIL import Image

from .image_provider import (
    IMAGE_OUTPUT_MAX_BYTES,
    ImageGenerationProviderError,
    ImageGenerationProviderRequest,
    ImageGenerationProviderResult,
)

QWEN_IMAGE21_PROVIDER_ID = "qwen_image21_local"
QWEN_IMAGE21_REVISION = "b3179ad355be050328e483a9dfdd9e60cd62adfa"
QWEN_IMAGE21_MODEL_ID = "Qwen-Image-2.1-" + QWEN_IMAGE21_REVISION
QWEN_IMAGE21_DIFFUSERS_REVISION = "80c7ed262aeffbeb43ef13ae04baeb9b84515a69"
QWEN_IMAGE21_ANYANGLE_ADAPTER_REVISION = "e42ac7827e2cad7ce22dc099109ae29681239eba"
QWEN_IMAGE21_ANYANGLE_MODEL_ID = (
    "Qwen-Image-2.1-"
    + QWEN_IMAGE21_REVISION
    + "-AnyAngle-"
    + QWEN_IMAGE21_ANYANGLE_ADAPTER_REVISION
)
QWEN_IMAGE21_ANYANGLE_RECIPE_ID = "qwen_image21_anyangle_v1"
QWEN_IMAGE21_ANYANGLE_PROMPT = "Change the camera angle from <image2> to <image1>."
QWEN_IMAGE21_ANYANGLE_ADAPTER_REPOSITORY = "lilylilith/QI_2.1_AnyAngle"
QWEN_IMAGE21_ANYANGLE_ADAPTER_FILENAME = "QI2.1_AnyAngle.safetensors"
QWEN_IMAGE21_ANYANGLE_ADAPTER_SIZE = 119590312
QWEN_IMAGE21_ANYANGLE_ADAPTER_SHA256 = (
    "e4d7a0d44a45ed62daabd0f2484a1a59046618a4c47e76b1eab5e386a7a35d8a"
)
QWEN_IMAGE21_ANYANGLE_ADAPTER_STRENGTH = 1.0
QWEN_IMAGE21_ANYANGLE_SCALE = 3.0
QWEN_IMAGE21_ANYANGLE_RECEIPT_NAME = "studio-adapter-receipt.json"
_QWEN_PROGRESS_PREFIX = "QWEN_IMAGE21_PROGRESS "
_QWEN_RESULT_PREFIX = b"QWEN_IMAGE21_RESULT "
QwenProgressCallback = Callable[[float], Awaitable[None] | None]
QwenImage21Profile = Literal["base", "anyangle"]
QWEN_IMAGE21_WEIGHTS = {
    "text_encoder/model-00001-of-00004.safetensors": 4998056552,
    "text_encoder/model-00002-of-00004.safetensors": 4915962464,
    "text_encoder/model-00003-of-00004.safetensors": 4915962496,
    "text_encoder/model-00004-of-00004.safetensors": 2704357976,
    "transformer/diffusion_pytorch_model-00001-of-00002.safetensors": 9968332504,
    "transformer/diffusion_pytorch_model-00002-of-00002.safetensors": 4261951904,
    "vae/diffusion_pytorch_model.safetensors": 1350989512,
}
_RUNTIME_ENV = (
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
)
_SHA256_CACHE: dict[tuple[str, int, int], str] = {}
_CHILD_ERROR_CODES = frozenset(
    {
        "cuda_unavailable",
        "cuda_out_of_memory",
        "invalid_input",
        "inference_failed",
        "adapter_load_failed",
    }
)


def file_sha256_cached(path: Path) -> str:
    """Compute SHA-256 with a process-local (path, size, mtime_ns) cache."""

    stat = path.stat()
    key = (str(path.resolve()), int(stat.st_size), int(stat.st_mtime_ns))
    cached = _SHA256_CACHE.get(key)
    if cached is not None:
        return cached
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(8 * 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    value = digest.hexdigest()
    _SHA256_CACHE[key] = value
    return value


@dataclass(frozen=True)
class QwenImage21Config:
    runtime_root: Path
    model_root: Path
    adapter_root: Path = Path(
        "D:/AI/models/Hot/image/Qwen-Image-2.1/adapters/QI_2.1_AnyAngle"
    ) / QWEN_IMAGE21_ANYANGLE_ADAPTER_REVISION
    timeout_seconds: float = 1800
    offload: str = "auto"

    @property
    def python(self) -> Path:
        return (
            self.runtime_root / "venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        )

    @property
    def adapter_file(self) -> Path:
        return self.adapter_root / QWEN_IMAGE21_ANYANGLE_ADAPTER_FILENAME

    @property
    def adapter_receipt_path(self) -> Path:
        return self.adapter_root / QWEN_IMAGE21_ANYANGLE_RECEIPT_NAME

    @classmethod
    def from_env(cls) -> QwenImage21Config:
        repo = Path(__file__).resolve().parents[2]
        return cls(
            runtime_root=Path(
                os.environ.get(
                    "GENERATION_STUDIO_QWEN_IMAGE21_RUNTIME", str(repo / ".runtime/qwen-image21")
                )
            ),
            model_root=Path(
                os.environ.get(
                    "GENERATION_STUDIO_QWEN_IMAGE21_MODEL_ROOT",
                    str(Path("D:/AI/models/Hot/image/Qwen-Image-2.1") / QWEN_IMAGE21_REVISION),
                )
            ),
            adapter_root=Path(
                os.environ.get(
                    "GENERATION_STUDIO_QWEN_IMAGE21_ANYANGLE_ADAPTER_ROOT",
                    str(
                        Path("D:/AI/models/Hot/image/Qwen-Image-2.1/adapters/QI_2.1_AnyAngle")
                        / QWEN_IMAGE21_ANYANGLE_ADAPTER_REVISION
                    ),
                )
            ),
            offload=os.environ.get("GENERATION_STUDIO_QWEN_IMAGE21_OFFLOAD", "auto"),
        )

    def readiness(self) -> str | None:
        """取得・importのreceiptを照合する。GPU生成成功を表す値ではない。"""
        try:
            model = json.loads((self.model_root / "studio-model-receipt.json").read_text("utf-8"))
            if model.get("revision") != QWEN_IMAGE21_REVISION or model.get("verified") is not True:
                return "model_missing"
            recorded = {entry["path"]: entry for entry in model["files"]}
            for name, size in QWEN_IMAGE21_WEIGHTS.items():
                if (
                    recorded[name]["size"] != size
                    or (self.model_root / name).stat().st_size != size
                ):
                    return "model_missing"
            for entry in model["files"]:
                name = entry["path"]
                if Path(name).is_absolute() or ".." in Path(name).parts:
                    return "model_missing"
                if (self.model_root / name).stat().st_size != entry["size"]:
                    return "model_missing"
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            return "model_missing"
        try:
            runtime = json.loads((self.runtime_root / "runtime-receipt.json").read_text("utf-8"))
            if (
                not self.python.is_file()
                or runtime.get("pipeline") != "QwenImage21Pipeline"
                or runtime.get("cuda") is not True
                or runtime.get("diffusers_revision") != QWEN_IMAGE21_DIFFUSERS_REVISION
            ):
                return "connection_failed"
        except (OSError, ValueError, TypeError, AttributeError):
            return "connection_failed"
        if self.offload not in {"auto", "model", "sequential"}:
            return "connection_failed"
        return None

    def anyangle_readiness(self) -> str | None:
        """Base readiness first, then adapter receipt / PEFT support."""

        base_issue = self.readiness()
        if base_issue is not None:
            return base_issue
        adapter_file = self.adapter_file
        receipt_path = self.adapter_receipt_path
        if not adapter_file.is_file() or not receipt_path.is_file():
            return "lora_missing"
        try:
            receipt = json.loads(receipt_path.read_text("utf-8"))
            if (
                receipt.get("repository") != QWEN_IMAGE21_ANYANGLE_ADAPTER_REPOSITORY
                or receipt.get("revision") != QWEN_IMAGE21_ANYANGLE_ADAPTER_REVISION
                or receipt.get("filename") != QWEN_IMAGE21_ANYANGLE_ADAPTER_FILENAME
                or receipt.get("size") != QWEN_IMAGE21_ANYANGLE_ADAPTER_SIZE
                or receipt.get("sha256") != QWEN_IMAGE21_ANYANGLE_ADAPTER_SHA256
                or receipt.get("verified") is not True
            ):
                return "lora_invalid"
            if adapter_file.stat().st_size != QWEN_IMAGE21_ANYANGLE_ADAPTER_SIZE:
                return "lora_invalid"
            if file_sha256_cached(adapter_file) != QWEN_IMAGE21_ANYANGLE_ADAPTER_SHA256:
                return "lora_invalid"
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            return "lora_invalid"
        try:
            runtime = json.loads((self.runtime_root / "runtime-receipt.json").read_text("utf-8"))
            peft = runtime.get("peft")
            if (
                not isinstance(peft, str)
                or not peft.strip()
                or runtime.get("qwen_image_lora_loader_mixin") is not True
                or runtime.get("load_lora_weights") is not True
                or runtime.get("set_adapters") is not True
            ):
                return "lora_invalid"
        except (OSError, ValueError, TypeError, AttributeError):
            return "lora_invalid"
        return None


def qwen_image21_payload(
    request: ImageGenerationProviderRequest,
    *,
    profile: QwenImage21Profile = "base",
) -> dict:
    if profile == "anyangle":
        return _qwen_image21_anyangle_payload(request)
    if profile != "base":
        raise ImageGenerationProviderError("qwen_image21_unsupported_control")
    if len(request.input_images) > 10:
        raise ImageGenerationProviderError("qwen_image21_reference_limit")
    semantics = request.image_semantics
    if (
        semantics.characters
        or semantics.image_to_image is not None
        or semantics.inpaint is not None
        or semantics.vibes
    ):
        raise ImageGenerationProviderError("qwen_image21_unsupported_semantics")
    settings = request.generation_settings
    if set(settings) - {"steps", "scale", "alpha_output", "output_format"}:
        raise ImageGenerationProviderError("qwen_image21_unsupported_control")
    steps = settings.get("steps", 40)
    scale = settings.get("scale", 1.0)
    alpha = settings.get("alpha_output", False)
    width, height = request.width or 1024, request.height or 1024
    if type(steps) is not int or not 1 <= steps <= 80:
        raise ImageGenerationProviderError("qwen_image21_invalid_steps")
    if type(scale) not in (int, float) or not 1.0 <= scale <= 10.0:
        raise ImageGenerationProviderError("qwen_image21_invalid_guidance")
    if type(alpha) is not bool or settings.get("output_format", "png") != "png":
        raise ImageGenerationProviderError("qwen_image21_invalid_output")
    if any(value < 256 or value > 2048 or value % 32 for value in (width, height)):
        raise ImageGenerationProviderError("qwen_image21_invalid_dimensions")
    if request.negative_prompt and scale <= 1:
        raise ImageGenerationProviderError("qwen_image21_negative_requires_guidance")
    if request.aspect_ratio and request.aspect_ratio != f"{width}:{height}":
        a, b = (int(value) for value in request.aspect_ratio.split(":"))
        if a * height != b * width:
            raise ImageGenerationProviderError("qwen_image21_aspect_mismatch")
    return {
        "prompt": request.prompt,
        "negative_prompt": request.negative_prompt,
        "seed": request.seed,
        "width": width,
        "height": height,
        "steps": steps,
        "scale": scale,
        "alpha_output": alpha,
        "images": [
            {"mime": image.mime_type, "base64": base64.b64encode(image.data).decode("ascii")}
            for image in request.input_images
        ],
    }


def _qwen_image21_anyangle_payload(request: ImageGenerationProviderRequest) -> dict:
    if len(request.input_images) != 2:
        raise ImageGenerationProviderError("qwen_image21_reference_limit")
    semantics = request.image_semantics
    if (
        semantics.characters
        or semantics.image_to_image is not None
        or semantics.inpaint is not None
        or semantics.vibes
    ):
        raise ImageGenerationProviderError("qwen_image21_unsupported_semantics")
    settings = request.generation_settings
    if set(settings) - {"steps", "scale", "alpha_output", "output_format"}:
        raise ImageGenerationProviderError("qwen_image21_unsupported_control")
    if request.prompt != QWEN_IMAGE21_ANYANGLE_PROMPT:
        raise ImageGenerationProviderError("qwen_image21_unsupported_control")
    if request.negative_prompt:
        raise ImageGenerationProviderError("qwen_image21_unsupported_control")
    steps = settings.get("steps", 40)
    scale = settings.get("scale", QWEN_IMAGE21_ANYANGLE_SCALE)
    alpha = settings.get("alpha_output", False)
    width, height = request.width or 1024, request.height or 1024
    if type(steps) is not int or not 20 <= steps <= 80:
        raise ImageGenerationProviderError("qwen_image21_invalid_steps")
    if type(scale) not in (int, float) or float(scale) != QWEN_IMAGE21_ANYANGLE_SCALE:
        raise ImageGenerationProviderError("qwen_image21_invalid_guidance")
    if alpha is not False or settings.get("output_format", "png") != "png":
        raise ImageGenerationProviderError("qwen_image21_invalid_output")
    if any(value < 256 or value > 2048 or value % 32 for value in (width, height)):
        raise ImageGenerationProviderError("qwen_image21_invalid_dimensions")
    if request.aspect_ratio and request.aspect_ratio != f"{width}:{height}":
        a, b = (int(value) for value in request.aspect_ratio.split(":"))
        if a * height != b * width:
            raise ImageGenerationProviderError("qwen_image21_aspect_mismatch")
    return {
        "prompt": request.prompt,
        "negative_prompt": "",
        "seed": request.seed,
        "width": width,
        "height": height,
        "steps": steps,
        "scale": float(scale),
        "alpha_output": False,
        "images": [
            {"mime": image.mime_type, "base64": base64.b64encode(image.data).decode("ascii")}
            for image in request.input_images
        ],
    }


async def _terminate_process_tree(process: asyncio.subprocess.Process) -> None:
    """Windows venvのredirector子プロセスも、このRunのPID配下だけ終了する。"""
    if process.returncode is not None:
        return
    if os.name == "nt":
        system_root = os.environ.get("SystemRoot", "C:/Windows")
        try:
            await asyncio.to_thread(
                subprocess.run,
                [
                    str(Path(system_root) / "System32/taskkill.exe"),
                    "/PID",
                    str(process.pid),
                    "/T",
                    "/F",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=False,
                env={"SystemRoot": system_root},
            )
        except (OSError, subprocess.TimeoutExpired):
            pass
    if process.returncode is None:
        process.kill()
    await process.wait()


class QwenImage21Provider:
    provider_id = QWEN_IMAGE21_PROVIDER_ID
    model_id = QWEN_IMAGE21_MODEL_ID

    def __init__(
        self,
        config: QwenImage21Config | None = None,
        *,
        profile: QwenImage21Profile = "base",
    ) -> None:
        if profile not in {"base", "anyangle"}:
            raise ValueError("unknown qwen image21 profile")
        self.profile: QwenImage21Profile = profile
        self.config = config or QwenImage21Config.from_env()
        if profile == "anyangle":
            self.model_id = QWEN_IMAGE21_ANYANGLE_MODEL_ID
        self._process: asyncio.subprocess.Process | None = None
        self._run_id: str | None = None
        self._lock = asyncio.Lock()

    @property
    def status(self) -> bool:
        if self.profile == "anyangle":
            return self.config.anyangle_readiness() is None
        return self.config.readiness() is None

    async def generate(
        self, request: ImageGenerationProviderRequest
    ) -> ImageGenerationProviderResult:
        return await self._generate(request, None)

    async def generate_with_progress(
        self,
        request: ImageGenerationProviderRequest,
        progress_callback: QwenProgressCallback,
    ) -> ImageGenerationProviderResult:
        return await self._generate(request, progress_callback)

    def _child_command(self) -> list[str]:
        driver = Path(__file__).with_name("qwen_image21_driver.py")
        command = [
            str(self.config.python),
            "-I",
            "-u",
            str(driver),
            "--model-root",
            str(self.config.model_root),
            "--offload",
            self.config.offload,
        ]
        if self.profile == "anyangle":
            # Server-owned absolute path stays on the CLI only; never in stdin JSON.
            # --verbatim-prompt も adapter 一式と揃えて付ける（baseには付けない）。
            command.extend(
                [
                    "--adapter-file",
                    str(self.config.adapter_file.resolve()),
                    "--adapter-name",
                    "anyangle",
                    "--adapter-strength",
                    "1.0",
                    "--verbatim-prompt",
                ]
            )
        return command

    async def _generate(
        self,
        request: ImageGenerationProviderRequest,
        progress_callback: QwenProgressCallback | None,
    ) -> ImageGenerationProviderResult:
        payload = qwen_image21_payload(request, profile=self.profile)
        if not self.status:
            raise ImageGenerationProviderError("qwen_image21_runtime_unavailable")
        environment = {name: os.environ[name] for name in _RUNTIME_ENV if name in os.environ}
        environment.update(
            {
                "PYTHONIOENCODING": "utf-8",
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "HF_HUB_DISABLE_TELEMETRY": "1",
                "DO_NOT_TRACK": "1",
                "HF_HOME": str(self.config.runtime_root / "hf-cache"),
            }
        )
        command = self._child_command()
        async with self._lock:
            process = await asyncio.create_subprocess_exec(
                *command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=environment,
            )
            self._process, self._run_id = process, request.run_id
            try:
                assert process.stdin is not None and process.stdout is not None and process.stderr is not None
                process.stdin.write(json.dumps(payload).encode("utf-8"))
                await process.stdin.drain()
                process.stdin.close()
                await process.stdin.wait_closed()

                async def read_progress() -> None:
                    while True:
                        line = await process.stderr.readline()
                        if not line:
                            return
                        text = line.decode("utf-8", errors="replace").strip()
                        if text == "Qwen-Image-2.1: adapter=anyangle strength=1.0":
                            print(text, file=sys.stderr, flush=True)
                            logging.getLogger(__name__).info(text)
                        if not text.startswith(_QWEN_PROGRESS_PREFIX) or progress_callback is None:
                            continue
                        try:
                            value = float(text.removeprefix(_QWEN_PROGRESS_PREFIX))
                        except ValueError:
                            continue
                        if not 0.0 <= value <= 1.0:
                            continue
                        callback_result = progress_callback(value)
                        if inspect.isawaitable(callback_result):
                            await callback_result

                async def read_stdout() -> bytes:
                    chunks: list[bytes] = []
                    total = 0
                    limit = 24 * 1024 * 1024
                    while True:
                        chunk = await process.stdout.read(1024 * 1024)
                        if not chunk:
                            return b"".join(chunks)
                        total += len(chunk)
                        if total > limit:
                            raise ImageGenerationProviderError("qwen_image21_output_too_large")
                        chunks.append(chunk)

                stdout_task = asyncio.create_task(read_stdout())
                stderr_task = asyncio.create_task(read_progress())
                try:
                    await asyncio.wait_for(
                        asyncio.gather(process.wait(), stderr_task),
                        self.config.timeout_seconds,
                    )
                    stdout = await stdout_task
                finally:
                    if not stdout_task.done():
                        stdout_task.cancel()
                        await asyncio.gather(stdout_task, return_exceptions=True)
                    if not stderr_task.done():
                        stderr_task.cancel()
                        await asyncio.gather(stderr_task, return_exceptions=True)
                if stdout.count(_QWEN_RESULT_PREFIX) != 1:
                    raise ImageGenerationProviderError("qwen_image21_output_json_invalid")
                marker_offset = stdout.index(_QWEN_RESULT_PREFIX) + len(_QWEN_RESULT_PREFIX)
                framed = stdout[marker_offset:].splitlines()[0] if stdout[marker_offset:] else b""
                try:
                    result = json.loads(framed)
                except (UnicodeDecodeError, json.JSONDecodeError, TypeError):
                    raise ImageGenerationProviderError("qwen_image21_output_json_invalid") from None
                if process.returncode or result.get("ok") is not True:
                    code = result.get("error")
                    if code not in _CHILD_ERROR_CODES:
                        code = "inference_failed"
                    raise ImageGenerationProviderError("qwen_image21_" + code)
                try:
                    encoded = result["image"]
                    if not isinstance(encoded, str):
                        raise TypeError
                    data = base64.b64decode(encoded, validate=True)
                except (KeyError, TypeError, ValueError):
                    raise ImageGenerationProviderError("qwen_image21_output_base64_invalid") from None
                if not 0 < len(data) <= IMAGE_OUTPUT_MAX_BYTES:
                    raise ImageGenerationProviderError("qwen_image21_output_size_invalid")
                try:
                    with Image.open(io.BytesIO(data)) as image:
                        valid = (
                            image.format == "PNG"
                            and image.size == (payload["width"], payload["height"])
                            and image.mode == ("RGBA" if payload["alpha_output"] else "RGB")
                        )
                        if not valid:
                            raise ImageGenerationProviderError("qwen_image21_output_format_invalid")
                        image.verify()
                except ImageGenerationProviderError:
                    raise
                except (OSError, ValueError):
                    raise ImageGenerationProviderError("qwen_image21_output_decode_invalid") from None
                return ImageGenerationProviderResult(
                    image_bytes=data,
                    mime_type="image/png",
                    width=payload["width"],
                    height=payload["height"],
                    provider_generation_id=request.run_id,
                )
            except TimeoutError:
                raise ImageGenerationProviderError("qwen_image21_timeout") from None
            finally:
                await _terminate_process_tree(process)
                self._process, self._run_id = None, None

    async def cancel(self, generation_id: str | None) -> None:
        if generation_id is None or generation_id != self._run_id:
            return
        if self._process is not None and self._process.returncode is None:
            await _terminate_process_tree(self._process)
