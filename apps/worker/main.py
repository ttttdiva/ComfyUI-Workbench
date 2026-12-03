"""Production worker entrypoint with explicit environment validation."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib
import inspect
import json
import logging
import os
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

# Keep source-tree and installed workers on the same canonical top-level
# namespace.  The checkout stores the package below ``packages/`` while the
# wheel installs it as ``generation_studio``.
_SOURCE_PACKAGE_ROOT = Path(__file__).resolve().parents[2] / "packages"
if (_SOURCE_PACKAGE_ROOT / "generation_studio").is_dir():
    _source_package_root_text = str(_SOURCE_PACKAGE_ROOT)
    if _source_package_root_text in sys.path:
        sys.path.remove(_source_package_root_text)
    sys.path.insert(0, _source_package_root_text)


from generation_studio.body_repair_postgres import PostgresBodyRepairStore
from generation_studio.body_repair_worker import BodyRepairProcessor
from generation_studio.canvas import PostgresCanvasStore
from generation_studio.canvas_agent_tools import CanvasAgentImageToolExecutor
from generation_studio.canvas_media import resolve_canvas_image_source
from generation_studio.codex_cli_provider import CodexCLIProvider
from generation_studio.comfy import HttpComfyAdapter
from generation_studio.core import PostgresCoreStore
from generation_studio.database import create_engine, create_session_factory
from generation_studio.previs_video_runtime import build_previs_video_service
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.generated_output_projection import GeneratedOutputProjectionConfig
from generation_studio.h3 import PostgresH3Store
from generation_studio.image_provider import (
    DEFAULT_IMAGE_DRIVER_PATH,
    DEFAULT_IMAGE_MODEL_ID,
    DEFAULT_IMAGE_PROVIDER_ID,
    ImageProviderRegistry,
    VercelAiGatewayConfig,
    VercelAiGatewayImageProvider,
)
from generation_studio.moss_caption import (
    MOSS_CAPTION_LOOPBACK_BASE_URL,
    MOSS_CAPTION_PROFILE,
    MOSS_CAPTION_PROFILE_REGISTRY,
    MossCaptionProcessor,
    MossCaptionService,
    OpenAICompatibleMossCaptionProvider,
)
from generation_studio.moss_caption_postgres import PostgresMossCaptionStore
from generation_studio.llm import (
    LOCAL_OPENAI_PUBLIC_MODEL_ID,
    LOCAL_OPENAI_PUBLIC_PROVIDER_ID,
    DeepInfraProvider,
    LocalOpenAIProviderRouter,
    PostgresPromptStore,
    ProviderRegistry,
)
from generation_studio.deepinfra_catalog import DeepInfraCatalogCache, DeepInfraCatalogClient
from generation_studio.local_llm_profiles import DEFAULT_LOCAL_LLM_PROFILE_ID
from generation_studio.local_llm_runtime import LocalLLMRuntimeManager
from generation_studio.minimax_h3_v2 import MINIMAX_H3_V2_MODEL_ID, MINIMAX_H3_V2_PROVIDER_ID
from generation_studio.native_image_providers import GeminiImageProvider, OpenAIImageProvider
from generation_studio.image_provider import openai_image_api_enabled
from generation_studio.bfl_image_provider import BflImageProvider
from generation_studio.novelai_image_provider import (
    NOVELAI_DEFAULT_API_MODEL_ID,
    NOVELAI_SUPPORTED_MODEL_IDS,
    NOVELAI_V4_5_MODEL_ID,
    NovelAIImageConfig,
    NovelAIImageProvider,
)
from generation_studio.grok_llm_provider import GrokGatewayProvider
from generation_studio.openai_provider import OpenAIResponsesProvider
from generation_studio.pipeline import PostgresPipelineStore
from generation_studio.pipeline_executor import PipelineExecutor, PostgresWorkflowRegistry
from generation_studio.preset_postgres import PostgresPresetStore
from generation_studio.qwen_image21_provider import QwenImage21Provider
from generation_studio.remote_video import (
    MiniMaxH3V2Provider,
    MiniMaxH3V2ProviderConfig,
    RemoteVideoDownloadPolicy,
    RemoteVideoProviderRegistry,
)
from generation_studio.repository import PostgresRunStore
from generation_studio.scenario import ModelUnavailableError
from generation_studio.sequence_postgres import PostgresSequenceService
from generation_studio.storage import CasStorage
from generation_studio.storyboard_automation_coordinator import StoryboardAutomationCoordinator
from generation_studio.storyboard_automation import StoryboardAutomationUnavailable
from generation_studio.storyboard_materials import (
    draw_storyboard_materials,
    planner_material_selection_payload,
    resolve_pose_revision_for_selection,
)
from generation_studio.video import (
    PostgresVideoStore,
    PostgresVideoWorkflowRegistry,
    VideoPromptGenerator,
)
try:
    from packages.openai_compatible import OpenAICompatibleClient, OpenAICompatibleConfig
except ImportError:  # installed worker package layout
    from openai_compatible import OpenAICompatibleClient, OpenAICompatibleConfig  # type: ignore[no-redef]
from generation_studio.flux3_klein_refine import (
    SubprocessFlux3KleinDetector,
    default_flux3_klein_detector_command,
)
from generation_studio.worker_health_postgres import PostgresWorkerHeartbeatStore

try:
    from .runner import StudioWorker, WorkerConfig
except ImportError:  # python apps/worker/main.py
    from apps.worker.runner import StudioWorker, WorkerConfig


class WorkerConfigurationError(RuntimeError):
    """Missing/unsafe deployment configuration (without echoing secrets)."""


def _build_flux3_klein_detector() -> Any | None:
    """Build the optional CPU detector bridge without downloading weights."""

    portable_root = os.environ.get("GENERATION_STUDIO_COMFY_ROOT") or os.environ.get(
        "COMFYUI_PORTABLE_ROOT"
    )
    if not portable_root:
        return None
    try:
        portable_python, bridge_script = default_flux3_klein_detector_command(portable_root)
    except Exception:
        return None
    model_root = Path(
        os.environ.get(
            "GENERATION_STUDIO_FLUX3_DETECTOR_MODEL_ROOT",
            r"D:\AI\models\Hot\image\ultralytics\bbox",
        )
    )
    model_paths = {
        "face": Path(os.environ.get("GENERATION_STUDIO_FLUX3_FACE_MODEL", str(model_root / "face_yolov8m.pt"))),
        "hand": Path(os.environ.get("GENERATION_STUDIO_FLUX3_HAND_MODEL", str(model_root / "hand_yolov8s.pt"))),
    }
    if any(not path.is_file() for path in model_paths.values()):
        return None
    timeout_seconds = float(os.environ.get("GENERATION_STUDIO_FLUX3_DETECTOR_TIMEOUT_SECONDS", "90"))
    if not 1 <= timeout_seconds <= 300:
        return None
    return SubprocessFlux3KleinDetector(
        command=(portable_python, bridge_script),
        model_by_kind={kind: str(path) for kind, path in model_paths.items()},
        timeout_seconds=timeout_seconds,
    )


def _required(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise WorkerConfigurationError(f"required worker configuration is missing: {name}")
    return value


def _opaque(name: str) -> str:
    value = _required(name)
    if not re.fullmatch(r"[a-z][a-z0-9]{1,31}_[A-Za-z0-9_-]{8,160}", value):
        raise WorkerConfigurationError(f"worker configuration is not an opaque ID: {name}")
    return value


def _worker_id(name: str) -> str:
    """Read a durable worker ID that fits ``worker_heartbeats.worker_id``."""

    value = _required(name)
    if not re.fullmatch(r"wrk_[A-Za-z0-9_-]{8,60}", value):
        raise WorkerConfigurationError(f"worker configuration is not a bounded opaque worker ID: {name}")
    return value


def _build_image_provider_registry() -> tuple[Any, Any]:
    """Construct all worker-owned image backends and an exact-pin registry.

    The selected image model now arrives as an immutable catalog selection on
    each Run.  Keep both built-in providers available in the worker process so
    a retry can resolve its original provider/model instead of consulting a
    mutable deployment default.  The returned second value is the provider
    selected by the legacy environment switch and is retained only for old
    ``StudioWorker(image_provider=...)`` callers.
    """

    try:
        novelai = NovelAIImageProvider.from_env()
        configured_provider_id = os.environ.get("GENERATION_STUDIO_IMAGE_PROVIDER_ID", DEFAULT_IMAGE_PROVIDER_ID).strip().lower() or DEFAULT_IMAGE_PROVIDER_ID
        if configured_provider_id == DEFAULT_IMAGE_PROVIDER_ID:
            vercel = VercelAiGatewayImageProvider.from_env()
        else:
            # ``VercelAiGatewayImageProvider.from_env`` historically reused
            # the global image-provider env var.  That would alias the
            # browser provider ID to the Grok adapter when ChatGPT/Gemini Web
            # is selected.  Keep the compatibility adapter on its canonical
            # pair unless Vercel is explicitly selected.
            timeout_raw = os.environ.get("GENERATION_STUDIO_IMAGE_DRIVER_TIMEOUT_SECONDS", "120")
            vercel = VercelAiGatewayImageProvider(
                VercelAiGatewayConfig(
                    provider_id=DEFAULT_IMAGE_PROVIDER_ID,
                    model_id=os.environ.get("GENERATION_STUDIO_IMAGE_MODEL_ID", DEFAULT_IMAGE_MODEL_ID).strip() or DEFAULT_IMAGE_MODEL_ID,
                    driver_path=os.environ.get("GENERATION_STUDIO_IMAGE_DRIVER_PATH", DEFAULT_IMAGE_DRIVER_PATH).strip() or DEFAULT_IMAGE_DRIVER_PATH,
                    node_executable=os.environ.get("GENERATION_STUDIO_NODE_EXECUTABLE", "node").strip() or "node",
                    timeout_seconds=float(timeout_raw),
                ),
                cwd=os.environ.get("GENERATION_STUDIO_IMAGE_DRIVER_CWD") or None,
            )
        novelai_providers: list[Any] = [novelai]
        # Register the code-owned NovelAI builtin aliases together.  Each
        # adapter reads the same process environment but pins its own
        # canonical/external model pair, allowing queued V4.5/V5 runs to
        # resume after an environment change without model fallback.
        for model_id in sorted(NOVELAI_SUPPORTED_MODEL_IDS):
            if model_id == getattr(novelai, "model_id", None):
                continue
            novelai_providers.append(
                NovelAIImageProvider(
                    NovelAIImageConfig(
                        model_id=model_id,
                        api_model_id=(NOVELAI_DEFAULT_API_MODEL_ID if model_id == NOVELAI_V4_5_MODEL_ID else None),
                    ),
                )
            )
    except (TypeError, ValueError) as exc:
        raise WorkerConfigurationError("image provider configuration is invalid") from exc

    providers = tuple(novelai_providers) + (
        vercel,
        QwenImage21Provider(profile="base"),
        QwenImage21Provider(profile="anyangle"),
    )
    # Browser-operated providers are worker-owned. ChatGPT uses the Workbench
    # Playwright lane while Gemini keeps the trusted CUA/MCP lane. This
    # composition root never resolves browser cookies, bootstrap credentials,
    # or API keys.
    for provider_id, model_id in (
        ("chatgpt_browser", "chatgpt-web-images"),
        ("gemini_browser", "nano-banana-web"),
    ):
        browser_provider = _build_browser_image_provider(provider_id, model_id)
        if browser_provider is not None:
            providers += (browser_provider,)
    # Native cloud image providers are worker-only.  Resolve credentials only
    # while constructing the worker registry and omit an adapter whose key is
    # unavailable, so an immutable cloud Run fails closed instead of falling
    # back to another provider/model pair.
    for provider in (
        OpenAIImageProvider(lambda: os.environ.get("OPENAI_API_KEY", "").strip() if openai_image_api_enabled() else None),
        GeminiImageProvider(lambda: os.environ.get("GEMINI_API_KEY", "").strip()),
        BflImageProvider(lambda: os.environ.get("BFL_API_KEY", "").strip()),
    ):
        if provider.status:
            providers += (provider,)
    try:
        registry = ImageProviderRegistry(providers)
    except (TypeError, ValueError) as exc:
        raise WorkerConfigurationError("image provider registry configuration is invalid") from exc

    selected_id = os.environ.get("GENERATION_STUDIO_IMAGE_PROVIDER_ID", "novelai").strip().lower() or "novelai"
    selected_id = {"chatgpt": "chatgpt_browser", "gemini": "gemini_browser"}.get(selected_id, selected_id)
    selected = next((provider for provider in providers if getattr(provider, "provider_id", None) == selected_id), None)
    if selected is None:
        raise WorkerConfigurationError("image provider selection is invalid")
    return registry, selected


def _build_browser_image_provider(provider_id: str, model_id: str) -> Any | None:
    """Load one browser provider without widening the worker secret boundary.

    The browser transport is optional during rolling deployment.  Keep this
    adapter duck-typed so an installed worker can start while the additive
    ``browser_transport`` package is absent, but once present require the
    provider to expose the exact pair pinned by the catalog.
    """

    module = None
    module_names = (
        ("generation_studio.chatgpt_playwright_transport",)
        if provider_id == "chatgpt_browser"
        else (
            "generation_studio.browser_image_provider",
            "generation_studio.browser_transport",
        )
    )
    for module_name in module_names:
        try:
            module = importlib.import_module(module_name)
            break
        except ModuleNotFoundError:
            continue
    if module is None:
        return None
    provider_cls = getattr(module, "BrowserImageProvider", None)
    if provider_cls is None:
        return None

    candidates: list[Any] = []
    config_cls = next(
        (
            getattr(module, name, None)
            for name in ("BrowserImageProviderConfig", "BrowserImageConfig", "BrowserTransportConfig")
            if isinstance(getattr(module, name, None), type)
        ),
        None,
    )
    config_candidates: list[Any] = []
    if config_cls is not None:
        config_factory = getattr(config_cls, "from_trusted_config", None)
        for kwargs in (
            {"provider_id": provider_id, "model_id": model_id},
            {"provider": provider_id, "model": model_id},
        ):
            try:
                config_candidates.append(
                    config_factory(**kwargs) if callable(config_factory) else config_cls(**kwargs)
                )
            except (TypeError, ValueError, OSError, RuntimeError):
                continue
    if config_candidates:
        for config in config_candidates:
            try:
                candidates.append(provider_cls(config=config))
                break
            except (TypeError, ValueError, OSError, RuntimeError):
                continue
    factory = getattr(provider_cls, "from_env", None)
    if callable(factory):
        for kwargs in (
            {"provider_id": provider_id, "model_id": model_id},
            {"provider": provider_id, "model": model_id},
            {},
        ):
            try:
                candidate = factory(**kwargs)
            except (TypeError, ValueError, OSError, RuntimeError):
                continue
            if inspect.isawaitable(candidate):
                # Worker construction is synchronous; async factories are not
                # safe to run here because they could own a live event loop.
                continue
            candidates.append(candidate)
            if candidate is not None:
                break
    if not candidates:
        for kwargs in (
            {"provider_id": provider_id, "model_id": model_id},
            {"provider": provider_id, "model": model_id},
        ):
            try:
                candidates.append(provider_cls(**kwargs))
                break
            except (TypeError, ValueError, OSError, RuntimeError):
                continue
    candidate = next((item for item in candidates if item is not None), None)
    if candidate is None or not callable(getattr(candidate, "generate", None)) or not callable(getattr(candidate, "cancel", None)):
        return None
    if getattr(candidate, "provider_id", None) != provider_id or getattr(candidate, "model_id", None) != model_id:
        return None
    return candidate


def _build_remote_video_provider_registry() -> tuple[Any | None, Any | None]:
    """Construct the worker-owned MiniMax H3 V2 provider, when configured.

    Remote-video credentials are resolved only inside the worker process.  A
    missing endpoint or key leaves the provider unavailable (runs then fail
    closed at the durable worker boundary) rather than causing a local/remote
    fallback.  The downloader allowlist is server-owned and defaults to the
    configured API origin; deployments using a distinct media CDN must set
    ``GENERATION_STUDIO_MINIMAX_OUTPUT_ALLOWED_HOSTS`` explicitly.
    """

    base_url = (
        os.environ.get("GENERATION_STUDIO_MINIMAX_H3_V2_BASE_URL", "").strip()
        or os.environ.get("GENERATION_STUDIO_MINIMAX_BASE_URL", "").strip()
    )
    if not base_url:
        return None, None

    api_key = os.environ.get("MINIMAX_H3_V2_API_KEY", "").strip()
    if not api_key:
        return None, None

    raw_hosts = os.environ.get("GENERATION_STUDIO_MINIMAX_OUTPUT_ALLOWED_HOSTS", "")
    output_hosts = {item.strip().lower().rstrip(".") for item in raw_hosts.split(",") if item.strip()}
    if not output_hosts:
        try:
            fallback_host = urlsplit(base_url).hostname
        except ValueError as exc:
            raise WorkerConfigurationError("MiniMax H3 V2 provider configuration is invalid") from exc
        if fallback_host:
            output_hosts.add(fallback_host.lower().rstrip("."))

    def bounded_float(name: str, default: str, *, maximum: float) -> float:
        raw = os.environ.get(name, default).strip()
        try:
            value = float(raw)
        except (TypeError, ValueError) as exc:
            raise WorkerConfigurationError("MiniMax H3 V2 provider configuration is invalid") from exc
        if value <= 0 or value > maximum:
            raise WorkerConfigurationError("MiniMax H3 V2 provider configuration is invalid")
        return value

    def bounded_int(name: str, default: int, *, maximum: int) -> int:
        raw = os.environ.get(name, str(default)).strip()
        try:
            value = int(raw)
        except (TypeError, ValueError) as exc:
            raise WorkerConfigurationError("MiniMax H3 V2 provider configuration is invalid") from exc
        if value <= 0 or value > maximum:
            raise WorkerConfigurationError("MiniMax H3 V2 provider configuration is invalid")
        return value

    timeout_seconds = bounded_float(
        "GENERATION_STUDIO_MINIMAX_H3_V2_TIMEOUT_SECONDS",
        "120",
        maximum=600.0,
    )
    max_bytes = bounded_int(
        "GENERATION_STUDIO_MINIMAX_OUTPUT_MAX_BYTES",
        2 * 1024 * 1024 * 1024,
        maximum=2 * 1024 * 1024 * 1024,
    )
    try:
        policy = RemoteVideoDownloadPolicy(
            allowed_hosts=frozenset(output_hosts),
            max_bytes=max_bytes,
            timeout_seconds=timeout_seconds,
        )
        provider = MiniMaxH3V2Provider(
            MiniMaxH3V2ProviderConfig(
                base_url=base_url,
                api_key=api_key,
                provider_id=MINIMAX_H3_V2_PROVIDER_ID,
                model_id=MINIMAX_H3_V2_MODEL_ID,
                download_policy=policy,
                timeout_seconds=timeout_seconds,
            )
        )
        registry = RemoteVideoProviderRegistry(provider)
    except (TypeError, ValueError, OSError) as exc:
        raise WorkerConfigurationError("MiniMax H3 V2 provider configuration is invalid") from exc
    return registry, provider


# A concise alias helps callers/tests that use the provider singular spelling
# while keeping the registry-returning helper explicit in the entrypoint.
_build_remote_video_provider = _build_remote_video_provider_registry


def _worker_max_poll_seconds() -> float:
    """空文字の環境変数は未設定扱いにする。float('') で起動が止まるのを防ぐ。"""

    raw = os.environ.get("GENERATION_STUDIO_WORKER_MAX_POLL_SECONDS", "").strip()
    return float(raw) if raw else 1800.0


def build_storyboard_automation_coordinator(
    *,
    factory: Any,
    scope: ScopeContext,
    run_store: Any,
    core_store: Any,
    prompt_store: Any,
    storage: Any,
    moss_caption_service: Any,
    material_selector: Any = None,
    prompt_compiler: Any = None,
    material_selector_factory: Any = None,
    prompt_compiler_factory: Any = None,
    sequence_service_factory: Any = None,
    adapter: Any = None,
    workflow_registry: Any = None,
    preset_store: Any = None,
    sequence_selection_resolver: Any = None,
    sequence_selection_resolver_async: Any = None,
    run_request_enricher: Any = None,
) -> tuple[StoryboardAutomationCoordinator, Any]:
    """既存Postgres Sequence/Run/CAS/PromptStoreへworker scopeで接続する。"""

    prompt_component_store = None
    try:
        variation_module = importlib.import_module(
            "generation_studio.variation_program_postgres"
        )
        prompt_store_class = getattr(variation_module, "PostgresPromptProgramStore", None)
        if callable(prompt_store_class):
            prompt_component_store = prompt_store_class(factory)
    except (ImportError, TypeError, ValueError, OSError):
        # 旧migration/runtimeでは既存Sequenceの文字列promptを継続し、
        # 未提供のPrompt Component解決を勝手なfallbackへ置き換えない。
        prompt_component_store = None

    create_live_selection_resolver = None
    if preset_store is None:
        try:
            preset_store = PostgresPresetStore(factory)
        except (TypeError, ValueError, OSError):
            preset_store = None

    if (
        adapter is not None
        and callable(getattr(adapter, "capabilities", None))
        and workflow_registry is not None
        and preset_store is not None
        and prompt_component_store is not None
    ):
        try:
            from types import SimpleNamespace

            from apps.api.main import (
                _resolve_image_selection,
                prepare_image_generation_payload,
            )
            from apps.api.sequence_image_bridge import build_sequence_run_enricher
            from generation_studio.workflow import PostgresWorkflowRegistry as ImageWorkflowRegistry
            from generation_studio.storyboard_automation_compiler import (
                StoryboardPromptCompilerError,
                create_storyboard_automation_prompt_compiler,
            )

            api_state_base = SimpleNamespace(
                run_store=run_store,
                body_repair_store=None,
                core_store=core_store,
                llm_store=prompt_store,
                adapter=adapter,
                storage=storage,
                workflow_registry=(
                    ImageWorkflowRegistry(factory)
                    if isinstance(workflow_registry, PostgresWorkflowRegistry)
                    else workflow_registry
                ),
                image_catalog=None,
                preset_store=preset_store,
                variation_program_store=prompt_component_store,
                image_generation_capabilities=(),
                browser_status={},
                companion_sessions=None,
                assistant_editing_service=None,
            )

            def create_live_selection_resolver(target_scope: ScopeContext) -> Any:
                async def resolve_live_selection(selection_id: str) -> Any:
                    # APIと同じ公開default・availabilityの投影を使う。
                    selection, catalog = await _resolve_image_selection(
                        api_state_base, selection_id, {}, scope=target_scope
                    )
                    public = next(
                        (
                            entry
                            for entry in catalog.get("selections", ())
                            if entry.get("image_model_selection_id") == selection_id
                        ),
                        {},
                    )
                    return {
                        **selection,
                        "recommendation": public.get("recommendation"),
                        "base_model_label": public.get("base_model_label"),
                        "recommendation_catalog": catalog,
                    }

                return resolve_live_selection

            async def prepare_sequence_semantic(
                semantic: Any,
                request: Any,
                current_scope: ScopeContext,
            ) -> Mapping[str, Any]:
                return await prepare_image_generation_payload(
                    semantic,
                    api_state_base,
                    current_scope,
                )

            if sequence_selection_resolver_async is None:
                sequence_selection_resolver_async = create_live_selection_resolver(scope)
            run_request_enricher = build_sequence_run_enricher(
                prepare_sequence_semantic
            )

            def build_prompt_compiler_for_scope(target_scope: ScopeContext) -> Any:
                try:
                    from generation_studio.storyboard_automation_runtime import StoryboardScenePromptFormatter

                    return create_storyboard_automation_prompt_compiler(
                        scope=target_scope,
                        scene_prompt_formatter=StoryboardScenePromptFormatter(
                            scope=target_scope, store=prompt_store
                        ),
                        component_revision_store=prompt_component_store,
                        image_selection_resolver=create_live_selection_resolver(target_scope),
                        prompt_profile_settings_provider=getattr(run_store, "get_prompt_profile_rules_enabled", None),
                    )
                except StoryboardPromptCompilerError as exc:
                    compiler_error = exc

                    async def unavailable_prompt_compiler(**_kwargs: Any) -> Any:
                        error = StoryboardAutomationUnavailable(
                            "Storyboard prompt compiler is unavailable"
                        )
                        setattr(error, "code", "worker_prompt_compiler_unavailable")
                        raise error from compiler_error

                    return unavailable_prompt_compiler

            if prompt_compiler_factory is None:
                if prompt_compiler is not None:
                    prompt_compiler_factory = lambda _target_scope: prompt_compiler
                else:
                    prompt_compiler_factory = build_prompt_compiler_for_scope
                    prompt_compiler = build_prompt_compiler_for_scope(scope)
            elif prompt_compiler is None:
                prompt_compiler = prompt_compiler_factory(scope)
        except (ImportError, AttributeError, TypeError, ValueError, OSError):
            # API/worker bridgeの依存が一つでも欠ける場合は下のfail-closed
            # seamを残し、静的selectionでqueueへ進まない。
            sequence_selection_resolver_async = None
            run_request_enricher = None

    def build_material_selector_for_scope(target_scope: ScopeContext) -> Any:
        async def select_materials(
            *,
            sequence_id: str,
            story_id: str,
            operation_idempotency_key: str,
            context: Any = None,
            **kwargs: Any,
        ) -> dict[str, Any]:
            ctx = context if isinstance(context, Mapping) else getattr(context, "__dict__", {})
            source_preset = (
                kwargs.get("source_preset")
                or (ctx.get("source_preset") if isinstance(ctx, Mapping) else None)
                or (ctx.get("source_preset_reference") if isinstance(ctx, Mapping) else None)
            )
            character_pin = (
                kwargs.get("character")
                or kwargs.get("character_pin")
                or (ctx.get("character") if isinstance(ctx, Mapping) else None)
                or (ctx.get("character_reference") if isinstance(ctx, Mapping) else None)
            )
            planner_direction = (
                kwargs.get("planner_direction")
                or (ctx.get("planner_direction") if isinstance(ctx, Mapping) else None)
            )
            digest = hashlib.sha256(
                f"storyboard-material:{target_scope.project_id}:{story_id}:{operation_idempotency_key}".encode()
            ).digest()
            selection_seed = int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)

            if source_preset:
                from generation_studio.storyboard_material_source_preset import (
                    MaterialSourcePresetReference,
                    draw_with_source_preset,
                )

                ref = (
                    source_preset
                    if isinstance(source_preset, MaterialSourcePresetReference)
                    else MaterialSourcePresetReference.model_validate(source_preset)
                )
                selection = await draw_with_source_preset(
                    prompt_component_store,
                    target_scope,
                    source_preset=ref,
                    preset_store=preset_store,
                    character_pin=character_pin,
                    story_id=story_id or sequence_id,
                    selection_seed=selection_seed,
                    planner_direction=planner_direction,
                )
            elif character_pin:
                from generation_studio.storyboard_character_pin import draw_with_character_pin

                pin_kwargs = character_pin.model_dump() if hasattr(character_pin, "model_dump") else dict(character_pin)
                selection = await draw_with_character_pin(
                    prompt_component_store,
                    target_scope,
                    story_id=story_id or sequence_id,
                    selection_seed=selection_seed,
                    planner_direction=planner_direction,
                    **pin_kwargs,
                )
            else:
                selection = await draw_storyboard_materials(
                    prompt_component_store,
                    target_scope,
                    story_id=story_id or sequence_id,
                    selection_seed=selection_seed,
                    planner_direction=planner_direction,
                )

            provenance = selection.model_dump(mode="json")
            if source_preset:
                ref_payload = (
                    source_preset.model_dump(mode="json", exclude_none=True)
                    if hasattr(source_preset, "model_dump")
                    else dict(source_preset)
                )
                provenance["source_preset_reference"] = ref_payload
            if character_pin:
                char_payload = (
                    character_pin.model_dump(mode="json", exclude_none=True)
                    if hasattr(character_pin, "model_dump")
                    else dict(character_pin)
                )
                provenance["character_reference"] = char_payload

            pose_revision = await resolve_pose_revision_for_selection(
                prompt_component_store, target_scope, selection
            )
            return {
                "material_selection": planner_material_selection_payload(
                    selection, pose_revision=pose_revision
                ),
                "material_selection_seed": selection.selection_seed,
                "material_selection_provenance": provenance,
            }

        return select_materials

    if (
        material_selector_factory is None
        and material_selector is None
        and prompt_component_store is not None
        and callable(getattr(prompt_component_store, "list_components", None))
    ):
        material_selector_factory = build_material_selector_for_scope
        material_selector = build_material_selector_for_scope(scope)
    elif material_selector_factory is None and material_selector is not None:
        material_selector_factory = lambda _target_scope: material_selector
    elif material_selector_factory is not None and material_selector is None:
        material_selector = material_selector_factory(scope)

    from generation_studio.storyboard_scenario_runtime import scenario_writer_factory_or_none

    def scenario_writer_factory(target_scope: ScopeContext, planner: Any) -> Any:
        # シナリオ先行 Stage A/B の resume でも API と同じ writer を使う。
        from generation_studio.storyboard_scenario_runtime import build_scenario_writer

        return build_scenario_writer(planner, prompt_component_store, target_scope)
    # API側のlive catalog/workflow/semantic enricherを共有できない場合は
    # 新規Runを生成せず、既存canonical Runのreconcileだけを許可する。
    # 静的builtin catalogを実行resolverとして使うとworkflow pin不一致を
    # 隠してしまうため、ここでfail closedする。
    if run_request_enricher is None:
        def unavailable_enricher(*_args: Any, **_kwargs: Any) -> Mapping[str, Any]:
            error = StoryboardAutomationUnavailable(
                "worker canonical Sequence image enricher is not configured"
            )
            setattr(error, "code", "worker_semantic_enricher_unavailable")
            raise error

        run_request_enricher = unavailable_enricher
    if sequence_selection_resolver is None:
        def unavailable_selection(_selection_id: str) -> Any:
            raise ModelUnavailableError(
                "worker live image selection resolver is not configured",
                selection_id=_selection_id,
                issues=(
                    {
                        "code": "worker_live_selection_unavailable",
                        "message": "worker live image selection resolver is not configured",
                        "action": "Inject the API shared live selection/workflow resolver before starting automation.",
                        "retryable": True,
                    },
                ),
            )

        sequence_selection_resolver = unavailable_selection
    root_sequence_service = PostgresSequenceService(
        factory,
        selection_resolver=sequence_selection_resolver,
        run_request_enricher=run_request_enricher,
        run_store=run_store,
        core_store=core_store,
        prompt_component_store=prompt_component_store,
    )
    if sequence_selection_resolver_async is not None:
        root_sequence_service.selection_resolver_async = sequence_selection_resolver_async

    def build_sequence_service_for_scope(target_scope: ScopeContext) -> Any:
        scoped = (
            root_sequence_service.for_scope(target_scope)
            if hasattr(root_sequence_service, "for_scope")
            else root_sequence_service
        )
        if callable(create_live_selection_resolver):
            resolver = create_live_selection_resolver(target_scope)
            if hasattr(scoped, "async_selection_resolver"):
                scoped.async_selection_resolver = resolver
            if hasattr(scoped, "_service") and hasattr(scoped._service, "async_selection_resolver"):
                scoped._service.async_selection_resolver = resolver
            elif hasattr(scoped, "selection_resolver_async"):
                try:
                    scoped.selection_resolver_async = resolver
                except Exception:
                    pass
        elif sequence_selection_resolver_async is not None:
            if hasattr(scoped, "async_selection_resolver"):
                scoped.async_selection_resolver = sequence_selection_resolver_async
            if hasattr(scoped, "_service") and hasattr(scoped._service, "async_selection_resolver"):
                scoped._service.async_selection_resolver = sequence_selection_resolver_async
        return scoped

    if sequence_service_factory is None:
        sequence_service_factory = build_sequence_service_for_scope
    sequence_service = sequence_service_factory(scope)

    from generation_studio.worker_scope import resolve_storyboard_requester_scope

    async def coordinator_scope_resolver(sequence_id: str) -> ScopeContext:
        return await resolve_storyboard_requester_scope(
            sequence_id,
            worker_scope=scope,
            session_factory=factory,
            sequence_service=sequence_service,
        )

    coordinator = StoryboardAutomationCoordinator(
        scope=scope,
        sequence_service=sequence_service,
        prompt_store=prompt_store,
        run_store=run_store,
        storage=storage,
        moss_caption_service=moss_caption_service,
        material_selector=material_selector,
        prompt_compiler=prompt_compiler,
        material_selector_factory=material_selector_factory,
        prompt_compiler_factory=prompt_compiler_factory,
        sequence_service_factory=sequence_service_factory,
        scope_resolver=coordinator_scope_resolver,
        scenario_writer_factory=scenario_writer_factory_or_none(scenario_writer_factory),
    )
    return coordinator, sequence_service


def build_worker_from_env() -> StudioWorker:
    database_url = _required("GENERATION_STUDIO_DATABASE_URL")
    comfy_url = _required("GENERATION_STUDIO_COMFY_URL")
    cas_root = _required("GENERATION_STUDIO_CAS_ROOT")
    worker_id = _worker_id("GENERATION_STUDIO_WORKER_ID")
    principal_id = _opaque("GENERATION_STUDIO_WORKER_PRINCIPAL_ID")
    session_id = _opaque("GENERATION_STUDIO_WORKER_SESSION_ID")
    workspace_id = _opaque("GENERATION_STUDIO_WORKER_WORKSPACE_ID")
    project_id = _opaque("GENERATION_STUDIO_WORKER_PROJECT_ID")
    allowed_hosts = {item.strip() for item in os.environ.get("GENERATION_STUDIO_COMFY_ALLOWED_HOSTS", "").split(",") if item.strip()}
    engine = create_engine(database_url)
    factory = create_session_factory(engine)
    heartbeat_store = PostgresWorkerHeartbeatStore(factory)
    store = PostgresRunStore(factory)
    cas_storage = CasStorage(cas_root)

    async def _resolve_canvas_source(scope: ScopeContext, binding: Any, *, include_dimensions: bool = False) -> dict[str, Any]:
        """Resolve Canvas branch media through the worker's scoped Run/CAS."""

        return await resolve_canvas_image_source(
            scope,
            binding,
            run_store=store,
            storage=cas_storage,
            include_dimensions=include_dimensions,
        )

    # Canvas is a durable projection over the same Run/OutputVersion substrate;
    # keep one session factory and inject the canonical RunStore for scoped
    # completion reconciliation.  No Canvas-specific queue is constructed.
    canvas_store = PostgresCanvasStore(
        factory,
        run_store=store,
        source_resolver=_resolve_canvas_source,
    )
    core_store = PostgresCoreStore(factory, store)
    # Providers read their own environment values at request time.
    deepinfra_catalog = DeepInfraCatalogCache(
        DeepInfraCatalogClient(
            api_key_resolver=lambda: os.environ.get("DEEPINFRA_API_KEY", "").strip() or None,
        )
    )
    deepinfra = DeepInfraProvider(
        timeout_seconds=float(os.environ.get("GENERATION_STUDIO_DEEPINFRA_TIMEOUT_SECONDS", "120")),
        catalog=deepinfra_catalog,
    )
    local_runtime = None
    local_profile_id = os.environ.get(
        "GENERATION_STUDIO_LOCAL_LLM_PROFILE",
        os.environ.get("GENERATION_STUDIO_LOCAL_LLM_PROFILE_ID", DEFAULT_LOCAL_LLM_PROFILE_ID),
    ).strip() or DEFAULT_LOCAL_LLM_PROFILE_ID
    try:
        # Pass a copied environment so the selected server-owned profile
        # reaches the runtime config without mutating process state.
        runtime_env = dict(os.environ)
        runtime_env.setdefault("GENERATION_STUDIO_LOCAL_LLM_PROFILE", local_profile_id)
        local_runtime = LocalLLMRuntimeManager.from_env(runtime_env)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise WorkerConfigurationError("local LLM runtime configuration is invalid") from exc
    from generation_studio.shared_local_config import SharedLocalConfig
    local_openai = LocalOpenAIProviderRouter(
        runtime_manager=local_runtime,
        shared_config=SharedLocalConfig.from_env(),
        shared_worker=True,
        timeout_seconds=float(os.environ.get("GENERATION_STUDIO_LOCAL_LLM_TIMEOUT_SECONDS", "120")),
    )
    openai = OpenAIResponsesProvider(
        timeout_seconds=float(os.environ.get("GENERATION_STUDIO_OPENAI_TIMEOUT_SECONDS", "120")),
    )
    grok = GrokGatewayProvider(
        timeout_seconds=float(os.environ.get("GENERATION_STUDIO_GROK_TIMEOUT_SECONDS", "120")),
    )
    codex_timeout = float(os.environ.get("GENERATION_STUDIO_CODEX_CLI_TIMEOUT_SECONDS", "120"))
    codex_factory = getattr(CodexCLIProvider, "from_env", None)
    if callable(codex_factory):
        codex_cli = codex_factory(timeout_seconds=codex_timeout)
    else:
        codex_cli = CodexCLIProvider(timeout_seconds=codex_timeout)
    verified_workflows = {item.strip() for item in os.environ.get("GENERATION_STUDIO_VERIFIED_WORKFLOW_IDS", "").split(",") if item.strip()}
    verified_profiles = {item.strip() for item in os.environ.get("GENERATION_STUDIO_VERIFIED_PROFILE_IDS", "").split(",") if item.strip()}
    capabilities_config = None
    raw_capabilities = os.environ.get("GENERATION_STUDIO_LLM_CAPABILITIES_JSON", "").strip()
    if raw_capabilities:
        try:
            parsed_capabilities = json.loads(raw_capabilities)
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            raise WorkerConfigurationError("LLM provider catalog configuration is invalid") from exc
        if not isinstance(parsed_capabilities, (dict, list, tuple)):
            raise WorkerConfigurationError("LLM provider catalog configuration is invalid")
        capabilities_config = parsed_capabilities
    from generation_studio.auth_postgres import PostgresAuthLifecycle
    from generation_studio.consumer_execution import create_consumer_providers

    from generation_studio.muse_native_factory import create_native_muse_provider

    try:
        _, consumer_grok_bot = create_consumer_providers(PostgresAuthLifecycle(factory))
    except Exception:
        from generation_studio.grok_bot_text_provider import GrokBotTextProvider
        consumer_grok_bot = GrokBotTextProvider(None, scope_namespace="")
    native_muse = create_native_muse_provider()
    llm_store = PostgresPromptStore(
        factory,
        providers=ProviderRegistry(
            muse_remote=native_muse,
            grok_bot=consumer_grok_bot,
            deepinfra=deepinfra,
            local_openai=local_openai,
            openai=openai,
            grok=grok,
            codex_cli=codex_cli,
            capabilities_config=capabilities_config,
        ),
        verified_workflow_ids=verified_workflows,
        verified_profile_ids=verified_profiles,
    )
    # H3 assistant jobs share the durable PromptStore/provider assets and the
    # scoped Core registry.  Production workers must never leave this queue
    # family as ``None``: otherwise queued h3_base/h3_reference jobs survive
    # restart but are never claimed or fenced.
    h3_store = PostgresH3Store(
        factory,
        llm_store,
        selector_resolver=core_store.resolve_assistant_selector,
        asset_validator=core_store.validate_assistant_context,
        asset_metadata_resolver=core_store.resolve_h3_binding_metadata,
    )
    adapter = HttpComfyAdapter(comfy_url, allowed_hosts=allowed_hosts)
    workflow_registry = PostgresWorkflowRegistry(factory)
    pipeline_executor = PipelineExecutor(
        adapter,
        cas_storage,
        workflow_registry,
    )
    pipeline_store = PostgresPipelineStore(factory, executor=pipeline_executor)
    pipeline_executor.pipeline_store = pipeline_store
    video_registry = PostgresVideoWorkflowRegistry(
        factory,
        allowed_selector_ids={item.strip() for item in os.environ.get("GENERATION_STUDIO_VERIFIED_VIDEO_SELECTOR_IDS", "").split(",") if item.strip()},
    )
    from generation_studio.h3_turbo_receipt import load_h3_turbo_verifier_from_environment
    h3_turbo_verifier = load_h3_turbo_verifier_from_environment(registry=video_registry, adapter=adapter)
    video_prompt_generator = VideoPromptGenerator(
        llm_store,
        allow_fake=False,
        default_provider_id=os.environ.get("GENERATION_STUDIO_VIDEO_LLM_PROVIDER", LOCAL_OPENAI_PUBLIC_PROVIDER_ID),
        default_model_id=os.environ.get("GENERATION_STUDIO_VIDEO_LLM_MODEL", LOCAL_OPENAI_PUBLIC_MODEL_ID),
    )
    video_store = PostgresVideoStore(
        factory,
        store,
        workflow_registry=video_registry,
        prompt_generator=video_prompt_generator,
        asset_metadata_resolver=getattr(core_store, "resolve_h3_binding_metadata", None),
        h3_turbo_verifier=h3_turbo_verifier,
    )
    # Provider credentials are intentionally read only in this worker process.
    # Provider/model configuration is server-owned environment, never an HTTP
    # request field.  Build both backends once; the immutable manifest selects
    # the exact pair for each queued run.  NovelAI uses its persistent API
    # token from the process environment.
    image_provider_registry, image_provider = _build_image_provider_registry()
    remote_video_provider_registry, remote_video_provider = _build_remote_video_provider_registry()
    scope = ScopeContext(principal_id=principal_id, session_id=session_id, workspace_id=workspace_id, project_id=project_id, role=MembershipRole.WORKER)
    previs_video_service, previs_video_runtime = build_previs_video_service(
        store, cas_storage, Path(__file__).resolve().parents[2], session_factory=factory,
    )
    body_repair_store = PostgresBodyRepairStore(factory)
    configured_sam3d_model = (
        os.environ.get(
            "GENERATION_STUDIO_BODY_REPAIR_SAM3D_MODEL",
            "",
        ).strip()
        or None
    )
    body_repair_processor = BodyRepairProcessor(
        store=body_repair_store,
        run_store=store,
        adapter=adapter,
        storage=cas_storage,
        scope=scope,
        sam3d_model_id=configured_sam3d_model,
    )
    # MOSS captioning shares the worker's managed local runtime.  The client
    # is fixed to the runtime's loopback endpoint and has no credential or
    # browser-configurable transport path.  ``MossCaptionProcessor`` owns the
    # provider lease; no second resident runner is created here.
    moss_caption_client = OpenAICompatibleClient(
        OpenAICompatibleConfig(
            base_url=MOSS_CAPTION_LOOPBACK_BASE_URL,
            allowed_hosts=("127.0.0.1",),
            allow_loopback_http=True,
            timeout_seconds=float(
                os.environ.get("GENERATION_STUDIO_LOCAL_LLM_TIMEOUT_SECONDS", "120")
            ),
            max_attempts=1,
        )
    )
    moss_caption_provider = OpenAICompatibleMossCaptionProvider(
        moss_caption_client,
        MOSS_CAPTION_PROFILE,
        runtime_manager=local_runtime,
    )
    moss_caption_service = MossCaptionService(
        PostgresMossCaptionStore(factory),
        store,
        cas_storage,
        profiles=MOSS_CAPTION_PROFILE_REGISTRY,
        providers={MOSS_CAPTION_PROFILE.profile_id: moss_caption_provider},
        worker_project_id=project_id,
    )
    from generation_studio.reference_tagging import ReferenceImageTaggerService

    reference_tagger_service = ReferenceImageTaggerService(Path(__file__).resolve().parents[2])
    # The existing PromptStore worker owns the tool loop. Each call receives
    # this worker's immutable scope and resolves the pinned source through the
    # existing MOSS CAS resolver before caption or tag inference.
    llm_store.canvas_tool_executor = CanvasAgentImageToolExecutor(
        run_store=store,
        storage=cas_storage,
        moss_caption_service=moss_caption_service,
        reference_tagger_service=reference_tagger_service,
    )
    from apps.api.material_authoring_tools import dispatch_material_create
    from generation_studio.variation_program_postgres import PostgresPromptProgramStore

    material_store = PostgresPromptProgramStore(factory)

    from generation_studio.material_asset_resolution import create_material_asset_resolver

    llm_store.material_store = material_store
    llm_store.material_asset_resolver = create_material_asset_resolver(store, cas_storage)

    async def _dispatch_material(scope: ScopeContext, job_id: str, ordinal: int, arguments: Any) -> Any:
        return await dispatch_material_create(material_store, scope, factory, job_id, ordinal, arguments)

    llm_store.material_tool_executor = _dispatch_material
    moss_caption_processor = MossCaptionProcessor(moss_caption_service)
    # Storyboard automationはAPIのprocess-local serviceを共有せず、workerの
    # 固定scopeから既存Sequence/Run/CAS/PromptStoreへ接続する。Sequence専用
    # DBやqueueは作らず、completion/dueは既存worker tickへ注入する。
    prompt_compiler = next(
        (
            getattr(owner, "storyboard_automation_prompt_compiler", None)
            for owner in (llm_store, core_store)
            if callable(getattr(owner, "storyboard_automation_prompt_compiler", None))
        ),
        None,
    )
    storyboard_automation, _sequence_service = build_storyboard_automation_coordinator(
        factory=factory,
        scope=scope,
        run_store=store,
        core_store=core_store,
        prompt_store=llm_store,
        storage=cas_storage,
        moss_caption_service=moss_caption_service,
        adapter=adapter,
        workflow_registry=workflow_registry,
        preset_store=PostgresPresetStore(factory),
        prompt_compiler=prompt_compiler,
    )
    worker = StudioWorker(
        store,
        adapter,
        pipeline_executor.storage,
        scope,
        WorkerConfig(
            worker_id=worker_id,
            poll_seconds=float(os.environ.get("GENERATION_STUDIO_WORKER_POLL_SECONDS", "0.25")),
            max_poll_seconds=_worker_max_poll_seconds(),
            max_poll_attempts=int(os.environ.get("GENERATION_STUDIO_WORKER_MAX_POLL_ATTEMPTS", "7200")),
            generated_output_projection=GeneratedOutputProjectionConfig.from_env(),
            flux3_klein_detector=_build_flux3_klein_detector(),
        ),
        core_store=core_store,
        llm_store=llm_store,
        h3_store=h3_store,
        pipeline_store=pipeline_store,
        heartbeat_store=heartbeat_store,
        video_store=video_store,
        image_provider=image_provider,
        image_provider_registry=image_provider_registry,
        remote_video_provider=remote_video_provider,
        remote_video_provider_registry=remote_video_provider_registry,
        workflow_registry=workflow_registry,
        h3_turbo_verifier=h3_turbo_verifier,
        body_repair_store=body_repair_store,
        body_repair_processor=body_repair_processor,
        moss_caption_processor=moss_caption_processor,
        canvas_store=canvas_store,
        previs_video_service=previs_video_service,
        previs_video_provider_registry=previs_video_runtime.providers,
        previs_depth_config=previs_video_runtime.depth_config,
        previs_work_root=previs_video_runtime.work_root,
        storyboard_automation_completion_hook=storyboard_automation.on_run_completed,
        storyboard_automation_due_hook=storyboard_automation.dispatch_due,
    )
    # 保存済みRefModはRun作者または接続共有の現行状態をworkerでも照合する。
    from generation_studio.auth_postgres import PostgresAuthLifecycle
    from generation_studio.companion_sessions import CompanionSessionService
    from generation_studio.h3_production_service import ProductionService
    from generation_studio.h3_production_store import PostgresProductionStore
    worker.saved_refmod_service = ProductionService(
        PostgresProductionStore(factory), store, workflow_registry, adapter)
    worker.saved_refmod_connection = CompanionSessionService(
        PostgresAuthLifecycle(factory)).saved_refmod_connection
    worker.h3_production_profiles = worker.saved_refmod_service.profiles
    # Keep the manager attached to the worker so ``main`` can close it even
    # when run_forever exits through cancellation or an unexpected exception.
    worker._shared_local_router = local_openai  # type: ignore[attr-defined]
    worker._local_llm_runtime = local_runtime  # type: ignore[attr-defined]
    worker._remote_video_provider = remote_video_provider  # type: ignore[attr-defined]
    return worker


def _configure_local_runtime_logging() -> None:
    if logging.getLogger().handlers:
        return
    for name in ("generation_studio.local_llm_runtime", "generation_studio.moss_caption", "generation_studio.llm"):
        logger = logging.getLogger(name)
        if not any(getattr(handler, "_studio_local_runtime", False) for handler in logger.handlers):
            handler = logging.StreamHandler(sys.stderr)
            handler._studio_local_runtime = True
            logger.addHandler(handler)
        logger.setLevel(logging.INFO)


async def main(worker: StudioWorker | None = None, *, once: bool = False) -> None:
    _configure_local_runtime_logging()
    configured = worker or build_worker_from_env()
    try:
        if once:
            caption_runner = getattr(configured, "run_moss_caption_once", None)
            if callable(caption_runner):
                result = caption_runner()
                if inspect.isawaitable(result):
                    await result
            await configured.run_once()
        else:
            await configured.run_forever()
    finally:
        router = getattr(configured, "_shared_local_router", None)
        if router is not None:
            await router.close()
        manager = getattr(configured, "_local_llm_runtime", None)
        close = getattr(manager, "aclose", None) or getattr(manager, "close", None)
        if callable(close):
            result = close()
            if asyncio.iscoroutine(result):
                await result
        provider = getattr(configured, "_remote_video_provider", None)
        close_provider = getattr(provider, "aclose", None) or getattr(provider, "close", None)
        if callable(close_provider):
            result = close_provider()
            if asyncio.iscoroutine(result):
                await result


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """workerの標準起動と1回処理起動のCLI引数を解釈する。"""

    parser = argparse.ArgumentParser(description="Generation Studio workerを起動する")
    parser.add_argument(
        "--once",
        action="store_true",
        help="対象scopeのqueueを1回だけ処理して終了する",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    asyncio.run(main(once=_parse_args().once))


__all__ = [
    "WorkerConfigurationError",
    "build_storyboard_automation_coordinator",
    "build_worker_from_env",
    "main",
]
