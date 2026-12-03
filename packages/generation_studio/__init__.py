"""Standalone Generation Studio Foundation.

This package deliberately has no import or runtime dependency on AoiTalk,
ComfyUI history, or the mobile bridge.  ComfyUI is reached only through the
adapter protocol in :mod:`generation_studio.comfy`.
"""

__version__ = "0.1.0"

from .domain import (  # noqa: E402,F401
    AssetMetadata,
    AssetState,
    ExecutionManifest,
    OutputDecision,
    OutputVersion,
    PROVIDER_GENERATION_STATES,
    RunSnapshot,
    RunStatus,
    ScopeContext,
    SourceRef,
    SourceRefType,
    StructuredCommand,
    opaque_id,
)
from .repository import PostgresRunRepository  # noqa: E402,F401
from .h3 import (  # noqa: E402,F401
    H3DurationCapability,
    H3ReferenceLimits,
    H3RuntimeCapabilities,
    H3_LOCAL_COMFY_CAPABILITIES,
    H3_MINIMAX_API_V2_CAPABILITIES,
    h3_runtime_capabilities,
)
from .manga import (  # noqa: E402,F401
    CompiledNovelAIPanelPrompt,
    CompiledNovelAIPrompt,
    MangaGenerationManifest,
    compile_novelai_manga_panel_prompts,
    compile_novelai_manga_prompt,
    validate_manga_manifest,
)
from .manga_compositor import (  # noqa: E402,F401
    MangaCompositionError,
    compose_manga_panels,
)
from .scenario import (  # noqa: E402,F401
    ImageSelectionSnapshot,
    InMemoryScenarioStore,
    ScenarioService,
    ScenarioSnapshot,
    ScenarioStatus,
    SceneRunRequest,
    Situation,
    Story,
    StoryScene,
    apply_prompt_refresh,
    build_scene_manifest_payload,
    build_scene_run_request,
    build_scene_run_requests,
    fit_preset_story,
    normalize_story,
)
from .scenario_postgres import PostgresScenarioService  # noqa: E402,F401
from .variation_program_postgres import (  # noqa: E402,F401
    InMemoryPromptProgramStore,
    PostgresPromptProgramStore,
    PromptProgramStoreUnavailable,
    production_prompt_program_store,
)
from .preset_postgres import (  # noqa: E402,F401
    PostgresPresetStore,
    PresetStoreError,
    PresetStoreUnavailable,
    production_preset_store,
)
from .variation_program_provisioning import (  # noqa: E402,F401
    BuiltinProvisioningError,
    provision_builtin_prompt_programs,
)
from .prompt_fragment_resolution import (  # noqa: E402,F401
    PromptFragmentResolution,
    PromptFragmentResolutionError,
    resolve_prompt_fragments,
)

__all__ = [
    "AssetMetadata",
    "AssetState",
    "ExecutionManifest",
    "OutputDecision",
    "OutputVersion",
    "PROVIDER_GENERATION_STATES",
    "RunSnapshot",
    "RunStatus",
    "ScopeContext",
    "SourceRef",
    "SourceRefType",
    "StructuredCommand",
    "opaque_id",
    "PostgresRunRepository",
    "H3DurationCapability",
    "H3ReferenceLimits",
    "H3RuntimeCapabilities",
    "H3_LOCAL_COMFY_CAPABILITIES",
    "H3_MINIMAX_API_V2_CAPABILITIES",
    "h3_runtime_capabilities",
    "MangaGenerationManifest",
    "CompiledNovelAIPanelPrompt",
    "CompiledNovelAIPrompt",
    "MangaCompositionError",
    "compose_manga_panels",
    "compile_novelai_manga_panel_prompts",
    "compile_novelai_manga_prompt",
    "validate_manga_manifest",
    "Story",
    "StoryScene",
    "Situation",
    "ImageSelectionSnapshot",
    "SceneRunRequest",
    "ScenarioSnapshot",
    "ScenarioStatus",
    "InMemoryScenarioStore",
    "ScenarioService",
    "normalize_story",
    "fit_preset_story",
    "apply_prompt_refresh",
    "build_scene_run_request",
    "build_scene_run_requests",
    "build_scene_manifest_payload",
    "PostgresScenarioService",
    "InMemoryPromptProgramStore",
    "PostgresPromptProgramStore",
    "PromptProgramStoreUnavailable",
    "production_prompt_program_store",
    "PostgresPresetStore",
    "PresetStoreError",
    "PresetStoreUnavailable",
    "production_preset_store",
    "BuiltinProvisioningError",
    "provision_builtin_prompt_programs",
    "PromptFragmentResolution",
    "PromptFragmentResolutionError",
    "resolve_prompt_fragments",
]
