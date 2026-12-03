from __future__ import annotations

from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[2]


def read_launcher() -> str:
    return (ROOT / "scripts" / "generation-studio.ps1").read_text(encoding="utf-8")


def fresh_config_block(launcher: str) -> str:
    """Extract only New-Config's fresh-generation object literal."""

    new_config = launcher.index("function New-Config")
    start = launcher.index("    $config = [ordered]@{", new_config)
    end = launcher.index("    Write-JsonAtomic $ConfigPath $config", start)
    return launcher[start:end]


def test_launcher_loads_root_environment_once_for_server_processes() -> None:
    launcher = read_launcher()
    assert "if ($Action -in @('setup', 'start', 'api-start-existing')) { Import-RootEnvironment }" in launcher
    assert launcher.count("{ Import-RootEnvironment }") == 1
    assert "Join-Path $RepoRoot '.env'" in launcher
    assert "Get-ChildEnvironment $Config $true" in launcher
    assert "Get-SanitizedChildEnvironment" in launcher
    for name in ("NOVELAI_PERSISTENT_API_TOKEN", "OPENAI_API_KEY", "GEMINI_API_KEY",
                 "DEEPINFRA_API_KEY", "MINIMAX_H3_V2_API_KEY", "AI_GATEWAY_API_KEY"):
        assert name in launcher
        assert name not in fresh_config_block(launcher)



def test_launcher_keeps_novelai_model_id_and_drops_verified_marker() -> None:
    launcher = read_launcher()
    fresh = fresh_config_block(launcher)
    child_environment = launcher.split("function Get-ChildEnvironment", 1)[1].split(
        "function Get-ProcessIdentity", 1
    )[0]

    assert re.search(r"(?m)^        image_provider_id = 'novelai'\s*$", fresh)
    assert re.search(r"(?m)^        novelai_api_model_id = 'nai-diffusion-5-full'\s*$", fresh)
    assert "GENERATION_STUDIO_NOVELAI_API_MODEL_ID = (Get-NonSecretSetting $Config 'GENERATION_STUDIO_NOVELAI_API_MODEL_ID' 'novelai_api_model_id' 'nai-diffusion-5-full')" in child_environment
    verified_env_name = "GENERATION_STUDIO_NOVELAI_API_" + "MODEL_VERIFIED"
    verified_config_key = "novelai_api_model_" + "verified"
    assert verified_env_name not in child_environment
    assert verified_config_key not in launcher
    assert verified_env_name not in launcher


def test_launcher_exposes_server_owned_local_qwen_defaults() -> None:
    launcher = read_launcher()
    fresh = fresh_config_block(launcher)
    assert re.search(r"(?m)^        llm_default_provider = 'local_openai'\s*$", fresh)
    assert re.search(r"(?m)^        llm_default_model = \$LocalLlmDefaultProfileId\s*$", fresh)
    assert "llm_default_provider = 'deepinfra'" not in fresh
    assert "llm_default_model = 'deepseek-ai/DeepSeek-V4-Flash-0731'" not in fresh
    for marker in (
        "GENERATION_STUDIO_LOCAL_LLM_ENDPOINT",
        "GENERATION_STUDIO_LOCAL_LLM_MODEL_ROOT",
        "GENERATION_STUDIO_LOCAL_LLM_MODEL_PATH",
        "qwen3.8-27b",
        "Qwen3.8-27B-UD-Q4_K_XL.gguf",
        "D:\\AI\\models\\Hot\\llm\\Qwen3.8-27B",
        "b10405-cuda13.3/llama-server.exe",
        "GENERATION_STUDIO_LOCAL_LLM_SERVER",
        "GENERATION_STUDIO_LOCAL_LLM_PORT",
        "GENERATION_STUDIO_LOCAL_LLM_LAZY_START",
        "GENERATION_STUDIO_LOCAL_LLM_IDLE_SECONDS",
    ):
        assert marker in launcher
    assert "127.0.0.1:8091/v1" in launcher
    assert "GENERATION_STUDIO_LLM_MODEL_PATH" not in launcher
    assert "GENERATION_STUDIO_ASSISTANT_LLM_PROVIDER" in launcher
    assert "GENERATION_STUDIO_ASSISTANT_LLM_MODEL" in launcher
    assert "GENERATION_STUDIO_CANVAS_AGENT_PROVIDER" in launcher
    assert "GENERATION_STUDIO_CANVAS_AGENT_MODEL" in launcher


def test_launcher_migrates_only_known_legacy_heretic_paths() -> None:
    launcher = read_launcher()
    assert "function Test-LegacyHereticLocalLlmConfig" in launcher
    assert "function Migrate-LegacyHereticLocalLlmConfig" in launcher
    assert "D:\\AI\\models\\llm\\Qwen3.8-27B-Heretic-Q4_K_M.gguf" in launcher
    assert "D:\\AI\\models\\Hot\\llm\\Qwen3.8-27B-Heretic" in launcher
    # Model roots are server-owned; migration must not enumerate a directory
    # or infer a replacement from whatever file happens to be present.
    migration = launcher.split("function Migrate-LegacyHereticLocalLlmConfig", 1)[1].split("function New-Config", 1)[0]
    assert "Get-ChildItem" not in migration
    assert "local_llm_model_path" in migration


def test_late_worker_children_are_owned_but_external_trees_remain_guarded() -> None:
    launcher = read_launcher()
    stop_component = launcher.split("function Stop-Component", 1)[1].split("function Stop-All", 1)[0]
    assert "($Name -eq 'worker')" in stop_component
    assert "Stop-OwnedProcessTree $rootPid $rootIdentity $Component" in stop_component
    assert "Test-ProcessIdentity" in stop_component
    assert "Get-DescendantProcessIds $RootPid" in launcher
    assert "Get-NetTCPConnection" in launcher
