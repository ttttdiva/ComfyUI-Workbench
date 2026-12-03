from __future__ import annotations

from generation_studio.llm import PromptAssetLoader
from generation_studio.tag_dictionary import InMemoryTagDictionaryStore, builtin_entries
from generation_studio.domain import MembershipRole, ScopeContext


def test_nsfw_system_instructions_keep_the_general_versions() -> None:
    loader = PromptAssetLoader()
    general = loader.load("image", purpose="image_prompt", system_version=1)
    nsfw = loader.load("image", purpose="image_prompt", system_version=2)
    assert "safe" in general.system_instruction.lower()
    assert "missionary" in nsfw.system_instruction.lower()
    assert "source#" in nsfw.system_instruction
    assert nsfw.system_instruction_version == 2
    assert loader.load("video", purpose="video_prompt", system_version=2).system_instruction_version == 2
    assert loader.load("improve", purpose="improve_prompt", system_version=2).system_instruction_version == 2
    assert "adult" in loader.load("video", purpose="h3_base", system_version=2).system_instruction.lower()


def test_explicit_tags_are_suggestable() -> None:
    names = {entry.name for entry in builtin_entries()}
    assert "missionary" in names
    assert "grabbing_anothers_ass" not in names
    store = InMemoryTagDictionaryStore()
    scope = ScopeContext(
        principal_id="prn_nsfw_tags01",
        session_id="ses_nsfw_tags01",
        workspace_id="wsp_nsfw_tags01",
        project_id="prj_nsfw_tags01",
        role=MembershipRole.OWNER,
    )
    import asyncio
    hits = asyncio.run(store.suggest(scope, "正常位"))
    assert hits and hits[0].name == "missionary"
