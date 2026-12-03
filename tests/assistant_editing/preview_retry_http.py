"""Composer/CAS 結合回帰専用。loopback・合成 provider・揮発 DB のみで実行する。"""
from __future__ import annotations

import argparse

import uvicorn
from fastapi import Request

from apps.api.main import create_app
from generation_studio.assistant_editing import (
    AssistantEditingService, InMemoryAssistantStore, PromptStoreAssistantPatchGenerator,
)
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.llm import InMemoryPromptStore
from generation_studio.queue import InMemoryRunQueue


def fixture_app():
    scope = ScopeContext(principal_id="prn_retry_fixture", session_id="ses_retry_fixture",
                         workspace_id="wsp_retry_fixture", project_id="prj_retry_fixture", role=MembershipRole.OWNER)
    prompts = InMemoryPromptStore()
    assistant = InMemoryAssistantStore()
    service = AssistantEditingService(assistant, prompt_store=prompts,
        patch_generator=PromptStoreAssistantPatchGenerator(prompts, provider_id="fake", model_id="fake-v1"))
    app = create_app(scope=scope, database_url="", queue=InMemoryRunQueue(), llm_store=prompts,
                     assistant_store=assistant, assistant_editing_service=service)
    counts = {"save": 0, "proposal": 0, "apply": 0}

    @app.middleware("http")
    async def count_requests(request: Request, call_next):
        if request.method == "POST":
            path = request.url.path
            for key, suffix in (("save", "/save"), ("proposal", "/proposals"), ("apply", "/apply")):
                if path.endswith(suffix):
                    counts[key] += 1
        return await call_next(request)

    @app.get("/fixture/stats")
    async def stats():
        return {**counts, "stored_proposals": len(assistant.proposals)}

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8993)
    args = parser.parse_args()
    uvicorn.run(fixture_app(), host="127.0.0.1", port=args.port, access_log=False)
