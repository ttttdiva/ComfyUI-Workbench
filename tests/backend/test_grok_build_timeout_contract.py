"""The configured Grok <=300s deadline must not be silently capped by Codex's 120s default.
Mock streams/processes only; no prompt, account, network or actual time delay.
"""
import asyncio
import json
from pathlib import Path
import pytest
from packages.generation_studio.grok_build_text_provider import GrokBuildTextProvider
from packages.generation_studio.codex_cli_provider import CodexCLIProvider
from packages.generation_studio.llm import PromptRequest


@pytest.mark.parametrize('configured,requested,expected',[(300,300000,300),(200,300000,200),(300,120000,120),(300,100,0.1),(10,120000,10)])
@pytest.mark.asyncio
async def test_provider_and_both_stream_deadlines_honor_the_bounded_request(monkeypatch, configured, requested, expected):
    provider=GrokBuildTextProvider(timeout_seconds=configured)
    monkeypatch.setattr(provider,'executable',lambda:Path('grok.exe'))
    monkeypatch.setattr(provider,'_prompt',lambda *_:'public synthetic fixture')
    class Process:
        returncode=0
        def __init__(self):
            self.stdout,self.stderr=asyncio.StreamReader(),asyncio.StreamReader()
            response=json.dumps({'positive':'fixture','negative':'','notes':[],'suggestions':[]})
            self.stdout.feed_data((json.dumps({'type':'result','response':response})+'\n').encode())
            self.stdout.feed_eof();self.stderr.feed_eof()
    async def spawn(*args,**kwargs):return Process()
    monkeypatch.setattr(provider,'_spawn',spawn)
    original=asyncio.wait_for;timeouts=[]
    async def wait_for(awaitable,timeout):
        timeouts.append(timeout)
        return await original(awaitable,timeout)
    monkeypatch.setattr(asyncio,'wait_for',wait_for)
    request=PromptRequest(purpose='image_prompt',request='public synthetic',provider_id='grok_build_cli',model_id='grok_build_cli_default',external_egress_approved=True,idempotency_key='fixture-timeout-contract',timeout_ms=requested)
    assert (await provider.generate(request,None)).positive=='fixture'
    assert timeouts == [expected,expected]


@pytest.mark.parametrize('invalid',[0,-1,301,float('inf'),float('-inf'),float('nan')])
def test_grok_contract_remains_finite_at_most_300_seconds(invalid):
    with pytest.raises(ValueError):GrokBuildTextProvider(timeout_seconds=invalid)


def test_codex_provider_120_second_contract_is_unchanged():
    with pytest.raises(ValueError):CodexCLIProvider(timeout_seconds=121)
