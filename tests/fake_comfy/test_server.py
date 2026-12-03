from __future__ import annotations

import asyncio

import pytest
from aiohttp import ClientSession

from tests.fake_comfy import FakeComfyServer


@pytest.mark.asyncio
async def test_queue_delete_cancels_only_target_prompt() -> None:
    async with FakeComfyServer(delay_seconds=0.2) as fake:
        async with ClientSession() as client:
            first = await (await client.post(fake.url + "/prompt", json={"prompt": {}, "filename": "same.png", "fake_scenario": "delayed", "delay_seconds": 1.0})).json()
            second = await (await client.post(fake.url + "/prompt", json={"prompt": {}, "filename": "same.png", "delay_seconds": 0.2})).json()
            response = await client.delete(fake.url + "/queue", params={"prompt_id": first["prompt_id"]})
            assert response.status == 200
            await asyncio.sleep(0.25)
            first_history = await (await client.get(fake.url + "/history/" + first["prompt_id"])).json()
            second_history = await (await client.get(fake.url + "/history/" + second["prompt_id"])).json()
            assert first_history[first["prompt_id"]]["status"] == "canceled"
            assert second_history[second["prompt_id"]]["status"] == "completed"
            third = await (await client.post(fake.url + "/prompt", json={"prompt": {}, "filename": "same.png"})).json()
            fourth = await (await client.post(fake.url + "/prompt", json={"prompt": {}, "filename": "same.png"})).json()
            await asyncio.sleep(0.25)
            third_history = await (await client.get(fake.url + "/history/" + third["prompt_id"])).json()
            fourth_history = await (await client.get(fake.url + "/history/" + fourth["prompt_id"])).json()
            third_name = third_history[third["prompt_id"]]["outputs"]["1"]["images"][0]["filename"]
            fourth_name = fourth_history[fourth["prompt_id"]]["outputs"]["1"]["images"][0]["filename"]
            third_subfolder = third_history[third["prompt_id"]]["outputs"]["1"]["images"][0]["subfolder"]
            fourth_subfolder = fourth_history[fourth["prompt_id"]]["outputs"]["1"]["images"][0]["subfolder"]
            assert (third_subfolder, third_name) != (fourth_subfolder, fourth_name)


@pytest.mark.asyncio
async def test_interrupt_requires_explicit_global_scenario() -> None:
    async with FakeComfyServer(delay_seconds=0.2) as fake:
        async with ClientSession() as client:
            first = await (await client.post(fake.url + "/prompt", json={"prompt": {}})).json()
            second = await (await client.post(fake.url + "/prompt", json={"prompt": {}})).json()
            refused = await client.post(fake.url + "/interrupt")
            assert refused.status == 400
            changed = await (await client.post(fake.url + "/interrupt", headers={"X-Fake-Scenario": "global_interrupt"})).json()
            assert set(changed["canceled"]) == {first["prompt_id"], second["prompt_id"]}


@pytest.mark.asyncio
async def test_concurrent_duplicate_submit_is_idempotent() -> None:
    async with FakeComfyServer(delay_seconds=0.01) as fake:
        async with ClientSession() as client:
            async def submit() -> dict:
                response = await client.post(fake.url + "/prompt", json={"prompt": {}, "idempotency_key": "parallel-key-001"})
                return await response.json()

            results = await asyncio.gather(*(submit() for _ in range(12)))
            assert len({result["prompt_id"] for result in results}) == 1
            assert sum(1 for result in results if result["fake"]["duplicate"]) == 11
