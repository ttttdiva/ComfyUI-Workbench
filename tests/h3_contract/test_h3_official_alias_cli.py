"""公式 alias operator 入口の合成契約。実サービスは使わない。"""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from generation_studio.domain import DomainError, MembershipRole
from generation_studio.models import RenderProfileRecord, VideoProfileRecord

from tests.h3_contract import test_h3_official_alias_profile_codec as fixtures

spec = importlib.util.spec_from_file_location("alias_cli", Path(__file__).parents[2] / "scripts/video-h3-official-alias-technical-run.py")
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


class TestAliasOperator(fixtures.CodecTests):
    def args(self, **changes):
        values = {"workflow_id": self.pin.version_id, "graph_hash": self.pin.graph_hash,
            "model_id": self.kw["model_id"], "run_key": self.kw["idempotency_key"], "seed": 42,
            "prompt_file": Path(self.test_dir) / "prompt.txt", "media_settings": Path(self.test_dir) / "media.json",
            "run_id": "unused", "render_id": "rpf_bridge0001", "video_id": "vpf_bridge0001", "verify_key": "verify-cli-test"}
        values["prompt_file"].write_text("test proof", encoding="utf8")
        values["media_settings"].write_text('{"duration_ms":2333,"fps":24}', encoding="utf8")
        return SimpleNamespace(**(values | changes))

    async def test_enqueue_replay_collision_pin_and_scope(self):
        args = self.args()
        registry = SimpleNamespace(validate=AsyncMock(return_value={"preflight":"ready"}))
        first = await cli.enqueue(self.factory, registry, self.scope, None, args)
        self.assertEqual(first, await cli.enqueue(self.factory, registry, self.scope, None, args))
        args.prompt_file.write_text("different", encoding="utf8")
        with self.assertRaises(ValueError):
            await cli.enqueue(self.factory, registry, self.scope, None, args)
        with self.assertRaises(ValueError):
            await cli.enqueue(self.factory, registry, self.scope, None, self.args(graph_hash="0" * 64))
        with self.assertRaises(ValueError):
            await cli.enqueue(self.factory, registry, self.scope.model_copy(update={"role": MembershipRole.VIEWER}), None, args)
        with self.assertRaises(ValueError):
            await cli.enqueue(self.factory, registry, self.scope.model_copy(update={"project_id": None}), None, args)

    async def test_enqueue_bad_model_media_and_preflight(self):
        registry = SimpleNamespace(validate=AsyncMock(return_value={"preflight":"ready"}))
        with self.assertRaises(ValueError):
            await cli.enqueue(self.factory, registry, self.scope, None, self.args(model_id="wrong"))
        registry.validate.assert_not_awaited()
        args = self.args()
        args.media_settings.write_text('[]', encoding="utf8")
        with self.assertRaises(TypeError):
            await cli.enqueue(self.factory, registry, self.scope, None, args)
        registry.validate.return_value = {"preflight":"blocked"}
        with self.assertRaises(ValueError):
            await cli.enqueue(self.factory, registry, self.scope, None, self.args())

    async def test_verify_bridge_and_rollback(self):
        with self.runtime_patches():
            run = await self.setup_worker()
            args = self.args(run_id=run.run_id)
            with self.assertRaises(ValueError):
                await cli.verify_bridge(self.factory, self.registry, self.scope, self.adapter, self.storage, args)
            await self.worker.run_once()
            original_history = self.adapter.history
            async def history(prompt_id):
                value = await original_history(prompt_id)
                value["outputs"]["14"] = value["outputs"].pop("21")
                value["outputs"]["14"]["videos"][0]["subfolder"] = "codex_validation"
                return value
            self.adapter.history = history
            async def bad_history(prompt_id):
                value = await history(prompt_id)
                value["provider_graph_hash"] = "0" * 64
                return value
            self.adapter.history = bad_history
            native = cli._helper("native_test", "video-native-fl2va-technical-run.py")
            with patch.object(cli, "_helper", return_value=native), self.assertRaises(DomainError):
                await cli.verify_bridge(self.factory, self.registry, self.scope, self.adapter, self.storage, args)
            async def bad_output(prompt_id):
                value = await history(prompt_id)
                value["outputs"]["14"]["videos"][0]["subfolder"] = "outside"
                return value
            self.adapter.history = bad_output
            with self.assertRaises(ValueError):
                await cli.verify_bridge(self.factory, self.registry, self.scope, self.adapter, self.storage, args)
            self.adapter.history = history
            # 実 output guard を通し、fixture の node と保存先を正規形に揃える。
            native = cli._helper("native_test", "video-native-fl2va-technical-run.py")
            with patch.object(cli, "_helper", return_value=native):
                with patch("generation_studio.video.PostgresVideoWorkflowRegistry.resolve_video_selector", new=AsyncMock(side_effect=ValueError("readback"))), self.assertRaises(ValueError):
                    await cli.verify_bridge(self.factory, self.registry, self.scope, self.adapter, self.storage, args)
                async with self.factory() as session:
                    self.assertIsNone(await session.get(RenderProfileRecord, args.render_id))
                    self.assertIsNone(await session.get(VideoProfileRecord, args.video_id))
                result = await cli.verify_bridge(self.factory, self.registry, self.scope, self.adapter, self.storage, args)
                self.assertEqual(result, await cli.verify_bridge(self.factory, self.registry, self.scope, self.adapter, self.storage, args))
                self.assertEqual(result["run_id"], run.run_id)
                old_fetch = self.adapter.fetch_output
                self.adapter.fetch_output = AsyncMock(return_value=b"different synthetic bytes")
                with self.assertRaises(DomainError):
                    await cli.verify_bridge(self.factory, self.registry, self.scope, self.adapter, self.storage, args)
                self.adapter.fetch_output = old_fetch
                registry = SimpleNamespace(validate=AsyncMock(return_value={"preflight":"ready"}))
                with self.assertRaises(ValueError):
                    await cli.enqueue(self.factory, registry, self.scope, self.adapter, self.args(run_key="different-reservation"))
                with self.assertRaises(ValueError):
                    await cli.verify_bridge(self.factory, self.registry, self.scope, self.adapter, self.storage, self.args(run_id=run.run_id, graph_hash="0" * 64))


@pytest.mark.asyncio
async def test_config_rejection_and_engine_dispose(tmp_path):
    from generation_studio import database
    scope = SimpleNamespace(can_admin=lambda: True, project_id="project")
    config = {"cas_root": str(tmp_path), "comfy_host":"127.0.0.1", "comfy_port":8188}
    auth = SimpleNamespace(_server_issued_scope=lambda *a, **k: (config, scope), _database_url=lambda c: "unused")
    native = SimpleNamespace(_comfy_url=lambda c: "http://127.0.0.1:8188")
    engine = SimpleNamespace(dispose=AsyncMock())
    args = SimpleNamespace(config=tmp_path / "config", action="enqueue")
    with patch.object(cli, "_helper", side_effect=[auth, native]), patch.object(database, "create_engine", return_value=engine), patch.object(database, "create_session_factory", side_effect=RuntimeError("secret")), pytest.raises(RuntimeError):
        await cli.from_config(args)
    engine.dispose.assert_awaited_once()
    config["cas_root"] = str(tmp_path / "missing")
    with patch.object(cli, "_helper", side_effect=[auth, native]), patch.object(database, "create_engine") as create:
        with pytest.raises(ValueError):
            await cli.from_config(args)
        create.assert_not_called()

def test_cli_rejects_bad_mode_without_runtime():
    import subprocess
    import sys
    result = subprocess.run([sys.executable, str(Path(cli.__file__)), "enqueue", "--workflow-id", "wfv_test", "--graph-hash", "0" * 64, "--model-id", "x", "--run-key", "x", "--mode", "I2VA", "--prompt-file", "x", "--seed", "1", "--media-settings", "x"], capture_output=True, text=True, check=False, creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
    assert result.returncode == 2
    assert "invalid choice" in result.stderr
