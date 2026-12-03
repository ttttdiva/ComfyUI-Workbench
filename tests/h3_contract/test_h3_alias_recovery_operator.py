"""公式 alias 回収 CLI の権限と委譲契約。"""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

spec = importlib.util.spec_from_file_location(
    "h3_alias_recovery_operator", Path(__file__).parents[2] / "scripts/video-h3-official-alias-technical-run.py"
)
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


@pytest.mark.asyncio
async def test_recovery_checks_scope_pin_and_run_before_delegating():
    args = SimpleNamespace(workflow_id="version", graph_hash="a" * 64, run_id="run",
                           prompt_id="prompt", recovery_key="recovery-key", expected_sha256="b" * 64)
    scope = SimpleNamespace(can_admin=lambda: True, project_id="project", workspace_id="workspace")
    session = AsyncMock()
    session.__aenter__.return_value = session
    session.scalar.return_value = {"workflow_version_id": "version"}
    def factory():
        return session
    result = SimpleNamespace(status=SimpleNamespace(value="queued"), run_id="run", prompt_id="prompt")
    resume = AsyncMock(return_value=result)
    with patch("generation_studio.h3_official_alias_proof._server_pin", new=AsyncMock(
        return_value=SimpleNamespace(graph_hash=args.graph_hash)
    )), patch("generation_studio.repository.PostgresRunStore.resume_h3_official_alias_output", new=resume):
        assert await cli.recover_output(factory, scope, args) == {
            "status": "queued", "run_id": "run", "prompt_id": "prompt"
        }
        resume.assert_awaited_once_with(scope, "run", "prompt", "recovery-key", "b" * 64)
        resume.reset_mock()
        session.scalar.return_value = {"workflow_version_id": "different"}
        with pytest.raises(ValueError):
            await cli.recover_output(factory, scope, args)
        resume.assert_not_awaited()
        scope.can_admin = lambda: False
        with pytest.raises(ValueError):
            await cli.recover_output(factory, scope, args)
        resume.assert_not_awaited()
