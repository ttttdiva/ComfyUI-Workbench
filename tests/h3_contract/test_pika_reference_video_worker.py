"""実workerのmetadata callbackを分離して検証。実GPU/全worker経路ではない。"""
import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
from generation_studio.h3_execution import H3ExecutionError
from generation_studio.pika_h3_flex import validate_pika_reference_video


def callback(probe):
    path=Path(__file__).resolve().parents[2]/'apps/worker/runner.py'
    tree=ast.parse(path.read_text(encoding='utf-8'))
    node=next(n for n in ast.walk(tree) if isinstance(n,ast.AsyncFunctionDef) and n.name=='validate_pika_reference_video')
    module=ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[]))
    ns={'self':SimpleNamespace(_probe_video_with_ffprobe=probe),
        'H3ExecutionError':H3ExecutionError,
        'validate_pika_reference_video_metadata':validate_pika_reference_video}
    exec(compile(module,str(path),'exec'),ns)
    return ns['validate_pika_reference_video']


@pytest.mark.asyncio
@pytest.mark.parametrize('fps,duration,valid',[(24,5000,True),(24,1000,False),(23,5000,False),(24,16000,False)])
async def test_real_callback_calls_metadata_validator_not_itself(fps,duration,valid):
    calls=[]
    async def probe(payload,declared):
        calls.append((payload,declared));return SimpleNamespace(frame_rate=fps,duration_ms=duration)
    validate=callback(probe)
    if valid:await validate(b'video','video/mp4')
    else:
        with pytest.raises(H3ExecutionError):await validate(b'video','video/mp4')
    assert calls==[(b'video',{'mime_type':'video/mp4'})]


@pytest.mark.asyncio
async def test_real_callback_rejects_non_video_before_probe():
    async def probe(*args):raise AssertionError('must not probe non-video')
    with pytest.raises(H3ExecutionError,match='MIME'):
        await callback(probe)(b'image','image/png')
