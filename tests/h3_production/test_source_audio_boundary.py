import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('derive', Path(__file__).parents[2] / 'scripts/h3-derive-source-audio.py')
derive = importlib.util.module_from_spec(spec)
spec.loader.exec_module(derive)
pytestmark = pytest.mark.skipif(not shutil.which('ffmpeg') or not shutil.which('ffprobe'), reason='ffmpeg required')


def ffmpeg(*args):
    subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-y', *map(str, args)], check=True,
                   creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))


def test_rebuild_175_frame_audio_from_full_source(tmp_path):
    guide, source, output = (tmp_path / name for name in ('guide.mp4', 'source.wav', 'output.mp4'))
    ffmpeg('-f', 'lavfi', '-i', 'color=size=32x32:rate=24:duration=7.291667',
           '-frames:v', '175', '-c:v', 'libx264', guide)
    ffmpeg('-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=44100:duration=8', source)
    assert derive.create(guide, source, output, 0) == (175, 233334)
    assert derive.audio_samples(output, 0, 233334) == 233334
    video = next(s for s in derive.probe(output) if s['codec_type'] == 'video')
    assert video['nb_read_frames'] == '175'
    with pytest.raises(ValueError):
        derive.create(guide, source, output, 0)


def test_short_source_is_rejected_without_silence(tmp_path):
    guide, source, output = (tmp_path / name for name in ('guide.mp4', 'source.wav', 'output.mp4'))
    ffmpeg('-f', 'lavfi', '-i', 'color=size=32x32:rate=24:duration=1', '-c:v', 'libx264', guide)
    ffmpeg('-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=44100:duration=0.95', source)
    with pytest.raises(ValueError, match='不足'):
        derive.create(guide, source, output, 0)
    assert not output.exists()
