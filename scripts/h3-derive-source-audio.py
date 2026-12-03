"""H3用映像に元動画の指定区間の音声を付けた新しい入力を作る。"""
from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
import subprocess
from fractions import Fraction
from pathlib import Path


def run(args):
    return subprocess.run(args, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)).stdout


def probe(path):
    return json.loads(run(['ffprobe', '-v', 'error', '-count_frames', '-show_entries',
        'stream=codec_type,nb_read_frames,r_frame_rate,sample_rate,channels', '-of', 'json', str(path)]))['streams']


def audio_samples(path, start, count):
    # Decode/resample before slicing: the count is in the target 32 kHz clock.
    filt = f'aresample=32000,atrim=start_sample={start}:end_sample={start + count},asetpts=PTS-STARTPTS'
    data = run(['ffmpeg', '-v', 'error', '-nostdin', '-i', str(path), '-map', '0:a:0',
                '-af', filt, '-ac', '2', '-f', 's16le', '-'])
    return len(data) // 4


def create(guide: Path, source: Path, output: Path, start_frame: int):
    if start_frame < 0 or output.exists() or output.resolve() in (guide.resolve(), source.resolve()):
        raise ValueError('開始位置または出力先が不正です')
    video = next(s for s in probe(guide) if s['codec_type'] == 'video')
    frames = int(video['nb_read_frames'])
    fps = Fraction(video['r_frame_rate'])
    if frames <= 0 or fps != 24:
        raise ValueError('ガイドは24fpsの有限映像である必要があります')
    start = start_frame * 32000 // 24
    required = math.ceil(Fraction(frames * 32000, 24))
    if audio_samples(source, start, required) != required:
        raise ValueError('元音声が指定区間に不足しています')
    filt = f'aresample=32000,atrim=start_sample={start}:end_sample={start + required},asetpts=PTS-STARTPTS'
    fd, temporary_name = tempfile.mkstemp(prefix='.h3-audio-', suffix='.mp4', dir=output.parent)
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        run(['ffmpeg', '-v', 'error', '-nostdin', '-y', '-i', str(guide), '-i', str(source),
             '-map', '0:v:0', '-map', '1:a:0', '-map_metadata', '-1', '-c:v', 'copy',
             '-af', filt, '-ac', '2', '-c:a', 'aac', '-b:a', '192k', str(temporary)])
        if audio_samples(temporary, 0, required) < required:
            raise ValueError('生成音声が必要サンプル数に不足しています')
        result = next(s for s in probe(temporary) if s['codec_type'] == 'video')
        if int(result['nb_read_frames']) != frames or Fraction(result['r_frame_rate']) != fps:
            raise ValueError('生成映像のフレーム契約が変化しました')
        os.link(temporary, output)  # 同名出力を上書きしない。
    finally:
        temporary.unlink(missing_ok=True)
    return frames, required


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--guide', required=True, type=Path)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--start-frame', required=True, type=int, help='元動画24fpsタイムラインの開始フレーム')
    args = parser.parse_args()
    frames, samples = create(args.guide, args.source, args.output, args.start_frame)
    print(f'frames={frames}, audio_samples_32000_at_least={samples}')
