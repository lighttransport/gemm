"""Validate rendered PNG frames, encode H.264, and verify every decoded frame."""
from pathlib import Path
import json
import subprocess
import sys

import cv2
import numpy as np


def encode(folder, fps=24, count=96, *, cuts=()):
    frames = folder/'render'
    size = None
    changes = []
    previous = None
    for index in range(1, count+1):
        path = frames/f'{index:04d}.png'
        rgb = cv2.imread(str(path))
        if rgb is None or rgb.std() < 1.:
            raise ValueError(f'Invalid frame {path}')
        if size is None:
            size = rgb.shape
        if rgb.shape != size:
            raise ValueError(f'Unexpected size in {path}')
        if previous is not None and index not in cuts:
            changes.append((index, float(cv2.absdiff(previous, rgb).mean())))
        previous = rgb
    dest = folder/'eyes.mp4'
    if dest.exists():
        raise FileExistsError(dest)
    subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-framerate', str(fps),
                    '-start_number', '1', '-i', str(frames/'%04d.png'), '-frames:v', str(count),
                    '-c:v', 'libx264', '-preset', 'slow', '-crf', '14', '-pix_fmt', 'yuv420p',
                    '-movflags', '+faststart', str(dest)], check=True)
    subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-xerror', '-i', str(dest),
                    '-f', 'null', '-'], check=True)
    stream = cv2.VideoCapture(str(dest))
    decoded = 0
    rate = stream.get(cv2.CAP_PROP_FPS)
    while True:
        ok, image = stream.read()
        if not ok:
            break
        if image.shape != size:
            raise ValueError('Unexpected encoded resolution')
        decoded += 1
    stream.release()
    if decoded != count or abs(rate-fps) > .001:
        raise ValueError(f'Decoded {decoded} at {rate} fps')
    stats = dict(frames=decoded, fps=rate, width=size[1], height=size[0],
                 greatest_mean_abs_change=max(changes, key=lambda x: x[1]), cuts=list(cuts))
    (folder/'video.json').write_text(json.dumps(stats, indent=2))
    return stats


if __name__ == '__main__':
    print(encode(Path(sys.argv[1]), cuts=tuple(map(int, sys.argv[2:]))))
