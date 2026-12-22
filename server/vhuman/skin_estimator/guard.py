"""One GPU job at a time, with a hard memory cap.

On 2026-12-21 two overlapping jobs ran the 16 GB card out of memory and the PC had to reboot. Every estimator run therefore
holds both locks in use on this machine (the Qwen runner's and server/vhuman/gpu.py's), starts only with enough free memory,
and caps its own allocator, so running short raises a Python out-of-memory error instead of overcommitting the device.
"""
import fcntl
import glob
import os
import time
from contextlib import contextmanager
from pathlib import Path

QWEN_LOCK = Path(os.environ.get('QIMG_GPU_LOCK', os.path.expanduser('~/.cache/vhuman/qwen-gpu.lock')))


def vram_mib():
    """(free, total) MiB of the first card above 8 GB, from sysfs (no GPU context needed)."""
    for d in sorted(glob.glob('/sys/class/drm/card*/device')):
        try:
            total, used = (int(open(f'{d}/mem_info_vram_{k}').read()) for k in ('total', 'used'))
        except OSError:
            continue
        if total > 8 << 30:
            return (total-used) >> 20, total >> 20
    raise RuntimeError('no GPU with more than 8 GB found')


@contextmanager
def session(cap_mib, *, headroom_mib=1024, wait_s=7200., log=print):
    """Hold the GPU for this process: wait for the locks and for cap + headroom free MiB, then cap torch's allocator."""
    from .. import gpu
    QWEN_LOCK.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic()+wait_s
    with QWEN_LOCK.open('a+') as lock:
        told = False
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() > deadline:
                    raise gpu.GpuBusy(f'{QWEN_LOCK} stayed locked for {wait_s:g} s') from None
                if not told:
                    log(f'waiting for another GPU job ({QWEN_LOCK})', flush=True); told = True
                time.sleep(2)
        with gpu.device_session(0, timeout=max(deadline-time.monotonic(), 1.), check_memory=False):
            while vram_mib()[0] < cap_mib+headroom_mib:
                if time.monotonic() > deadline:
                    raise gpu.GpuBusy(f'{vram_mib()[0]} MiB free, {cap_mib+headroom_mib} needed')
                time.sleep(5)
            import torch
            torch.cuda.set_per_process_memory_fraction(min(cap_mib/(torch.cuda.mem_get_info()[1]/2**20), 1.))
            log(f'gpu session: {vram_mib()[0]} MiB free, allocator capped at {cap_mib} MiB', flush=True)
            yield
