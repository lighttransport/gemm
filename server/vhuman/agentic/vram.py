"""Peak VRAM sampling (NVML or rocm-smi) per stage, with a budget guard (default 12 GB)."""
import json
import subprocess
import threading
import time

BUDGET_GB = 12.0


def used_gb():
    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        return pynvml.nvmlDeviceGetMemoryInfo(h).used / 2**30
    except Exception:
        pass
    try:
        out = subprocess.run(['rocm-smi', '--showmeminfo', 'vram', '--json'], capture_output=True, text=True,
                             timeout=5).stdout
        card = next(iter(json.loads(out).values()))
        k = next(k for k in card if 'Used' in k)
        return int(card[k]) / 2**30
    except Exception:
        return None


class VramGuard:
    """with VramGuard('stage2') as g: ...; g.peak (GB or None). Raises after exit if peak > budget and strict."""

    def __init__(self, stage, budget_gb=BUDGET_GB, interval=0.5, strict=True, sampler=used_gb):
        self.stage, self.budget, self.interval, self.strict, self.sampler = stage, budget_gb, interval, strict, sampler
        self.peak = None
        self._stop = threading.Event()

    def _sample(self):
        v = self.sampler()
        if v is not None:
            self.peak = v if self.peak is None else max(self.peak, v)

    def _run(self):
        while not self._stop.is_set():
            self._sample()
            time.sleep(self.interval)

    def __enter__(self):
        self._sample()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()
        self._sample()
        if self.strict and self.peak is not None and self.peak > self.budget and exc[0] is None:
            raise RuntimeError(f'{self.stage}: peak VRAM {self.peak:.2f} GB > budget {self.budget} GB')
        return False

    def record(self):
        return {'stage': self.stage, 'peak_vram_gb': None if self.peak is None else round(self.peak, 3),
                'budget_gb': self.budget}


def guarded_worker(command, *, budget_gb=7.2, reserve_gb=0., sampler=used_gb,
                   launch=subprocess.Popen, interval=.05):
    """Run one isolated GPU process. Caller supplies the CPU fallback."""
    if not 0 < budget_gb <= 8 or reserve_gb < 0 or interval <= 0:
        raise ValueError('invalid GPU budget')
    peak = sampler()
    result = dict(peak_vram_gb=peak, budget_gb=budget_gb, accepted=False)
    if peak is None or peak + reserve_gb >= budget_gb:
        return dict(result, reason='telemetry unavailable' if peak is None else 'insufficient headroom')
    worker = launch(command)
    try:
        while True:
            current = sampler()
            if current is None:
                return dict(result, reason='telemetry unavailable')
            result['peak_vram_gb'] = max(current, result['peak_vram_gb'])
            if current > budget_gb:
                return dict(result, reason='budget exceeded')
            code = worker.poll()
            if code is not None:
                return {**result, 'accepted': code == 0, 'exit_code': code}
            time.sleep(interval)
    finally:
        if worker.poll() is None:
            worker.terminate()
            try:
                worker.wait(timeout=2)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()
