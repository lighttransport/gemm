"""diffrt: differentiable rendering on LightRT (HIP) + PyTorch, scenes via LightUSD.

Environment (see server/vhuman/ROCM.md): run with the ROCm venv
`tmp/vhuman-rocm-venv/bin/python` and `LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib`.
LightUSD Python is found via `DIFFRT_LIGHTUSD_PY` or the default checkout path.
"""
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SCRATCH = REPO / 'tmp' / 'diffrt'
