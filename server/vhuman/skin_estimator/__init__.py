"""Portrait photo -> clean skin colour, surface normals and a hair mask, in one step (plan 2026-12-22).

FLUX.2-klein-base-4B (Apache-2.0) with a LoRA, used as a dense predictor: the photo's latent goes straight in at a fixed
time step, no noise, and the latent of the wanted map comes out (the Marigold V2 formulation, arXiv 2609.08084). The text
encoder runs once, offline, to make one fixed prompt embedding per map.

  python -m server.vhuman.skin_estimator.prompts    fixed prompt embeddings (CPU, once)
  python -m server.vhuman.skin_estimator.train      training (GPU, resumable)
  python -m server.vhuman.skin_estimator.infer      maps for a photo
  python -m server.vhuman.skin_estimator.evaluate   scores against MetaHuman base colour
"""
import os
from pathlib import Path

BASE = Path(os.environ.get('VHUMAN_KLEIN_BASE', '/mnt/nvme01/models/klein2-4b-base'))
MODELS = Path(os.environ.get('VHUMAN_SKIN_ESTIMATOR', '/mnt/nvme01/models/vhuman-skin-estimator'))
PROMPTS = MODELS/'prompts.safetensors'
DATA = Path(os.environ.get('VHUMAN_ESTIMATOR_DATA', '/mnt/nvme01/data/vhuman-mh/estimator_v1'))

# map name -> prompt. albedo: linear base colour of the bare skin, sRGB encoded. normal: camera-space normal * .5 + .5
# (x right, y up, z to the camera). masks: R facial hair, G scalp hair, B skin.
TASKS = dict(
    albedo='Unlit skin color map of this face: evenly flat base color, no shadows, no highlights, no shading, no facial hair.',
    normal='Surface normal map of this face in camera space.',
    masks='Segmentation map of this face: red facial hair and eyebrows, green scalp hair, blue bare skin, black background.')
TASK_NAMES = tuple(TASKS)
