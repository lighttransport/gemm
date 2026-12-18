# MARCUS-Avatar baseline (ROCm)

[MARCUS-Avatar](https://github.com/lighttransport/MARCUS-Avatar) (ECCV 2026; submodule at
`third_party/MARCUS-Avatar`, unmodified) reconstructs a HiFi3D++ head and 1024² UV PBR maps
from one portrait:

1. Deep3D-style 3DMM regression.
2. UV unwrap of the visible texels.
3. Five LongCat-Image-Edit LoRA passes: inpaint, delight, albedo, rsd, normal.
4. A joint IntrinsiX "align" pass.

This folder runs it on the RX 9070 XT and scores it with the same appearance bench as
the vhuman `gmr2` and `uika-flame` heads. Nothing under `server/vhuman` is modified.

## Setup

```bash
sh server/marcus/setup_marcus.sh                 # venv tmp/marcus-rocm-venv + weights
sh server/marcus/setup_marcus.sh --verify-only
```

The weights go to `/mnt/nvme01/models/MARCUS-Avatar`:

- `ckpts/`, `assets/topo/`, about 3 GB;
- `LongCat-Image-Edit/`, 29 GB.

JoyCaption is not used, because the prompts are fixed as in upstream `pipeline.py`.

Deviations from upstream, all made in our driver only:

- **diffusers 0.37.1, not the pinned 0.35.2.** 0.35.2 has no `LongCatImageEditPipeline`, and
  upstream's `pipeline.py`, `batch_infer.py` and `app.py` all import that class from
  `diffusers`. transformers stays at 4.57.1, and huggingface_hub is held below 1.0.
- **Offload.** The Qwen2.5-VL text encoder (16.6 GB) and the DiT (12.5 GB) each exceed the
  card's VRAM. The default `--offload group` streams the DiT one block at a time (block-level
  group offloading) and offloads the text encoder and VAE leaf by leaf. `sequential` is the
  fallback.
- **nvdiffrast is not needed.** Its only user, `utils/renderer_nvdiffrast.py`, is not on the
  inference path.
- **Seed 43, like upstream, on a CPU generator** (upstream uses a CUDA one), so the noise is
  reproducible across devices.
- **Steps:** 31 per LoRA pass and 40 for align, the defaults of the upstream Gradio `app.py`
  (`pipeline.py` uses 50). With align on, the per-LoRA rsd and normal passes are skipped,
  because align regenerates both maps.
- **Speed** with about 5 GB of VRAM held by other processes, block-level DiT offload, and a
  measured peak of 6.7 GB for this process: about 20 s/step for a LoRA pass and about
  95 s/step for align, which batches three outputs. That is roughly 1.5 h per subject.
  Leaf-level offload ran at 40–85 s/step.
- **GLB export** is best-effort. Upstream `save_glb` passes `TextureInfo(scale=...)`, which
  current pygltflib rejects. The bench does not use the GLB.
- **Align LoRA:** `lora_align/33000.safetensors`, as in `batch_infer.py`. `pipeline.py` uses
  18000 and `app.py` uses 27000_0120. Override with `ALIGN_LORA_PATH`.

## Run

```bash
export LD_LIBRARY_PATH="$(python3 -B -m server.vhuman.rocm_runtime)" TF_CPP_MIN_LOG_LEVEL=2
ids="mh_000000 mh_000001 mh_000002 mh_000031 mh_000258"
tmp/marcus-rocm-venv/bin/python server/marcus/run_marcus.py \
    --image $(for i in $ids; do echo tmp/ear_bench_gmr/$i/fixture/front.png; done) \
    --out   $(for i in $ids; do echo tmp/marcus_bench/$i; done)
# Scoring uses the UIKA venv (PyTorch3D, LPIPS, DISTS):
PYTHONPATH=$PWD /mnt/nvme01/venvs/gemm/uika/bin/python -m server.marcus.bench --score --device rocm
```

`--unwrap-only` runs only stages 1 and 2. All five LoRA stages run for every image before the
align pass starts, because building the align transformer unloads the PEFT adapters.

## Comparability

`bench.py` writes runs under `tmp/ear_bench_<mode>/<sid>` in the layout that
`server/vhuman/agentic/uika_appearance.py` expects:

- MARCUS posed vertices are aligned to the gmr2 fitted head (its `captured` frame). The scale
  starts from the head-width ratio, a rigid ICP over four axis flips picks the rotation, and a
  similarity ICP with bidirectional correspondences then refines the fit on the face region,
  bounded by the 68 landmarks.
- gmr2's `registration.json` then carries the mesh into the MetaHuman ground-truth frame.
- The face-region trimmed RMS to the gmr2 surface is printed per subject, and anything over
  5 mm is flagged.

Upstream's UVs are v-up, so `bench.py` flips them to the image-row convention the vhuman
rasterizer samples in. This was checked by projecting the unwrap onto all five views.

| mode | texture |
|---|---|
| `marcus` | final aligned albedo (`albedo_align.png`) |
| `marcus-albedo` | albedo LoRA output |
| `marcus-delight` | delit texture, a lit control |
| `marcus-unwrap` | raw observed unwrap, black where unobserved |

MARCUS has no ears or scalp texture beyond the HiFi3D++ head UV. Like every other mode, the
bench scores only the skin and nose parsing mask of the reference views.

## Results

_pending_
