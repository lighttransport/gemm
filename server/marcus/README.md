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

5 held-out MH subjects (mh_000000/1/2/31/258), scored by `uika_appearance` against the reference renders.
MARCUS runs natively on RDNA4 (`rdna4/longcat`, no PyTorch; `server/marcus/run_native_bench.sh`) as modes
`marcusn*`; at 1024 px it matches the PyTorch pipeline at 33-38 dB per output on mh_000000 (same seed-43 noise).
Face registration to the gmr2 head: 1.6-2.1 mm trimmed RMS. Sheet: `tmp/marcusn_results.png`.

| mode | front LPIPS | +-40 LPIPS | +-90 LPIPS | +-90 DISTS | +-90 CIE76 |
|---|---:|---:|---:|---:|---:|
| gmr2 | 0.0371 | 0.1117 | 0.1744 | 0.2581 | 21.64 |
| uika-flame | **0.0292** | **0.0869** | **0.1499** | **0.2355** | **19.59** |
| marcusn (aligned albedo) | 0.1533 | 0.1960 | 0.2301 | 0.3097 | 22.85 |
| marcusn-albedo | 0.1547 | 0.1948 | 0.2307 | 0.3122 | 22.99 |
| marcusn-delight | 0.1356 | 0.1788 | 0.2171 | 0.2998 | 23.25 |
| marcusn-unwrap (observed only) | 0.1367 | 0.1853 | 0.2028 | 0.2841 | 29.65 |

MARCUS is behind both vhuman pipelines at every angle. It does paint the whole head (scalp, ears, neck) where
gmr2/uika-flame leave flat fill, but its albedo is yellow and mottled, and its delight pass lightens dark skin
toward a common tone (mh_000001: inpaint mean RGB 116/81/70 -> delight 150/111/86, the same in PyTorch). The
references and gmr2/uika textures carry lighting while MARCUS's albedo does not, which costs it some front LPIPS,
but its delit (lit-control) texture is still far behind.

Time per subject (RX 9070 XT, power-limited): native ~14 min (inpaint 76 s, delight 119 s, albedo 109 s,
align 535 s); PyTorch with group offload ~105 min (measured while another process shared the GPU).

## Hybrid: uika-flame texture + MARCUS fill (`hybrid.py`)

uika-flame's mesh/UVs are kept; each texel's 3D point (GT frame) takes the registered MARCUS delit texture
(nearest surface point within 12 mm, else the MARCUS point in the same direction from the head centre),
gain-matched to uika's colour over the texels both observe, and replaces uika where uika did not observe.
5 subjects, `tmp/hybrid_appearance`:

| mode | front LPIPS | +-40 LPIPS | +-90 LPIPS | +-90 DISTS | +-90 CIE76 |
|---|---:|---:|---:|---:|---:|
| uika-flame | **0.0292** | 0.0869 | 0.1499 | 0.2355 | 19.59 |
| uika-marcus (fill unobserved texels) | 0.0315 | 0.0879 | 0.1522 | 0.2413 | 18.45 |
| uika-marcus-smooth (fill low-passed, outward seam) | 0.0296 | 0.0884 | 0.1564 | 0.2359 | 18.48 |
| uika-marcus-grey-smooth (+ replace grey observed texels) | 0.0332 | 0.0801 | 0.1467 | **0.2350** | **17.90** |
| uika-greyfix (control: same gate, flat uika mean colour) | 0.0367 | 0.0812 | **0.1442** | 0.2369 | 18.14 |

Filling only uika's unobserved texels does not help: MARCUS's mottled albedo costs more LPIPS than its colour
gains (CIE76 improves ~1 unit). The one real gain comes from replacing uika texels marked observed in
`skin_coverage.png` that are grey (saturation < 0.12: 6-18% of observed texels, in front of the ears and on the
neck; grazing-angle samples of background/clothing). The control shows that this gain does not need MARCUS: a
flat fill with uika's own mean skin colour does as well (+-90 0.1442 vs 0.1467). Takeaway for vhuman: gate
`skin_coverage` against such grey/low-confidence texels before completion; MARCUS is not worth adding.
