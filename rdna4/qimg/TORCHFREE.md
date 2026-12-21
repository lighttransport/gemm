# Torch-free Qwen-Image-Edit-2511 (RX 9070 XT, gfx1201)

`qimg_edit_torchfree.py` runs an Edit-2511 edit end to end with numpy, Pillow, tokenizers and native HIP libraries.
There is no PyTorch or diffusers anywhere in this path. It mirrors diffusers `QwenImageEditPlusPipeline` for one
reference image. Each stage frees its GPU memory before the next stage starts.

| Stage | Implementation |
|---|---|
| Prompt encode | Stock Qwen2.5-VL-7B through `rdna4/longcat` (`libhip_longcat.so`, `longcat_te_*`, FP8 LM pack `/mnt/nvme01/models/MARCUS-Avatar/native/qwen25vl_fp8.safetensors`). The LongCat text encoder is byte-identical to `qwen-image-edit-2511/base/text_encoder` (md5 of sampled tensors). Edit-Plus template, `Picture 1: ` image prefix, 384² Lanczos condition image, 64 template rows dropped. |
| VAE encode | New `qimg_vae_enc.c` → `libhip_qimg_vae.so`. It `#include`s `hip_qimg_runner.c` read-only and reuses the decoder's WMMA conv / RMS-norm / resblock / mid-attention helpers. Single frame: each causal conv uses its last temporal tap, and `time_conv` is skipped (diffusers skips it for the first chunk too). Downsample (pad 0,1,0,1 + 3x3 stride 2) is a pad-1 conv sampled at odd pixels. Output is the posterior mean, normalised as `(mu - latents_mean) / latents_std`. |
| Host prep | numpy LoRA reader: PEFT `lora_A[.default].weight`, kohya `lora_down` + `.alpha`. It writes the `QIMG_STREAM_LORA` file (same layout as `qimg_edit_native.build_stream_lora`). Host modulation (`img_mod.1` / `txt_mod.1` plus LoRA deltas) is computed from the BF16 `base/transformer` weights, with the pipeline's BF16 rounding of the time embedding. Both are cached under `tmp/qimg-torchfree/`. |
| Denoise | Existing `libhip_qimg.so`: streamed GGUF Q4_K_M DiT, `QIMG_HOST_MOD=1`, unmerged LoRA, one CFG pair per streamed block pass. FlowMatch Euler with the scheduler config (dynamic exponential shift, `shift_terminal` 0.02). True CFG with norm rescale. Timestep fed as `bf16(bf16(t)/1000)`, as the pipeline does. Noise comes from numpy (`default_rng(seed)`), so results are not bitwise those of a torch-seeded run. |
| VAE decode | Existing `hip_qimg_vae_decode`, run on a Wan-renamed copy of the diffusers VAE file. `wan_vae_file()` rewrites the header only, once, into `tmp/qimg-torchfree/qwen_image_vae_wan.safetensors`. |

## Build and run

```sh
make -C rdna4/qimg libhip_qimg.so                 # existing DiT runner (owned by the qimg port)
make -C rdna4/qimg -f Makefile.torchfree          # libhip_qimg_vae.so (VAE encoder + decoder)
make -C rdna4/longcat libhip_longcat.so           # prompt encoder host
export LD_LIBRARY_PATH="$(tmp/vhuman-rocm-venv/bin/python -m server.vhuman.rocm_runtime)"   # /opt/rocm/core/lib
tmp/longcat-native-venv/bin/python rdna4/qimg/qimg_edit_torchfree.py \
    --image tmp/ear_bench_gmr2/mh_000000/recon/geometry/reconstruction/front/view_0.png \
    --out tmp/skinprior/qdelight_native/mh_000000/flat_0.png \
    --lora /mnt/nvme02/models/loras-extra/studio-delight/QIE-2511-Studio-DeLight-5000.safetensors
# defaults: studio trigger prompt, delight_input.NEGATIVE, 20 steps, cfg 4, seed 4242, 1024², --mrope 3d
```

- The venv is `tmp/longcat-native-venv` (numpy, Pillow, tokenizers; no torch).
- `QIMG_DIT_VRAM_MB` defaults to 6144 (26 of 60 Q4 blocks resident).
- Every output gets a `.json` next to it with per-stage timing and VRAM peaks, both per process (KFD sysfs) and device-wide.
- `--dump x.npz` saves the intermediates.
- The batch run used for the five subjects is `tmp/qimg-torchfree/run_all.sh`.

## Parity

The parity tool is `tools/torchfree_parity.py`. Its torch side runs in `tmp/vhuman-rocm-venv`. The numbers below are for
mh_000000 view_0.

| Check | Result |
|---|---|
| VAE encode, 512² (torch fp32 on GPU) | latent cos **0.999988**, rel L2 1.0% |
| VAE decode of that latent, 512² | rgb cos 0.999888, rel L2 2.5% |
| VAE round trip, 1024² | mean abs error 0.009 (in [-1,1]) |
| Host modulation at t=0.5, no LoRA (vs torch `HostModulation`, BF16 source) | img / txt / img0 cos **0.999999**, rel L2 0.17% |
| Prompt embeds, native 3D vs torch fp32 3D | whole tensor 0.956; text rows median **0.9986** (neg 0.9992), min 0.9885; image rows median 0.989 |
| Same, torch BF16 3D vs torch fp32 3D (the reference's own noise) | whole 0.947; text rows median 0.9997, min 0.9985; image rows median 0.986 |
| Prompt embeds, native 1D vs installed torch `encode_prompt` (BF16) | whole 0.943; text rows after the image 0.989–0.999; image rows median 0.985 |
| Prompt `pixel_values` vs `Qwen2VLImageProcessor` | max abs difference 0.015 |
| Vision tower vs torch fp32 (same `pixel_values`) | cos 0.996, row median 0.9991 |

Torch at 1024² does not fit: an untiled fp32 VAE encode asks for a 10 GiB conv3d buffer. That is why the
VAE check runs at 512².

The prompt encoder's image rows match torch BF16 about as well as torch BF16 matches fp32. Its text rows are slightly
worse because of the FP8 LM weights (2.6% weight rel error). A BF16 LM pack (15 GB) does not fit the VRAM budget.

The DiT itself is unchanged. For its parity, see `resume-qedit.md` (GGUF streamed vs diffusers BF16, cos 0.99953;
with LoRA, 0.99965).

### M-RoPE: the installed torch path does not use 3D positions

`QwenImageEditPlusPipeline._get_qwen_prompt_embeds` calls the text encoder without `mm_token_type_ids`.
transformers 5.18 only builds Qwen2.5-VL 3D (t, h, w) positions when it gets them. Without them it falls back to
plain 1D positions for the image tokens, so the torch reference in `tmp/vhuman-rocm-venv` encodes prompts unlike
transformers 4.x and unlike the model's training.

- `--mrope 3d` (the default) uses the correct M-RoPE.
- `--mrope 1d` reproduces the installed torch path.

With 1D, native vs torch-1D image rows rise from 0.83 to 0.985. With 3D, native vs torch-3D (with `mm_token_type_ids`
passed) gives the numbers in the table. This also affects the existing torch-based editors
(`server/vhuman/reconstruction/qwen_edit_backend.py`).

### Studio LoRA keys

`QIE-2511-Studio-DeLight-5000.safetensors` uses PEFT keys of the form `<module>.lora_A.default.weight`.
`tools/svdquant_from_bf16.LoraMerge` only matches `.lora_A.weight` and `.lora_down.weight`. So the existing
`qimg_edit_native` path binds **0** modules for this LoRA, and runs without it. Its cache
`tmp/qimg-loracache/a0319e0126a8502e.json` shows 0 streamed linears and 0 modulation modules.

The torch-free reader binds all 720 modules: 600 streamed linears (q/k/v/out, add_q/k/v, to_add_out,
img_mlp.net.2, txt_mlp.net.2) and 120 modulation layers. Alpha falls back to r, so the scale is 1.0.

## Timing and VRAM (1024², 20 steps, CFG 4, studio LoRA, GPU otherwise idle)

Times are in seconds. The edit is 1024² with one 1024² reference image, CFG paired, and `QIMG_DIT_VRAM_MB=6144`.

| Subject | Prompt enc | VAE enc | Host prep | DiT load | Denoise (s/step) | VAE dec | Total |
|---|---|---|---|---|---|---|---|
| mh_000000 | 5.7 | 7.0 | 0.7 | 11.2 | 258 (12.9) | 7.9 | 291 |
| mh_000001 | 8.2 | 6.7 | 1.5 | 25.7 | 261 (13.1) | 7.9 | 311 |
| mh_000002 | 5.8 | 7.0 | 0.8 | 11.8 | 262 (13.1) | 7.8 | 295 |
| mh_000031 | 5.8 | 6.9 | 0.8 | 12.1 | 258 (12.9) | 8.0 | 292 |
| mh_000258 | 5.9 | 6.9 | 0.9 | 11.9 | 262 (13.1) | 7.9 | 295 |

**Per-process VRAM peaks (KFD), the same for every subject:**

| Stage | Peak |
|---|---|
| Prompt encode (FP8 7B LM + vision) | **8225 MiB** |
| VAE encode | 1756 MiB |
| DiT load | 4562 MiB (26 of 60 blocks resident, 34 streamed) |
| Denoise | 5848 MiB |
| VAE decode | 2142 MiB |

The device-wide peak was about 9.9 GB, including about 1.3 GB used by other processes.

**Other costs:**

- **First run only:** host modulation adds about 47 s (21 timesteps, 13.6 GB of BF16 mod weights, numpy), and the stream-LoRA file takes about 3 s. Both are cached after that.
- **Host RAM:** the GGUF host arena takes 8.4 GB pinned.

The denoise rate of 12.9–13.1 s/step matches the torch-hosted GGUF path in `resume-qedit.md` (12.7–14.6 s/step).
Its CFG maths, scheduler and modulation lookup cost under 0.1 s per step.

The outputs are in `tmp/skinprior/qdelight_native/<subject>/flat_0.png`, with each run's log in `run.log` next to it.

## GPU safety (2026-12-21)
Two runs at once on the 16 GB RX 9070 XT ran out of VRAM; an unchecked `hipMalloc` left a NULL buffer and the next
kernel faulted the GPU (amdgpu page fault near address 0), which forced a reboot. Now:
- `qimg_edit_torchfree.py` takes a system-wide lock (`~/.cache/vhuman/qwen-gpu.lock`, `QIMG_GPU_LOCK`), so only one
  Qwen edit uses the GPU at a time, and waits until `QIMG_MIN_FREE_MB` (default 10240) is free. It gives up with
  exit code 75 after `QIMG_VRAM_WAIT_S` (default 1800 s); `flat_guide` and `qwen_complete` treat that as "skipped".
- `qimg_vae_enc.c` checks every allocation and weight upload and returns an error instead of launching on NULL.
- Measured on one 1024 px edit: process peak 8.2 GB (prompt encode), device peak 9.8 GB above the desktop baseline
  (denoise), 24.6 s/step, 545 s total.
- Not covered: GPU users that don't take the lock (the other session's torch/HIP runners, Blender, browsers) can
  still start mid-run; the free-VRAM check only happens at start.
