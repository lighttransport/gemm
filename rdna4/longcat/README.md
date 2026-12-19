# Native LongCat-Image-Edit DiT for MARCUS (RDNA4, no PyTorch)

Status 2026-12-18: the MARCUS texture passes (inpaint/delight/albedo/rsd/normal) run end to end without
PyTorch: `run_native.py` (numpy + Pillow + tokenizers; venv `tmp/longcat-native-venv`). The IntrinsiX align
pass (batched LoRA + cross-intrinsic attention) is not wired into the driver yet; the runner already
loads align LoRA files into slots.

Pieces:
- DiT: `hip_longcat_runner.c` (this dir).
- Qwen2.5-VL-7B text encoder (vision tower with window attention + 28-layer LM with M-RoPE):
  `longcat_te.inc` (GPU, in the same runner) + `longcat_te.py` (host prep). Weights:
  `tools/pack_qwen25vl.py` -> `qwen25vl_fp8.safetensors` (LM FP8 weight-only, vision BF16, 8.5 GB).
- VAE: decoder = rdna4/flux2 HIP VAE (loader now takes latent_channels from the checkpoint,
  `common/flux2_klein_vae.h`); encoder = `longcat_vae.c` on the same GPU helpers. `libhip_longcat_vae.so`.

## End-to-end (mh_000000 delight pass, 31 steps, CFG 2, INT8s DiT, same torch noise)
38.4 dB PSNR vs PyTorch bf16; visually identical. 533 s: text 6.5 s, DiT 16.9 s/step (2 forwards), VAE ~5 s.

| piece | parity |
|---|---|
| VAE decode | 41.0 dB vs torch, 2.0 s |
| VAE encode | cos 0.99978 (latents), 5.0 s (was 0.998 / 2.7 s before the mid-attention fix below) |
| Qwen2.5-VL text rows | cos 0.999 vs torch f32 |
| Qwen2.5-VL image rows | cos 0.956 vs torch f32 (torch's own bf16 run: 0.959; these rows are precision-sensitive) |


Build: `make` (HIPRTC kernels from ../qimg, compiled at first use). Python side is numpy + ctypes
(`longcat_native.py`, `longcat_host.py` for timestep modulation and RoPE tables).

Weights (`tools/longcat_quant.py`, numpy only):
- `longcat_dit_fp8.safetensors`   FP8 e4m3 per-channel weights (4.6 GB)
- `longcat_dit_bf16.safetensors`  original BF16 weights, modulation linears dropped (9.1 GB; `--format bf16`)
- `longcat_dit_int8s.safetensors` INT8 W8A8 + SmoothQuant alpha 0.5, calibrated on the delight pass (4.6 GB)

Formats (selected by the file's weight dtype): bf16 file -> BF16 WMMA; int8s file -> INT8 W8A8; fp8 file -> FP8 weight x BF16 activation (default) or
FP8 W8A8 with `LONGCAT_ACT=fp8`.

## Parity vs PyTorch bf16 (mh_000000, delight LoRA, `tools/parity_dit.py`)

| format | step 0 cos | step 15 cos | worst block cos |
|---|---:|---:|---:|
| BF16 (original) | 0.99997 | 0.99995 | 0.99977 |
| FP8 weight-only (bf16 act) | 0.99987 | 0.99954 | 0.99938 |
| INT8 W8A8 SmoothQuant | 0.99984 | 0.99954 | 0.99936 |
| FP8 W8A8 (per-token act) | 0.99299 | 0.98290 | 0.9076 |

FP8 W8A8 fails at double block 9: a handful of text tokens carry 1e5-1e6 activations and per-token
e4m3 loses the rest of the row. Not used.

## Speed (one forward, 838 txt + 8192 img tokens, idle GPU, LONGCAT_PROFILE=1)
BF16 17.9 s (linears 15.2 s), INT8s 8.1 s (linears 5.6 s), FP8 weight-only 11.1 s; attention 1.9 s.

Earlier, shared GPU:
~40 s/forward: attention ~19 s, 8-bit linears ~10 s, LoRA side branch ~9 s. Measured while
another process held the GPU at 99-100% use, so these are not representative.
Profile with `LONGCAT_PROFILE=1`.

## Fast path (2026-12-18, idle GPU, power-limited RX 9070 XT)

- INT8 linears through hipBLASLt (`libhip_longcat_blaslt.so`, i8 x i8 -> i32, unit scales; the runner's
  `lc_i8_epi` applies x_scale[row] * w_scale[col] + bias). 145-168 TOPS on the DiT shapes (`bench_blaslt`),
  bit-identical across algorithms (integer accumulation). `LONGCAT_BLASLT=0` falls back to `gemm_w8a8_pgr2`.
- SageAttention gfx12 (INT8 QK, FP8 PV; `libhip_longcat_sage.so`, rebuilt from rdna4/qimg21 against the
  runner's ROCm). Default on in `run_native.py`; `LONGCAT_SAGE=0` uses fa16 `fa_db_vt`.
- SmoothQuant calibration merges the delight pass and 8 align steps (`longcat_dit_int8s2.safetensors`);
  delight-only calibration left the align forward at cos 0.996.
- Plugins are dlopened from this directory and refused if they would bring a second libamdhip64 into
  the process.

| config | B=1 forward | align forward (B=3) | delight cos | align cos |
|---|---:|---:|---:|---:|
| INT8 tiled `gemm_w8a8_wmma` + fa_db (first port) | 8.1 s | - | 0.99954 | - |
| INT8 hipBLASLt + fa_db_vt, int8s2 | 3.0 s | 17.6 s | 0.99951 | 0.99958 |
| + Sage attention (default) | 2.03 s | 8.75 s | 0.99927 | 0.99882 |
| BF16 weights (reference) + fa_db_vt | 16.5 s | 57 s | 0.99995 | 0.99995 |

B=1 breakdown (default): linears 0.77 s, LoRA 0.39 s, attention 0.61 s, rest 0.27 s.
Align breakdown: linears 2.27 s, LoRA 1.15 s, attention 4.5 s (27k-token joint attention), rest 0.83 s.

## Fixes and further speedups (2026-12-19)

**VAE mid-attention was silently skipped.** `vae_self_attn` (rdna4/flux2) kept one row of scores in shared
memory: (spatial + 256) * 4 bytes = 66.5 KB for a 128x128 latent, over the 64 KB limit, so the launch failed
with hipErrorInvalidValue and the block used a stale pool buffer. The kernel now walks keys in tiles of 4096
with a running softmax (shared memory <= 17 KB at any size; identical math for spatial <= 4096, so FLUX.2 at
1024 px is unaffected). VAE parity vs PyTorch: encode cos 0.998 -> 0.99978, decode 41.0 -> 57.7 dB. Each call
now takes ~5 s instead of ~2.5 s because the attention actually runs.

**Chained passes were corrupted by that leftover error.** The failed launch left a pending HIP error; the next
SageAttention call (first DiT forward of the following pass) returned it and skipped its kernels, leaving a
stale attention output in one block. Native outputs after the first pass came out dark and streaky. The
runner now logs a pending error before Sage and falls back to fa16 attention if Sage fails.

**Fused LoRA (INT8 path).** At load, A' = A * diag(smooth) is quantised per row to int8; the down-projection
runs through hipBLASLt on the activations already quantised for the base GEMM ([M,32] int32), and the
up-projection is folded into the dequant epilogue (`lc_i8_epi_lora`: Y = acc*xs*ws + b + (T*xs*as) . B^T).
`LONGCAT_LORA_BF16=1` keeps the separate BF16 GEMMs.

**Tuned SageAttention.** `longcat_sage.hip` is the qimg21 wrapper with the instantiation picked by
`tools/sage_sweep.hip` (32-key tiles, 256 query rows per block, inverse-sum epilogue; queries padded to 256).

| per forward (idle GPU) | single pass (B=1) | align (B=3) | delight cos | align cos |
|---|---:|---:|---:|---:|
| hipBLASLt + Sage (previous) | 2.03 s | 8.75 s | 0.99927 | 0.99882 |
| + fused LoRA | 1.60 s | 7.37 s | 0.99924 | 0.99884 |
| + tuned Sage | 1.60 s | 7.04 s | 0.99925 | 0.99883 |

Align breakdown now: linears 2.05 s, LoRA 0.33 s, attention 3.79 s (27,090-token joint attention, ~80 TOPS in
the Sage kernel), norm/elementwise 0.85 s.

Sage sweep (one call, 24 heads x 128; best of 3):

| tokens | default BC64/BR128 | BC32/BR256/inv-l |
|---|---:|---:|
| 27,090 | 140 ms (64 TOPS) | 113 ms (80 TOPS) |
| 9,030 | 16.9 ms (60 TOPS) | 13.2 ms (76 TOPS) |
