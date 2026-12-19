# Plan: 8-bit LongCat DiT for MARCUS on the RX 9070 XT

Status: plan (2026-12-18). Nothing implemented yet.

## Why

The LongCat DiT is 12.5 GB in bf16, about 6.3B parameters. On a 16 GB card where other
processes hold about 5 GB, it cannot stay resident, so every denoising step streams the
whole model from host RAM. Measured on mh_000000 with block-level group offload:

| pass | steps | time | s/step |
|---|---:|---:|---:|
| inpaint (cfg 1) | 31 | 7.5 min | ~15 |
| delight (cfg 2) | 31 | 12.4 min | ~24 |
| albedo (cfg 2) | 31 | 14.9 min | ~29 |
| align (3 maps jointly, cfg 2) | 40 | ~63 min (est.) | ~95 |

At 8 bits, the DiT is about 6.5 GB and fits next to the VAE and activations in the
roughly 10.8 GB that is free. This removes the streaming, which is the dominant cost.

## Probe results on this card (torch 2.11 + ROCm 7.2.2, gfx1201)

- `torch._scaled_mm` with FP8 e4m3 works, with both per-tensor scales and row-wise scales
  (per-token activation, per-channel weight).
- `torch._int_mm` (INT8) works.
- torchao, optimum-quanto and bitsandbytes are not installed. The plan needs none of them.
- GEMM throughput for a 4608×3072×12288 matmul, measured while the align pass was loading
  the GPU, so only the ranking means anything:

  | path | TFLOPS |
  |---|---:|
  | bf16 | 4.1 |
  | FP8 weight-only (dequantise, then bf16) | 8.0 |
  | FP8 W8A8 (`_scaled_mm`) | 15.4 |

  Re-measure on an idle GPU.
- `rdna4/fp8/` notes that the direct hipBLASLt C++ FP8 path fails on this card, while the
  PyTorch `_scaled_mm` route works. Use the latter.

## Recommendation: FP8 e4m3, in two phases

FP8 rather than INT8:

- e4m3 keeps the dynamic range of bf16 weights without calibration.
- Row-wise scaled `_scaled_mm` is a single fused call.
- INT8 W8A8 would need per-token activation scaling and SmoothQuant-style outlier
  handling in a DiT with known activation outliers.

### Phase 1: weight-only FP8 (lower risk, removes the streaming)
- An `FP8Linear(nn.Linear)` subclass stores `weight_fp8` (e4m3) and a per-output-channel
  `scale` (bf16). Its forward computes `x @ (w_fp8.to(bf16) * scale).T + b`.
  - Activations and accumulation stay bf16, so the arithmetic is unchanged apart from
    weight rounding.
  - Subclassing `nn.Linear` keeps PEFT and `batch_lora` working: both check
    `isinstance(..., nn.Linear)` and wrap `base_layer`.
- Quantise in place after the adapters are attached, swapping each LoRA layer's
  `base_layer`. LoRA A/B stay bf16, which preserves the trained MARCUS deltas exactly.
  - For the per-LoRA pipeline: `PeftModel -> LoraModel -> DiT`, every `lora.Linear.base_layer`.
  - For align: after `inject_trainable_batched_lora`, every wrapped base linear.
- Keep these in bf16 (small, and sensitive):
  - norms;
  - the timestep and guidance embedders;
  - `x_embedder` and `context_embedder`;
  - `proj_out` / `norm_out`;
  - the AdaLN modulation linears (`norm1.linear` etc.).

  They are under 3% of parameters.
- Placement:
  - The DiT is resident on the GPU: `--offload fp8` puts the DiT on the GPU and keeps the
    group offload for the text encoder.
  - The VAE is resident on the GPU.
  - The text encoder stays group-offloaded: it runs once per pass, and that cost was
    measured within the ~10–20 s per-pass overhead.
- Cache the quantised state dict at
  `/mnt/nvme01/models/MARCUS-Avatar/cache/longcat_dit_fp8.safetensors`, keyed by the hash
  of the transformer shards. Converting from bf16 each run would cost about 1 min.

### Phase 2: FP8 W8A8 via `_scaled_mm` (compute speed-up, only after phase 1 passes)
- In the same module, quantise activations per token on the fly (`amax` → scale →
  `to(e4m3)`), then call `_scaled_mm(x8, w8.T, scale_a=row, scale_b=col, out_dtype=bf16)`.
- Fall back to the phase-1 path for shapes `_scaled_mm` rejects (it needs K and N
  divisible by 16, and the LoRA paths stay bf16).
- Gate with an environment variable, `MARCUS_FP8_ACT=1`.

## Validation (on mh_000000, for which bf16 references now exist)
1. **Per-layer check:** relative error of each quantised linear against bf16 on recorded
   activations from one step. Expect under 1% for weight-only.
2. **Per-pass image parity:** the same seed (43, CPU generator) and step count as the bf16
   run. Compare `inpaint.png`, `delight.png`, `albedo.png` and `*_align.png` with the bf16
   outputs in `tmp/marcus_bench/mh_000000`.
   - Report PSNR and LPIPS.
   - Phase-1 gate: LPIPS ≤ 0.02 and PSNR ≥ 32 dB for every pass.
   - Diffusion can drift with seeds, so the bench score below is the deciding check.
3. **Bench check:** the ±90° LPIPS and front LPIPS of `marcus-albedo` (and `marcus`) with
   FP8 must be within 0.003 of bf16.
4. **Speed and memory:** s/step for each pass and peak VRAM, written to `timing.json`. Target:
   - LoRA passes ≤ 8 s/step;
   - align ≤ 25 s/step;
   - so a full subject in ≤ 25 min, against about 100 min now.

## Files
- New: `server/marcus/fp8.py`, holding `FP8Linear`, `quantize_dit(module, skip=...)` and
  the cache load/save.
- Edit: `server/marcus/run_marcus.py`, adding `--offload fp8`. It calls `quantize_dit` after
  the adapters load and again after `inject_trainable_batched_lora`, then moves the DiT to
  the GPU.
- New: `server/marcus/fp8_parity.py`, which runs validation steps 1 and 2 and writes a
  markdown table.
- No changes to the submodule or to `server/vhuman`.

## Risks
- Wrapping the base layer: PEFT's `lora.Linear` may re-read `base_layer.weight` for merges or
  dtype checks. We never merge, but if it reads the dtype, we may need to expose a bf16
  `weight` property.
- The VRAM headroom depends on the other processes. With 5 GB taken, the budget is DiT
  6.5 GB, VAE 0.2 GB and activations for the 3-way align batch at 1024², about 2–3 GB. That
  is tight, so measure it. The fallback is `num_blocks_per_group=8`, offloading only part
  of the DiT.
- Quality: e4m3 per-channel weight-only is usually near-lossless for DiTs. W8A8 is less
  certain, which is why it is gated.
