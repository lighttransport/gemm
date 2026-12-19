# MARCUS / LongCat-Image-Edit on RDNA4 without PyTorch

Status: plan, 2026-12-18. Decisions: port the diffusion part first, and make INT8 + SmoothQuant
and FP8 e4m3 W8A8 both selectable. Preprocessing stays in the existing venv for now (it produces
`unwrap.png` and `mesh.npz`, already cached for the 5 bench subjects).

## Why
Running PyTorch with block offload on the RX 9070 XT takes about 20–29 s/step for each LoRA
pass and about 68–158 s/step for align. That is about 1.5–2 h per subject. The 12.5 GB bf16 DiT
is streamed from host RAM on every step. An 8-bit DiT of about 6.3 GB stays resident.
`rdna4/flux2` measured 0.04–0.08 s/step for a 4B DiT on this card.

## Model facts (from the checkpoints)
| part | architecture | size | native starting point |
|---|---|---|---|
| DiT | FLUX.1-dev layout: 10 double-stream and 20 single-stream blocks, 24×128 heads (3072), AdaLayerNormZero, GELU-tanh MLP 4×, QK RMSNorm, 3-axis RoPE [16,56,56] θ=1e4, `in_channels` 64 (2×2-packed 16-ch latents), `joint_attention_dim` 3584, no guidance embedding | 6.3B, 12.5 GB bf16 | `rdna4/qimg`: MMDiT double blocks, edit multi-segment RoPE, INT8-smooth and FP8×FP8 WMMA, tiled GEMM with a fused low-rank phase |
| LoRAs | 5 PEFT adapters (inpaint, delight, albedo, rsd, normal); align uses batched LoRA, r=32, 3 per-batch-element sets over the same 12 target linears, plus a cross-image joint attention | 94 MB each, 283 MB align | the qimg `lora_down`/`lora_up` low-rank phase fused into the tiled GEMM |
| text and vision encoder | Qwen2.5-VL-7B: 28-layer LM at 3584, plus a ViT (32 blocks, 1280, window attention, 2D RoPE, 2×2 merger). The edit prompt embeds the input image (`<|image_pad|>`). | 16.6 GB bf16 | LM: `rdna4/llm` and `common/qwen_image_text_encoder.h`. Vision tower: **new** (the only Qwen2.5-VL-specific port) |
| VAE | FLUX.1 AutoencoderKL, 16 ch, [128,256,512,512], scaling and shift from the config | 0.17 GB | `common/flux2_klein_vae.h` (same block structure, 32 ch plus BN) → adapt to 16 ch with scale/shift |
| scheduler | FlowMatchEuler, dynamic shift (base 0.5 at 256 tokens, max 1.15 at 4096) | — | NumPy |

## Architecture
- `rdna4/longcat/` holds a HIPRTC runner library, `libhip_longcat.so`, with a C API. Python
  orchestration uses only NumPy, Pillow, safetensors (for reading headers) and `tokenizers`,
  through ctypes. There is no torch at run time. PyTorch is used only offline, to dump parity
  references.
- **Weights:** one quantised base DiT file per format, written by
  `tools/longcat_quant.py` (NumPy plus safetensors; no torch):
  - `longcat_dit_int8s.safetensors`: int8 per-output-channel weights plus a SmoothQuant
    `smooth[n_in]`, calibrated from activation absmax recorded during bf16 reference steps on
    mh_000000 (all 5 adapters plus align).
  - `longcat_dit_fp8.safetensors`: e4m3 weights with a per-channel scale. Activations get a
    per-token scale at run time.
  - Kept in bf16: modulation (`norm1.linear` and the single `norm.linear`), `x_embedder`,
    `context_embedder`, the time embedder, `norm_out` and `proj_out` (under 3%).
- **LoRA at run time, never merged:** the adapter A/B stay bf16 and are resident (5 × 94 MB plus
  283 MB). `longcat_set_adapter(id)` swaps pointers.
  - Each targeted linear runs `Y = Q(X)·Wq + s·(X·A)·B`, using the qimg low-rank phase.
  - PEFT `lora_alpha/r` gives the scale `s`.
  - The smooth factor is folded into A at load, as qimg does.
  - Align runs batch 3 with per-element A/B and one joint attention over all three images'
    tokens (the non-decoupled `CrossIntrinsicAttnProcessor2_0`). Text is per element.
- **Memory plan (16 GB, about 5 GB held by other processes):**
  - DiT 6.3 GB, LoRAs 0.75 GB, activations about 1.5 GB (1024² edit: 4096 target plus 4096
    reference tokens plus about 0.6k text; align triples the image tokens).
  - The text encoder runs before the denoise loop. It loads as an 8-bit LM (about 7.6 GB) plus
    the bf16 ViT (1.3 GB), then is freed before the DiT loads. Alternatively the DiT stays
    resident and the encoder streams by layer. Measure both; a page-cache reload of the 6.3 GB
    DiT takes about 1–2 s.
  - Every pass encodes its own (prompt, image) pair, since the input image changes per pass.

## Phases and gates (each one passes before the next starts)
- **P0, references:** from the existing venv, dump for mh_000000 and the delight pass:
  - VL inputs (`input_ids`, `pixel_values`, grid) and the prompt embeds;
  - image latents (VAE encode);
  - DiT input/output for steps 0 and 15 (cond and uncond), per block for step 0;
  - align step 0 (batch 3);
  - VAE decode input/output;
  - activation absmax per linear for every pass (the calibration set).
- **P1, DiT in bf16-weight mode** (correctness first, reusing qimg kernels): single forward,
  cos ≥ 0.9999 against the reference at every block.
- **P2, 8-bit DiT:** INT8+smooth and FP8, behind a flag. Gates: final velocity cos ≥ 0.999;
  then step time and VRAM.
- **P3, LoRA side branch and adapter switching.** Gates: delight step-0 cos ≥ 0.999 with the
  adapter on; align batch-3 step 0 cos ≥ 0.999.
- **P4, FLUX.1 VAE encode and decode.** Gate: PSNR ≥ 40 dB against PyTorch.
- **P5, Qwen2.5-VL:** port the vision tower, LM 8-bit (the same INT8/FP8 choice), NumPy image
  processor and chat template. Gate: prompt-embed cos ≥ 0.999 against the reference.
- **P6, end to end:** `server/marcus/run_native.py`, a drop-in for `run_marcus.py` stages
  1–2 (same outputs). Gate on mh_000000, against the PyTorch outputs:
  - image LPIPS per pass ≤ 0.05;
  - bench ±90° LPIPS within 0.005;
  - timing recorded.

  Then run the 5 bench subjects.

## Targets
- DiT: ≤ 1.5 s/step for an LoRA pass (two CFG passes) and ≤ 4 s/step for align.
- About 5 min per subject end to end, against about 100 min now.

## Not in scope (phase 2 later)
Preprocessing nets (RetinaFace, TF 68-landmark, DML-CSR parsing, Deep3D ResNet, RealESRGAN),
the UV unwrap, and GLB export.
