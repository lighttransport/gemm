# diffusers.js offscreen WebGPU drivers (Qwen-Image 2.1)

Runs [diffusers.js](https://github.com/lighttransport/diffusers.js) (vendored,
patched — see `third_party/diffusers.js/PATCHES.md`) on the RX 9070 XT through
WebGPU, with no display. Two runtimes share one CLI/progress contract:

| Driver | Runtime | Weights |
|---|---|---|
| `diffusersjs_generate.mjs` | Headless Chrome 159 (`--enable-unsafe-webgpu --use-angle=vulkan`) via puppeteer-core | `unsloth/Qwen-Image-2.1-Turbo-GGUF` (`qwen-image-2.1-turbo-Q4_K_M.gguf` default), cached in the Chrome profile |
| `diffusersjs_node_generate.mjs` | Pure Node via Dawn (`webgpu` npm pkg) | Local snapshot dir (e.g. `~/models/qimg-21` BF16) streamed from disk, or an HF repo id |

`probe_webgpu.mjs` is the Phase-0 check: it asserts headless Chrome sees a real
AMD RDNA-4 adapter (not SwiftShader) and can dispatch + read back.

## Setup

```sh
# vendored diffusers.js build (browser bundle, self-contained)
npm --prefix third_party/diffusers.js install
node third_party/diffusers.js/build.mjs        # dist/index.js
node third_party/diffusers.js/build.mjs node   # dist/index.node.js (Node driver)

# drivers
npm --prefix tools/diffusersjs install
node tools/diffusersjs/node_modules/webgpu/build/postinstall.js   # Dawn binary (Node driver)
```

Node ≥ 22 works for the app build (`build.mjs` drives esbuild directly; the
upstream `npm run build` needs a Node with type-stripping, e.g. 26).

## Chrome driver (primary)

```sh
node tools/diffusersjs/diffusersjs_generate.mjs \
  --prompt "a red apple on a white table, soft studio light" \
  --width 256 --height 256 --seed 42 \
  --out tmp/diffusersjs/apple-256.png
```

- First run downloads the Turbo GGUFs (~14 GB incl. the Qwen3-VL-8B text
  encoder GGUF) into the persistent profile `tmp/diffusersjs-profile`;
  later runs read from that cache (adding the base GGUF grows the cache to
  ~22 GB). Watch disk space (`df -h`).
- Turbo checkpoints carry their own sigma schedule: `--steps` is accepted
  but the checkpoint governs (~8 steps).
- `--gguf-file qwen-image-2.1-turbo-Q3_K_M.gguf` (or any supported name in
  `SUPPORTED_MODELS`) trades quality/VRAM.
- Stdout: `webgpu: stage|load|step ...` progress plus `timing:` lines in the
  format `server/qwen_image21/app.py` parses.

## Node driver

```sh
node tools/diffusersjs/diffusersjs_node_generate.mjs \
  --model ~/models/qimg-21 --prompt "a red apple" \
  --width 256 --height 256 --steps 8 --seed 42 \
  --out tmp/diffusersjs/node-apple.png
node tools/diffusersjs/diffusersjs_node_generate.mjs --model ~/models/qimg-21 --check-only
```

- `--model` a local snapshot (BF16 `Qwen/Qwen-Image-2.1` layout) reuses the
  weights already on disk; an HF repo id streams over HTTP with no persistent
  cache in Node.
- `navigator.gpu` is shimmed from Dawn before the library loads; the
  vendored fork gains a node build (fs byte source + local snapshot reader,
  patch #2 in `PATCHES.md`).

## Server integration

`server/qwen_image21` exposes this as the `webgpu` backend
(launch `--chrome`, `--node`, `--webgpu-profile`, `--webgpu-model`,
`--webgpu-gguf-file`): the form's backend select gains "WebGPU · diffusers.js
(offscreen)", runs are serialized on the ROCm device lock, and compare mode
pairs it with the ROCm PyTorch reference. The server default is the base
`unsloth/Qwen-Image-2.1-GGUF` / `qwen-image-2.1-Q4_K_M.gguf` so compare runs
the same base checkpoint as the local BF16 reference and forwards the
reference's initial noise to the driver. `GET /api/health` reports `webgpu`;
per-stage `timing:` lines from the driver appear in the result's timing
breakdown. A live server compare at 256x256 / 2 steps measured 36.05 dB PSNR,
image cosine 0.999882 with matched noise.

## Notes / limits

- **512x512 GPU watchdog fix (vendored patch #4):** a full-size transformer or
  VAE graph is hundreds of compute dispatches in one WebGPU command buffer;
  at 512x512 the joint transformer graph takes ~6 s, exceeding Linux amdgpu's
  default 2 s lockup timeout and resetting the ring (`VK_ERROR_DEVICE_LOST`).
  The vendored build now cuts graph submissions into bounded chunks of at most
  64 dispatches (`PATCHES.md` #4), which keeps every `vkQueueSubmit` short.
  The normal feature set (including `shader-f16`) is used; `--strip-features`
  is only a diagnostic. 256x256 output stayed byte-identical before/after the
  patch, and 256/384/512 all complete (8-step Turbo).
- **Measured results (warm cache, RX 9070 XT):**
  - 256x256 Turbo Q4_K_M: ~43-53 s wall (`load` ~2 s, text encoder ~10-13 s,
    transformer ~21-25 s with ~1.4 s/step, VAE ~9-12 s); peak VRAM ~10.4 GiB.
  - 384x384 Turbo: ~88 s (`transformer` ~39 s, ~3.3 s/step, `vae` ~34 s);
    peak ~10.2 GiB.
  - 512x512 Turbo: ~87-90 s (`transformer` ~59-60 s, ~5.8 s/step, `vae`
    ~14 s); peak ~10.6 GiB. Repeated runs are byte-identical PNGs
    (`sha256 1aed33ee...` for the current default build at seed 42).
  - Node Dawn with the local BF16 base snapshot (`~/models/qimg-21`):
    256x256, 8 steps, ~50 s warm (~79 s first run), stage split text encoder
    ~29-43 s, transformer ~9-12 s (~0.8 s/step), VAE ~8-25 s; peak VRAM
    ~15.9 GiB (from the 16 GB card, using `enable_model_cpu_offload`). Repeat
    runs produce byte-identical PNGs and bit-identical saved latents.
- **PyTorch parity (256x256, 8 steps, seed 42, prompt in README):** PyTorch
  reference was run with `cuda/qimg21/reference.py --model ~/models/qimg-21
  --device rocm --offload resident --sdpa-backend default --dump-initial-latents`
  (84 s). Starting from its dumped initial noise:
  - Node BF16 (same weights): PNG PSNR 39.99 dB, cosine 0.999935; final latent
    cosine 0.999743 (rel L2 0.023).
  - Chrome WebGPU base `unsloth/Qwen-Image-2.1-GGUF` Q4_K_M: PNG PSNR
    31.57 dB, cosine 0.999551; final latent cosine 0.998698 (rel L2 0.051).
    The gap is expected from Q4_K_M transformer/text-encoder quantization
    (the Chrome cache reuses the already-downloaded Turbo VAE/processor/text
    encoder; the first base run also pays the ~10 min base GGUF download).
  - Chrome Turbo Q4_K_M uses a different (Turbo) checkpoint, so its image is
    compared only visually against the base reference.
- 16 GB VRAM: Chrome/Node drivers call `enable_model_cpu_offload()` (one
  component resident at a time; Chrome streams GGUF weights from the
  IndexedDB profile cache).
- First Chrome run is dominated by the model download and WGSL compile on
  RADV; warm runs are the representative timing. Use `--timeout` generously
  for cold base GGUF downloads.
- Node Dawn stdout includes `webgpu: stage`, per-step times and
  `webgpu: stage-timings` JSON; `--initial-latents` and `--save-latents` match
  the Chrome driver's parity workflow.
