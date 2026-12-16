# AGENTS.md

Guidance for coding agents that build apps with Diffusers.js (`@huggingface/diffusers`). It runs diffusion models locally in the browser, on WebGPU, with the API of 🤗 Diffusers: it generates, edits and upscales images, and makes videos and songs.

The package's type declarations (`index.d.ts`) are the authoritative reference: they document every option, default and return type. Read them when this file doesn't answer a question. To work on Diffusers.js itself, see the README's Development section instead.

## Setup

```bash
npm install --save-exact @huggingface/diffusers@preview
```

Or, on a page without a bundler:

```html
<script type="module">
  import { DiffusionPipeline, Generator } from "https://cdn.jsdelivr.net/npm/@huggingface/diffusers@0.0.1-preview.1";
</script>
```

- The library is in preview, and its API may change between releases. Keep the exact version pinned.
- It is an ES module for browsers with WebGPU. Recommend Chrome or Edge. Serve the page over HTTPS or from `localhost`.
- It runs in the browser only. In a framework that renders on a server (such as Next.js, Nuxt or SvelteKit), load it in client-only code, for example with `await import("@huggingface/diffusers")` in an event handler.
- For the best performance, users enable `chrome://flags/#enable-unsafe-webgpu` and relaunch the browser. Without the flag, everything works, just slower. Tell users about it; code can't set it.

## Rules

1. **Use only supported repository IDs.** This release loads a curated set of repositories. `SUPPORTED_MODELS` (exported) lists every one, by ID: pipelines (`kind: "pipeline"`, with the allowed `gguf` file names for GGUF repositories), LoRAs (`kind: "lora"`) and tiny autoencoders (`kind: "vae"`). Any other ID throws an error that lists the supported ones. Don't invent IDs or file names.
2. **Check before downloading.** `await Pipeline.checkAvailability(id)` resolves to `{ ok, reason }` without reading weights, and never throws. Show `reason` to the user when `ok` is false.
3. **Load on a user action, and show progress.** Models are several gigabytes. Start `from_pretrained` from a button or similar, not on page load, and show download progress (see [Progress and cancellation](#progress-and-cancellation)).
4. **Run one call at a time per pipeline.** `await` each call before starting the next. Disable the button or queue requests in your app.
5. **Free the GPU.** Call `await pipe.dispose()` when a pipeline is no longer needed, and before loading another large one.
6. **Never hard-code, bundle or store a Hugging Face token.** A gated model (Ideogram 4.6) needs the user's own token, passed as `from_pretrained`'s `token`. Ask for it at runtime (for example, in a password field), and don't write it to `localStorage`, cookies, logs or your source. The library sends it to the Hugging Face Hub only.
7. **Respect the licenses.** Some models and LoRAs are non-commercial (see the table below). Check before building a commercial product.
8. **Keep Diffusers' names.** Options use Python's argument names (`num_inference_steps`, `guidance_scale`, `negative_prompt`, ...) and are passed as one object. Anything that loads or runs returns a promise.

## Models

| Task | Default repository ID | Load with | Returns | Download | Defaults | License |
| --- | --- | --- | --- | ---: | --- | --- |
| Text-to-image | `prism-ml/bonsai-image-ternary-4B-mlx-2bit` | `DiffusionPipeline` | `{ images }` | 3.9 GB | 1024×1024, 4 steps | Apache 2.0 |
| Text-to-image, image editing | `unsloth/Qwen-Image-2.1-Turbo-GGUF` | `DiffusionPipeline` | `{ images }` | 9.3 GB | 1024×1024, 8 steps | Qwen research |
| Text-to-image | `unsloth/flux-3-image-klein-GGUF` | `ModularPipeline` | images array | 13.1 GB | 1024×1024, 16 steps | FLUX Kommunity |
| Text-to-image | `ideogram-ai/Ideogram-4.6-dev-nf4` | `DiffusionPipeline` | `{ images }` | 9.7 GB | 2048×2048, 12 steps | Non-commercial, gated |
| Text-to-image | `carlofkl/DreamLite-mobile` | `DiffusionPipeline` | `{ images }` | 3.6 GB | 1024×1024, 4 steps | CC BY-NC 4.0 |
| Upscaling (1×, 2×, 4×) | `kandinskylab/Kandinsky-ImageSR-2.0-GGUF` | `ModularPipeline` | images array | 4.4 GB | 4×, one step per tile | MIT |
| Text-to-video | `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` | `DiffusionPipeline` | `{ frames }` | 6.7 GB | 480×832, 81 frames, 50 steps | Apache 2.0 |
| Text-to-music | `ACE-Music/acestep-v15-xl-turbo-diffusers` | `DiffusionPipeline` | `{ audios }` | 10.8 GB | 60 s, 8 steps | MIT |

Choosing one:
- **Images:** Bonsai Image is a good default (Apache 2.0, small download). DreamLite is the smallest and quickest, but non-commercial. Qwen-Image is the only one that edits and combines pictures.
- **Variants:** Bonsai Image 1-bit is `prism-ml/bonsai-image-binary-4B-mlx-1bit`. Qwen-Image's base model is `unsloth/Qwen-Image-2.1-GGUF` (40 steps, or 2 with the DMD2 LoRA). For a GGUF repository, `gguf_file` picks a smaller or larger quantization from its list in `SUPPORTED_MODELS`.
- **Few-step LoRAs:** Wan 2.1 takes 4 steps with the CausVid LoRA (`Kijai/WanVideo_comfy`, non-commercial), and Ideogram 4.6 takes 2 with its DMD2 LoRA (non-commercial). At 1024×1024, Ideogram is much faster than at its 2048×2048 default.
- **Loading:** `DiffusionPipeline` and `ModularPipeline` pick the right class for the repository. Importing that class directly (for example `QwenImage21Pipeline`) does the same and lets a bundler drop the others. Every model also loads through `ModularPipeline`; FLUX.3 Klein and Kandinsky ImageSR load only through it, and need `await pipe.load_components()` before the first call.

## A complete page

A page that follows the rules: it loads on a click, checks the device first, shows progress, and runs one call at a time. Recipes below swap in other models.

```html
<button id="run">Generate</button>
<p id="status"></p>
<img id="output" alt="">

<script type="module">
  import { DiffusionPipeline, Generator } from "https://cdn.jsdelivr.net/npm/@huggingface/diffusers@0.0.1-preview.1";

  const model_id = "prism-ml/bonsai-image-ternary-4B-mlx-2bit";
  const [button, status, output] = ["run", "status", "output"].map((id) => document.getElementById(id));
  let pipe = null;

  button.onclick = async () => {
    button.disabled = true; // one call at a time
    try {
      if (!pipe) {
        const { ok, reason } = await DiffusionPipeline.checkAvailability(model_id);
        if (!ok) throw new Error(reason);
        pipe = await DiffusionPipeline.from_pretrained(model_id, {
          // Weights keep streaming during the first call, so this goes on after from_pretrained resolves.
          progress_callback: ({ component, loaded, total }) => {
            if (loaded !== undefined && total) status.textContent = `Downloading ${component}: ${Math.round((100 * loaded) / total)}%`;
          },
        });
      }
      const { images } = await pipe({
        prompt: "An icy Bonsai tree, in a rainy forest with snowy mountains in the background, photo realistic",
        height: 1024,
        width: 1024,
        num_inference_steps: 4,
        generator: new Generator().manual_seed(0),
        progress_callback: (stage, step, total) => {
          if (stage === "denoise" && step !== undefined) status.textContent = `Step ${step} of ${total}`;
        },
      });
      output.src = URL.createObjectURL(await images[0].toBlob());
      status.textContent = "Done";
    } catch (error) {
      status.textContent = error.message;
    } finally {
      button.disabled = false;
    }
  };
</script>
```

## Recipes

Most recipes follow the [launch post](https://huggingface.co/blog/diffusersjs)'s examples. Each is seeded: a seeded `Generator` draws the same noise as PyTorch, so the result is the same every run. They assume page elements named `img`, `video`, `audio`, `input` and `tokenInput`, and a `picture` read as in the [Qwen-Image recipe](#qwen-image-21).

### Text-to-image (Bonsai Image)

```js
import { DiffusionPipeline, Generator } from "@huggingface/diffusers";

const model_id = "prism-ml/bonsai-image-ternary-4B-mlx-2bit";
const { ok, reason } = await DiffusionPipeline.checkAvailability(model_id);
if (!ok) throw new Error(reason);

const pipe = await DiffusionPipeline.from_pretrained(model_id);
const { images } = await pipe({
  prompt: "An icy Bonsai tree, in a rainy forest with snowy mountains in the background, photo realistic",
  height: 1024,
  width: 1024,
  num_inference_steps: 4,
  generator: new Generator().manual_seed(0),
});
img.src = URL.createObjectURL(await images[0].toBlob()); // or: await images[0].save("icy-bonsai.png")
```

The same pattern works for Qwen-Image, Ideogram and DreamLite. Sizes must suit the model: most round `height` and `width` down to the multiple they need, and Ideogram takes multiples of 16 from 256 to 8192 per side, at most 4096×4096 pixels (see the declarations).

### Qwen-Image 2.1

Generate from a prompt, or edit: pass one or more pictures as `image`, and refer to them as "Picture 1", "Picture 2", ... in the prompt.

```js
import { Generator, QwenImage21Pipeline } from "@huggingface/diffusers";

// Pick a smaller or larger quantization with { gguf_file: "qwen-image-2.1-turbo-Q3_K_M.gguf" }.
const pipe = await QwenImage21Pipeline.from_pretrained("unsloth/Qwen-Image-2.1-Turbo-GGUF");
const { images } = await pipe({
  prompt: "A lighthouse on a cliff at dusk, oil painting",
  height: 1024,
  width: 1024,
  generator: new Generator().manual_seed(0),
});

const { images: edited } = await pipe({
  prompt: "Turn Picture 1 into a watercolor painting",
  image: picture, // or images[0]
  generator: new Generator().manual_seed(0),
});
```

A picture is a `RawImage` a pipeline returned, or any `ImageData`-like object (`{ data, width, height, channels? }`), such as one read from a file input (for a URL, pass the `fetch` response's `blob()` to `createImageBitmap`):

```js
const bitmap = await createImageBitmap(input.files[0]);
const context = new OffscreenCanvas(bitmap.width, bitmap.height).getContext("2d");
if (!context) throw new Error("Could not create a 2D canvas context");
context.drawImage(bitmap, 0, 0);
const picture = context.getImageData(0, 0, bitmap.width, bitmap.height);
```

### Qwen-Image in 2 steps (DMD2 LoRA)

```js
import { FlowMatchEulerDiscreteScheduler, Generator, QwenImage21Pipeline } from "@huggingface/diffusers";

const pipe = await QwenImage21Pipeline.from_pretrained("unsloth/Qwen-Image-2.1-GGUF");
await pipe.load_lora_weights("linoyts/Qwen-Image-2.1-DMD2-2steps", {
  weight_name: "pytorch_lora_weights_v1_5.safetensors",
  adapter_name: "dmd2",
});
pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(pipe.scheduler.config, {
  use_dynamic_shifting: false,
  shift: 1,
  shift_terminal: null,
});

const { images } = await pipe({
  prompt: "A red kite over a lake",
  num_inference_steps: 2,
  generator: new Generator().manual_seed(0),
});

pipe.set_adapters("dmd2", 0.8); // change its strength
pipe.unload_lora_weights();      // or remove it
```

### FLUX.3 Klein (modular)

```js
import { Generator, ModularPipeline } from "@huggingface/diffusers";

const pipe = await ModularPipeline.from_pretrained("unsloth/flux-3-image-klein-GGUF");
await pipe.load_components();

const [image] = await pipe({
  prompt: "A quiet street in Kyoto in autumn, red maple leaves, wooden houses, soft evening light, film photo",
  generator: new Generator().manual_seed(0),
  output: "images",
});
```

### Ideogram 4.6 (gated)

The user accepts the model's license on the Hub, then enters a token that can read it.

```js
import { Generator, Ideogram46Pipeline } from "@huggingface/diffusers";

const pipe = await Ideogram46Pipeline.from_pretrained("ideogram-ai/Ideogram-4.6-dev-nf4", {
  token: tokenInput.value, // the user's own token, entered at runtime
});
const { images } = await pipe({
  prompt: "A neon sign that reads 'Open Late' in the window of a rainy diner at night",
  height: 1024,
  width: 1024,
  generator: new Generator().manual_seed(0),
});
```

For 2 steps instead of 12, load the DMD2 LoRA and keep the pipeline's own schedule:

```js
await pipe.load_lora_weights("linoyts/Ideogram-4.6-dev-DMD2-2steps");
const { images } = await pipe({ prompt, height: 1024, width: 1024, num_inference_steps: 2 });
```

### DreamLite

```js
import { DreamLiteMobilePipeline, Generator } from "@huggingface/diffusers";

const pipe = await DreamLiteMobilePipeline.from_pretrained("carlofkl/DreamLite-mobile");
const { images } = await pipe({
  prompt: "A lighthouse on a cliff at dusk, oil painting",
  generator: new Generator().manual_seed(0),
});
```

### Upscaling (Kandinsky ImageSR 2.0)

```js
import { ModularPipeline } from "@huggingface/diffusers";

const pipe = await ModularPipeline.from_pretrained("kandinskylab/Kandinsky-ImageSR-2.0-GGUF");
await pipe.load_components({ dtype: "bfloat16" }); // as in Diffusers; runs in float16 on WebGPU

const [upscaled] = await pipe({ image: picture, upscale_factor: 4, creativity: 4 });
```

There is no prompt. `upscale_factor` is 1 (clean up at the same size), 2 or 4. `creativity`, from 0 to 8, sets how much new detail it may add: lower levels keep fine text and details.

### Text-to-video (Wan 2.1)

```js
import { Generator, WanPipeline, export_to_video } from "@huggingface/diffusers";

const pipe = await WanPipeline.from_pretrained("Wan-AI/Wan2.1-T2V-1.3B-Diffusers");
await pipe.load_lora_weights("Kijai/WanVideo_comfy"); // CausVid

const { frames } = await pipe({
  prompt:
    "A red fox trots from left to right across fresh snow in a quiet birch forest. " +
    "The camera tracks alongside at the fox’s eye level in a single continuous shot. " +
    "Each paw sinks slightly into the snow and kicks up a small puff. " +
    "Nearby birch trunks slide past faster than the distant trees. " +
    "Soft blue winter shadows, warm late-afternoon rim light on the fox’s fur.",
  height: 480,
  width: 832,
  num_frames: 81, // 5 seconds at 16 frames a second; a count that isn't 4k + 1 is rounded down to one
  num_inference_steps: 4,
  guidance_scale: 1,
  generator: new Generator().manual_seed(0),
});

video.src = URL.createObjectURL(await export_to_video(frames[0], undefined, 16)); // MP4 Blob, via WebCodecs
```

`height: 480, width: 832` is the trained size; swap them for a portrait video. A smaller size (for example 256×416) or fewer frames is several times faster. Without the LoRA, use about 30 steps and `guidance_scale: 5`.

### Text-to-music (ACE-Step 1.5)

```js
import { AceStepPipeline, Generator } from "@huggingface/diffusers";

const pipe = await AceStepPipeline.from_pretrained("ACE-Music/acestep-v15-xl-turbo-diffusers");
const { audios } = await pipe({
  prompt: "Intimate indie folk ballad, fingerpicked acoustic guitar, warm male vocals, gentle waltz feel",
  lyrics: "[Verse]\nThe kettle hums a quiet tune\nYour coat still hangs beside the door\n\n[Chorus]\nSo leave the porch light on for me",
  audio_duration: 60, // seconds
  bpm: 76,
  keyscale: "D major",
  generator: new Generator().manual_seed(0),
});
audio.src = URL.createObjectURL(audios[0].toBlob()); // WAV
```

Section tags such as `[Verse]` and `[Chorus]` structure the lyrics. `vocal_language` sets the language they're sung in, and `timesignature` the meter.

## Coming from Python

| Diffusers (Python) | Diffusers.js |
| --- | --- |
| `pipe = WanPipeline.from_pretrained(model_id, torch_dtype=torch.bfloat16)` | `const pipe = await WanPipeline.from_pretrained(model_id, { dtype: "bfloat16" })` |
| `frames = pipe(prompt=prompt, num_frames=33).frames[0]` | `const { frames } = await pipe({ prompt, num_frames: 33 })` |
| `generator=torch.Generator().manual_seed(0)` | `generator: new Generator().manual_seed(0)` |
| `pipe.load_lora_weights(repo_id, weight_name=name)` | `await pipe.load_lora_weights(repo_id, { weight_name: name })` |
| `pipe.scheduler = Scheduler.from_config(pipe.scheduler.config, shift=1)` | `pipe.scheduler = Scheduler.from_config(pipe.scheduler.config, { shift: 1 })` |
| `pipe.enable_model_cpu_offload()` | `pipe.enable_model_cpu_offload()` |
| `export_to_video(frames, "video.mp4", fps=16)` | `await export_to_video(frames[0], "video.mp4", 16)` |

## Outputs

- **`RawImage`**: `data` (`Uint8ClampedArray`), `width`, `height`, `channels`.
  - `await toBlob()` gives a PNG Blob, and `png()` the PNG bytes.
  - `toCanvas()` draws it on a new canvas.
  - `await save(name)` downloads it.
  - `RawImage.from(imageData)` wraps an `ImageData`-like object.
- **Video:** `frames[0]` is an array of `RawImage`, one per frame. `await export_to_video(frames[0], filename?, fps)` returns an H.264 MP4 Blob, and downloads it when given a file name. Pass `fps` (16 for Wan 2.1): the default is 10, as in Diffusers.
- **`RawAudio`**: `audio` (`Float32Array`, channels interleaved), `sampling_rate`, `channels`.
  - `toBlob()` (synchronous) gives a WAV Blob.
  - `await save(name)` downloads it.

## Progress and cancellation

- **Loading:** `from_pretrained(id, { progress_callback })` reports `{ phase, component, loaded, total, fromCache }` events.
  - Weights stream while a call runs, so these events continue after `from_pretrained` resolves, during the first call.
  - Byte progress comes in events with `loaded` (bytes so far) and `total`. Bonsai Image also reports tensor counts, with `processed` instead of `loaded`.
  - The browser caches downloaded weights, so later visits read them from the cache (`fromCache: true`). An interrupted download resumes.
- **Generating:** a call's `progress_callback(stage, step, total)` reports each stage (`"text_encoder"`, `"transformer"`, `"denoise"`, `"vae"`, ...) as it starts, and each denoising step as `("denoise", step, total)`.
- **Cancelling:**
  - Pass an `AbortSignal` as a call's `signal` to stop it between steps. The call rejects with the signal's reason.
  - A `signal` passed to `from_pretrained` stays active for the pipeline's lifetime and stops its weight streams.

## Memory and speed

- Without offloading, every component stays on the GPU after the first call, so later calls skip loading.
- When GPU memory is tight, call `pipe.enable_model_cpu_offload()` before the first call. Each component is freed after its stage and read again from the browser cache next time. To keep one loaded, name it: `pipe._exclude_from_cpu_offload = ["text_encoder"]`.
- Smaller sizes, fewer frames, shorter audio, few-step LoRAs and smaller GGUF quantizations (`gguf_file`) all reduce time and memory.
- The first call is the slowest: it downloads weights and compiles kernels.

## More features

- **Seeds:** `new Generator().manual_seed(42)` draws the same noise as `torch.Generator().manual_seed(42)`. `new Generator("mps")` matches Apple's MPS backend.
- **LoRA:**
  - `await pipe.load_lora_weights(repo, { weight_name, adapter_name })` loads an adapter, and `pipe.set_adapters(name, scale)` sets its strength.
  - `pipe.unload_lora_weights()` removes it.
  - Supported LoRAs are in `SUPPORTED_MODELS` with `kind: "lora"`.
- **Schedulers:** `pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(pipe.scheduler.config, { shift: 1 })`, as in Diffusers. The library includes `FlowMatchEulerDiscreteScheduler` and `UniPCMultistepScheduler`.
- **Live previews (Qwen-Image):**
  - Pass `callback_on_step_end` with `callback_on_step_end_tensor_inputs: ["latents"]` to get the latents after each step.
  - `await pipe.decode_latents(latents, { height, width, vae })` turns them into an image.
  - The tiny autoencoder `madebyollin/taeqi2_1` (`AutoencoderTiny.from_pretrained`) makes this cheap.
- **First-block cache (Wan):** `pipe.transformer.enable_cache(new FirstBlockCacheConfig({ threshold: 0.05 }))` skips work in steps that change little.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `<id> is not a supported pipeline; supported: ...` | Use an ID from `SUPPORTED_MODELS`. |
| `unsupported gguf_file` | Use a file name from that repository's `gguf` list in `SUPPORTED_MODELS`. |
| `checkAvailability` returns `ok: false` | Show `reason`: usually no WebGPU, or a GPU without the features the model needs. Suggest Chrome or Edge. |
| `Call load_components() before generating` | A `ModularPipeline` needs `await pipe.load_components()` after `from_pretrained`. |
| `<repo> is gated: accept its terms on the Hub, then pass an access token ...` | The user accepts the model's license on the Hub and enters a token that can read it, passed as `token`. |
| Out of memory, or the GPU device is lost | Dispose other pipelines, enable CPU offload, or use a smaller size or quantization. |
| Slow generation | Suggest the `chrome://flags/#enable-unsafe-webgpu` flag, a smaller size, or a few-step LoRA. |

## Links

- Launch post: https://huggingface.co/blog/diffusersjs
- Demo: https://huggingface.co/spaces/webgpu-kernels/diffusers.js
- Issues and feature requests: https://github.com/huggingface/diffusers.js/issues
