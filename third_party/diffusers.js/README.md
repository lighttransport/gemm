# Diffusers.js: local image, video and music generation in your browser

Run diffusion models locally with WebGPU. Diffusers.js brings the
[Hugging Face Diffusers](https://huggingface.co/docs/diffusers/) API to JavaScript,
with custom WebGPU kernels from [`@huggingface/kernels`](https://www.npmjs.com/package/@huggingface/kernels).
Building an app with a coding agent? Point it at [AGENTS.md](AGENTS.md).

## Installation

```sh
npm install --save-exact @huggingface/diffusers@preview
```

## Quickstart

Load a checkpoint from the Hugging Face Hub with `from_pretrained`, then call the
pipeline with a prompt. This example generates a 512 × 512 image with FLUX.2 Klein.

```js
import { DiffusionPipeline, Generator } from "@huggingface/diffusers";

const model = "prism-ml/bonsai-image-ternary-4B-mlx-2bit";
const pipe = await DiffusionPipeline.from_pretrained(model);

const { images } = await pipe({
  prompt: "A lighthouse on a cliff at dusk, oil painting",
  height: 512,
  width: 512,
  generator: new Generator().manual_seed(0),
});

await images[0].save("lighthouse.png");
```

Reuse the pipeline for more prompts. Await each call before starting the next one.
When you're done, call `await pipe.dispose()` to release GPU memory.

## Pipelines

A **pipeline** connects the **models** that encode your inputs, denoise a sample and
decode the result. A **scheduler** controls how the sample changes at each step.
You can use the checkpoint defaults or swap compatible components.

| Task | Pipeline | Supported checkpoints |
| --- | --- | --- |
| Text to image | [Flux2KleinPipeline](src/pipelines/flux2/flux2-klein-pipeline.ts) | [Bonsai FLUX.2 Klein](src/pipelines/flux2/checkpoints.ts) |
| Text to image | [DreamLiteMobilePipeline](src/pipelines/dreamlite/dreamlite-mobile-pipeline.ts) | [DreamLite Mobile](src/pipelines/dreamlite/checkpoints.ts) |
| Text to image | [Ideogram46Pipeline](src/pipelines/ideogram4_6/pipeline_ideogram4_6.ts) | [Ideogram 4.6](src/pipelines/ideogram4_6/checkpoints.ts) |
| Image generation and editing | [QwenImage21Pipeline](src/pipelines/qwenimage21/qwen-image21-pipeline.ts) | [Qwen-Image 2.1 and Turbo](src/pipelines/qwenimage21/checkpoints.ts) |
| Text to video | [WanPipeline](src/pipelines/wan/wan-pipeline.ts) | [Wan 2.1](src/pipelines/wan/checkpoints.ts) |
| Text to music | [AceStepPipeline](src/pipelines/ace_step/ace-step-pipeline.ts) | [ACE-Step 1.5](src/pipelines/ace_step/checkpoints.ts) |
| Text to image | [Flux3DistilledModularPipeline](src/modular_pipelines/flux3/modular_pipeline.ts) | [FLUX.3 Klein](src/modular_pipelines/flux3/checkpoints.ts) |
| Image upscaling | [KandinskyImageSRModularPipeline](src/modular_pipelines/kandinsky_imagesr/modular_pipeline.ts) | [Kandinsky ImageSR](src/modular_pipelines/kandinsky_imagesr/checkpoints.ts) |

Use [`DiffusionPipeline`](src/pipelines/pipeline_utils.ts) to select a standard pipeline by
checkpoint. If you only need one family, import its class directly so your bundler
can drop the others. For [`ModularPipeline`](src/modular_pipelines/modular_pipeline.ts), call
`await pipe.load_components()` after `from_pretrained`. Use `pipe.update_components()`
to supply replacements.

See [`SUPPORTED_MODELS`](src/loaders/registry.ts) for the full registry,
including adapters and autoencoders, and the [API reference](index.d.ts)
for options and return types.

## Running in the browser

Serve your app over HTTPS or localhost in a browser with WebGPU enabled. The first
run can download several gigabytes of weights. Before loading a model, you can
check whether the device supports it.

```js
const support = await DiffusionPipeline.checkAvailability(model);
if (!support.ok) throw new Error(support.reason);
```

The pipeline loads its kernels from the Hugging Face Hub at
[pinned revisions](src/kernels/revisions.ts).

## Development

Use Node.js 22.14 or later. In the standalone Diffusers.js repository, run

```sh
npm install
npm run build
```

`npm run build` type-checks the source and bundles it into `dist/index.js`.

### Adding a pipeline

1. Define the model configuration, weight shapes and graph together, as in the
   [Ideogram transformer](src/models/transformers/transformer_ideogram4_6.ts).
2. Assemble the components in a [pipeline](src/pipelines/ideogram4_6/pipeline_ideogram4_6.ts)
   and list supported checkpoints in [`checkpoints.ts`](src/pipelines/ideogram4_6/checkpoints.ts).
   Ideogram reuses the [Qwen3-VL text encoder](src/models/text_encoders/qwen3_vl.ts)
   and [FLUX.2 autoencoder](src/models/autoencoders/autoencoder_kl_flux2.ts).
   Its [modular pipeline](src/modular_pipelines/ideogram4_6/modular_pipeline.ts)
   delegates generation to the same pipeline.
3. Add the checkpoints to the [registry](src/loaders/registry.ts), register the class
   in the [pipeline factories](src/pipelines/registry.ts) and export it from the [entry point](src/index.ts).
4. Document the [public API](index.d.ts) and compare a seeded
   run against the Python pipeline.

## License

Diffusers.js is licensed under [Apache 2.0](LICENSE). The GGUF decoders and IQ
tables derived from llama.cpp use the [MIT license](src/utils/gguf/LICENSE.ggml).
Each model and adapter has its own license.
