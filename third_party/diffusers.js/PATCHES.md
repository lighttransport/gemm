# Local patches to vendored diffusers.js

Base: `lighttransport/diffusers.js` @ `a2c0d11b62848cece045ff0f681ba96fdcb4a0f6`
("Introducing Diffusers.js"), fork of `huggingface/diffusers.js`.
Package: `@huggingface/diffusers@0.0.1-preview.1`.

This tree is vendored under `third_party/diffusers.js` in the pixal3d repo for
offscreen (headless Chrome / Node) WebGPU execution of Qwen-Image 2.1 on an
RX 9070 XT. Keep patches minimal, one per heading, and note them here.

## 1. Self-contained bundle usable on Node 22 (`build.mjs`)

Upstream `build.ts` sets esbuild `packages: "external"`, so `dist/index.js`
keeps bare `@huggingface/kernels|jinja|tokenizers` imports — unusable from a
plain static page without an import map — and `npm run build` shells out to
`node --experimental-strip-types build.ts`, which fails on the system Node
22.22.1 (`ERR_NO_TYPESCRIPT`; the build succeeds on Node 26).

`build.mjs` (new file, upstream `build.ts` untouched) drives esbuild
directly, bundles all dependencies, and accepts a `browser|node` flavor
argument for the Phase-4 Node build. Build with any Node ≥ 22:

```
npm install
node build.mjs          # dist/index.js     (browser)
node build.mjs node     # dist/index.node.js (node, Phase 4)
```

`build.mjs` also carries the `@huggingface/kernels` submission-chunking
esbuild plugin for patch #4 below, so the dependency tree itself stays
unmodified and the patch survives a fresh `npm install`.

## 2. Node runtime: filesystem IO, local snapshots, device shim hook

Upstream is browser-only in three places: `src/utils/io/file-io.ts` re-exports
`file-io.browser.ts` (local paths throw), `getPipelineIo()` always returns the
HTTP reader (`resolveUrlResource` requires a page `location`), and
`pipelineDevice()` reads `globalThis.navigator?.gpu` with a browser-only
reason. Kernels are already supplied-device capable
(`createContext({device, adapter, gpu})`), and `RawImage.save()` already
branches on `isNodeRuntime()` — it just reaches the throwing stub.

Changes:

- `src/utils/io/file-io.node.ts` (new): fs implementation of
  `openFileByteSource` (FileHandle pread ranges, `size` from `stat`),
  `pathExists`, `writeFile`, plus a new `readTextFile` (stubbed in
  `file-io.browser.ts` for interface parity).
- `src/utils/model-io/node-resource-reader.ts` (new): a `ResourceRootIo` for
  local roots — text/JSON via `readTextFile`, safetensors via
  `openSafeTensorsLazyWithSource` over the fs byte source. No `node:*`
  imports, so it bundles in the browser build too (and throws there).
- `src/pipelines/pipeline-runtime.ts`: `getPipelineIo()` now dispatches per
  root — HTTP roots keep the existing reader/cache, other roots use the node
  reader. `pipelineDevice()`'s no-WebGPU reason names the Node fix.
- `src/utils/io/resource-url.ts`: `resolveUrlResource` joins local roots on
  disk when there is no page `location` (Node); browser relative-URL
  resolution is unchanged.
- `build.mjs`: the `node` flavor aliases `file-io.ts` to `file-io.node.ts`
  (esbuild plugin); the browser flavor is untouched.

Node usage additionally shimms `navigator.gpu` from a Dawn implementation
(e.g. the `webgpu` npm package) before loading the library; the drivers in
`tools/diffusersjs/` do this. The safetensors cache already no-ops without
IndexedDB.

## 3. Debug toggle: disable Qwen-Image prefix-cache graph switch

`qwen-image21-transformer.ts` gained an opt-in
`globalThis.__qwenImageNoPrefixCache` check: when set, the joint step does
not mark the prefix cached and drops the prepared image-only graph, so every
step reruns the joint graph. Used to bisect device-loss failures between the
full and prefix-cached graphs during bring-up. Off by default; no behavior
change when unset.

## 4. Bound per-submission GPU work in compiled kernel graphs (`build.mjs`)

**Symptom.** At 512x512 the Qwen-Image 2.1 joint transformer graph is a
single WebGPU command buffer of ~726 compute dispatches (the 256x256 graph’s
equivalent takes ~1.4 s; the 512x512 graph takes ~6 s). On Linux amdgpu the
default per-submission GPU lockup/hung-job timeout is 2000 ms, so the driver
resets the ring (`amdgpu: ring gfx timeout` in dmesg) while that job is still
running; the next WebGPU call then fails with `VK_ERROR_DEVICE_LOST` /
mapping error. The same failure was misdiagnosed earlier as a `shader-f16`
problem; 256x256 and 512x512 both run with the normal feature set enabled.

**Fix.** `@huggingface/kernels` already knows how to split a compiled program
sequence at steps whose pass metadata has `submitAfter: true`
(`co()`/`runMergedSteps`). Patch #4 adds an esbuild `onLoad` plugin in
`build.mjs` that rewrites `co()` in `node_modules/@huggingface/kernels/index.js`
so it also cuts a new command buffer every 64 compute dispatches (while still
honoring existing `submitAfter` markers). The runtime submits each chunk and
waits for it, keeping queue order and results unchanged while every
`vkQueueSubmit` stays well under the watchdog.

**Verification.** At 256x256 the output PNG is byte-identical before/after the
patch (`sha256 41b7760b…`, f32 variant); 512x512 and 384x384 full 8-step
Turbo generations now complete, and 512x512 repeated runs are byte-identical.
