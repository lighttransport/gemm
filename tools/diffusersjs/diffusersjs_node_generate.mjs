// Pure-Node Qwen-Image 2.1 generation with vendored diffusers.js on WebGPU
// (Dawn, via the `webgpu` npm package). No Chrome.
//
//   node tools/diffusersjs/diffusersjs_node_generate.mjs \
//     --model ~/models/qimg-21 --prompt "a red apple" --width 256 --height 256 \
//     --steps 8 --seed 42 --out tmp/diffusersjs/node-apple.png
//
// `--model` may be a supported HF repo id (downloads over HTTP each run; the
// Node HTTP reader has no persistent cache) or a local diffusers snapshot
// directory such as ~/models/qimg-21 (the BF16 Qwen/Qwen-Image-2.1 layout),
// which streams from disk. Local reuse is the fast path on this machine.
//
// Setup (once):  npm --prefix tools/diffusersjs install
//                node tools/diffusersjs/node_modules/webgpu/build/postinstall.js
//                node third_party/diffusers.js/build.mjs node
//
// Stdout progress lines match diffusersjs_generate.mjs (webgpu:/timing:).
import { writeFileSync, mkdirSync, readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";

const args = process.argv.slice(2);
const arg = (name, fallback = undefined) => {
  const i = args.indexOf(name);
  return i >= 0 && i + 1 < args.length ? args[i + 1] : fallback;
};

// Minimal .npy float32/float64 reader (C order) for --initial-latents.
function readNpy(path) {
  const buf = readFileSync(path);
  if (buf.toString("latin1", 0, 6) !== "\x93NUMPY") throw new Error(`${path}: not an .npy file`);
  const major = buf[6];
  const headerLen = major === 1 ? buf.readUInt16LE(8) : buf.readUInt32LE(8);
  const headerStart = major === 1 ? 10 : 12;
  const header = buf.toString("latin1", headerStart, headerStart + headerLen);
  const descr = /'descr':\s*'([^']+)'/.exec(header)?.[1];
  const shape = JSON.parse(("[" + /'shape':\s*\(([^)]*)\)/.exec(header)?.[1] + "]").replace(/,\s*\]/, "]"));
  if (/'fortran_order':\s*True/.test(header)) throw new Error(`${path}: Fortran-order arrays are not supported`);
  const dataStart = headerStart + headerLen;
  const count = shape.reduce((a, b) => a * b, 1);
  const out = new Float32Array(count);
  if (descr === "<f4") {
    for (let i = 0; i < count; i++) out[i] = buf.readFloatLE(dataStart + i * 4);
  } else if (descr === "<f8") {
    for (let i = 0; i < count; i++) out[i] = buf.readDoubleLE(dataStart + i * 8);
  } else {
    throw new Error(`${path}: unsupported dtype ${descr}`);
  }
  return { data: out, shape };
}

function writeNpyF32(path, data, shape) {
  const header = `{'descr': '<f4', 'fortran_order': False, 'shape': (${shape.join(", ")}${shape.length === 1 ? "," : ""}), }`;
  const preamble = 10;
  const pad = (64 - ((preamble + header.length + 1) % 64)) % 64;
  const headerStr = header + " ".repeat(pad) + "\n";
  const out = Buffer.alloc(preamble + headerStr.length + data.length * 4);
  out.write("\x93NUMPY", 0, "latin1");
  out[6] = 1; out[7] = 0;
  out.writeUInt16LE(headerStr.length, 8);
  out.write(headerStr, preamble, "latin1");
  let off = preamble + headerStr.length;
  for (let i = 0; i < data.length; i++, off += 4) out.writeFloatLE(data[i], off);
  writeFileSync(path, out);
}

// Expose Dawn as navigator.gpu before the library loads: kernels'
// createContext() picks the adapter up from there (no DOM in Node).
const { create } = await import("webgpu");
const gpu = create([]);
Object.defineProperty(globalThis, "navigator", {
  value: { ...(globalThis.navigator ?? {}), gpu },
  configurable: true,
});
// Dawn's Node bindings do not install the WebGPU global constants the
// kernels library references (GPUBufferUsage & friends); supply the standard
// values (WebGPU spec) for any that are missing.
const GPU_CONSTANTS = {
  GPUBufferUsage: { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 },
  GPUTextureUsage: { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16, CANVAS_CONFIGURATION: 32 },
  GPUShaderStage: { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 },
  GPUMapMode: { READ: 1, WRITE: 2 },
  GPUColorWrite: { RED: 1, GREEN: 2, BLUE: 4, ALPHA: 8, ALL: 15 },
  GPULoadOp: { LOAD: "load", CLEAR: "clear" },
  GPUStoreOp: { STORE: "store", DISCARD: "discard" },
  GPUIndexFormat: { UINT16: "uint16", UINT32: "uint32" },
  GPUPrimitiveTopology: { "point-list": "point-list", "line-list": "line-list", "line-strip": "line-strip", "triangle-list": "triangle-list", "triangle-strip": "triangle-strip" },
  GPUVertexFormat: {},
  GPUBlendFactor: { ZERO: "zero", ONE: "one", SRC: "src", "ONE-MINUS-SRC": "one-minus-src", SRC_ALPHA: "src-alpha", "ONE-MINUS-SRC-ALPHA": "one-minus-src-alpha", DST: "dst", "ONE-MINUS-DST": "one-minus-dst", DST_ALPHA: "dst-alpha", "ONE-MINUS-DST-ALPHA": "one-minus-dst-alpha", SRC_ALPHA_SATURATED: "src-alpha-saturated" },
  GPUTextureViewDimension: { "1d": "1d", "2d": "2d", "2d-array": "2d-array", cube: "cube", "cube-array": "cube-array", "3d": "3d" },
  GPUTextureDimension: { "1d": "1d", "2d": "2d", "3d": "3d" },
  GPUTextureFormat: {},
  GPUQueryType: { OCCLUSION: "occlusion", TIMESTAMP: "timestamp" },
  GPUMemoryHeapProperty: { DEVICE_LOCAL: 1, FOLLOWED_BY_HOST_VISIBLE: 2 },
};
for (const [name, value] of Object.entries(GPU_CONSTANTS)) {
  if (globalThis[name] === undefined) globalThis[name] = value;
}

const { QwenImage21Pipeline, Generator } = await import(
  "../../third_party/diffusers.js/dist/index.node.js");

const model = arg("--model", "unsloth/Qwen-Image-2.1-Turbo-GGUF");
const ggufFile = arg("--gguf-file", null);
const isLocal = model.startsWith("/") || model.startsWith("~") || model.startsWith(".");
const modelPath = isLocal ? resolve(model.replace(/^~/, process.env.HOME)) : model;

const t0 = Date.now();
let lastStepAt = null;
const lastLoadPct = new Map();
const stageMarks = [];
const mark = (stage) => {
  const at = Date.now() - t0;
  stageMarks.push({ stage, at_ms: at });
  console.log(`webgpu: stage ${stage}`);
};

const avail = await QwenImage21Pipeline.checkAvailability(
  modelPath, ggufFile ? { gguf_file: ggufFile } : {});
console.log(`webgpu: availability ok=${avail.ok}${avail.reason ? " reason=" + avail.reason : ""}`);
if (!avail.ok) process.exit(2);
if (args.includes("--check-only")) process.exit(0);

const pipe = await QwenImage21Pipeline.from_pretrained(modelPath, {
  ...(ggufFile ? { gguf_file: ggufFile } : {}),
  progress_callback: (ev) => {
    if (ev.loaded != null && ev.total) {
      const pct = Math.round((100 * ev.loaded) / ev.total);
      const key = ev.component ?? "?";
      if (lastLoadPct.get(key) !== pct) {
        lastLoadPct.set(key, pct);
        console.log(`webgpu: load ${key} ${pct}%${ev.fromCache ? " (cache)" : ""}`);
      }
    }
  },
});
pipe.enable_model_cpu_offload();

let finalLatents = null;
const captureLatents = args.includes("--save-latents") || arg("--output-type") === "latent";
const call = {
  prompt: arg("--prompt", "a red apple on a white table, soft studio light"),
  height: Number(arg("--height", "256")),
  width: Number(arg("--width", "256")),
  generator: new Generator().manual_seed(Number(arg("--seed", "42"))),
  progress_callback: (stage, step, total) => {
    if (stage === "denoise") {
      const now = Date.now();
      const ms = lastStepAt ? now - lastStepAt : null;
      lastStepAt = now;
      console.log(`webgpu: step ${step}/${total}${ms != null ? ` ${ms} ms` : ""}`);
    } else {
      mark(stage);
    }
  },
};
if (arg("--steps")) call.num_inference_steps = Number(arg("--steps"));
if (arg("--sigmas")) call.sigmas = arg("--sigmas").split(",").map(Number);
if (arg("--output-type")) call.output_type = arg("--output-type");
if (arg("--initial-latents")) call.latents = readNpy(resolve(arg("--initial-latents"))).data;
if (captureLatents) {
  call.callback_on_step_end = (p, step, timestep, kwargs) => {
    if (kwargs?.latents) finalLatents = kwargs.latents;
    return undefined;
  };
  call.callback_on_step_end_tensor_inputs = ["latents"];
}
if (arg("--negative")) {
  call.negative_prompt = arg("--negative");
  call.true_cfg_scale = Number(arg("--true-cfg", "4"));
}

const tCall = Date.now();
mark("call_start");
const { images } = await pipe(call);
mark("decode_done");
const stageEvents = [];
for (let i = 0; i < stageMarks.length; i++) {
  const cur = stageMarks[i], next = stageMarks[i + 1];
  if (["call_start", "text_encoder", "transformer", "vae", "decode_done"].includes(cur.stage)) {
    stageEvents.push({ stage: cur.stage, at_ms: cur.at_ms,
      duration_ms: next ? next.at_ms - cur.at_ms : null });
  }
}
const genMs = Date.now() - tCall;
console.log(`timing: diffusers.js total ${((Date.now() - t0) / 1000).toFixed(3)} s`);
console.log(`timing: diffusers.js call (image generation) ${(genMs / 1000).toFixed(3)} s`);
console.log("webgpu: stage-timings " + JSON.stringify({ call_ms: genMs, stages: stageEvents }));

const out = resolve(arg("--out", "tmp/diffusersjs/node-out.png"));
mkdirSync(dirname(out), { recursive: true });
const image = Array.isArray(images) ? images[0] : images;
if (image instanceof Float32Array) {
  const w = Number(arg("--width", "256")), h = Number(arg("--height", "256"));
  const channels = image.length / ((h / 16) * (w / 16));
  writeNpyF32(out.replace(/\.png$/, ".latents.npy"), image, [image.length / channels, channels]);
  console.log(`webgpu: wrote latents ${out.replace(/\.png$/, ".latents.npy")} (${image.length} floats)`);
} else {
  if (finalLatents) writeNpyF32(out.replace(/\.png$/, ".latents.npy"), finalLatents, [finalLatents.length / 64, 64]);
  writeFileSync(out, image.png());
  console.log(`webgpu: wrote ${out} (${image.width}x${image.height})`);
}
if (finalLatents && image instanceof Float32Array) {
  writeNpyF32(out.replace(/\.png$/, ".latents.npy"), finalLatents, [finalLatents.length / 64, 64]);
}
await pipe.dispose();
