// Offscreen Qwen-Image 2.1 generation with vendored diffusers.js on WebGPU,
// driven through headless Chrome (no display, no page interaction).
//
//   node tools/diffusersjs/diffusersjs_generate.mjs \
//     --prompt "a red apple on a white table, soft studio light" \
//     --width 256 --height 256 --seed 42 --out tmp/diffusersjs/apple.png
//
// Options:
//   --model <hf-repo-id>     default unsloth/Qwen-Image-2.1-Turbo-GGUF
//   --gguf-file <name>       default qwen-image-2.1-turbo-Q4_K_M.gguf
//   --negative <text>        --true-cfg <n> (default 4 when negative set)
//   --steps <n>              forwarded; Turbo checkpoints ignore it (saved sigmas)
//   --sigmas <a,b,...>       override the sigma schedule (e.g. "1" for one step)
//   --seed <n>               default 42
//   --chrome <path>          default /usr/bin/google-chrome
//   --profile <dir>          persistent Chrome profile (weight cache lives here;
//                            default tmp/diffusersjs-profile)
//   --timeout <seconds>      default 1800 (first run downloads ~14 GB)
//   --initial-latents <npy>  start from a PyTorch prepare_latents dump (parity)
//   --save-latents           also save final packed latents as <out>.latents.npy
//   --output-type latent     return final latents instead of decoding to PNG
//   --repeat <n>             run n seeds (seed + i), writing <out>.0.png, ...
//   Diagnostics: --strip-features <csv>, --kernel-debug,
//                --debug-timestamps, --no-prefix-cache, --port <n>
//
// Stdout carries machine-readable progress lines the demo server understands:
//   webgpu: stage <name> | webgpu: load <component> <pct>% |
//   webgpu: step <i>/<n> [x ms] | timing: <label> <s> s
import { createServer } from "node:http";
import { readFileSync, writeFileSync, mkdirSync, existsSync } from "node:fs";
import { dirname, join, resolve, extname } from "node:path";
import { fileURLToPath } from "node:url";
import puppeteer from "puppeteer-core";

export const REPO = resolve(dirname(fileURLToPath(import.meta.url)), "../..");

// Minimal .npy float32/float64 reader (C order) for --initial-latents, so a
// WebGPU run can start from the exact noise a PyTorch reference dumped.
function readNpy(path) {
  const buf = readFileSync(path);
  if (buf.toString("latin1", 0, 6) !== "\x93NUMPY") throw new Error(`${path}: not an .npy file`);
  const major = buf[6];
  const headerLen = major === 1 ? buf.readUInt16LE(8) : buf.readUInt32LE(8);
  const headerStart = major === 1 ? 10 : 12;
  const header = buf.toString("latin1", headerStart, headerStart + headerLen);
  const descr = /'descr':\s*'([^']+)'/.exec(header)?.[1];
  const shape = JSON.parse(("[" + /'shape':\s*\(([^)]*)\)/.exec(header)?.[1] + "]").replace(/,\s*\]/, "]"));
  const fortran = /'fortran_order':\s*(True|False)/.exec(header)?.[1] === "True";
  if (fortran) throw new Error(`${path}: Fortran-order arrays are not supported`);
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

// Minimal .npy writer for float32 latents captured from the pipeline.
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

function arg(name, fallback = undefined) {
  const i = process.argv.indexOf(name);
  return i >= 0 && i + 1 < process.argv.length ? process.argv[i + 1] : fallback;
}

export async function generate(opts) {
  const distDir = join(REPO, "third_party/diffusers.js/dist");
  if (!existsSync(join(distDir, "index.js"))) {
    throw new Error(`vendored diffusers.js not built: ${join(distDir, "index.js")} missing (run: node third_party/diffusers.js/build.mjs)`);
  }
  const runnerHtml = readFileSync(join(REPO, "web/diffusers_qwen21.html"));
  const server = createServer((req, res) => {
    const url = new URL(req.url, "http://127.0.0.1");
    if (url.pathname === "/" || url.pathname === "/runner.html") {
      res.writeHead(200, { "content-type": "text/html; charset=utf-8" });
      res.end(runnerHtml);
    } else if (url.pathname.startsWith("/vendor/")) {
      const file = join(distDir, url.pathname.slice("/vendor/".length));
      if (!file.startsWith(distDir) || !existsSync(file)) {
        res.writeHead(404); res.end("not found"); return;
      }
      res.writeHead(200, { "content-type": "text/javascript; charset=utf-8" });
      res.end(readFileSync(file));
    } else {
      res.writeHead(404); res.end("not found");
    }
  });
  // Fixed port: the weight cache is an IndexedDB origin store, so an
  // ephemeral port per run would re-download ~8 GB every run (and litter
  // the profile with one origin per run).
  const listenPort = opts.port ?? 18765;
  await new Promise((r) => server.listen(listenPort, "127.0.0.1", r));
  const port = server.address().port;

  const profile = resolve(opts.profile);
  mkdirSync(profile, { recursive: true });
  const browser = await puppeteer.launch({
    executablePath: opts.chrome,
    headless: true,
    protocolTimeout: 0,
    userDataDir: profile,
    args: [
      "--no-sandbox",
      // Headless Chrome has no display server; these enable WebGPU on the
      // Vulkan/RADV adapter (--enable-unsafe-webgpu also exposes optional
      // subgroup-matrix adapters when the driver advertises them).
      "--enable-unsafe-webgpu",
      "--use-angle=vulkan",
      "--enable-features=Vulkan",
      "--disable-gpu-sandbox",
      "--window-size=1280,800",
    ],
  });
  const t0 = Date.now();
  let lastStepAt = null;
  const wallT0 = Date.now();
  const events = [];
  const lastLoadPct = new Map();
  let timedStage = null;
  let timedStageAt = null;
  const timedStages = new Set(["text_encoder", "transformer", "vae", "decode_done"]);
  try {
    const page = await browser.newPage();
    // Diagnostic only: --strip-features shader-f16 selects f32 kernel variants.
    // Not needed for stability (the 512x512 ring timeout was a command-buffer
    // size issue fixed in vendored diffusers.js patch #4).
    const strip = opts.stripFeatures ?? [];
    if (strip.length) {
      await page.evaluateOnNewDocument((strip) => {
        const orig = GPUAdapter.prototype.requestDevice;
        GPUAdapter.prototype.requestDevice = function (desc = {}) {
          const d = { ...desc, requiredFeatures: (desc.requiredFeatures ?? []).filter((f) => !strip.includes(f)) };
          return orig.apply(this, [d]);
        };
      }, strip);
    }
    if (opts.kernelDebug) {
      // Log every compute pipeline created and dispatch recorded, so the last
      // entries before a VK_ERROR_DEVICE_LOST name the hanging kernel.
      await page.evaluateOnNewDocument(() => {
        const labels = new WeakMap();
        let dispatchCount = 0;
        let submitCount = 0;
        const tt = () => performance.now().toFixed(1);
        const origCreate = GPUDevice.prototype.createComputePipeline;
        GPUDevice.prototype.createComputePipeline = function (desc) {
          console.log(`KERNELDBG@${tt()}: create ${desc.label ?? "?"}`);
          return origCreate.apply(this, [desc]);
        };
        if (GPUDevice.prototype.createComputePipelineAsync) {
          const origCreateAsync = GPUDevice.prototype.createComputePipelineAsync;
          GPUDevice.prototype.createComputePipelineAsync = function (desc) {
            console.log(`KERNELDBG@${tt()}: createAsync ${desc.label ?? "?"}`);
            return origCreateAsync.apply(this, [desc]);
          };
        }
        const origSubmit = GPUQueue.prototype.submit;
        GPUQueue.prototype.submit = function (buffers) {
          console.log(`KERNELDBG@${tt()}: submit #${++submitCount} buffers=${buffers.length} dispatchesSoFar=${dispatchCount}`);
          return origSubmit.apply(this, [buffers]);
        };
        const origSet = GPUComputePassEncoder.prototype.setPipeline;
        GPUComputePassEncoder.prototype.setPipeline = function (p) {
          labels.set(this, p.label ?? "?");
          return origSet.apply(this, [p]);
        };
        const origDispatch = GPUComputePassEncoder.prototype.dispatchWorkgroups;
        GPUComputePassEncoder.prototype.dispatchWorkgroups = function (x, y, z) {
          dispatchCount++;
          console.log(`KERNELDBG@${tt()}: dispatch ${labels.get(this) ?? "?"} ${x},${y ?? 1},${z ?? 1}`);
          return origDispatch.apply(this, [x, y, z]);
        };
      });
    }
    page.on("console", (msg) => {
      const text = msg.text();
      if (text.startsWith("KERNELDBG:") || text.startsWith("KERNELDBG@")) {
        writeFileSync(opts.out + ".kernels.log", text + "\n", { flag: "a" });
        return;
      }
      if (!text.startsWith("DIFFUSERSJS:")) return;
      let ev;
      try { ev = JSON.parse(text.slice("DIFFUSERSJS:".length)); } catch { return; }
      events.push(ev);
      if (ev.type === "stage") {
        if (timedStage && ev.elapsed_s != null) {
          // Print before the next stage line so the server's timing parser
          // attributes it to the stage that just finished.
          console.log(`timing: diffusers.js ${timedStage} ${(ev.elapsed_s - timedStageAt).toFixed(3)} s`);
        }
        if (timedStages.has(ev.stage) && ev.elapsed_s != null) {
          timedStage = ev.stage;
          timedStageAt = ev.elapsed_s;
        } else {
          timedStage = null;
          timedStageAt = null;
        }
        if (opts.debugTimestamps) {
          console.log(`webgpu-debug: stage ${ev.stage} wall+${((Date.now() - wallT0) / 1000).toFixed(2)}s page+${ev.elapsed_s?.toFixed(2)}s`);
        }
        console.log(`webgpu: stage ${ev.stage}`);
      } else if (ev.type === "load" && ev.loaded != null && ev.total) {
        const pct = Math.round((100 * ev.loaded) / ev.total);
        const key = ev.component ?? "?";
        if (lastLoadPct.get(key) !== pct) {
          lastLoadPct.set(key, pct);
          console.log(`webgpu: load ${key} ${pct}%${ev.fromCache ? " (cache)" : ""}`);
        }
      } else if (ev.type === "step" && ev.step != null) {
        const now = Date.now();
        const ms = lastStepAt ? now - lastStepAt : null;
        lastStepAt = now;
        if (opts.debugTimestamps) {
          console.log(`webgpu-debug: step ${ev.step}/${ev.total} wall+${((now - wallT0) / 1000).toFixed(2)}s page+${ev.elapsed_s?.toFixed(2)}s`);
        }
        console.log(`webgpu: step ${ev.step}/${ev.total}${ms != null ? ` ${ms} ms` : ""}`);
      } else if (ev.type === "availability") {
        console.log(`webgpu: availability ok=${ev.ok}${ev.reason ? " reason=" + ev.reason : ""}`);
      } else if (ev.type === "done") {
        if (timedStage && ev.elapsed_s != null) {
          console.log(`timing: diffusers.js ${timedStage} ${(ev.elapsed_s - timedStageAt).toFixed(3)} s`);
          timedStage = null;
        }
        console.log(`timing: diffusers.js total ${(ev.elapsed_s).toFixed(3)} s`);
        console.log(`timing: diffusers.js call (image generation) ${(ev.call_ms / 1000).toFixed(3)} s`);
      }
    });
    page.on("pageerror", (e) => console.log(`webgpu: pageerror ${String(e)}`));
    await page.goto(`http://127.0.0.1:${port}/runner.html`, { waitUntil: "load", timeout: 60000 });
    await page.waitForFunction(() => window.__diffusersReady === true, { timeout: 60000 });

    // Fire-and-poll: a generation (download + denoise) far outlives any single
    // CDP evaluate, so start it detached and poll for completion.
    const runOnce = async (seed) => {
      const latentsB64 = opts.initialLatents
        ? Buffer.from(readNpy(opts.initialLatents).data.buffer).toString("base64") : null;
      await page.evaluate((o) => {
        window.__result = null;
        window.__error = null;
        window.__runDiffusersQwen21(o)
          .then((r) => { window.__result = r; })
          .catch((e) => { window.__error = String(e?.stack ?? e); });
      }, {
        model: opts.model,
        gguf_file: opts.ggufFile ?? null,
        prompt: opts.prompt,
        negative_prompt: opts.negative ?? null,
        true_cfg_scale: opts.trueCfg ?? null,
        width: opts.width,
        height: opts.height,
        steps: opts.steps ?? null,
        seed,
        no_prefix_cache: opts.noPrefixCache ?? null,
        sigmas: opts.sigmas ?? null,
        calls: opts.calls ?? null,
        latents_b64: latentsB64,
        capture_latents: opts.saveLatents ?? false,
        output_type: opts.outputType ?? null,
      });
      await page.waitForFunction(() => window.__result !== null || window.__error !== null,
        { timeout: opts.timeoutMs ?? 1800000, polling: 1000 });
      const error = await page.evaluate(() => window.__error);
      if (error) throw new Error(error);
      return page.evaluate(() => window.__result);
    };
    let summary;
    for (let i = 0; i < (opts.repeat ?? 1); i++) {
      const result = await runOnce(opts.seed + i);
      const png = result.png_b64 ? Buffer.from(result.png_b64, "base64") : null;
      const outPath = (opts.repeat ?? 1) > 1
        ? resolve(opts.out).replace(/\.png$/, `.${i}.png`) : resolve(opts.out);
      mkdirSync(dirname(outPath), { recursive: true });
      if (png) writeFileSync(outPath, png);
      let latentsPath = null;
      if (result.latents_b64) {
        latentsPath = outPath.replace(/\.png$/, ".latents.npy");
        const raw = Buffer.from(result.latents_b64, "base64");
        const f32 = new Float32Array(raw.buffer, raw.byteOffset, raw.length / 4);
        writeNpyF32(latentsPath, f32, result.latents_shape);
      }
      summary = {
        out: outPath, bytes: png?.length ?? 0,
        width: result.width, height: result.height,
        call_ms: result.call_ms, total_ms: result.total_ms,
        load_ms: result.timings?.load_ms ?? null,
        stages: result.timings?.stages ?? null,
        latents: latentsPath,
        wall_s: (Date.now() - t0) / 1000,
        model: opts.model, gguf_file: opts.ggufFile ?? null,
        seed: opts.seed + i, prompt: opts.prompt,
      };
      if (png) {
        console.log(`webgpu: wrote ${summary.out} (${png.length} bytes, ${result.width}x${result.height})`);
      } else if (latentsPath) {
        console.log(`webgpu: wrote ${latentsPath} (${result.latents_shape.join("x")} latents)`);
      }
      if (summary.stages) {
        console.log("webgpu: stage-timings " + JSON.stringify({
          load_ms: summary.load_ms,
          call_ms: summary.call_ms,
          stages: summary.stages,
        }));
      }
      console.log("webgpu: summary " + JSON.stringify(summary));
    }
    return summary;
  } finally {
    await browser.close().catch(() => {});
    server.close();
  }
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const opts = {
    model: arg("--model", "unsloth/Qwen-Image-2.1-Turbo-GGUF"),
    ggufFile: arg("--gguf-file", "qwen-image-2.1-turbo-Q4_K_M.gguf"),
    prompt: arg("--prompt", "a red apple on a white table, soft studio light"),
    negative: arg("--negative", null),
    trueCfg: arg("--true-cfg") ? Number(arg("--true-cfg")) : null,
    width: Number(arg("--width", "256")),
    height: Number(arg("--height", "256")),
    steps: arg("--steps") ? Number(arg("--steps")) : null,
    seed: Number(arg("--seed", "42")),
    chrome: arg("--chrome", "/usr/bin/google-chrome"),
    profile: arg("--profile", join(REPO, "tmp/diffusersjs-profile")),
    kernelDebug: process.argv.includes("--kernel-debug"),
    debugTimestamps: process.argv.includes("--debug-timestamps"),
    noPrefixCache: process.argv.includes("--no-prefix-cache"),
    sigmas: arg("--sigmas") ? arg("--sigmas").split(",").map(Number) : null,
    repeat: Number(arg("--repeat", "1")),
    calls: arg("--calls") ? Number(arg("--calls")) : null,
    stripFeatures: arg("--strip-features") ? arg("--strip-features").split(",") : null,
    port: arg("--port") ? Number(arg("--port")) : undefined,
    initialLatents: arg("--initial-latents") ?? null,
    saveLatents: process.argv.includes("--save-latents"),
    outputType: arg("--output-type") ?? null,
    out: arg("--out", join(REPO, "tmp/diffusersjs/out.png")),
    timeoutMs: Number(arg("--timeout", "1800")) * 1000,
  };
  const timeoutMs = Number(arg("--timeout", "1800")) * 1000;
  const watchdog = setTimeout(() => {
    console.error(`webgpu: timeout after ${timeoutMs / 1000}s`);
    process.exit(124);
  }, timeoutMs);
  generate(opts)
    .then(() => clearTimeout(watchdog))
    .catch((e) => {
      clearTimeout(watchdog);
      console.error(`webgpu: failed: ${e?.stack ?? e}`);
      process.exit(1);
    });
}
