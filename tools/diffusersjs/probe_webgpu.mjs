// Phase-0 probe: does headless Chrome expose a real WebGPU adapter on this
// machine (RX 9070 XT / RADV), and can it dispatch + read back?
//
// Usage: node tools/diffusersjs/probe_webgpu.mjs [--chrome /usr/bin/google-chrome]
import { createServer } from "node:http";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const REPO = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
import puppeteer from "puppeteer-core";

const args = process.argv.slice(2);
const chromePath =
  args.includes("--chrome") ? args[args.indexOf("--chrome") + 1] : "/usr/bin/google-chrome";

const server = createServer((req, res) => {
  res.writeHead(200, { "content-type": "text/html" });
  res.end("<!doctype html><title>webgpu probe</title>probe");
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const port = server.address().port;

const profile = mkdtempSync(join(REPO, "tmp", "chrome-webgpu-probe-"));
const browser = await puppeteer.launch({
  executablePath: chromePath,
  headless: true,
  userDataDir: profile,
  args: [
    "--no-sandbox",
    "--enable-unsafe-webgpu",
    "--use-angle=vulkan",
    "--enable-features=Vulkan",
    "--disable-gpu-sandbox",
  ],
});
try {
  const page = await browser.newPage();
  page.on("console", (m) => console.log("[page]", m.text()));
  page.on("pageerror", (e) => console.log("[pageerror]", String(e)));
  await page.goto(`http://127.0.0.1:${port}/`, { waitUntil: "load", timeout: 30000 });

  const result = await page.evaluate(async () => {
    const out = { secureContext: window.isSecureContext, hasGpu: !!navigator.gpu };
    if (!navigator.gpu) return out;
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    out.adapter = adapter
      ? {
          info: adapter.info
            ? {
                vendor: adapter.info.vendor,
                architecture: adapter.info.architecture,
                device: adapter.info.device,
                description: adapter.info.description,
              }
            : null,
        }
      : null;
    if (!adapter) return out;
    const features = [];
    for (const f of [
      "shader-f16",
      "texture-and-samplerLetBinding", // (typo guard: unknown names are ignored)
      "subgroup-matrix",
      "timestamp-query",
      "depth32float-stencil8",
      "texture-compression-bc",
      "indirect-first-instance",
    ]) {
      try {
        if (adapter.features?.has(f)) features.push(f);
      } catch {}
    }
    out.features = features;
    out.allFeatures = adapter.features ? [...adapter.features] : [];
    out.limits = adapter.limits
      ? {
          maxBufferSize: adapter.limits.maxBufferSize,
          maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
          maxBindGroups: adapter.limits.maxBindGroups,
          maxComputeWorkgroupSizeX: adapter.limits.maxComputeWorkgroupSizeX,
          maxComputeWorkgroupsPerDimension: adapter.limits.maxComputeWorkgroupsPerDimension,
        }
      : null;
    const device = await adapter.requestDevice();
    out.deviceOk = true;
    // compute dispatch + readback
    const n = 256;
    const buf = device.createBuffer({
      size: n * 4 * 2,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    const enc = device.createCommandEncoder();
    const src = device.createBuffer({
      size: n * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(src, 0, new Float32Array(Array.from({ length: n }, (_, i) => i + 1)));
    const shader = device.createShaderModule({
      code: `@group(0) @binding(0) var<storage, read> a: array<f32>;
              @group(0) @binding(1) var<storage, read_write> b: array<f32>;
              @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x < ${n}u) { b[id.x] = a[id.x] * 2.0; } }`,
    });
    const info = await shader.getCompilationInfo();
    out.shaderMessages = info.messages.map((m) => `${m.type}: ${m.message}`);
    const pipe = device.createComputePipeline({ layout: "auto", compute: { module: shader, entryPoint: "main" } });
    const bind = device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: src } },
        { binding: 1, resource: { buffer: buf } },
      ],
    });
    const pass = enc.beginComputePass();
    pass.setPipeline(pipe);
    pass.setBindGroup(0, bind);
    pass.dispatchWorkgroups(Math.ceil(n / 64));
    pass.end();
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    out.readbackNote = "dispatch submitted; readback via staging below";
    // proper readback: copy first n floats (they were written into buf by compute at offset 0? compute wrote b[0..n-1] at 0)
    const stage = device.createBuffer({
      size: n * 4,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const enc2 = device.createCommandEncoder();
    enc2.copyBufferToBuffer(buf, 0, stage, 0, n * 4);
    device.queue.submit([enc2.finish()]);
    await stage.mapAsync(GPUMapMode.READ);
    const vals = new Float32Array(stage.getMappedRange().slice(0));
    stage.unmap();
    out.readback = [vals[0], vals[1], vals[n - 1]];
    out.readbackOk = vals[0] === 2 && vals[1] === 4 && vals[n - 1] === 2 * n;
    device.destroy();
    return out;
  });
  console.log(JSON.stringify(result, null, 2));
  const isSwiftShader = /swiftshader|llvmpipe/i.test(JSON.stringify(result.adapter?.info ?? {}));
  console.log("SWIFTSHADER_FALLBACK:", isSwiftShader);
  console.log("READBACK_OK:", result.readbackOk === true);
} finally {
  await browser.close().catch(() => {});
  server.close();
}
