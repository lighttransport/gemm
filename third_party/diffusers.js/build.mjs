// Local build (patch #1, see PATCHES.md): esbuild directly, bundles the
// @huggingface/* dependencies, and runs on Node 22 (the system node without
// --experimental-strip-types support). Usage: node build.mjs [browser|node]
import { readFileSync } from "node:fs";
import { build } from "esbuild";

const flavor = process.argv[2] ?? "browser";
const license = readFileSync("src/utils/gguf/LICENSE.ggml", "utf8").trim();

// Node flavor (patch #2): src/utils/io/file-io.ts re-exports the browser stub;
// alias it to the fs implementation for the node bundle only.
const nodeFileIoAlias = {
  name: "diffusersjs-node-file-io",
  setup(b) {
    b.onResolve({ filter: /(^|\/)file-io\.ts$/ }, (a) => ({
      path: new URL("./src/utils/io/file-io.node.ts", import.meta.url).pathname,
    }));
  },
};

// Patch #4 (PATCHES.md): split large graph command buffers into bounded
// submissions. A 512x512 transformer/VAE graph is one submit with ~700
// dispatches; on Linux amdgpu the per-submission watchdog (~2 s) resets the
// ring before the job finishes, surfacing as VK_ERROR_DEVICE_LOST. Chunking
// on dispatch count keeps each vkQueueSubmit well under the watchdog while
// preserving queue order (no host wait between chunks).
const kernelsSubmitChunk = {
  name: "diffusersjs-kernels-submit-chunks",
  setup(b) {
    b.onLoad({ filter: /@huggingface[\\/]kernels[\\/]index\.js$/ }, (args) => {
      const src = readFileSync(args.path, "utf8");
      const from = "function co(n){let e=[],t=0;for(let r=0;r<n.length;++r){let o=n[r];kn(o)&&o.submitAfter&&!Ve(o.dispatchWorkgroups)&&(e.push(n.slice(t,r+1)),t=r+1)}return t<n.length&&e.push(n.slice(t)),e}";
      const to = "function co(n){let e=[],t=0,c=0;for(let r=0;r<n.length;++r){let o=n[r];if(kn(o)&&!Ve(o.dispatchWorkgroups)){c++;if(o.submitAfter||c>=64){e.push(n.slice(t,r+1)),t=r+1,c=0}}}return t<n.length&&e.push(n.slice(t)),e}";
      if (!src.includes(from)) {
        throw new Error("@huggingface/kernels index.js: submit-chunk patch (#4) did not match; update build.mjs/PATCHES.md");
      }
      return { contents: src.replace(from, to), loader: "js" };
    });
  },
};

const plugins = [kernelsSubmitChunk, ...(flavor === "node" ? [nodeFileIoAlias] : [])];
await build({
  entryPoints: ["src/index.ts"],
  outfile: flavor === "node" ? "dist/index.node.js" : "dist/index.js",
  bundle: true,
  format: "esm",
  platform: flavor === "node" ? "node" : "browser",
  target: "es2022",
  minify: true,
  plugins,
  banner: { js: `/*! GGUF decoding and IQ tables from llama.cpp\n\n${license}\n*/` },
});
console.log(`built dist/index${flavor === "node" ? ".node" : ""}.js`);
