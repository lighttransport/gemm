import { readFileSync } from "node:fs";
import { build } from "esbuild";

const license = readFileSync("src/utils/gguf/LICENSE.ggml", "utf8").trim();

await build({
  entryPoints: ["src/index.ts"],
  outfile: "dist/index.js",
  bundle: true,
  format: "esm",
  platform: "browser",
  target: "es2022",
  packages: "external",
  minify: true,
  banner: { js: `/*! GGUF decoding and IQ tables from llama.cpp\n\n${license}\n*/` },
});
