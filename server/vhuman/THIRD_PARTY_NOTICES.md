# Third-party notices

Optional full-face CPU volume preparation uses separately installed
`wildmeshing==0.4.1` bindings and fTetWild. The bindings and underlying mesher
retain their upstream licenses (including fTetWild's MPL-2.0); no mesher source
or binary is bundled here. Sources: https://github.com/wildmeshing/wildmeshing-python
and https://github.com/wildmeshing/fTetWild. CPU USD validation uses the separately
installed `usd-core==26.8` distribution. LightGeom changes are distributed as an
Apache-2.0 source patch against the pinned upstream checkout.

The optional native mobile player links the separately installed
[Google Filament 1.77.2 SDK](https://github.com/google/filament/releases/tag/v1.77.2),
licensed under Apache-2.0. Preserve the SDK's LICENSE and bundled third-party
notices when distributing a linked app. No SDK binaries are checked into this
repository. The mobile server uses the separately installed `websockets` package
(BSD-3-Clause). Apple system frameworks are supplied by iOS/Xcode and are not
redistributed as open-source components. The portable deformation runtime and
app glue are repository-authored MIT code.

The PBR Neutral tone-mapping adaptations in `eye/optics.py` and
`web/vhuman_eye_shader.js` follow Three.js `NeutralToneMapping`:
https://github.com/mrdoob/three.js/blob/r170/src/renderers/shaders/ShaderChunk/tonemapping_pars_fragment.glsl.js

Three.js license: https://github.com/mrdoob/three.js/blob/r170/LICENSE

The MIT License

Copyright © 2010-2024 three.js authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.

Other external dependencies are installed separately and retain their package
licenses. No third-party model weights or generated images are shipped here.

The optional GNM v3 model weights are fetched from
https://huggingface.co/google/gnm-v3 (Apache-2.0). The pinned
repository revision is `c01e90d298d82301f9fd18f54806be751775cb7c`; the
`v3_0/gnm_head.npz` SHA-256 is
`61d78bbfb4ad8e0b38495804a4caef3214d3df00f8c3f68761e63b41ce3747eb`.
The model card at https://huggingface.co/google/gnm-v3 declares Apache-2.0.

ICT-FaceKit Light meshes and shapes are fetched from
https://github.com/USC-ICT/ICT-FaceKit (MIT), pinned to commit
`da5f95a607f5e6b37755b38d3385d7f2853732e5`. Its license is at
https://github.com/USC-ICT/ICT-FaceKit/blob/master/LICENSE.
The download cache and fitted user assets are excluded from this repository.
# MediaPipe face model metadata

`native_landmarks.py` uses the 146-landmark subset and 52 blendshape names from
Google MediaPipe `v0.10.21`, `face_blendshapes_graph.cc` (Copyright 2023 The
MediaPipe Authors), licensed under Apache License 2.0:
https://www.apache.org/licenses/LICENSE-2.0

Source: https://github.com/google-ai-edge/mediapipe/blob/v0.10.21/mediapipe/tasks/cc/vision/face_landmarker/face_blendshapes_graph.cc

The C++ executor is an independent implementation. Model weights are downloaded
separately by `rig/setup_face_video.sh`, verified by SHA256, and remain outside
the repository. Exported graph receipts retain their source task/tensor hashes.

# Multiview texture completion (evaluation only)

`reconstruction/mvadapter_backend.py` imports MV-Adapter
(https://github.com/huanngzh/MV-Adapter, Apache-2.0, commit
`4277e0018232bac82bb2c103caf0893cedb711be`), cloned to `tmp/MV-Adapter`, not
vendored. Its `mvadapter_ig2mv_sdxl.safetensors` weights are Apache-2.0, but
they run on Stable Diffusion XL base 1.0 (CreativeML OpenRAIL++-M, use-based
restrictions). Outputs are tagged `openrail++-m` and are an evaluation
baseline, not a permissive shipping path.

CAP4D (https://github.com/felixtaubner/cap4d) is CC BY-NC 4.0 and its MMDM
weights depend on FLAME. No CAP4D code or weights are used. `mv_qwen.sequential`
is an independent implementation of the published idea (views generated in
sequence, conditioned on mesh renders and on earlier views), using GNM.

# Qwen-Image-Edit-2511 and BiRefNet (multiview texture completion)

`reconstruction/qwen_edit_backend.py` uses Qwen-Image-Edit-2511 (https://huggingface.co/Qwen/Qwen-Image-Edit-2511,
Apache-2.0). It runs either as the GGUF Q4_K_M build (https://huggingface.co/unsloth/Qwen-Image-Edit-2511-GGUF,
same licence) or as a local SVDQuant INT4/INT8 repack made by `rdna4/qimg/tools/svdquant_from_bf16.py`. Its text
encoder is the stock Qwen2.5-VL-7B-Instruct (Apache-2.0). No weights are shipped.

`reconstruction/mv_qwen.py` mattes the portrait reference with BiRefNet (https://github.com/ZhengPeng7/BiRefNet,
MIT), loaded from a local copy at run time.

The optional SOMA-X body model (`--body-model soma`) uses the separately
installed [`py-soma-x`](https://github.com/NVlabs/SOMA-X) package (Apache-2.0)
and its assets from https://huggingface.co/nvidia/SOMA-X, fetched at setup time
and not bundled here. The assets include MHR TorchScript models and an Anny
identity backend that retain their own upstream terms (MHR is Apache-2.0; check
the Anny terms before use). SMPL, SMPL-H, SMPL-X and MANO backends are not used.
SOMA-X additionally requires `torch` and `warp-lang` in a separate interpreter.

The optional GNM Body model (`--body-model gnm`) uses `gnm_body.npz` from https://huggingface.co/google/gnm-v4
(Apache-2.0), fetched at setup time and not bundled. `body/gnm_body.py` reimplements the equations of
https://github.com/google/GNM (Apache-2.0). `body/gnm_mhr_map.npz` and `body/gnm_head_body_map.npz` are
correspondences derived from the GNM and MHR (Apache-2.0) template meshes;
`body/gnm_correctives.npz` is learned from posed MHR meshes.
