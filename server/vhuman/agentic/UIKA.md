# UIKA single-portrait experiments

Run from the gemm root after the existing vhuman CPU and ROCm setups. The
dedicated Python 3.12 environment inherits the working ROCm environment
(including its PyTorch3D extension). CPU inference uses this same environment
without selecting a GPU. The setup patches only the dedicated inference
checkout. Training and the original CUDA renderer are outside this adapter.

```bash
export TMPDIR=$PWD/tmp PYTHONPATH=$PWD OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
export VHUMAN_MH_MODELS=/mnt/nvme01/models/vhuman-mh
export VHUMAN_UIKA_DEVICE=rocm VHUMAN_UIKA_CACHE=$PWD/tmp/uika_cache
P=tmp/vhuman-cpu-venv/bin/python
bash server/vhuman/setup_uika.sh
bash server/vhuman/setup_uika.sh --verify-only
image=tmp/ear_bench_gmr/mh_000000/fixture/front.png
$P -m server.vhuman.agentic.uika_predict --device rocm --image "$image" --out tmp/uika_demo
$P -m server.vhuman.agentic.uika_render tmp/uika_demo/avatar.npz --size 256
$P -m server.vhuman.agentic.reconstruct --front "$image" --head-init uika --quality preview --out tmp/uika_head
```

Use `--device cpu` and `VHUMAN_UIKA_DEVICE=cpu` for CPU execution. The preview
renderer defaults to CPU. To render on AMD, launch it with the ROCm Python
and library path from ../ROCM.md and pass `--device rocm`. Keep local images,
outputs and downloaded models private. Respect the FLAME license and the
licenses in the [UIKA checkout](https://github.com/robbyant-research/UIKA).
The setup uses the inference assets under /mnt/nvme01/models/UIKA/source,
including the example sequences. It reads the licensed ZIP files from the
adjacent FLAME directory.

## What is measured

The upstream released configuration zeros the canonical shape vector.
The source portrait supplies Gaussian offsets, colour, opacity, scale and
orientation. No driving subject contributes identity or expression. The
NPZ stores canonical positions in metres, offsets, scalar-first rotations,
opacity, scales, RGB (shs), template vertices and UV sample vertex IDs.
The PLY uses the upstream Gaussian conventions. Camera previews use an
orbit about the origin, distance 0.75 m, focal length twice the image
width. Depth is alpha-normalized camera depth in metres, zero outside
coverage. These are static canonical renders.

The `uika` initializer transfers local offsets to GNM via template eye
centres, skin masks and robust regression. Hair and large displacements
can still contaminate this estimate. `uika-flame` fits the shared template
as a control. `gmr-uika` regularizes toward GMR and uses its expression.
Portrait landmarks refine the initial coefficients. The fitted GNM mesh
is in geometry/reconstruction/front/geometry.npz. Use a separate output
directory for every initializer. The optional cache is keyed by input file
bytes and device. Avoid concurrent writers for one portrait.

```bash
for mode in uika uika-flame gmr-uika; do
    $P -m server.vhuman.agentic.ear_bench --portrait-only --head-init "$mode" --out "tmp/ear_bench_$mode" \
        --ids mh_000000 mh_000001 mh_000002 mh_000031 mh_000258
done
$P -m server.vhuman.agentic.uika_compare --review --out tmp/uika_compare \
    tmp/ear_bench_gmr tmp/ear_bench_uika tmp/ear_bench_uika-flame tmp/ear_bench_gmr-uika
```

The default harness also runs a multi-view stage for registration and
evaluation. The portrait-only option uses the same registration for scoring and skips multi-view fitting. Only GNM and prior-only ear rows enter the paired comparison.
Review sheets show the source views and the pre-ear-replacement GNM meshes
under identical fixture cameras with simple normal shading. They do not
measure baked texture quality. Never fit against evaluation meshes.

## HeadEngine follow-up

Pin [HeadEngine](https://github.com/Zijian-Wu/HeadEngine) at
`bff44eae11c328bef4f5c88d839a0e35063cb9f6`. It generates training sequences.
First isolate its multi-view stage, inventory weight licenses and peak
memory, and replace identity generation with the same portrait crop.
Start with static yaw ±30°, ±60° and ±90° before considering animation
or VHAP tracking. Cache masks, camera estimates and confidence with source
hashes. Reject identity or landmark drift. Mark every generated view
synthetic and use it only for weak side-shape constraints. Keep real
observations authoritative and exclude generated views from evaluation,
texture evidence and camera calibration. Benchmark each initializer with
and without these constraints on the same five subjects.

## Motion from a cached avatar

The FLAME animation adapter reads the provided sequence's camera and pose
for each frame and keeps the released canonical identity coefficients at
zero. It calls the upstream UV skinning code on the learned Gaussian
positions. The supplied driving identity, static offset, images and masks
are never used. Orientations and scales remain canonical as in upstream
UIKA. The first invocation builds a CPU compositor with a C11 compiler
under the repository tmp directory. The CPU path restricts work to the
original raster tiles and skips pixels farther than seven standard
deviations along either axis.

```bash
export TMPDIR=$PWD/tmp PYTHONPATH=$PWD OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
P=tmp/vhuman-cpu-venv/bin/python
$P -m server.vhuman.agentic.uika_motion tmp/uika_demo/avatar.npz \
    --motion /mnt/nvme01/models/UIKA/source/assets/motion/0000 \
    --out tmp/uika_sequence --size 256 --video
```

Use a fresh output directory. Resume interrupted runs with `--resume` and the same input files, frame limit, size and device. Add `--frames 2 --device rocm` for an AMD
deformation smoke test. Gaussian compositing remains on CPU for the
motion runner. The standalone preview still supports PyTorch ROCm
compositing. The runner writes numbered RGBA PNGs, camera-sequence
provenance and, with FFmpeg and libx264 available, an optional H.264 MP4
against black. Only square views with equal focal lengths are supported.
The default playback rate is 25 fps. This rate is independent of render
throughput.

## Appearance benchmark

```bash
export TMPDIR=$PWD/tmp PYTHONPATH=$PWD OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH="$(python3 -m server.vhuman.rocm_runtime):${LD_LIBRARY_PATH:-}"
export TORCH_HOME=/mnt/nvme01/models/UIKA/metrics
bash server/vhuman/setup_uika.sh --appearance
P=tmp/vhuman-rocm-venv/bin/python
$P -m server.vhuman.agentic.uika_appearance --device rocm --render-only
$P -m server.vhuman.agentic.uika_appearance --score-only
```

Use the four default ear benchmark directories under tmp. The first
command uses PyTorch3D for GNM projection and the CPU Gaussian compositor
for native UIKA. The second uses the vhuman face parser, AlexNet LPIPS,
VGG16 DISTS and CIE76 on CPU. The scoring models use the torchvision
checkpoint cache under TORCH_HOME. The output lives in tmp/uika_appearance.
Only reuse projections with the same inputs, registration and resolution.

Each fitted mesh uses the baked base color at the captured pose before
ear replacement. This diagnostic omits the eye meshes, relighting and
final scene materials. Native UIKA includes captured lighting. Its camera
alignment uses the UIKA-initialized GNM fit's root pose and interpupillary
scale plus the same evaluation registration. No held-out image is used to
optimize texture or pose. The front view measures input reproduction.
The ±40° views participate in evaluation registration. Only ±90° are
held out from that registration.

The reference parser selects skin and nose at confidence ≥0.5. LPIPS and
DISTS receive the same reference-defined square crop for all methods,
with non-skin pixels filled gray and each crop resized to 256². CIE76
uses the original selected pixels. A missing render pixel stays gray,
so the scores reflect coverage as well as color. These metrics exclude
ears and cannot replace the geometry benchmark. The native rendering is
an appearance diagnostic. It is not a final shaded GNM scene comparison.
