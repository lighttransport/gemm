# UIKA geometry without the FLAME renderer

`--head-init uika-gnm` is an experimental, single-portrait update to a GMR
prediction. It produces the standard fitted GNM mesh. The existing `gmr-uika`,
`uika` and `uika-flame` modes all require FLAME. The automatic initializer
continues to prefer GMR.

## Reproduce

Run from the repository root after the vhuman CPU, GMR and ROCm environments
are available. The dedicated UIKA Python environment inherits the ROCm
environment's PyTorch and PyTorch3D packages even for CPU execution.

```bash
export TMPDIR=$PWD/tmp PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6
export VHUMAN_UIKA_DEVICE=rocm VHUMAN_UIKA_CACHE=$PWD/tmp/uika_cache
P=tmp/vhuman-cpu-venv/bin/python
bash server/vhuman/setup_uika.sh --geometry-only
$P -m server.vhuman.agentic.reconstruct --front portrait.png \
    --head-init uika-gnm --stage geometry --no-ear-prior \
    --quality preview --out tmp/gnm_map_demo
```

Set `VHUMAN_UIKA_DEVICE=cpu` for CPU inference. The geometry stage still runs
the existing observation, landmark, parsing and material steps. The example
disables the MetaHuman ear prior. For a baseline using the same settings,
use `--head-init gmr` with another output directory. For a route without
any UIKA dependencies, skip the UIKA setup and use GMR alone.

The fitted mesh is in `geometry/reconstruction/front/geometry.npz`. Its
`uika_gnm/` sibling holds the predicted displacement and opacity field, UV
correspondences, updated coefficients, timing and mapping diagnostics.
Cache entries depend on the actual 512² RGB crop and mask, device, worker
version and filtered weights. Projected GMR vertices are recomputed for
each fit. An insufficient correspondence count or missing asset stops
explicit inference. Use a fresh output directory after changing the model.

## Dependency boundary

The [upstream notices](https://github.com/robbyant-research/UIKA/blob/master/LICENSES/THIRD_PARTY_LICENSES.md)
distinguish the MIT UIKA release from its third-party components. Inspection
of the pinned release found 18 renderer tensors embedded in the original
checkpoint, including template, UV correspondence, shape and skinning data.
The geometry setup selects only encoder, UV predictor, transformer and
decoder tensors. The result has 1,554 tensors and a pinned SHA-256. It
never needs the FLAME ZIPs, external model zoo assets, motion examples,
VGGHead or StyleMatte. It does not read the renderer's tensor payloads.

When available, the local release supplies the selected byte ranges.
Otherwise setup requests only the header and selected ranges from the
pinned Hugging Face release, and refuses a full-file HTTP response.
The local extraction and remote header range were tested. A complete
fresh network installation remains untested. The build uses an upstream
Git checkout that also contains unrelated source files. The dedicated
runtime bundle is `/mnt/nvme01/models/UIKA/geometry`. It excludes the FLAME
implementation and UVGS renderer. The separate existing full UIKA
installation and licensed files are left intact.

This is a runtime dependency reduction. UIKA training and the semantics
of its learned UV space still reflect the original training setup. The
worker imports DINOv3 and VGGT-derived code with separate licenses.
Do not describe the whole route as MIT/Apache-only. Review the retained
notices, the GMR and GNM assets, and the rest of the application's
dependencies for the intended deployment.

## Mapping

1. Project the posed GMR vertices through the predicted camera. Make a
   head crop and silhouette mask without another learned detector.
2. Run FUVT, both UIKA encoder passes, the transformer and the UV decoder.
   Gather only UV texels selected by FUVT. Evaluate the XYZ offset and
   opacity heads directly, before upstream template addition.
3. Reject occluded GNM skin vertices, UV discontinuities, low opacity and
   offsets over 15 mm. These predictions are approximate local displacements.
   They do not define absolute 3D positions without an anchor.
4. Remove the median displacement and fit a robust, regularized update to
   the first 64 GNM identity modes. Penalize movement over the whole head.
   Keep the GMR expression, remaining coefficients and downstream portrait fit.
   This is a deterministic mapper. It has no training stage on benchmark subjects.

## Evaluation

```bash
export VHUMAN_MH_MODELS=/mnt/nvme01/models/vhuman-mh
$P -m server.vhuman.agentic.ear_bench --portrait-only --head-init uika-gnm \
    --out tmp/ear_bench_uika-gnm --ids mh_000000 mh_000001 mh_000002 mh_000031 mh_000258
$P -m server.vhuman.agentic.uika_compare --review --out tmp/uika_map_compare \
    tmp/ear_bench_gmr tmp/ear_bench_uika-gnm
```

The benchmark uses the existing evaluation assets, including MetaHuman
ground truth and ear-prior scoring. The raw GNM row excludes ear replacement.
All calibrated evaluation frames remain outside the mapper. No native
Gaussian avatar, motion output or FLAME-derived correspondence cache is
required. Avoid using the original UIKA appearance runner to test this
boundary because it explicitly loads the original avatar and FLAME masks.
