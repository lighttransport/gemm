#!/bin/bash
# Run from repository root after setup_rocm.sh
set -euo pipefail
D=/mnt/nvme01/models/UIKA
V=/mnt/nvme01/venvs/gemm/uika
export TMPDIR=$PWD/tmp HF_HOME=$D/hf UV_CACHE_DIR=$D/cache
export LD_LIBRARY_PATH="$(python3 -B -m server.vhuman.rocm_runtime):${LD_LIBRARY_PATH:-}"
mkdir -p "$D" "$TMPDIR"
if [[ ${1:-} == --appearance ]]; then
    mkdir -p "$D/metrics/hub/checkpoints"
    cd "$D/metrics/hub/checkpoints"
    while read -r hash file; do
        if [[ ! -f $file ]]; then
            curl --fail --location --retry 3 --continue-at - --output "$file.partial" \
                "https://download.pytorch.org/models/$file"
            echo "$hash  $file.partial" | sha256sum -c -
            mv "$file.partial" "$file"
        fi
        echo "$hash  $file" | sha256sum -c -
    done <<'WEIGHTS'
7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02 alexnet-owt-7be5be79.pth
397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0 vgg16-397923af.pth
WEIGHTS
    exit 0
fi
if [[ ${1:-} == --verify-only ]]; then
    cd "$D/source"
    if [[ -f $D/assets.sha256 ]]; then sha256sum --quiet -c "$D/assets.sha256"; fi
    exec "$V/bin/python" install/prepare_assets.py --verify-only
fi
if [[ ${1:-} == --geometry-only ]] && [[ -x $V/bin/python && -d $D/source ]]; then
    exec "$V/bin/python" -m server.vhuman.agentic.uika_geometry_setup
fi
test -d "$D/source" || git clone https://github.com/robbyant-research/UIKA "$D/source"
git -C "$D/source" checkout --detach c539f41df842ff21faba49cd60e65e73774e8fbd
test -x "$V/bin/python" || uv venv --python tmp/vhuman-rocm-venv/bin/python "$V"
realpath tmp/vhuman-rocm-venv/lib/python3.12/site-packages > "$V/lib/python3.12/site-packages/rocm.pth"
uv pip install --python "$V/bin/python" gdown huggingface_hub==0.29.3
uv pip install --python "$V/bin/python" --no-deps omegaconf==2.4.0 antlr4-python3-runtime==4.9.3 diffusers==0.32.2 transformers==4.49.0 tokenizers==0.21.1 timm==1.0.32 plyfile jaxtyping typeguard loguru einops trimesh safetensors iopath yacs portalocker wadler-lindig importlib_metadata zipp opencv-python-headless==4.10.0.84
if [[ ${1:-} == --geometry-only ]]; then
    exec "$V/bin/python" -m server.vhuman.agentic.uika_geometry_setup
fi
cd "$D/source"
sed -i "/^from diff_gaussian_rasterization import/d" uika/models/rendering/uvgs_renderer.py
sed -i "s/torch.load(self.vggheadmodel_path/torch.jit.load(self.vggheadmodel_path/" tools/vgghead_detector/VGGDetector.py
sed -i "/^from uika.models.uv_modules.p3dmm import/d" uika/models/uv_modules/__init__.py
sed -i 's/ss = pickle.load(f, encoding="latin1")/from uika_flame import load_flame\n            ss = load_flame(f)/' uika/models/rendering/flame_model/base_flame.py
mkdir -p model_zoo/human_parametric_models
unzip -jn ../../FLAME/FLAME2023.zip FLAME2023/flame2023.pkl -d model_zoo/human_parametric_models
unzip -jn ../../FLAME/FLAME_masks.zip FLAME_masks.pkl -d model_zoo/human_parametric_models
"$V/bin/python" install/prepare_assets.py
find model_zoo assets/ref assets/motion -type f -print0 | sort -z | xargs -0 sha256sum > "$D/assets.sha256.new"
mv "$D/assets.sha256.new" "$D/assets.sha256"
