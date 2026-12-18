#!/bin/sh
# MARCUS-Avatar inference on ROCm (RX 9070 XT). Usage: setup_marcus.sh [--verify-only|--no-download]
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
mode=${1:-}
export MARCUS_MODELS="${MARCUS_MODELS:-/mnt/nvme01/models/MARCUS-Avatar}"
export TMPDIR="$root/tmp/marcus-tmp"; mkdir -p "$TMPDIR"
export LD_LIBRARY_PATH="$(PYTHONPATH="$root" python3 -B -m server.vhuman.rocm_runtime)${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
venv="$root/tmp/marcus-rocm-venv"; py="$venv/bin/python"
if [ "$mode" != --verify-only ]; then
  [ -x "$py" ] || uv venv --python 3.12 "$venv"
  W=https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2.2
  uv pip install --python "$py" \
    "torch @ $W/torch-2.11.0+rocm7.2.2.lw.git4e323059-cp312-cp312-linux_x86_64.whl" \
    "torchvision @ $W/torchvision-0.26.0+rocm7.2.2.git336d36e8-cp312-cp312-linux_x86_64.whl" \
    "triton @ $W/triton-3.6.0+rocm7.2.2.git4ed88892-cp312-cp312-linux_x86_64.whl" \
    diffusers==0.37.1 transformers==4.57.1 accelerate==1.11.0 peft==0.18.0 'huggingface_hub>=0.34,<1.0' \
    safetensors einops sentencepiece opencv-python-headless mediapipe tensorflow-cpu mtcnn albumentations \
    kornia timm scipy scikit-image pillow imageio imageio-ffmpeg 'realesrgan>=0.3.0' numpy trimesh pygltflib \
    tqdm easydict protobuf torchsummary
  f=$("$py" -c 'import importlib.util as u,os;print(os.path.dirname(u.find_spec("basicsr").origin))')/data/degradations.py
  sed -i 's|torchvision\.transforms\.functional_tensor|torchvision.transforms.functional|' "$f"
  if [ "$mode" != --no-download ]; then
    "$py" - <<PY
from huggingface_hub import snapshot_download
m="$MARCUS_MODELS"
snapshot_download("luh0502/MARCUS-Avatar", local_dir=m, allow_patterns=["ckpts/**","assets/topo/**"],
                  ignore_patterns=["ckpts/lora_align/2*","ckpts/lora_dalign/*","ckpts/lora_inpainting/transformer_old/*","ckpts/lora_inpainting/transformer_caption*/*"])
snapshot_download("meituan-longcat/LongCat-Image-Edit", local_dir=m+"/LongCat-Image-Edit")
PY
  fi
fi
"$py" -B - <<PY
import os, torch
assert torch.version.hip and torch.cuda.is_available(), "ROCm GPU not visible"
m="$MARCUS_MODELS"
need=["ckpts/deep3d_model/epoch_latest.pth","ckpts/face_box/large_base_net.pth","ckpts/lm_model/68lm_detector.pb",
      "ckpts/parsing_model/dml_csr_celebA.pth","ckpts/sr_model/RealESRGAN_x4plus.pth",
      "assets/topo/hifi3dpp_model_info.mat","assets/topo/unwrap_1024_info.mat","assets/topo/similarity_Lm3D_all.mat",
      "LongCat-Image-Edit/model_index.json","ckpts/lora_align/33000.safetensors"]+[f"ckpts/lora_{n}/transformer/adapter_model.safetensors" for n in ("inpainting","delight","albedo","rsd","normal")]
miss=[p for p in need if not os.path.exists(os.path.join(m,p))]
assert not miss, miss
import diffusers, peft, tensorflow, mediapipe, pygltflib, realesrgan
print("ok", torch.__version__, torch.cuda.get_device_name(0), diffusers.__version__)
PY
