#!/bin/sh
# Native RDNA4 MARCUS (rdna4/longcat, no PyTorch) on the 5 held-out MH subjects, then score as mode "marcusn".
# Reuses the PyTorch run's preprocessing (unwrap.png + mesh.npz from tmp/marcus_bench/<id>/).
set -e
cd "$(dirname "$0")/../.."
export LD_LIBRARY_PATH="$(python3 -B -m server.vhuman.rocm_runtime):${LD_LIBRARY_PATH:-}"
IDS="${IDS:-mh_000000 mh_000001 mh_000002 mh_000031 mh_000258}"
for id in $IDS; do
  out=tmp/marcus_native/$id
  mkdir -p "$out"
  cp tmp/marcus_bench/$id/unwrap.png tmp/marcus_bench/$id/mesh.npz "$out/"
  if [ -f "$out/albedo_align.png" ] && [ -z "$FORCE" ]; then echo "$id: done"; continue; fi
  echo "== $id"
  tmp/longcat-native-venv/bin/python rdna4/longcat/run_native.py --input "$out/unwrap.png" --out "$out" --align
done
PYTHONPATH=$PWD OMP_NUM_THREADS=8 tmp/vhuman-rocm-venv/bin/python -m server.marcus.bench --marcus tmp/marcus_native --prefix marcusn \
  --appearance-out tmp/marcusn_appearance --score --device rocm --ids $IDS
