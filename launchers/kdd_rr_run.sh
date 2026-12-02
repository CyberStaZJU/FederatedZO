#!/usr/bin/env bash
set -euo pipefail
root=${1:?experiment root}
task=${2:?dataset}
py=${3:?python executable}
cd "$root"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH="$root/env"
# The downloader publishes this hard link only after the full weights hash matches.
while [[ ! -s verified-model/pytorch_model.bin ]]; do sleep 15; done
[[ -n "${CUDA_VISIBLE_DEVICES:-}" ]] || export CUDA_VISIBLE_DEVICES=0
"$py" -c 'import torch; assert torch.cuda.is_available(); print(torch.ones(1,device="cuda").item(),torch.cuda.get_device_name(),flush=True)'
exec "$py" -Bu repro/kdd_rr_train.py "$root" "$task"
