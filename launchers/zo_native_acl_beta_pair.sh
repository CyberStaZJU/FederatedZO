#!/usr/bin/env bash
set -euo pipefail

state=${1:?experiment state root}
py=${2:?Python environment}
gpu=${CUDA_VISIBLE_DEVICES:?select one assigned GPU}
release=zo_native_acl_lr_screen_20261201
bundle=$state/manifests/$release
logs=$state/logs/$release
mkdir -p "$logs"
exec 8>>"$logs/pair.lock"
flock -n 8
exec >>"$logs/pair-driver.log" 2>&1
(cd "$bundle" && sha256sum --quiet -c SHA256SUMS)
(cd "$state" && sha256sum --quiet -c "$bundle/opt-sst2-assets.sha256")

export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8

"$py" -c 'import torch; assert torch.cuda.device_count() == 1; assert torch.ones(1, device="cuda").item() == 1'
exec "$py" -u "$bundle/zo_native_acl_lr_screen.py" "$state" "$bundle" "$gpu"
