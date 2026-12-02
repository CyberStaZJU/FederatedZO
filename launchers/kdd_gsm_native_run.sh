#!/usr/bin/env bash
set -euo pipefail
root="$HOME/ZeroOrderAsync_state/kdd_rr_20261202"
cd "$root"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH="$root/env" PYTHONDONTWRITEBYTECODE=1
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    : "${CUDA_VISIBLE_DEVICES:?Slurm GPU required}"
    py="$HOME/ZeroOrderAsync_state/opt_sst2_v1/envs/opt-cu128-cached/bin/python"
else
    : "${CUDA_VISIBLE_DEVICES:?assigned GPU required}"
    py="$HOME/ZeroOrderAsync_state/envs/decomfl-cuda/bin/python"
fi
"$py" -c 'import torch; print(torch.cuda.get_device_name(),torch.ones(1,device="cuda").item(),flush=True)'
exec "$py" -Bu repro/gsm-native/kdd_gsm_native.py "$root" "$1" "$2"
