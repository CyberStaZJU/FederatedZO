#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/ZeroOrderAsync_state/kdd_rr_20261202"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/env"
: "${CUDA_VISIBLE_DEVICES:?Slurm GPU required}"
py="$HOME/ZeroOrderAsync_state/opt_sst2_v1/envs/opt-cu128-cached/bin/python"
"$py" -c 'import torch; print(torch.cuda.get_device_name(),torch.ones(1,device="cuda").item(),flush=True)'
exec 8>runs/code-native/dispatch.lock
flock -n 8
for arm in decomfl fedkseed; do
    "$py" -Bu repro/code-native/kdd_code_native.py "$PWD" "$arm" 1 >>"logs/code-native-$arm-$SLURM_JOB_ID.log" 2>&1
done
pids=()
for arm in decomfl fedkseed; do
    "$py" -Bu repro/code-native/kdd_code_native.py "$PWD" "$arm" 500 >>"logs/code-native-$arm-$SLURM_JOB_ID.log" 2>&1 &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
exit "$failed"
