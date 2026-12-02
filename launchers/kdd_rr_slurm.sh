#!/usr/bin/env bash
set -euo pipefail
root=${1:?experiment root}
task=${2:?dataset}
gpu=${3:?Slurm GPU type}
target=${4:-10}
cd "$root"
py="$HOME/ZeroOrderAsync_state/opt_sst2_v1/envs/opt-cu128-cached/bin/python"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$root/env" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
: "${CUDA_VISIBLE_DEVICES:?Slurm GPU allocation required}"
if (( target == 10 )); then
    "$py" -Bu repro/kdd_rr_verify.py "$root"
fi
"$py" -Bu repro/kdd_rr_train.py "$root" "$task" --through-round "$target"
# The trainer exits successfully only after both arms have committed this boundary.
if (( target < 500 )); then
    # Measured paired rounds take 7–15 seconds. Keep checkpoints every 10 rounds.
    next=$((target + 100))
    if (( next > 500 )); then next=500; fi
    sbatch --parsable --dependency="afterok:$SLURM_JOB_ID" --kill-on-invalid-dep=yes \
        --job-name="kdd-rr-$task" --partition=gpu --qos=urgent --gres="gpu:$gpu:1" \
        --time=03:00:00 --cpus-per-task=4 --mem=9G --output="$root/logs/$task-%j.log" \
        "$root/repro/kdd_rr_slurm.sh" "$root" "$task" "$gpu" "$next"
fi
