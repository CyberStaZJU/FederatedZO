#!/usr/bin/env bash
#SBATCH --partition=gpu
#SBATCH --qos=urgent
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --job-name=kdd-gsm-s2-fks
set -euo pipefail
cd "$HOME/ZeroOrderAsync_state/kdd_rr_20261202"
: "${CUDA_VISIBLE_DEVICES:?Slurm GPU required}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/env"
export KDD_SEGMENT_END=$(($(date +%s) + 10200))
pack="$PWD/repro/native-multiseed"
py="$HOME/ZeroOrderAsync_state/opt_sst2_v1/envs/opt-cu128-cached/bin/python"
(cd "$pack" && sha256sum --quiet -c checksums)
"$py" -Bu "$pack/kdd_native_multiseed.py" "$PWD" fedkseed gsm8k 2 500
if ! python3 -c 'import json,sys; sys.exit("500" not in json.load(open("runs/gsm-native/seed-2/fedkseed/metrics.json")))'; then
    sbatch --parsable --dependency="afterany:$SLURM_JOB_ID" --output="$PWD/logs/native-gsm8k-2-fedkseed-%j.log" "$pack/kdd_gsm_seed2_slurm.sh"
fi
