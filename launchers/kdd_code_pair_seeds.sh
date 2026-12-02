#!/usr/bin/env bash
#SBATCH --partition=gpu
#SBATCH --qos=urgent
#SBATCH --gres=gpu:4090r:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --job-name=kdd-codepair-s2
set -euo pipefail
seed=${1:?training seed}
[[ "$seed" == 1 || "$seed" == 2 ]]
cd "$HOME/ZeroOrderAsync_state/kdd_rr_20261202"
pack="$PWD/repro/code-pair-seeds"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/env"
: "${CUDA_VISIBLE_DEVICES:?allocated GPU required}"
(cd "$pack" && sha256sum --quiet -c checksums)
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    py="$HOME/ZeroOrderAsync_state/opt_sst2_v1/envs/opt-cu128-cached/bin/python"
    export KDD_SEGMENT_END=$(($(date +%s) + 10200))
else
    py="$HOME/ZeroOrderAsync_state/envs/decomfl-cuda/bin/python"
    while (( $(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits) < 15000 )); do sleep 10; done
fi
"$py" -Bu "$pack/kdd_rr_code_pair.py" "$PWD" code --seed "$seed" --through-round 500
if [[ -n "${SLURM_JOB_ID:-}" ]] && ! python3 -c 'import sys,json,pathlib; base=pathlib.Path("runs/code")/("seed-"+sys.argv[1]); sys.exit(not all("500" in json.loads((base/m/"metrics.json").read_text()) for m in ("fedmezo","step_round_robin")))' "$seed"; then
    sbatch --parsable --dependency="afterany:$SLURM_JOB_ID" --output="$PWD/logs/code-pair-s$seed-%j.log" "$pack/kdd_code_pair_seeds.sh" "$seed"
fi
