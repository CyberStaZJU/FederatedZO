#!/usr/bin/env bash
set -euo pipefail
root=${1:?KDD experiment root}
task=${2:?dataset}
seed=${3:?paired training seed}
card=${4:-}
cd "$root"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
: "${CUDA_VISIBLE_DEVICES:?assigned GPU required}"
pack="$root/repro/native-multiseed"
case "$task" in code) group=code-native ;; gsm8k) group=gsm-native ;; *) exit 2 ;; esac
[[ "$seed" = 1 || "$seed" = 2 ]]
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    py="$HOME/ZeroOrderAsync_state/opt_sst2_v1/envs/opt-cu128-cached/bin/python"
    export PYTHONPATH="$root/env"
    export KDD_SEGMENT_END=$(($(date +%s) + 10200))
elif [[ -x "$root/env/bin/python" ]]; then
    py="$root/env/bin/python"
else
    py="$HOME/ZeroOrderAsync_state/envs/decomfl-cuda/bin/python"
    export PYTHONPATH="$root/env"
fi
exec 8>"logs/native-pair-$task-$seed.lock"
flock -n 8
(cd "$pack" && sha256sum --quiet -c checksums)
pids=()
for arm in decomfl fedkseed; do
    out="runs/$group/seed-$seed/$arm"
    if [[ -f "$out/metrics.json" && -f "$out/checkpoint.pt" ]] && python3 -c 'import json,sys;sys.exit("500" not in json.load(open(sys.argv[1])))' "$out/metrics.json"; then
        continue
    fi
    if [[ -z "${SLURM_JOB_ID:-}" ]]; then
        echo "Waiting for a model slot for $arm on GPU $CUDA_VISIBLE_DEVICES"
        until (( $(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits) >= 15000 )); do sleep 12; done
    fi
    "$py" -Bu "$pack/kdd_native_multiseed.py" "$root" "$arm" "$task" "$seed" 500 >>"logs/native-$task-$seed-$arm.log" 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
(( rc == 0 )) || exit 1
if ! python3 -c 'import json,sys,pathlib; sys.exit(not all("500" in json.loads((pathlib.Path(sys.argv[1])/m/"metrics.json").read_text()) for m in ("decomfl","fedkseed")))' "runs/$group/seed-$seed"; then
    [[ -n "${SLURM_JOB_ID:-}" && -n "$card" ]]
    sbatch --parsable --dependency="afterany:$SLURM_JOB_ID" --partition=gpu --qos=urgent --gres="gpu:$card:1" --cpus-per-task=6 --mem=9G --time=03:00:00 --job-name="kdd-$task-s$seed" --output="$root/logs/native-$task-$seed-%j.log" "$pack/kdd_native_pair.sh" "$root" "$task" "$seed" "$card"
fi
