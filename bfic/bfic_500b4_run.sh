#!/usr/bin/env bash
# Run exactly one (task, arm, seed) group of bfic_glue_500b4_thap_v2_main_20261212.
# Protocol: batch 4, 500 rounds, lr 1e-6, ZO radius mu 1e-3,
# local_steps 10, 5-of-20
# clients, constant schedule, 100 train forwards per round, 50,000 per group.
# usage: bfic_500b4_run.sh <state_root> <python> <task> <arm> <seed>
set -uo pipefail
root=${1:?provide state root}
py=${2:?provide python executable}
task=${3:?provide task}
arm=${4:?provide arm}
seed=${5:?provide seed}
tag=bfic_glue_500b4_thap_v2_main_20261212
pkg="$root/manifests/$tag"
log="$root/logs/$tag"
out="$root/runs/$tag/$task/seed-$seed/$arm"
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p "$log" "$out"
cd "$pkg" || exit 1
sha256sum -c --status SHA256SUMS || { echo "$(date -Is) SHA256SUMS mismatch"; exit 1; }
if [[ -f "$out/final.json" ]] && "$py" -c 'import json,sys;d=json.load(open(sys.argv[1]));assert d["complete"] and d["rounds_reached"]==500' "$out/final.json" 2>/dev/null; then
    echo "$(date -Is) ALREADY_COMPLETE $task $arm seed$seed"
    exit 0
fi
echo "$(date -Is) START $task $arm seed$seed"
"$py" -u bfic_main_entry.py "$root" "$task" "$arm" "$seed" >>"$log/${task}_${arm}_seed${seed}.log" 2>&1
rc=$?
if (( rc != 0 )); then
    echo "$(date -Is) FAILED $task $arm seed$seed rc=$rc"
    tail -25 "$log/${task}_${arm}_seed${seed}.log"
    exit 3
fi
"$py" -c 'import json,sys;d=json.load(open(sys.argv[1]));assert d["complete"] and d["rounds_reached"]==500,d;print("verified",d["task"],d["arm"],d["seed"],d["final_validation"])' "$out/final.json" \
    || { echo "$(date -Is) FINAL_VERIFY_FAILED $task $arm seed$seed"; exit 3; }
echo "$(date -Is) FINISHED $task $arm seed$seed"
