#!/usr/bin/env bash
set -euo pipefail

state=${1:?experiment state root}
export CUDA_VISIBLE_DEVICES=${2:?GPU UUID}
lane=${3:?desktop or autodl}
bundle=$(cd "$(dirname "$0")" && pwd)
formal=$state/manifests/zo_native_formal_20261201
old_logs=$state/logs/zo_native_formal_20261201
logs=$state/logs/${bundle##*/}
(cd "$bundle" && sha256sum --quiet --strict -c SHA256SUMS)
case "$lane" in
    desktop) model=llama; tasks=(sst2 sst5 rte qnli mnli); py=$state/envs/decomfl-cuda/bin/python ;;
    autodl) model=opt; tasks=(rte mnli); py=$state/env/bin/python ;;
    *) exit 2 ;;
esac
exec 9>>"$old_logs/$lane.lock"
printf '%s waiting for the %s GPU queue\n' "$(date -Is)" "$lane"
flock 9
for task in "${tasks[@]}"; do
    [[ -z $(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader) ]]
    bash "$bundle/zo_native_A_q1.sh" "$state" "$py" "$model" "$task" >>"$logs/$model-$task-A-q1.log" 2>&1
    db=$state/runs/${bundle##*/}/zo_native/$model/$task/A/1e-06/progress.sqlite
    "$py" "$bundle/zo_native_curve.py" "$db" --require-final >"$logs/$model-$task-A-q1-curve.tsv"
done

if [[ $lane == desktop ]]; then
    # Resume the desktop baselines after the A sweep.
    for task in sst2 sst5 rte qnli mnli; do
        for method in decomfl fedkseed; do
            db=$state/runs/zo_native_formal_20261201/zo_native/llama/$task/$method/1e-06/progress.sqlite
            if [[ -s $db ]] && "$py" "$bundle/zo_native_curve.py" "$db" --require-final >/dev/null 2>&1; then
                continue
            fi
            [[ -z $(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader) ]]
            bash "$formal/zo_native_formal.sh" "$state" "$py" llama "$task" "$method" \
                >>"$old_logs/llama-$task-$method.log" 2>&1
        done
    done
fi
