#!/usr/bin/env bash
set -euo pipefail
state=${1:?experiment state root}
export CUDA_VISIBLE_DEVICES=${2:?desktop GPU UUID}
formal=$state/manifests/zo_native_formal_20261201
logs=$state/logs/zo_native_formal_20261201
py=$state/envs/decomfl-cuda/bin/python
exec 9>>"$logs/desktop.lock"
flock -n 9
for task in sst2 sst5 rte qnli mnli; do
    for method in A decomfl fedkseed; do
        if [[ -n $(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader) ]]; then
            printf '%s GPU became occupied\n' "$(date -Is)" >&2
            exit 1
        fi
        bash "$formal/zo_native_formal.sh" "$state" "$py" llama "$task" "$method" \
            >>"$logs/llama-$task-$method.log" 2>&1
    done
done
