#!/usr/bin/env bash
set -euo pipefail

state=${1:?experiment state root}
gpu=${2:?desktop GPU UUID}
driver=${3:-}
worker=${4:-}
bundle=$(cd "$(dirname "$0")" && pwd)
formal=$state/logs/zo_native_formal_20261201
logs=$state/logs/${bundle##*/}
py=$state/envs/decomfl-cuda/bin/python
pilot_lrs=()
if (( $# > 4 )); then
    [[ $# == 6 ]]
    pilot_lrs=(--pilot-lrs "$5" "$6")
fi

export CUDA_VISIBLE_DEVICES=$gpu
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
(cd "$bundle" && sha256sum --quiet --strict -c SHA256SUMS)
mkdir -p "$logs"
exec 8>>"$logs/pilot.lock"
flock -n 8

if [[ -n $driver ]]; then
    # Let the active child finish while its parent holds the queue lock.
    [[ $(readlink "/proc/$driver/fd/9") == "$formal/desktop.lock" ]]
    [[ $(ps -p "$worker" -o ppid= | tr -d ' ') == "$driver" ]]
    driver_started=$(ps -p "$driver" -o lstart=)
    resume_queue() {
        if [[ $(ps -p "$driver" -o lstart=) == "$driver_started" ]]; then
            kill -CONT "$driver"
            printf '%s resumed desktop training queue\n' "$(date -Is)"
        fi
    }
    trap resume_queue EXIT
    trap 'exit 130' INT
    trap 'exit 143' HUP TERM
    kill -STOP "$driver"
    printf '%s waiting for current desktop worker %s to finish\n' "$(date -Is)" "$worker"
    while [[ $(ps -p "$worker" -o state= | tr -d ' ') =~ ^[RDSTtI]$ ]]; do
        sleep 10
    done
else
    exec 9>>"$formal/desktop.lock"
    flock -n 9
fi

active=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)
[[ -z $active ]] || { printf 'GPU became occupied by %s\n' "$active" >&2; exit 1; }
"$py" -c 'import torch; assert torch.cuda.device_count() == 1; assert torch.ones(1, device="cuda").item() == 1; print(torch.__version__, torch.cuda.get_device_name(0), flush=True)'
"$py" -u "$bundle/zo_native_acl_lr_screen.py" "$state" "$bundle" "$gpu" \
    --server-rule eq6_literal --pilot-only "${pilot_lrs[@]}"
