#!/usr/bin/env bash
set -euo pipefail

state=${1:?experiment state root}
gpu=${2:?desktop GPU UUID}
driver=${3:?running pilot driver PID}
screen=${4:?running pilot controller PID}
py=$state/envs/decomfl-cuda/bin/python
bundle=$(cd "$(dirname "$0")" && pwd)
report=$state/logs/zo_native_acl_eq6_pilot_20261201/round10-screen.json

(cd "$bundle" && sha256sum --quiet --strict -c SHA256SUMS)
[[ $(ps -p "$screen" -o ppid= | tr -d ' ') == "$driver" ]]
driver_started=$(ps -p "$driver" -o lstart=)
resume_pilot() {
    if [[ $(ps -p "$driver" -o lstart=) == "$driver_started" ]]; then
        kill -CONT "$driver"
    fi
}
trap resume_pilot EXIT
trap 'exit 130' INT
trap 'exit 143' HUP TERM
kill -STOP "$driver"
printf '%s waiting for the 5e-6 pilot result\n' "$(date -Is)"
while [[ $(ps -p "$screen" -o state= | tr -d ' ') =~ ^[RDSTtI]$ ]]; do
    sleep 10
done
status=$("$py" -c 'import json,sys; r=json.load(open(sys.argv[1])); print(next(t["status"] for t in r["trials"] if t["lr"]==5e-6))' "$report")
if [[ $status == improved ]]; then
    printf '%s 5e-6 passed the pilot threshold\n' "$(date -Is)"
    exit 0
fi
[[ $status == inspect || $status == unstable ]]
export CUDA_VISIBLE_DEVICES=$gpu
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
"$py" -u "$bundle/zo_native_acl_lr_screen.py" "$state" "$bundle" "$gpu" \
    --server-rule eq6_literal --pilot-only --pilot-lrs 1e-5 5e-5
