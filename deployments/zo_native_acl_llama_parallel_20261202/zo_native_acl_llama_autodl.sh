#!/usr/bin/env bash
set -euo pipefail

state=${1:?experiment state root}
instance=${2:?AutoDL port for the assigned GPU lanes}
bundle=$(cd "$(dirname "$0")" && pwd)
release=${bundle##*/}
logs=$state/logs/$release
py=$state/env/bin/python
weights=$state/data/acl_table1_llama_3b
metadata=$state/manifests/zo_native_baselines_3seeds_balanced_20261201
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$logs"
exec 9>>"$logs/bootstrap.lock"
flock -n 9
(cd "$bundle" && sha256sum --strict --quiet -c SHA256SUMS)

ready=no
for attempt in {1..160}; do
    if [[ -x $py && -s $metadata/acl_table1_inputs.sha256 &&
          -s $metadata/llama-verified.json && -d $state/repos/DeComFL/.git &&
          -s $weights/model-00001-of-00002.safetensors &&
          -s $weights/model-00002-of-00002.safetensors ]] && ! pgrep -x rsync >/dev/null; then
        ready=yes
        break
    fi
    printf '%s waiting for the asset transfer\n' "$(date -Is)"
    sleep 15
done
[[ $ready == yes ]]
"$py" -u "$bundle/zo_native_acl_llama_dual.py" "$state" "$instance"
expected=$("$py" -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["instances"][sys.argv[2]]))' \
    "$bundle/zo_native_acl_llama_dual.json" "$instance")
mapfile -t gpus < <(nvidia-smi --query-gpu=uuid --format=csv,noheader)
[[ ${#gpus[@]} -eq "$expected" ]]
workers=()
for i in "${!gpus[@]}"; do
    "$py" -u "$bundle/zo_native_acl_llama_dual.py" "$state" "$instance" \
        --lane "$i" --gpu "${gpus[$i]}" >>"$logs/gpu-$i.log" 2>&1 &
    pid=$!
    workers+=("$pid")
    printf '%s GPU %s %s driver %s\n' "$(date -Is)" "$i" "${gpus[$i]}" "$pid"
    sleep 10
done
failed=0
for pid in "${workers[@]}"; do
    if ! wait "$pid"; then
        printf '%s GPU driver %s failed\n' "$(date -Is)" "$pid" >&2
        failed=1
    fi
done
exit "$failed"
