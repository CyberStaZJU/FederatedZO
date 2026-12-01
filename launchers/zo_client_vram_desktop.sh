#!/usr/bin/env bash
set -euo pipefail
state=/home/jczn2/ZeroOrderAsync_state
code=$state/manifests/zo_native_fp32_20261201
logs=$state/logs/zo_native_fp32_20261201
runs=$state/runs/zo_native_fp32_20261201
root=$state/acl_table1
py=$state/envs/decomfl-cuda/bin/python
export CUDA_VISIBLE_DEVICES=${1:?GPU UUID required}
export PYTHONPATH="$code"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
exec 9>>"$runs/driver.lock"
flock -n 9
cd "$code"
wait_idle() {
    while [[ -n $(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader) ]]; do
        sleep 5
    done
}
wait_idle
"$py" -u zo_client_vram.py --check >"$logs/kernel.log" 2>&1
dtypes=(fp32)
if [[ ${2:-} == --include-bf16 ]]; then
    dtypes+=(bf16)
fi
for dtype in "${dtypes[@]}"; do
    for method in inference fedkseed A decomfl ours; do
        name=$method
        config="$code/zo_native_fp32.json"
        if [[ $method == A ]]; then
            name=A-q1
            config="$code/zo_native_A_q1_fp32.json"
        fi
        result="$runs/$name-$dtype.json"
        if [[ -s "$result" ]] && "$py" -c 'import json,sys; r=json.load(open(sys.argv[1])); assert len(r["steps"])==5 and r["peak_allocated"]>r["before"]' "$result"; then
            continue
        fi
        wait_idle
        printf '%s starting %s %s\n' "$(date -Is)" "$method" "$dtype"
        "$py" -u zo_client_vram.py --root "$root" --weights "$state/data/acl_table1_llama_3b" \
            --method "$method" --config "$config" --dtype "$dtype" --output "$result" >"$logs/$name-$dtype.log" 2>&1
    done
done
