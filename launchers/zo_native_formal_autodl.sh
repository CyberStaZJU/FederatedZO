#!/usr/bin/env bash
set -euo pipefail
state=${1:?experiment state root}
export CUDA_VISIBLE_DEVICES=${2:?AutoDL GPU UUID}
method=${3:?ours or decomfl}
case "$method" in ours|decomfl) ;; *) exit 2 ;; esac
release=zo_native_formal_20261201
formal=$state/manifests/$release
bundle=$state/manifests/zo_native_fp32_20261201
logs=$state/logs/$release
py=$state/env/bin/python
run_tag=opt-sst2-$method
method_path=$method
if [[ $method == ours ]]; then
    if [[ -f $formal/acl-ours.paused ]]; then
        printf '%s skipping paused ACL Ours (opt sst2)\n' "$(date -Is)"
        exit 0
    fi
    run_tag+=-eq5-replay
    method_path+=/eq5_replay
fi
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TOKENIZERS_PARALLELISM=false

exec 9>>"$logs/autodl.lock"
flock -n 9
printf '%s driver=%s method=%s\n' "$(date -Is)" "$$" "$method"
(cd "$formal" && sha256sum --quiet -c autodl.sha256)
(cd "$state" && sha256sum -c "$formal/opt-sst2-assets.sha256")
test -z "$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader)"
"$py" -u "$bundle/zo_client_vram.py" --check >"$logs/cuda-check.log" 2>&1
test -z "$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader)"
bash "$formal/zo_native_formal.sh" "$state" "$py" opt sst2 "$method" 2>&1 |
    awk '{print strftime("%Y-%m-%dT%H:%M:%S%z"), $0; fflush()}' >>"$logs/$run_tag.log"
db=$state/runs/$release/zo_native/opt/sst2/$method_path/1e-06/progress.sqlite
"$py" "$formal/zo_native_curve.py" "$db" --require-final >"$logs/$run_tag-curve.tsv"
printf '%s training and validation curve complete\n' "$(date -Is)"
