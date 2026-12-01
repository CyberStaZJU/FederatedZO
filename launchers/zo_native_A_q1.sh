#!/usr/bin/env bash
set -euo pipefail

state=${1:?experiment state root}
py=${2:?Python environment}
model=${3:?opt or llama}
task=${4:?task}
bundle=$(cd "$(dirname "$0")" && pwd)
release=${bundle##*/}
logs=$state/logs/$release
run=$state/runs/$release
data=$state/acl_table1
upstream=$state/repos/DeComFL
[[ -d $upstream/.git ]] || upstream=$data/DeComFL
case "$model" in
    opt) weights=$state/opt_sst2_v1/assets/opt ;;
    llama) weights=$state/data/acl_table1_llama_3b ;;
    *) exit 2 ;;
esac

export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
(cd "$bundle" && sha256sum --quiet --strict -c SHA256SUMS)
"$py" -c 'import torch; assert torch.cuda.device_count() == 1; assert torch.ones(1, device="cuda").item() == 1; print(torch.__version__, torch.cuda.get_device_name(), flush=True)'

audit=$logs/memory/$model-$task
mkdir -p "$audit"
if [[ ! -s $audit/inference.json ]]; then
    "$py" -u "$bundle/zo_client_vram.py" --root "$data" --weights "$weights" \
        --config "$bundle/zo_native_A_q1_fp32.json" --model "$model" --method inference \
        --dtype fp32 --output "$audit/inference.json"
fi
if [[ ! -s $audit/q1.json ]]; then
    "$py" -u "$bundle/zo_client_vram.py" --root "$data" --weights "$weights" \
        --config "$bundle/zo_native_A_q1_fp32.json" --model "$model" --method A \
        --dtype fp32 --output "$audit/q1.json"
fi
"$py" - "$audit" <<'PY'
import json
import sys
from pathlib import Path

folder = Path(sys.argv[1])
inference, q1 = (json.loads((folder / name).read_text()) for name in ('inference.json', 'q1.json'))
assert inference['method'] == 'inference' and q1['method'] == 'A'
for key in ('model', 'gpu', 'seed', 'dtype', 'params', 'model_revision'):
    assert inference[key] == q1[key], key
assert len(q1['steps']) == len(inference['steps']) == 5
for reference, step in zip(inference['steps'], q1['steps'], strict=True):
    assert reference['rows'] == step['rows'] and reference['queries'] == 1 and step['queries'] == 2
    assert reference['directions'] == 0 and step['directions'] == 1
for key in ('peak_allocated', 'peak_reserved', 'sampled_process_mib'):
    print(key, 'inference', inference[key], 'q1', q1[key], flush=True)
assert q1['peak_allocated'] - inference['peak_allocated'] <= 64 * 2**20
PY

printf '%s start %s %s A q=1\n' "$(date -Is)" "$model" "$task"
exec "$py" -u "$bundle/zo_native.py" "$data" "$run" "$model" "$task" A \
    --lr 1e-6 --config "$bundle/zo_native_A_q1_fp32.json" \
    --model-folder "$weights" --upstream-dir "$upstream"
