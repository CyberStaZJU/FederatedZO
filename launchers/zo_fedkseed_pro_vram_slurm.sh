#!/usr/bin/env bash
set -euo pipefail

state=${1:?state root}
py=${2:?python environment}
release=zo_fedkseed_pro_audit_20261201
bundle=$state/manifests/$release
out=$state/runs/$release/${SLURM_JOB_ID:?Slurm GPU allocation required}
: "${CUDA_VISIBLE_DEVICES:?Slurm GPU visibility required}"
mkdir -p "$out"
(cd "$bundle" && sha256sum --quiet -c SHA256SUMS)
(cd "$state" && sha256sum --quiet -c "$bundle/acl_table1_opt_assets.sha256" &&
    sha256sum --quiet -c "$bundle/acl_table1_inputs.sha256")

export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
"$py" -c 'import torch; assert torch.cuda.device_count()==1; assert torch.ones(1,device="cuda").item()==1'
"$py" -u "$bundle/zo_client_vram.py" --check
for method in inference fedkseed-pro; do
    "$py" -u "$bundle/zo_client_vram.py" --model opt --root "$state/acl_table1" \
        --weights "$state/opt_sst2_v1/assets/opt" --config "$bundle/zo_native_fedkseed_pro_fp32.json" \
        --method "$method" --dtype fp32 --output "$out/$method.json"
done
"$py" - "$out" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
baseline = json.loads((path / "inference.json").read_text())
pro = json.loads((path / "fedkseed-pro.json").read_text())
assert pro["replay_seeds"] == 4096
assert [s["rows"] for s in pro["steps"]] == [s["rows"] for s in baseline["steps"]]
assert sum(s["queries"] for s in pro["steps"]) == 10
delta = pro["peak_allocated"] - baseline["peak_allocated"]
print("inference_peak_allocated_bytes", baseline["peak_allocated"], "pro_peak_allocated_bytes",
      pro["peak_allocated"], "delta_bytes", delta, flush=True)
if delta > 64 * 2**20:
    raise SystemExit("FedKSeed-Pro peak is more than 64 MiB above inference")
PY
