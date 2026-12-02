#!/usr/bin/env bash
set -euo pipefail
root=${1:?experiment root}
task=${2:?dataset}
through=${3:?last round}
cd "$root"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$root/repro:$root/env"
: "${CUDA_VISIBLE_DEVICES:?Slurm allocation required}"
py="$HOME/ZeroOrderAsync_state/opt_sst2_v1/envs/opt-cu128-cached/bin/python"
exec "$py" -Bu - "$root" "$task" "$through" <<'PY'
import json
import sys
from pathlib import Path

import torch
from kdd_rr_step_train import RATES, run

root = Path(sys.argv[1])
task = sys.argv[2]
through = int(sys.argv[3])
if task not in ("gsm8k", "code", "alpaca") or not 1 <= through <= 500:
    raise ValueError((task, through))
folder = root / "runs" / task / "seed-0"
reference = json.loads((folder / "fedmezo" / "manifest.json").read_text())
if reference["learning_rate"] != RATES[task] or reference["gpu"] != torch.cuda.get_device_name():
    raise RuntimeError("allocated GPU or learning rate differs from the paired control")
run(root, task, 0, through)
folder = folder / "step_round_robin"
checkpoint = torch.load(folder / "checkpoint.pt", map_location="meta", weights_only=True)
metrics = {int(k): v for k, v in json.loads((folder / "metrics.json").read_text()).items()}
if checkpoint["round"] < through or checkpoint["history"] != metrics or through not in metrics:
    raise RuntimeError("checkpoint and recorded evaluations differ")
print(f"verified {task} round {through}, held-out loss {metrics[through]}", flush=True)
PY
