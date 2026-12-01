#!/usr/bin/env bash
set -euo pipefail

action=${1:?submit or run}
state=${2:?experiment state root}
task=${3:?task}
method=${4:?method}
seed=${5:?seed}
bundle=$state/manifests/zo_native_baselines_3seeds_balanced_20261201
core=$state/manifests/zo_native_fp32_20261201
logs=$state/logs/${bundle##*/}
out=$state/runs/${bundle##*/}/seed-$seed
py=$state/opt_sst2_v1/envs/opt-cu128-cached/bin/python
self=$bundle/zo_native_baselines_3seeds_slurm.sh
upstream=$state/repos/DeComFL
[[ -d $upstream/.git ]] || upstream=$state/acl_table1/DeComFL

(cd "$bundle" && sha256sum --strict --quiet -c SHA256SUMS)
gpu=$("$py" - "$bundle" "$task" "$method" "$seed" <<'PY'
import json
import sys
from pathlib import Path
bundle, task, method, seed = sys.argv[1:]
cfg = json.loads((Path(bundle) / 'zo_native_baselines_3seeds.json').read_text())
run = ['opt', task, int(seed)]
if method == 'A':
    assert task == 'mnli' and run in cfg['a_lanes']['gpuserver']
    print('4090r')
else:
    assert method in cfg['methods'] and run in cfg['lanes']['gpuserver']
    print(cfg['slurm_gpu'][f'{task}-{seed}'])
PY
)

name=opt-$task-$method-seed-$seed
if [[ $action == submit ]]; then
    dependency=${6:-}
    exec 8>>"$logs/submit.lock"
    flock 8
    active=$(squeue --me -h --name="$name" -o '%i')
    for existing in $active; do
        case "$dependency" in
            "afterany:$existing"|"afternotok:$existing") ;;
            *) printf '%s\n' "$existing"; exit 0 ;;
        esac
    done
    args=(--parsable --partition=gpu --time=03:00:00 --signal=B:USR1@180 --no-requeue
          --cpus-per-task=4 --mem=9216M --gres="gpu:$gpu:1" --job-name="$name"
          --open-mode=append --output="$logs/$name-%j.log" --chdir="$state")
    [[ -z $dependency ]] || args+=(--dependency="$dependency")
    [[ $dependency != afternotok:* ]] || args+=(--kill-on-invalid-dep=yes)
    job=$(sbatch "${args[@]}" "$self" run "$state" "$task" "$method" "$seed")
    printf '%s\t%s\t%s\t%s\n' "$(date -Is)" "$job" "$name" "${dependency:-initial}" >>"$logs/slurm-jobs.tsv"
    printf '%s\n' "$job"
    exit 0
fi

[[ $action == run && -n ${SLURM_JOB_ID:-} ]]
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
(cd "$core" && sha256sum --strict --quiet -c "$bundle/training.sha256")
"$py" -c 'import torch; assert torch.cuda.device_count() == 1; assert torch.ones(1,device="cuda").item() == 1; print(torch.cuda.get_device_name(0), flush=True)'
config="$bundle/seed-$seed.json"
[[ $method != A ]] || config="$bundle/seed-$seed-A.json"
"$py" -u "$core/zo_native.py" "$state/acl_table1" "$out" opt "$task" "$method" \
    --lr 1e-6 --config "$config" --upstream-dir "$upstream" \
    --model-folder "$state/opt_sst2_v1/assets/opt" &
worker=$!
next_segment() {
    kill -TERM "$worker" 2>/dev/null || true
    wait "$worker" || true
    bash "$self" submit "$state" "$task" "$method" "$seed" "afterany:$SLURM_JOB_ID"
    exit 0
}
trap next_segment USR1
wait "$worker"
trap - USR1
db=$out/zo_native/opt/$task/$method/1e-06/progress.sqlite
"$py" "$bundle/zo_native_curve.py" "$db" --require-final >"$logs/$name-curve.tsv"
