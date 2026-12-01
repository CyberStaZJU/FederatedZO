#!/usr/bin/env bash
set -euo pipefail

state=${1:?experiment state root}
py=${2:?Python environment}
model=${3:?model}
task=${4:?task}
method=${5:?method}
if [[ $method == A ]]; then
    printf 'Use the single-direction A launcher\n' >&2
    exit 2
fi
bundle=$state/manifests/zo_native_fp32_20261201
formal=$state/manifests/zo_native_formal_20261201
if [[ $model == opt && -f $formal/opt-$task-$method.assigned-elsewhere ]]; then
    printf '%s %s %s is assigned to another node\n' "$(date -Is)" "$task" "$method" >&2
    exit 75
fi
if [[ $method == ours && -f $formal/acl-ours.paused ]]; then
    printf '%s skipping paused ACL Ours (%s %s)\n' "$(date -Is)" "$model" "$task"
    exit 0
fi
run_root=$state/runs/zo_native_formal_20261201
data=$state/acl_table1
model_dir=$state/opt_sst2_v1/assets/opt
if [[ $model == llama ]]; then
    model_dir=$state/data/acl_table1_llama_3b
    if [[ ! -d $model_dir ]]; then
        model_dir=$data/inputs/llama
    fi
fi
upstream=$state/repos/DeComFL
if [[ ! -d $upstream/.git ]]; then
    upstream=$data/DeComFL
fi
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
(cd "$bundle" && sha256sum --quiet -c SHA256SUMS)
(cd "$formal" && sha256sum --quiet -c SHA256SUMS)
test -d "$model_dir"
printf '%s %s %s %s GPU=%s\n' "$(date -Is)" "$model" "$task" "$method" "${CUDA_VISIBLE_DEVICES:?select one assigned GPU}"
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv,noheader
"$py" -c 'import torch, triton; assert torch.cuda.device_count() == 1; assert torch.ones(1,device="cuda").item() == 1; print(torch.__version__, torch.cuda.get_device_name(0), triton.__version__, flush=True)'
opts=()
if [[ $method == ours ]]; then
    opts=(--betas "$formal/zo_native_acl_fixed_betas_50.json" --server-rule eq5_replay)
fi
command=("$py" -u "$bundle/zo_native.py" "$data" "$run_root" "$model" "$task" "$method"
         --lr 1e-6 --config "$bundle/zo_native_fp32.json" --model-folder "$model_dir" --upstream-dir "$upstream" "${opts[@]}")
if [[ -z ${SLURM_JOB_ID:-} ]]; then
    exec "${command[@]}"
fi

# The parent receives Slurm's warning signal. Any uncommitted client is repeated.
resume() {
    kill -TERM "$worker" 2>/dev/null || true
    wait "$worker" || true
    printf '%s resubmitting job %s from its committed clients\n' "$(date -Is)" "$SLURM_JOB_ID"
    scontrol requeue "$SLURM_JOB_ID"
    exit 0
}
"${command[@]}" &
worker=$!
trap resume USR1
wait "$worker"
