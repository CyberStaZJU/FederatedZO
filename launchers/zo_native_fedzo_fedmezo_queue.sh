#!/usr/bin/env bash
set -euo pipefail

role=${1:?submit-opt, run-opt, or desktop}
state=${2:?experiment state root}
py=${3:?Python environment}
bundle=$(cd "$(dirname "$0")" && pwd)
logs=$state/logs/${bundle##*/}
runs=$state/runs/${bundle##*/}
script=$bundle/zo_native_fedzo_fedmezo_queue.sh
mkdir -p "$logs"
(cd "$bundle" && sha256sum --strict --quiet -c SHA256SUMS)
tasks=(sst2 sst5 mnli rte qnli)
seeds=(20261130 20261201 20261202)
methods=(fedmezo fedzo)

submit_task() {
    local task=$1 dependency=${2:-} name gpu active
    name=opt-$task-fedzo-fedmezo
    case "$task" in
        sst2) gpu=4090r ;;
        sst5) gpu=a100 ;;
        mnli|qnli) gpu=4090 ;;
        rte) gpu=4070ti ;;
        *) return 2 ;;
    esac
    local args=(--parsable --partition=gpu --gres="gpu:$gpu:1" --cpus-per-task=4 --mem=9216M
                --time=03:00:00 --signal=B:USR1@180 --no-requeue --job-name="$name"
                --output="$logs/$name-%j.log" --open-mode=append)
    (
        flock 8
        active=$(squeue --me -h --name="$name" -o '%i' | awk -v current="$dependency" '$1 != current')
        if [[ -z $active ]]; then
            [[ -z $dependency ]] || args+=(--dependency="afterany:$dependency")
            active=$(sbatch "${args[@]}" "$script" run-opt "$state" "$py" "$task")
        fi
        printf '%s\t%s\n' "$task" "$active"
    ) 8>>"$logs/submit.lock"
}

if [[ $role == submit-opt ]]; then
    for task in "${tasks[@]}"; do
        submit_task "$task"
    done
    exit 0
fi

wait_for_desktop() {
    local model=$1 gpu=$2 required_gpu=8192 required_ram=20 mib ram
    if [[ $model == llama ]]; then
        required_gpu=16384
        required_ram=28
    fi
    while :; do
        mib=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
        ram=$(awk '$1=="MemAvailable:" { print $2 }' /proc/meminfo)
        if (( mib >= required_gpu && ram >= required_ram * 1024 * 1024 )); then
            printf '%s capacity %s GPU=%s MiB host=%s KiB\n' "$(date -Is)" "$model" "$mib" "$ram"
            return
        fi
        printf '%s waiting for %s GPU=%s MiB host=%s KiB\n' "$(date -Is)" "$model" "$mib" "$ram"
        sleep 60
    done
}

run_one() {
    local model=$1 task=$2 method=$3 seed=$4
    shift 4
    local label=$model-$task-$method-$seed db=$runs/seed-$seed/zo_native/$model/$task/$method/1e-06/progress.sqlite
    if [[ -f $db ]] && "$py" "$bundle/zo_native_curve.py" "$db" --require-final >"$logs/$label-curve.tsv" 2>/dev/null; then
        return
    fi
    [[ $role != desktop ]] || wait_for_desktop "$model" "$CUDA_VISIBLE_DEVICES"
    "$py" -u "$bundle/zo_native_fedzo_fedmezo.py" "$state" "$model" "$task" "$method" "$seed" "$@" \
        >>"$logs/$label.log" 2>&1 &
    worker=$!
    wait "$worker"
    worker=
    if (( $# == 0 )); then
        "$py" "$bundle/zo_native_curve.py" "$db" --require-final >"$logs/$label-curve.tsv"
    fi
}

export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
if [[ $role == run-opt && -n ${SLURM_JOB_ID:-} ]]; then
    task=${4:?OPT task}
    worker=
    next_segment() {
        if [[ -n $worker ]]; then
            kill -TERM "$worker" 2>/dev/null || true
            wait "$worker" || true
        fi
        printf '%s Slurm continuation from packet checkpoints\n' "$(date -Is)"
        submit_task "$task" "$SLURM_JOB_ID"
        exit 0
    }
    trap next_segment USR1
    for seed in "${seeds[@]}"; do
        if [[ $task == sst2 && $seed == "${seeds[0]}" ]]; then continue; fi
        for method in "${methods[@]}"; do
            run_one opt "$task" "$method" "$seed"
        done
    done
elif [[ $role == desktop ]]; then
    export CUDA_VISIBLE_DEVICES=${4:?exclusive CUDA ID or GPU UUID}
    exec 9>>"$logs/desktop.lock"
    flock -n 9
    for method in "${methods[@]}"; do
        run_one opt sst2 "$method" "${seeds[0]}" --through-round 1
    done
    for method in "${methods[@]}"; do
        run_one opt sst2 "$method" "${seeds[0]}"
    done
    for seed in "${seeds[@]}"; do
        for task in "${tasks[@]}"; do
            for method in "${methods[@]}"; do
                run_one llama "$task" "$method" "$seed"
            done
        done
    done
else
    exit 2
fi
