#!/usr/bin/env bash
set -euo pipefail

action=${1:?prepare, queue, submit or run}
state=${2:?experiment state root}
lane=${3:?node name}
name=${4:-}
release=zo_native_extend70_20261202
bundle=$state/manifests/$release
logs=$state/logs/$release
self=$bundle/zo_native_extend70.sh
case "$lane" in
    desktop) py=$state/envs/decomfl-cuda/bin/python; gpu_lock=desktop.lock ;;
    gpuserver) py=$state/opt_sst2_v1/envs/opt-cu128-cached/bin/python ;;
    *) py=$state/env/bin/python; gpu_lock=autodl.lock ;;
esac
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p "$logs"
(cd "$bundle" && sha256sum --quiet --strict -c SHA256SUMS)

if [[ $action == prepare ]]; then
    exec "$py" "$bundle/zo_native_extend70.py" "$state" "$lane" --prepare
fi

if [[ $lane == gpuserver ]]; then
    gpu=$("$py" -c '
import json,sys
jobs=json.load(open(sys.argv[1]))["gpuserver"]
print(next(job["gpu"] for job in jobs if job["name"] == sys.argv[2]))
' "$bundle/zo_native_extend70.json" "$name")
    case "$action" in
        submit)
            dependency=${5:-}
            exec 8>>"$logs/submit.lock"
            flock 8
            for job in $(squeue --me -h --name="$name" -o '%i'); do
                if [[ $dependency != "afterany:$job" ]]; then
                    printf '%s\n' "$job"
                    exit 0
                fi
            done
            options=(--parsable --partition=gpu --time=03:00:00 --signal=B:USR1@180
                     --no-requeue --cpus-per-task=4 --mem=9216M --gres="gpu:$gpu:1"
                     --job-name="$name" --output="$logs/$name-%j.log" --chdir="$state")
            [[ -z $dependency ]] || options+=(--dependency="$dependency")
            job=$(sbatch "${options[@]}" "$self" run "$state" "$lane" "$name")
            printf '%s\t%s\t%s\t%s\n' "$(date -Is)" "$job" "$name" "${dependency:-initial}" >>"$logs/slurm-jobs.tsv"
            printf '%s\n' "$job"
            ;;
        run)
            [[ -n ${SLURM_JOB_ID:-} ]]
            "$py" -u "$bundle/zo_native_extend70.py" "$state" "$lane" "$name" &
            worker=$!
            next_segment() {
                kill -TERM "$worker" 2>/dev/null || true
                wait "$worker" || true
                bash "$self" submit "$state" "$lane" "$name" "afterany:$SLURM_JOB_ID"
                exit 0
            }
            trap next_segment USR1
            wait "$worker"
            ;;
        *) exit 2 ;;
    esac
    exit 0
fi

[[ $action == queue && ( $name == exclusive || $name == alongside ) ]]
export CUDA_VISIBLE_DEVICES=${5:?GPU UUID}
jobs=$("$py" -c '
import json,sys
jobs=json.load(open(sys.argv[1]))[sys.argv[2]]
print(*(job["name"] for job in jobs if job["queue"] == sys.argv[3]), sep=" ")
' "$bundle/zo_native_extend70.json" "$lane" "$name")
[[ -n $jobs ]]
if [[ $name == exclusive ]]; then
    exec 9>>"$state/logs/zo_native_formal_20261201/$gpu_lock"
    printf '%s waiting for %s\n' "$(date -Is)" "$gpu_lock"
    flock 9
fi
exec 8>>"$logs/extension-gpu.lock"
flock 8

for job in $jobs; do
    while true; do
        active=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader)
        if [[ -z $active ]]; then
            break
        fi
        if [[ $name == alongside && $active =~ ^[0-9]+$ ]] &&
           grep -zaFq "$state/" "/proc/$active/cmdline" &&
           grep -zaFq '/zo_native.py' "/proc/$active/cmdline"; then
            free=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits)
            host_kib=$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)
            if [[ $lane == desktop ]] && (( free >= 12 * 1024 && host_kib >= 20 * 1024 * 1024 )); then
                break
            fi
            if [[ $lane == WESTC ]] && (( free >= 8 * 1024 && host_kib >= 10 * 1024 * 1024 )); then
                break
            fi
        fi
        printf '%s %s waiting for accelerator capacity\n' "$(date -Is)" "$job"
        sleep 30
    done
    printf '%s starting %s\n' "$(date -Is)" "$job"
    "$py" -u "$bundle/zo_native_extend70.py" "$state" "$lane" "$job" >>"$logs/$job.log" 2>&1
    printf '%s completed %s\n' "$(date -Is)" "$job"
done
