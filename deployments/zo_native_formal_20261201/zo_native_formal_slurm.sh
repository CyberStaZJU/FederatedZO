#!/usr/bin/env bash
set -euo pipefail

state=${2:?state root}
py=${3:?python environment}
task=${4:?task}
method=${5:?method}
if [[ $method == A && $task != sst2 ]]; then
    printf 'OPT %s A is assigned to AutoDL\n' "$task" >&2
    [[ $1 == submit ]] && exit 0
    exit 2
fi
if [[ $task == sst2 && $method == decomfl ]]; then
    printf 'OPT SST-2 DeComFL is assigned to AutoDL\n' >&2
    exit 2
fi
if [[ $method == decomfl && $task != sst5 ]]; then
    printf 'OPT %s DeComFL is assigned to AutoDL\n' "$task" >&2
    if [[ $1 == submit ]]; then
        exit 0
    fi
    exit 2
fi
if [[ $method == ours ]]; then
    printf "ACL Ours needs more host RAM than the one-GPU Slurm limit\n" >&2
    exit 2
fi
formal=$state/manifests/zo_native_formal_20261201
logs=$state/logs/zo_native_formal_20261201
self=$formal/zo_native_formal_slurm.sh
(cd "$formal" && sha256sum --quiet -c slurm.sha256)

if [[ $1 == submit ]]; then
    dependency_id=${6:-}
    if [[ $method == fedkseed && $dependency_id == afterok:* ]]; then
        printf 'OPT %s FedKSeed has its own submission\n' "$task" >&2
        exit 0
    fi
    mem=9216M
    gpu=4070ti
    if [[ $method == fedkseed ]]; then
        case "$task" in
            sst2|mnli) gpu=4090r ;;
            sst5|rte) gpu=a100 ;;
            qnli) gpu=4090 ;;
            *) exit 2 ;;
        esac
    fi
    job_name=native-opt-$task-$method
    exec 8>>"$logs/submit.lock"
    flock 8
    active=$(squeue --me -h --name="$job_name" -o '%i')
    for existing in $active; do
        if [[ $dependency_id != "afterany:$existing" ]]; then
            printf '%s\n' "$existing"
            exit 0
        fi
    done
    submit_args=(--parsable --partition=gpu --time=03:00:00 --signal=B:USR1@180 --no-requeue
                 --cpus-per-task=4 --mem="$mem" --gres="gpu:$gpu:1" --job-name="$job_name"
                 --open-mode=append --output="$logs/opt-$task-$method-%j.log" --chdir="$state")
    if [[ -n $dependency_id ]]; then
        submit_args+=(--dependency="$dependency_id")
    fi
    job=$(sbatch "${submit_args[@]}" "$self" run "$state" "$py" "$task" "$method")
    (
        flock 9
        printf '%s\t%s\t%s\t%s\t%s\n' "$(date -Is)" "$job" "$task" "$method" "${6:-initial}" >&9
    ) 9>>"$logs/slurm-jobs.tsv"
    printf '%s\n' "$job"
    exit 0
fi
[[ $1 == run && -n ${SLURM_JOB_ID:-} ]]

# The Slurm site requires a new job at each segment boundary. Keep the same
# GPU type and use the same scalar database in every segment.
next_segment() {
    kill -TERM "$worker" 2>/dev/null || true
    wait "$worker" || true
    printf '%s new segment for job %s\n' "$(date -Is)" "$SLURM_JOB_ID"
    bash "$self" submit "$state" "$py" "$task" "$method" "afterany:$SLURM_JOB_ID"
    exit 0
}
env -u SLURM_JOB_ID bash "$formal/zo_native_formal.sh" "$state" "$py" opt "$task" "$method" &
worker=$!
trap next_segment USR1
wait "$worker"
trap - USR1
