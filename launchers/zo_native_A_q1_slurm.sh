#!/usr/bin/env bash
set -euo pipefail

action=${1:?submit or run}
state=${2:?experiment state root}
py=${3:?Python environment}
task=${4:?task}
case "$task" in
    sst2) gpu=4090r ;;
    sst5) gpu=a100 ;;
    qnli) gpu=4070ti ;;
    *) exit 2 ;;
esac
release=zo_native_A_q1_20261201
bundle=$state/manifests/$release
logs=$state/logs/$release
self=$bundle/zo_native_A_q1_slurm.sh
(cd "$bundle" && sha256sum --quiet --strict -c SHA256SUMS)

if [[ $action == submit ]]; then
    dependency=${5:-}
    name=native-opt-$task-A-q1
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
          --open-mode=append --output="$logs/opt-$task-A-q1-%j.log" --chdir="$state")
    [[ -z $dependency ]] || args+=(--dependency="$dependency")
    [[ $dependency != afternotok:* ]] || args+=(--kill-on-invalid-dep=yes)
    job=$(sbatch "${args[@]}" "$self" run "$state" "$py" "$task")
    printf '%s\t%s\t%s\t%s\n' "$(date -Is)" "$job" "$task" "${dependency:-initial}" >>"$logs/slurm-jobs.tsv"
    printf '%s\n' "$job"
    exit 0
fi

[[ $action == run && -n ${SLURM_JOB_ID:-} ]]
bash "$bundle/zo_native_A_q1.sh" "$state" "$py" opt "$task" &
worker=$!
next_segment() {
    kill -TERM "$worker" 2>/dev/null || true
    wait "$worker" || true
    bash "$self" submit "$state" "$py" "$task" "afterany:$SLURM_JOB_ID"
    exit 0
}
trap next_segment USR1
wait "$worker"
trap - USR1
db=$state/runs/$release/zo_native/opt/$task/A/1e-06/progress.sqlite
"$py" "$bundle/zo_native_curve.py" "$db" --require-final >"$logs/opt-$task-A-q1-curve.tsv"
