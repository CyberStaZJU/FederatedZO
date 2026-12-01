#!/usr/bin/env bash
set -euo pipefail
state=${1:?experiment state root}
export CUDA_VISIBLE_DEVICES=${2:?AutoDL GPU UUID}
method=${3:?decomfl}
previous=
case "$method:${4:-}" in
    decomfl:) tasks=(rte mnli); previous=sst2 ;;
    decomfl:qnli) tasks=(qnli) ;;
    decomfl:mnli) tasks=(mnli); previous=rte ;;
    *) exit 2 ;;
esac
release=zo_native_formal_20261201
formal=$state/manifests/$release
logs=$state/logs/$release
runs=$state/runs/$release/zo_native/opt
py=$state/env/bin/python
(cd "$formal" && sha256sum --quiet -c autodl-followup.sha256)
(cd "$state" && sha256sum --quiet -c "$formal/acl_table1_inputs.sha256")
exec 9>>"$logs/autodl.lock"
printf '%s waiting for GPU to run %s on %s\n' "$(date -Is)" "$method" "${tasks[*]}"
flock 9
if [[ -n $previous ]]; then
    "$py" "$formal/zo_native_curve.py" "$runs/$previous/$method/1e-06/progress.sqlite" --require-final >/dev/null
fi
for task in "${tasks[@]}"; do
    db=$runs/$task/$method/1e-06/progress.sqlite
    curve=$logs/opt-$task-$method-curve.tsv
    if [[ -s $db ]] && "$py" "$formal/zo_native_curve.py" "$db" --require-final >/dev/null 2>&1; then
        "$py" "$formal/zo_native_curve.py" "$db" --require-final >"$curve"
        continue
    fi
    test -z "$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader)"
    printf '%s starting OPT %s %s\n' "$(date -Is)" "$task" "$method"
    bash "$formal/zo_native_formal.sh" "$state" "$py" opt "$task" "$method"         >>"$logs/opt-$task-$method.log" 2>&1
    "$py" "$formal/zo_native_curve.py" "$db" --require-final >"$curve"
done
