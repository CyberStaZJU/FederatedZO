#!/usr/bin/env bash
set -euo pipefail

state=${1:?state root}
run=${2:?model-task-method-seed}
job=${SLURM_JOB_ID:?Slurm allocation required}
bundle=$state/manifests/zo_native_matrix100_20261202
logs=$state/logs/${bundle##*/}
py=$state/opt_sst2_v1/envs/opt-cu128-cached/bin/python

export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
(cd "$bundle" && sha256sum --strict --quiet -c SHA256SUMS)

"$py" -u "$bundle/zo_native_matrix100.py" "$state" gpuserver "$run" &
worker=$!
segment_end() {
    kill -TERM "$worker" 2>/dev/null || true
    wait "$worker" || true
    printf 'Saved client packets for the next Slurm segment\n'
    exit 0
}
trap segment_end USR1
code=0
wait "$worker" || code=$?
if (( code != 0 && code != 75 )); then
    printf '%s\n' "$code" >"$logs/$run-$job.failed"
fi
exit "$code"
