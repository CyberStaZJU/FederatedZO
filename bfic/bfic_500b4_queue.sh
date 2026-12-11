#!/usr/bin/env bash
# Serial queue over the requested tasks x 3 arms x 3 seeds on one GPU.
# Groups listed in $root/runs/<tag>/SKIP_GROUPS as "task:arm:seed" are skipped
# (used for FedMeZO cells already published in the 20c5a500 matrix).
# usage: bfic_500b4_queue.sh <state_root> <python> <task> [<task> ...]
set -uo pipefail
root=${1:?provide state root}
py=${2:?provide python executable}
shift 2
tag=bfic_glue_500b4_20261210
skipfile="$root/runs/$tag/SKIP_GROUPS"
mkdir -p "$root/runs/$tag" "$root/logs/$tag"
echo "$(date -Is) QUEUE_START tasks=$* host=$(hostname)"
for task in "$@"; do
    for seed in 0 1 2; do
        for arm in fedmezo bfic_full bfic_random; do
            if [[ -f "$skipfile" ]] && grep -qx "${task}:${arm}:${seed}" "$skipfile"; then
                echo "$(date -Is) SKIP $task $arm seed$seed (listed in SKIP_GROUPS)"
                continue
            fi
            bash "$root/manifests/$tag/bfic_500b4_run.sh" "$root" "$py" "$task" "$arm" "$seed"
            rc=$?
            if (( rc != 0 )); then echo "$(date -Is) QUEUE_STOP rc=$rc at $task $arm seed$seed"; exit "$rc"; fi
        done
    done
done
echo "$(date -Is) QUEUE_DONE tasks=$*"
