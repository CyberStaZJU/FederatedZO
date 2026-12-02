#!/usr/bin/env bash
set -euo pipefail
root=${1:?experiment root}
cd "$root"
exec 9>"$root/logs/submit.lock"
flock -n 9
jobs=()
for entry in alpaca:a100 code:a100 gsm8k:4090r; do
    task=${entry%:*}
    gpu=${entry#*:}
    job=$(sbatch --parsable --hold \
        --partition=gpu --qos=urgent --gres="gpu:$gpu:1" --time=03:00:00 --mem=9G --cpus-per-task=4 \
        --job-name="kdd-rr-$task" --output="$root/logs/$task-%j.log" \
        "$root/repro/kdd_rr_slurm.sh" "$root" "$task" "$gpu" 10)
    jobs+=("$job")
    echo "$task $gpu $job"
done
nohup bash "$root/repro/kdd_rr_release.sh" "$root" "${jobs[@]}" >"$root/logs/release.log" 2>&1 </dev/null 9>&- &
