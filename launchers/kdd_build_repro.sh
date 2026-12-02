#!/usr/bin/env bash
# Build the runnable modules from the versioned training entry points and patches.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
out=${1:?destination directory}
mkdir "$out"
cp "$repo"/launchers/kdd_*.py "$repo"/launchers/kdd_*.sh "$out/"
for lib in kdd_rr_step_dolly:kdd_rr_step_train kdd_rr_gsm_pair:kdd_rr_gsm_pair kdd_rr_code_4090:kdd_rr_code_4090; do
    patch -s -o "$out/${lib#*:}.py" "$out/kdd_rr_train.py" < "$repo/patches/${lib%:*}.patch"
done
cp "$out/kdd_gsm_parallel.py" "$out/kdd_gsm_parallel_compact.py"
beta=zo_native_acl_annealed_0p9_0p99_betas_50.json
for group in gsm-native code-native native-multiseed; do
    mkdir "$out/$group"
    cp "$repo/launchers/zo_native_shared.py" "$out/kdd_rr_train.py" "$repo/configs/$beta" "$out/$group/"
done
cp "$out/kdd_gsm_native.py" "$out/kdd_gsm_native_run.sh" "$out/gsm-native/"
patch -s -o "$out/code-native/kdd_code_native.py" "$out/kdd_gsm_native.py" < "$repo/patches/kdd_code_native.patch"
cp "$out/kdd_code_native_slurm.sh" "$out/code-native/"
patch -s -o "$out/native-multiseed/kdd_native_multiseed.py" "$out/kdd_gsm_native.py" < "$repo/patches/kdd_native_multiseed.patch"
cp "$out/kdd_native_pair.sh" "$out/kdd_gsm_seed2_slurm.sh" "$out/native-multiseed/"
mkdir "$out/code-pair-seeds"
patch -s -o "$out/code-pair-seeds/kdd_rr_code_pair.py" "$out/kdd_rr_gsm_pair.py" < "$repo/patches/kdd_code_pair_seeds.patch"
cp "$out/kdd_rr_step_train.py" "$out/kdd_code_pair_seeds.sh" "$out/code-pair-seeds/"
hashcmd=(sha256sum)
if ! command -v sha256sum >/dev/null; then hashcmd=(shasum -a 256); fi
(cd "$out/native-multiseed" && "${hashcmd[@]}" kdd_native_multiseed.py kdd_rr_train.py zo_native_shared.py kdd_native_pair.sh "$beta" > checksums)
(cd "$out/code-pair-seeds" && "${hashcmd[@]}" kdd_rr_code_pair.py kdd_rr_step_train.py kdd_code_pair_seeds.sh > checksums)
chmod +x "$out"/*.sh "$out"/*/*.sh
