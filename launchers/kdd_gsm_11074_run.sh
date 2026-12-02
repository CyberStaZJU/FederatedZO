#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/kdd_gsm_rr_3seed
exec 8>logs/pair-queue.lock
flock -n 8
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
while [[ ! -s verified-model/pytorch_model.bin ]]; do sleep 10; done
echo '32268cfa47263b8abef86c9238e3ec7d64faabde504413b8e0a4d56002d76ec0  verified-model/pytorch_model.bin' | sha256sum -c -
echo '938499984c9dad7f591dd00a6a9c2bdffd7df84a630518eef7087499a6c511ce  data/gsm8k-0.pt' | sha256sum -c -
env/bin/python -c 'import torch; print(torch.cuda.get_device_name(), torch.ones(1,device="cuda").item(),flush=True)'
for through in 10 500; do
    for seed in 1 2; do
        env/bin/python -Bu repro/kdd_rr_gsm_pair.py "$PWD" gsm8k --seed "$seed" --through-round "$through" >> "logs/seed-$seed.log" 2>&1
    done
done
