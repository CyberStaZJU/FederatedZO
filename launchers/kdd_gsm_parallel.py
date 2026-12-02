"""Serialize transient FP32 loading, then train independent seeds in parallel."""
import argparse
import fcntl
import gc
import json
from pathlib import Path

import torch
import kdd_rr_gsm_pair as pair

build = pair.build_model


def load_and_trim(root, seed):
    with (root/'logs/model-load.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        model, pad = build(root, seed)
        model.cpu()
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        model.cuda()
        print(json.dumps(dict(seed=seed, after_load_allocated=torch.cuda.memory_allocated(),
                              after_load_reserved=torch.cuda.memory_reserved())), flush=True)
    return model, pad


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('seed',type=int,choices=[1,2])
    parser.add_argument('through',type=int)
    args = parser.parse_args()
    if not 1 <= args.through <= 500:
        parser.error('through must be within 1..500')
    pair.build_model = load_and_trim
    pair.run(args.root,'gsm8k',args.seed,args.through)
