"""Compare two frozen A implementations on every pretrained FP32 weight and one saved round."""
import argparse
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import torch


def load_trainer(folder, name):
    spec = importlib.util.spec_from_file_location(name, folder / 'zo_native.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('state', type=Path)
    parser.add_argument('model', choices=('llama', 'opt'))
    parser.add_argument('task')
    parser.add_argument('seed', type=int)
    parser.add_argument('candidate', type=Path)
    args = parser.parse_args()
    bundle = args.state / 'manifests/zo_native_matrix100_20261202'
    sys.path.insert(0, str(bundle))
    import zo_native_matrix100 as matrix

    key = args.model, args.task, 'A', args.seed
    with matrix.reader(matrix.run_folder(args.state, key) / 'progress.sqlite') as db:
        identity = matrix.metadata(db)
        cfg = identity['config']
        n = cfg['models'][args.model]
        packets = [json.loads(db.execute('SELECT value FROM records WHERE name=?',
                                         (f'c/1/{i}',)).fetchone()[0]) for i in range(n)]
    source = matrix.frozen_core(args.state, identity)
    hashes = matrix.code_hashes(args.candidate)
    if any(hashes[f] != identity['code'][f] for f in matrix.SOURCE_FILES[1:]):
        raise ValueError('training helpers differ')
    if torch.cuda.device_count() != 1 or cfg['weight_dtype'] != 'fp32' or cfg['directions'] != 1:
        raise ValueError('expected one GPU and single-direction FP32')
    sys.path.insert(0, str(source))
    from acl_table1_tasks import Task

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    task = Task(args.state / 'acl_table1', args.task, args.model, cfg)
    assert task.flat.numel() == identity['size']
    observations = {}
    for name, folder in [('original', source), ('candidate', args.candidate)]:
        impl = load_trainer(folder, name)
        torch.cuda.reset_peak_memory_stats()
        # The original aggregate writes to its CPU base only. Its input flat is
        # therefore still the pretrained model when constructing the candidate.
        protocol = impl.Protocol('A', task.flat, [[i] for i in range(n)], cfg, 262144)
        torch.cuda.synchronize()
        start = time.perf_counter()
        protocol.aggregate(1, None, packets)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        observations[name] = dict(seconds=elapsed, peak_bytes=torch.cuda.max_memory_allocated(),
                                  weights_sha256=hashlib.sha256(memoryview(protocol.base.numpy())
                                                               .cast('B')).hexdigest())
        del protocol
        gc.collect()
    original, candidate = observations['original'], observations['candidate']
    if original['weights_sha256'] != candidate['weights_sha256']:
        raise ValueError(f'FP32 weights differ: {observations}')
    if candidate['peak_bytes'] > original['peak_bytes'] or candidate['seconds'] >= original['seconds']:
        raise ValueError(f'candidate failed peak memory or speed check: {observations}')
    print(json.dumps(dict(key=key, parameters=identity['size'], observations=observations)))


if __name__ == '__main__':
    main()
