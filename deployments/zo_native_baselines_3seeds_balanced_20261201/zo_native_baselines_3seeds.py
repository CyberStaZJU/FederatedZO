"""Extend the verified baseline sweep with two paired seeds on three AutoDL nodes."""
import argparse
import fcntl
import hashlib
import itertools
import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path


def plan_for(bundle, core, lane):
    plan = json.loads((bundle / 'zo_native_baselines_3seeds.json').read_text())
    cfg = json.loads((core / 'zo_native_fp32.json').read_text())
    first, *added = plan['seeds']
    assert cfg['seed'] == first and len(added) == 2 and len(set(plan['seeds'])) == 3
    assert cfg['rounds'] == 50 and cfg['local_steps'] == 5 and cfg['directions'] == 50
    assert plan['methods'] == ['fedkseed', 'decomfl']
    assert set(plan['slurm_gpu']) == {f'{task}-{seed}' for _, task, seed in plan['lanes']['gpuserver']}
    assigned = [tuple(run) for runs in plan['lanes'].values() for run in runs]
    assert len(assigned) == len(set(assigned))
    assert set(assigned) == set(itertools.product(cfg['models'], cfg['tasks'], added))
    runs = [(model, task, method, seed)
            for method in plan['methods'] for model, task, seed in plan['lanes'][lane]]
    return cfg, added, sorted(runs, key=lambda run: run[0] == 'llama')


def process_running(handle):
    pid, started = handle.split(':', 1)
    try:
        fields = (Path('/proc') / pid / 'stat').read_text().rsplit(')', 1)[1].split()
    except FileNotFoundError:
        return False
    return fields[0] != 'Z' and fields[19] == started


def verify_llama(bundle, weights, revision):
    issued = json.loads((bundle / 'llama-verified.json').read_text())
    assert issued['meta_revision'] == revision
    sizes = issued['bytes']
    print('waiting for the LLaMA transfer if any files are incomplete', flush=True)
    while any(not (weights/name).is_file() or (weights/name).stat().st_size != size
              for name, size in sizes.items()):
        time.sleep(30)
    for name, checksum in issued['sha256'].items():
        with (weights / name).open('rb') as f:
            assert hashlib.file_digest(f, 'sha256').hexdigest() == checksum, name
    print('verified LLaMA checkpoint', revision, flush=True)


def complete(db, run):
    if not db.exists():
        return False
    with sqlite3.connect(db.as_uri() + '?mode=ro', uri=True) as connection:
        records = dict(connection.execute("SELECT name,value FROM records WHERE name IN ('manifest','result')"))
    if 'manifest' in records:
        manifest = json.loads(records['manifest'])
        assert (manifest['model'], manifest['task'], manifest['method'], manifest['config']['seed']) == run
        return 'result' in records
    return False


def main(state, lane, gpu, after, check):
    bundle = Path(__file__).resolve().parent
    core = state / 'manifests/zo_native_fp32_20261201'
    formal = state / 'logs/zo_native_formal_20261201'
    logs = state / 'logs' / bundle.name
    cfg, added, runs = plan_for(bundle, core, lane)
    for path, manifest in ((bundle, bundle/'SHA256SUMS'),
                           (core, bundle/'training.sha256'),
                           (state, bundle/'acl_table1_inputs.sha256'),
                           (state, bundle/'acl_table1_opt_assets.sha256')):
        subprocess.run(['sha256sum', '--strict', '--quiet', '-c', str(manifest)], cwd=path, check=True)
    upstream = state / 'repos/DeComFL'
    if not (upstream / '.git').is_dir():
        upstream = state / 'acl_table1/DeComFL'
    commit = subprocess.check_output(['git', '-C', str(upstream), 'rev-parse', 'HEAD'], text=True).strip()
    assert commit == cfg['upstream']
    weights = {'opt': state/'opt_sst2_v1/assets/opt', 'llama': state/'data/acl_table1_llama_3b'}
    print(f'{lane}: verified OPT, training inputs and {len(runs)} assigned runs', flush=True)
    if check:
        return
    assert lane != 'gpuserver', 'use the Slurm launcher for gpuserver'

    configs = logs / 'resolved-configs'
    configs.mkdir(parents=True, exist_ok=True)
    for seed in added:
        path = configs / f'seed-{seed}.json'
        chosen = dict(cfg, seed=seed)
        if path.exists():
            assert json.loads(path.read_text()) == chosen
        else:
            path.write_text(json.dumps(chosen, indent=2) + '\n')

    os.environ.update(CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
                      OPENBLAS_NUM_THREADS='2', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      PYTHONDONTWRITEBYTECODE='1', TOKENIZERS_PARALLELISM='false',
                      CUBLAS_WORKSPACE_CONFIG=':4096:8')
    print(f'{lane}: waiting for predecessors {after} and the GPU lock', flush=True)
    while any(process_running(handle) for handle in after):
        time.sleep(10)

    failed = []
    llama_verified = False
    lock_name = 'desktop.lock' if lane == 'desktop' else 'autodl.lock'
    with (formal/lock_name).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        active = subprocess.check_output(['nvidia-smi', '-i', gpu,
            '--query-compute-apps=pid', '--format=csv,noheader'], text=True)
        assert not active.strip(), active
        subprocess.run([sys.executable, '-c',
                        'import torch; assert torch.cuda.device_count() == 1; '
                        'assert torch.ones(1, device="cuda").item() == 1; '
                        'print(torch.__version__, torch.cuda.get_device_name(), flush=True)'], check=True)
        for model, task, method, seed in runs:
            run = (model, task, method, seed)
            if model == 'llama' and not llama_verified:
                verify_llama(bundle, weights['llama'], cfg['llama_revision'])
                llama_verified = True
            name = f'{model}-{task}-{method}-seed-{seed}'
            output = state/'runs'/bundle.name/f'seed-{seed}'
            db = output/'zo_native'/model/task/method/str(cfg['lr'])/'progress.sqlite'
            if not complete(db, run):
                print(time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'starting', name, flush=True)
                cmd = [sys.executable, '-u', str(core/'zo_native.py'), str(state/'acl_table1'),
                       str(output), model, task, method, '--lr', str(cfg['lr']),
                       '--config', str(configs/f'seed-{seed}.json'), '--upstream-dir', str(upstream),
                       '--model-folder', str(weights[model])]
                with (logs/f'{name}.log').open('a') as log:
                    job = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
                if job.returncode or not complete(db, run):
                    failed.append(run)
                    print('failed', name, 'exit', job.returncode, flush=True)
                    continue
            with (logs/f'{name}-curve.tsv').open('w') as curve:
                subprocess.run([sys.executable, str(bundle/'zo_native_curve.py'),
                                str(db), '--require-final'], stdout=curve, check=True)
            print('finished', name, flush=True)
    (logs/'batch-summary.json').write_text(json.dumps(dict(assigned=len(runs), failed=failed), indent=2)+'\n')
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('state', type=Path)
    p.add_argument('lane', choices=['A', 'RTE', 'QNLI', 'desktop', 'gpuserver'])
    p.add_argument('gpu')
    p.add_argument('--after', nargs='*', default=[])
    p.add_argument('--check', action='store_true')
    main(**vars(p.parse_args()))
