"""Run assigned ACL Ours tasks on one AutoDL GPU."""
import argparse
import fcntl
import json
from itertools import product
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from zo_native_baselines_3seeds import complete, verify_llama


def wait_for_opt_capacity(state, gpu):
    limit = Path('/sys/fs/cgroup/memory.max')
    usage = Path('/sys/fs/cgroup/memory.current')
    while True:
        pids = subprocess.check_output(['nvidia-smi', '-i', gpu, '--query-compute-apps=pid',
                                        '--format=csv,noheader'], text=True).split()
        own_gpu = True
        for pid in pids:
            try:
                cmdline = Path(f'/proc/{int(pid)}/cmdline').read_bytes()
            except FileNotFoundError:
                own_gpu = False
                break
            own_gpu &= os.fsencode(state) + b'/' in cmdline and b'/zo_native.py' in cmdline
        mib = int(subprocess.check_output(['nvidia-smi', '-i', gpu, '--query-gpu=memory.free',
                                          '--format=csv,noheader,nounits'], text=True))
        available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                             if line.startswith('MemAvailable:'))) * 1024
        if limit.is_file() and (maximum := limit.read_text().strip()) != 'max':
            available = min(available, int(maximum) - int(usage.read_text()))
        if own_gpu and len(pids) <= 1 and mib >= 8192 and available >= 20 * 2**30:
            print(f'OPT capacity verified: GPU {mib} MiB, host {available / 2**30:.1f} GiB free', flush=True)
            return
        print(f'waiting for OPT capacity: {len(pids)} GPU processes, {mib} MiB GPU free, '
              f'{available / 2**30:.1f} GiB host free', flush=True)
        time.sleep(45)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('state', type=Path)
    parser.add_argument('instance')
    parser.add_argument('--model', choices=('llama', 'opt'), default='llama')
    parser.add_argument('--lane', type=int)
    parser.add_argument('--gpu')
    args = parser.parse_args()
    state = args.state.resolve()
    bundle = Path(__file__).resolve().parent
    logs = state / 'logs' / bundle.name
    core = bundle / 'training'
    meta = state / 'manifests/zo_native_baselines_3seeds_balanced_20261201'
    weights = state / ('data/acl_table1_llama_3b' if args.model == 'llama' else 'opt_sst2_v1/assets/opt')
    upstream = state / 'repos/DeComFL'
    plan_name = 'zo_native_acl_llama_dual.json' if args.model == 'llama' else 'zo_native_acl_opt_parallel.json'
    plan = json.loads((bundle / plan_name).read_text())
    lanes = plan['instances'][args.instance]
    if args.lane is not None and not 0 <= args.lane < len(lanes):
        parser.error('lane must match an assigned GPU')
    base = json.loads((core / 'zo_native_fp32.json').read_text())
    betas = json.loads((core / 'zo_native_acl_annealed_0p9_0p99_betas_50.json').read_text())
    assert base['models']['llama'] == 10 and base['directions'] == 50 and base['local_steps'] == 5
    assert plan['learning_rate'] == 1e-4 and plan['rounds'] == 70
    assert len(betas) == 50 and betas[-1] == [0.9, 0.99]
    chosen = [tuple(job) for instance in plan['instances'].values() for lane in instance for job in lane]
    assert len(chosen) == len(set(chosen))
    expected = set(product(base['tasks'], (20261130, 20261201, 20261202)))
    if args.model == 'opt':
        expected.remove(('sst2', 20261130))  # The desktop checkpoint continuation.
    assert set(chosen) == expected
    subprocess.run(['sha256sum', '--strict', '--quiet', '-c', 'SHA256SUMS'], cwd=bundle, check=True)
    commit = subprocess.check_output(['git', '-C', str(upstream), 'rev-parse', 'HEAD'], text=True).strip()
    assert commit == base['upstream']
    logs.mkdir(parents=True, exist_ok=True)
    ready = logs / 'verified-inputs.json'
    configs = logs / 'resolved-configs'
    beta_file = configs / 'betas-70.json'

    if args.lane is None:
        subprocess.run(['sha256sum', '--strict', '--quiet', '-c', str(meta / 'acl_table1_inputs.sha256')],
                       cwd=state, check=True)
        if args.model == 'llama':
            verify_llama(meta, weights, base['llama_revision'])
        else:
            subprocess.run(['sha256sum', '--strict', '--quiet', '-c', str(meta/'acl_table1_opt_assets.sha256')],
                           cwd=state, check=True)
        configs.mkdir(exist_ok=True)
        beta_file.write_text(json.dumps(betas + [betas[-1]] * 20) + '\n')
        local_jobs = [job for lane in lanes for job in lane]
        for seed in sorted({seed for _, seed in local_jobs}):
            cfg = dict(base, seed=seed, rounds=plan['rounds'], lr=plan['learning_rate'])
            (configs / f'seed-{seed}.json').write_text(json.dumps(cfg, indent=2) + '\n')
        ready.write_text(json.dumps(dict(upstream=commit, llama_revision=base['llama_revision'])) + '\n')
        print(f'verified training assets and {len(local_jobs)} distinct jobs', flush=True)
        return

    assert args.gpu and json.loads(ready.read_text())['llama_revision'] == base['llama_revision']
    os.environ.update(CUDA_VISIBLE_DEVICES=args.gpu, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
                      OPENBLAS_NUM_THREADS='2', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      PYTHONDONTWRITEBYTECODE='1', TOKENIZERS_PARALLELISM='false',
                      CUBLAS_WORKSPACE_CONFIG=':4096:8')
    with (logs / f'{args.gpu}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.model == 'llama':
            active = subprocess.check_output(['nvidia-smi', '-i', args.gpu, '--query-compute-apps=pid',
                                              '--format=csv,noheader'], text=True)
            assert not active.strip(), active
        else:
            wait_for_opt_capacity(state, args.gpu)
        subprocess.run([sys.executable, '-c',
                        'import torch; assert torch.cuda.device_count()==1; '
                        'assert torch.ones(1,device="cuda").item()==1; '
                        'print(torch.__version__,torch.cuda.get_device_name(0),flush=True)'], check=True)
        for task, seed in lanes[args.lane]:
            out = state / 'runs' / bundle.name / f'seed-{seed}'
            lr = str(plan['learning_rate'])
            run = (args.model, task, 'ours', seed)
            db = out / f'zo_native/{args.model}/{task}/ours/{lr}/progress.sqlite'
            name = f'{args.model}-{task}-ours-seed-{seed}'
            if not complete(db, run):
                if args.model == 'opt':
                    wait_for_opt_capacity(state, args.gpu)
                print(datetime.now().astimezone().isoformat(), 'starting', name, flush=True)
                cmd = [sys.executable, '-u', str(core / 'zo_native.py'), str(state / 'acl_table1'),
                       str(out), args.model, task, 'ours', '--lr', lr,
                       '--server-rule', 'eq6_literal', '--betas', str(beta_file), '--measure-server-updates',
                       '--config', str(configs / f'seed-{seed}.json'), '--model-folder', str(weights),
                       '--upstream-dir', str(upstream)]
                with (logs / f'{name}.log').open('a') as log:
                    subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
                assert complete(db, run)
            with (logs / f'{name}-curve.tsv').open('w') as curve:
                subprocess.run([sys.executable, str(bundle / 'zo_native_curve.py'),
                                str(db), '--require-final'], stdout=curve, check=True)
            print(datetime.now().astimezone().isoformat(), 'finished', name, flush=True)


if __name__ == '__main__':
    main()
