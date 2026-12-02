"""Resolve and run the author-based FedZO and FedMeZO ports."""
import argparse
import fcntl
import json
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('state', type=Path)
    parser.add_argument('model', choices=['opt', 'llama'])
    parser.add_argument('task')
    parser.add_argument('method', choices=['fedzo', 'fedmezo'])
    parser.add_argument('seed', type=int)
    parser.add_argument('--through-round', type=int)
    parser.add_argument('--scalar-checkpoint', action='store_true')
    args = parser.parse_args()
    bundle = Path(__file__).resolve().parent
    cfg = json.loads((bundle / 'zo_native_fp32.json').read_text())
    plan = json.loads((bundle / 'zo_native_fedzo_fedmezo.json').read_text())
    if args.task not in cfg['tasks'] or args.seed not in plan['seeds']:
        parser.error('task or seed is outside the replication matrix')
    method = plan['methods'][args.method]
    cfg.update(seed=args.seed, rounds=plan['rounds'], directions=method['directions'],
               lr=method['lr'], source_algorithm=method)
    state = args.state.resolve()
    logs = state / 'logs' / bundle.name
    logs.mkdir(parents=True, exist_ok=True)
    value = json.dumps(cfg, indent=2, sort_keys=True) + '\n'
    config = logs / f'{args.method}-{args.seed}.json'
    with (logs / 'config.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not config.exists():
            config.write_text(value)
        elif config.read_text() != value:
            raise RuntimeError(f'resolved configuration differs: {config}')
    out = state / 'runs' / bundle.name / f'seed-{args.seed}'
    data = state / 'acl_table1'
    repo = state / 'repos/DeComFL'
    if not (repo / '.git').exists():
        repo = data / 'DeComFL'
    model = state / ('opt_sst2_v1/assets/opt' if args.model == 'opt' else 'data/acl_table1_llama_3b')
    if args.model == 'llama' and not model.is_dir():
        model = data / 'inputs/llama'
    if not model.is_dir():
        raise FileNotFoundError(model)
    os.environ.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
                      HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
                      CUBLAS_WORKSPACE_CONFIG=':4096:8', PYTHONDONTWRITEBYTECODE='1')
    command = [sys.executable, '-u', str(bundle / 'zo_native.py'), str(data), str(out),
               args.model, args.task, args.method, '--config', str(config), '--lr', str(method['lr']),
               '--upstream-dir', str(repo), '--model-folder', str(model)]
    if args.through_round is not None:
        command += ['--through-round', str(args.through_round)]
    if args.scalar_checkpoint:
        command.append('--scalar-checkpoint')
    os.execv(sys.executable, command)


if __name__ == '__main__':
    main()
