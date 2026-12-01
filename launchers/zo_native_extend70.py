"""Resume a native ZO checkpoint with the training code that created it."""
import argparse
import fcntl
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path


def read_checkpoint(source, initial_round, job):
    with sqlite3.connect(source.as_uri() + '?mode=ro', uri=True, timeout=10) as db:
        if db.execute('PRAGMA quick_check').fetchone() != ('ok',):
            raise RuntimeError(f'SQLite integrity check failed: {source}')
        rows = dict(db.execute('SELECT name, value FROM records ORDER BY name'))
    identity = json.loads(rows['manifest'])
    cfg = identity['config']
    run = (identity['model'], identity['task'], identity['method'], cfg['seed'])
    if run != tuple(job[k] for k in ('model', 'task', 'method', 'seed')) or cfg['rounds'] != 50:
        raise RuntimeError(f'checkpoint identity differs from the requested source: {source}')
    if run[2] == 'A' and cfg['directions'] != 1:
        raise RuntimeError('the retired 50-direction A is outside this continuation')
    if run[2] == 'ours' and (initial_round != 10 or cfg['lr'] != 1e-4
                           or cfg.get('server_rule') != 'eq6_literal'):
        raise RuntimeError('expected the selected ACL Ours 1e-4 pilot')
    if run[2] != 'ours' and initial_round != 50:
        raise RuntimeError('expected a completed 50-round run')
    client_keys = {
        f'c/{round_number}/{client}'
        for round_number in range(1, initial_round + 1)
        for client in range(cfg['models'][identity['model']])
    }
    if {key for key in rows if key.startswith('c/')} != client_keys:
        raise RuntimeError(f'incomplete or inconsistent checkpoint client packets: {source}')
    for round_number in range(0, initial_round + 1, cfg['eval_every']):
        if f'e/{round_number}' not in rows:
            raise RuntimeError(f'missing evaluation at round {round_number}: {source}')
    if initial_round == 50:
        if json.loads(rows['result'])['final'] != json.loads(rows['e/50']):
            raise RuntimeError(f'round 50 result differs from its evaluation: {source}')
    elif 'u/10' not in rows or 'result' in rows:
        raise RuntimeError(f'missing pilot diagnostics or unexpected final result: {source}')
    return identity, rows


def prepare(state, release, job):
    source = state / job['source']
    identity, rows = read_checkpoint(source, job['source_round'], job)
    core = state / 'manifests' / job['bundle']
    for filename, expected in identity['code'].items():
        actual = hashlib.sha256((core / filename).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f'original training code changed: {core / filename}')
    if identity['method'] == 'ours':
        betas = identity['config']['beta_series']
        if len(betas) != 50 or betas[-1] != [0.9, 0.99]:
            raise RuntimeError('unexpected ACL beta schedule')
        betas = betas + [betas[-1]] * 20
    else:
        betas = None

    provenance = {
        'source': job['source'],
        'round': job['source_round'],
        'records_sha256': hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
    }
    cfg = identity['config']
    cfg['rounds'] = 70
    if betas is not None:
        cfg['beta_series'] = betas
    rows['manifest'] = json.dumps(identity)
    rows['continuation'] = json.dumps(provenance)
    if 'result' in rows:
        rows['result/50'] = rows.pop('result')

    out = state / 'runs' / release / f'seed-{cfg["seed"]}'
    folder = out / 'zo_native' / identity['model'] / identity['task'] / identity['method'] / str(cfg['lr'])
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / 'progress.sqlite'
    with (folder / 'prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with sqlite3.connect(destination, timeout=15) as db:
            db.execute('PRAGMA synchronous=FULL')
            db.execute('CREATE TABLE IF NOT EXISTS records (name TEXT PRIMARY KEY, value TEXT NOT NULL)')
            initialized = db.execute("SELECT value FROM records WHERE name='manifest'").fetchone()
            if initialized is None:
                db.executemany('INSERT INTO records VALUES (?, ?)', rows.items())
            else:
                saved = dict(db.execute('SELECT name, value FROM records'))
                if (json.loads(initialized[0]) != identity or
                        any(saved.get(key) != value for key, value in rows.items())):
                    raise RuntimeError(f'the continuation prefix differs from the source: {destination}')
        config = folder / 'resolved-config.json'
        config.write_text(json.dumps(cfg, indent=2) + '\n')
        if betas is not None:
            (folder / 'betas.json').write_text(json.dumps(betas) + '\n')
    print(f'{job["name"]}: verified round {job["source_round"]} prefix in {destination}', flush=True)
    return core, cfg, out, folder


def launch(state, job, core, cfg, out, folder):
    import torch
    assert torch.cuda.device_count() == 1
    assert torch.ones(1, device='cuda').item() == 1
    upstream = state / 'repos' / 'DeComFL'
    if not (upstream / '.git').is_dir():
        upstream = state / 'acl_table1' / 'DeComFL'
    args = [
        sys.executable, '-u', str(core / 'zo_native.py'), str(state / 'acl_table1'),
        str(out), job['model'], job['task'], job['method'],
        '--config', str(folder / 'resolved-config.json'),
        '--lr', str(cfg['lr']), '--probe-restore', cfg['probe_restore'],
        '--upstream-dir', str(upstream),
    ]
    if job['method'] == 'ours':
        args.extend(('--betas', str(folder / 'betas.json'), '--server-rule', cfg['server_rule']))
        if cfg.get('server_update_samples'):
            args.append('--measure-server-updates')
    # The Slurm batch process can terminate this PID at a segment boundary.
    os.execv(sys.executable, args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('state', type=Path)
    parser.add_argument('lane')
    parser.add_argument('name', nargs='?')
    parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    bundle = Path(__file__).resolve().parent
    plan = json.loads((bundle / 'zo_native_extend70.json').read_text())
    jobs = plan[args.lane]
    if args.name:
        jobs = [job for job in jobs if job['name'] == args.name]
        if len(jobs) != 1:
            parser.error('expected a unique job name on this lane')
    elif not args.prepare:
        parser.error('a single job is required for training')
    for job in jobs:
        prepared = prepare(args.state.resolve(), bundle.name, job)
        if not args.prepare:
            launch(args.state.resolve(), job, *prepared)


if __name__ == '__main__':
    main()
