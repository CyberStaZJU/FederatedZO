"""Dispatch assigned groups when a GPU and its host have enough memory."""
import argparse
import fcntl
import itertools
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time


def host_available():
    meminfo = Path('/proc/meminfo').read_text().splitlines()
    available = int(next(row.split()[1] for row in meminfo if row.startswith('MemAvailable:'))) * 1024
    root = Path('/sys/fs/cgroup')
    limit = root / 'memory.max'
    if limit.is_file() and (maximum := limit.read_text().strip()) != 'max':
        available = min(available, int(maximum) - int((root / 'memory.current').read_text()))
    return available


def capacity(active, model, site):
    min_gpu, min_host = (16384, 28 if site == 'desktop' else 36) if model == 'llama' else (8192, 20)
    if host_available() < min_host * 2**30:
        return None
    out = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid,memory.free',
                                   '--format=csv,noheader,nounits'], text=True)
    for row in out.splitlines():
        gpu, free = row.split(', ')
        if gpu not in active and int(free) >= min_gpu:
            return gpu, int(free)


def complete(folder, run):
    db = folder / 'progress.sqlite'
    if not db.exists():
        return False
    with sqlite3.connect(db.as_uri() + '?mode=ro', uri=True, timeout=10) as connection:
        rows = dict(connection.execute("SELECT name,value FROM records WHERE name IN ('manifest','result')"))
    if 'manifest' in rows:
        identity = json.loads(rows['manifest'])
        assert (*[identity[k] for k in ('model', 'task', 'method')], identity['config']['seed']) == run
    return 'result' in rows


def busy(folder):
    lock = folder / 'lock'
    if not lock.exists():
        return False
    with lock.open('r') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('state', type=Path)
    parser.add_argument('site')
    parser.add_argument('core', type=Path)
    args = parser.parse_args()
    state, core = args.state.resolve(), args.core.resolve()
    bundle = Path(__file__).resolve().parent
    plan = json.loads((bundle / 'zo_native_fedzo_fedmezo_dispatch.json').read_text())
    protocol = json.loads((core / 'zo_native_fedzo_fedmezo.json').read_text())
    base = json.loads((core / 'zo_native_fp32.json').read_text())
    chosen = [tuple(row) for rows in plan.values() for row in rows]
    expected = set(itertools.product(['llama'], base['tasks'], protocol['seeds']))
    expected.add(('opt', 'sst2', protocol['seeds'][0]))
    assert len(chosen) == len(set(chosen)) and set(chosen) == expected
    if args.site not in plan:
        parser.error('site is outside the dispatch plan')
    subprocess.run(['sha256sum', '--strict', '--quiet', '-c', 'SHA256SUMS'], cwd=core, check=True)
    logs = state / 'logs' / core.name
    logs.mkdir(parents=True, exist_ok=True)
    methods = ('fedzo', 'fedmezo') if args.site in ('23173', '24780') else ('fedmezo', 'fedzo')
    pending = [(m, t, method, s) for m, t, s in plan[args.site] for method in methods]
    active = {}
    failures = []
    print(f'{args.site}: {len(pending)} assigned runs', flush=True)
    with (logs / 'dispatch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while pending or active:
            for gpu, (process, run, folder) in list(active.items()):
                if (code := process.poll()) is None:
                    continue
                del active[gpu]
                if code or not complete(folder, run):
                    failures.append(run)
                    print('failed', *run, 'exit', code, flush=True)
                else:
                    with (logs / ('-'.join(map(str, run)) + '-curve.tsv')).open('w') as curve:
                        subprocess.run([sys.executable, str(core / 'zo_native_curve.py'),
                                        str(folder / 'progress.sqlite'), '--require-final'], stdout=curve, check=True)
                    print('finished', *run, flush=True)
            for run in list(pending):
                model, task, method, seed = run
                folder = state / 'runs' / core.name / f'seed-{seed}' / 'zo_native' / model / task / method / '1e-06'
                if complete(folder, run):
                    pending.remove(run)
                    continue
                if busy(folder) or (args.site == 'desktop' and active):
                    continue
                if (slot := capacity(active, model, args.site)) is None:
                    continue
                gpu, free = slot
                environment = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
                                   OPENBLAS_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1')
                command = [sys.executable, '-u', str(core / 'zo_native_fedzo_fedmezo.py'), str(state),
                           model, task, method, str(seed)]
                if args.site != 'desktop':
                    command.append('--scalar-checkpoint')
                with (logs / ('-'.join(map(str, run)) + '.log')).open('a') as log:
                    process = subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
                pending.remove(run)
                active[gpu] = process, run, folder
                print(time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'started', *run, gpu,
                      f'{free} MiB GPU free', f'{host_available() / 2**30:.1f} GiB host free', flush=True)
                break  # Recheck actual memory after this process has loaded its weights.
            time.sleep(45)
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
