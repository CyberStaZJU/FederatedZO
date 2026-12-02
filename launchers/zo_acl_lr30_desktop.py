"""Run and verify a paired 30-round OPT SST-2 ACL learning-rate pilot."""

import argparse
from contextlib import contextmanager
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


RELEASE = 'zo_native_acl_q1_lr30_20261202'
MATRIX = 'zo_native_matrix100_20261202'
KEY = ('opt', 'sst2', 'ours', 20261130)
YIELDING_RUN = ('llama', 'sst2', 'A', 20261130)
RATES = (1e-6, 1e-4)
ROUNDS = 30


def record(label, **data):
    print(json.dumps(dict(event=label, at=time.time(), **data)), flush=True)


@contextmanager
def reserve_dispatcher(state, bundle, dispatch):
    controller = str(bundle / 'zo_native_matrix100_dispatch.py')
    procs = [(proc, dispatch.process_args(proc)) for proc in Path('/proc').glob('[0-9]*')]
    (proc, command), = [(proc, args) for proc, args in procs
                         if controller in args and args[-2:] == [str(state), 'desktop']]
    pid = int(proc.name)
    dispatch.with_pidfd(proc, pid, command, signal.SIGSTOP)
    try:
        yield
    finally:
        dispatch.with_pidfd(proc, pid, command, signal.SIGCONT)
        record('dispatcher resumed', pid=pid)


def yield_slot(state, matrix, dispatch):
    for pid, (_, key) in dispatch.local_workers(state)[1].items():
        if key != YIELDING_RUN:
            continue
        proc = Path('/proc') / str(pid)
        cmd = dispatch.process_args(proc)
        folder = matrix.run_folder(state, key)
        with matrix.reader(folder / 'progress.sqlite') as db:
            assert db.execute('PRAGMA quick_check').fetchone() == ('ok',)
            before = db.execute("SELECT count(*) FROM records WHERE name GLOB 'c/*'").fetchone()[0]
        dispatch.with_pidfd(proc, pid, cmd, signal.SIGTERM)
        for _ in range(120):
            if not matrix.busy_lock(folder / 'worker.lock') and not matrix.busy_lock(folder / 'lock'):
                break
            time.sleep(0.25)
        else:
            raise RuntimeError(f'worker {pid} did not release its checkpoint')
        with matrix.reader(folder / 'progress.sqlite') as db:
            assert db.execute('PRAGMA quick_check').fetchone() == ('ok',)
            names = {row[0] for row in db.execute("SELECT name FROM records WHERE name GLOB 'c/*'")}
            assert len(names) >= before and names == {f'c/{i // 10 + 1}/{i % 10}' for i in range(len(names))}
        record('yielded GPU slot', pid=pid, run=dispatch.label(key), saved_clients=len(names))
        return


def eligible(state, dispatch):
    _, reserved = dispatch.local_workers(state)
    cards, loading_host = dispatch.gpu_capacity(state, 'desktop', reserved)
    gpu_mib, host_gib = dispatch.required_memory(KEY, 'desktop')
    if dispatch.host_gib() - loading_host >= host_gib:
        return next((gpu for gpu, (free, _, _, _) in cards.items() if free >= gpu_mib), None)
    return None


def wait_for_start(work, process, matrix):
    for _ in range(180):
        if process.poll() not in (None, 0):
            raise RuntimeError(f'trainer exited {process.returncode}. See {work}')
        if work.is_file():
            with matrix.reader(work) as db:
                if db.execute("SELECT 1 FROM sqlite_master WHERE name='records'").fetchone():
                    if db.execute("SELECT 1 FROM records WHERE name='e/0'").fetchone():
                        return
        time.sleep(2)
    raise RuntimeError(f'trainer did not reach its initial evaluation. See {work}')


def summarize(files, expected, matrix):
    observations = {}
    identities = []
    rounds = tuple(range(0, ROUNDS + 1, 5))
    for rate, path in files.items():
        with matrix.reader(path) as db:
            assert db.execute('PRAGMA quick_check').fetchone() == ('ok',)
            rows = dict(db.execute('SELECT name,value FROM records'))
        identity = json.loads(rows['manifest'])
        identities.append(identity)
        assert identity['code'] == expected and identity['config']['lr'] == rate
        assert identity['config']['directions'] == 1 and identity['config']['local_steps'] == 5
        clients = {name for name in rows if name.startswith('c/')}
        assert clients == {f'c/{r}/{i}' for r in range(1, ROUNDS + 1) for i in range(20)}
        assert all(len(block['slopes']) == 5 and len(block['seeds']) == 5
                   and all(len(row) == 1 and math.isfinite(row[0]) for row in block['slopes'])
                   for block in (json.loads(rows[name]) for name in clients))
        evaluation = {r: json.loads(rows[f'e/{r}']) for r in rounds}
        assert all(math.isfinite(item['loss']) for item in evaluation.values())
        assert json.loads(rows['result'])['final'] == evaluation[ROUNDS]
        updates = {r: json.loads(rows[f'u/{r}']) for r in range(1, ROUNDS + 1)}
        late_loss = sum(evaluation[r]['loss'] for r in rounds[-3:]) / 3
        observations[str(rate)] = dict(evaluation=evaluation, updates=updates, late_loss=late_loss,
                                        training_forwards=len(clients) * 5 * 2, sqlite=str(path))
    assert {k: v for k, v in identities[0]['config'].items() if k != 'lr'} == {
        k: v for k, v in identities[1]['config'].items() if k != 'lr'}
    assert observations[str(RATES[0])]['evaluation'][0] == observations[str(RATES[1])]['evaluation'][0]
    for path_a, path_b in [tuple(files.values())]:
        with matrix.reader(path_a) as left, matrix.reader(path_b) as right:
            query = "SELECT value FROM records WHERE name GLOB 'c/*' ORDER BY name"
            assert all(json.loads(a[0])['seeds'] == json.loads(b[0])['seeds']
                       for a, b in zip(left.execute(query), right.execute(query), strict=True))
    return dict(results=observations, code=expected, resolved_config=identities[0]['config'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('state', type=Path)
    args = parser.parse_args()
    state = args.state.resolve()
    bundle = state / 'manifests' / MATRIX
    sys.path.insert(0, str(bundle))
    import zo_native_matrix100 as matrix
    import zo_native_matrix100_dispatch as dispatch

    subprocess.run(['sha256sum', '--strict', '--quiet', '-c', 'SHA256SUMS'], cwd=bundle, check=True)
    repo, model_path = matrix.local_assets(state, KEY[0])
    matrix.verify_assets(state, [KEY])
    logs = state / 'logs' / RELEASE
    output = state / 'runs' / RELEASE / f'seed-{KEY[3]}'
    logs.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    cfg = matrix.parameters(KEY)
    cfg.update(rounds=ROUNDS, beta_series=cfg['beta_series'][:ROUNDS], model_folder=str(model_path))
    assert cfg['directions'] == 1 and cfg['eval_every'] == 5 and not cfg.get('cuda_moments')
    beta_path = logs / 'betas.json'
    beta_path.write_text(json.dumps(cfg['beta_series']) + '\n')
    files = {rate: output.joinpath('zo_native', *KEY[:3], str(rate), 'progress.sqlite') for rate in RATES}
    env = dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
               TOKENIZERS_PARALLELISM='false', PYTHONDONTWRITEBYTECODE='1',
               CUBLAS_WORKSPACE_CONFIG=':4096:8', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    running = {}
    with (logs / 'pilot.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any(path.exists() for path in files.values()):
            raise RuntimeError('pilot already has training records')
        with reserve_dispatcher(state, bundle, dispatch):
            if eligible(state, dispatch) is None:
                yield_slot(state, matrix, dispatch)
            for rate in RATES:
                for _ in range(540):
                    if (gpu := eligible(state, dispatch)) is not None:
                        break
                    time.sleep(5)
                else:
                    raise RuntimeError('no eligible desktop GPU and host memory')
                config = logs / f'{rate}-config.json'
                config.write_text(json.dumps(dict(cfg, lr=rate), indent=2) + '\n')
                command = [sys.executable, '-u', str(bundle / 'zo_native.py'), str(state / 'acl_table1'),
                           str(output), *KEY[:3], '--lr', str(rate), '--config', str(config),
                           '--upstream-dir', str(repo), '--probe-restore', cfg['probe_restore'],
                           '--betas', str(beta_path), '--server-rule', cfg['server_rule'], '--measure-server-updates']
                train_env = dict(env, CUDA_VISIBLE_DEVICES=gpu)
                if not running:
                    subprocess.run([sys.executable, '-c',
                                    'import torch; assert torch.cuda.device_count() == 1 and torch.ones(1, device="cuda").item() == 1'],
                                   env=train_env, check=True)
                with (logs / f'{rate}.log').open('a') as stream:
                    process = subprocess.Popen(command, env=train_env, stdout=stream, stderr=subprocess.STDOUT)
                record('trainer started', rate=rate, pid=process.pid, gpu=gpu)
                running[rate] = process
                wait_for_start(files[rate], process, matrix)
                record('initial evaluation saved', rate=rate)
        codes = {rate: proc.wait() for rate, proc in running.items()}
        if any(codes.values()):
            raise RuntimeError(f'trainer exit codes: {codes}')
        report = summarize(files, matrix.code_hashes(bundle), matrix)
        summary = logs / 'summary.json'
        with summary.open('x') as stream:
            json.dump(report, stream, indent=2)
        record('pilot complete', summary=str(summary))


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main()
