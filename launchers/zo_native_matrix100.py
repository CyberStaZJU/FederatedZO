"""Train or resume one assigned run in the 100-round federated matrix."""
import argparse
import copy
import fcntl
import hashlib
import itertools
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile

from zo_native_matrix100_seed_gate import stages

BUNDLE = Path(__file__).resolve().parent
RELEASE = 'zo_native_matrix100_20261202'
MODELS = ('opt', 'llama')
TASKS = ('sst2', 'sst5', 'mnli', 'rte', 'qnli')
METHODS = ('fedmezo', 'fedzo', 'fedkseed', 'decomfl', 'ours', 'A')
SEEDS = (20261130, 20261201, 20261202)
ROUNDS = 100
SOURCE_FILES = ('zo_native.py', 'zo_native_shared.py', 'zo_cuda_directions.py', 'acl_table1_tasks.py')
FEDZO_RESUME = {
    '6852b5f4bd20bf3221d9a1cc38ce09da94ee261c0bd89bdeec3bf94a65ea5de7',
    '1fee05b5914e607817174c6c66f027cda76bb4d68989a8f0d8367e293f9022ca',
}
BASE = json.loads((BUNDLE / 'zo_native_fp32.json').read_text())
FEDAVG = json.loads((BUNDLE / 'zo_native_fedzo_fedmezo.json').read_text())['methods']
BETA_PREFIX = json.loads((BUNDLE / 'zo_native_acl_annealed_0p9_0p99_betas_50.json').read_text())
BETAS = BETA_PREFIX + [BETA_PREFIX[-1]] * (ROUNDS - len(BETA_PREFIX))
MATRIX = json.loads((BUNDLE / 'zo_native_matrix100.json').read_text())
FOLLOWUPS = tuple(MATRIX.get('single_direction_followups', ()))
STAGES = stages(MATRIX)
SINGLE_DIRECTION_RELEASE = RELEASE + '_single_direction'
CUDA_MOMENTS_CORE = BUNDLE / 'source' / 'acl_q1_cuda_moments'
CUDA_MOMENTS_KEYS = {tuple(row) for row in MATRIX.get('acl_cuda_moments', ())}
A_GPU_AGGREGATE = {
    'f251991044ae1d5cd053e2caab3b4c396944b20bddb856ba5071769d53bd365d':
        '1738644152f81fd6032cd2fb09048524482e44bc5bfbbdbef3aae95e2f260c87',
    '95428c48b1427fd3ef3d83210d9f63a8b04a6e8de701982022df352940f7c5a2':
        '4731ee7311e7eb54e8be4e86699523bc78b657abc73e123f75dcae5cd70b1368',
    'c4d0ef5292ea449e2ba7628f8625017a718dbc4e8d9cc182983b7adc174cc24b':
        '37d22f26b33a9ce7db5c4333a28fe9a8fc66188f79ab3644213fc9a8c2bb6ed2',
}


def plan():
    data = MATRIX
    assert data['rounds'] == ROUNDS and data['release'] == RELEASE
    rows = [tuple(row) for site in data['sites'].values() for row in site['runs']]
    assert len(rows) == 180 and set(rows) == set(itertools.product(MODELS, TASKS, METHODS, SEEDS))
    deferred = set(data.get('deferred_methods', ()))
    if not deferred.issubset(METHODS):
        raise ValueError(f'unknown deferred methods: {deferred.difference(METHODS)}')
    if not set(FOLLOWUPS).issubset({'decomfl', 'ours'} - deferred):
        raise ValueError('single-direction followups must be enabled DeComFL or ACL methods')
    slurm = data['sites']['gpuserver']
    if any(key not in STAGES.get('ours', {}).get('gpuserver', ()) or key[0] != 'opt'
           or slurm['gres'].get('-'.join(map(str, key))) not in {'4090', '4090r', 'a100'}
           for key in CUDA_MOMENTS_KEYS):
        raise ValueError('CUDA server moments require a Slurm OPT ACL run with at least 24 GiB VRAM')
    return data['sites'], deferred


def priority_plan():
    data = MATRIX
    methods = set(data.get('priority_methods', ()))
    seed = data.get('priority_seed')
    if not methods.issubset(METHODS) or (seed is not None and seed not in SEEDS):
        raise ValueError('invalid priority methods or seed')
    return methods, seed


def stage_receipt(state, stage):
    return state / 'logs' / RELEASE / f'{stage}-complete.json'


def stage_labels(stage, site=None):
    assignments = STAGES[stage]
    keys = assignments[site] if site is not None else set().union(*assignments.values())
    return sorted('-'.join(map(str, key)) for key in keys)


def stage_complete(state, stage):
    path = stage_receipt(state, stage)
    return path.is_file() and json.loads(path.read_text()) == stage_labels(stage)


def active_stage(state):
    return next((stage for stage in STAGES if not stage_complete(state, stage)), None)


def run_out(state, key):
    release = SINGLE_DIRECTION_RELEASE if key[2] in FOLLOWUPS else RELEASE
    return state / 'runs' / release / f'seed-{key[3]}'


def run_folder(state, key):
    return run_out(state, key).joinpath('zo_native', *key[:3], str(parameters(key)['lr']))


def parameters(key):
    model, task, method, seed = key
    cfg = dict(BASE, seed=seed, rounds=ROUNDS)
    if method in ('A', 'fedkseed', 'fedmezo', *FOLLOWUPS):
        cfg['directions'] = 1
    if method in FEDAVG:
        cfg['source_algorithm'] = FEDAVG[method]
    if method == 'ours':
        cfg.update(lr=1e-4, server_rule='eq6_literal', beta_series=BETAS)
        if key in CUDA_MOMENTS_KEYS:
            cfg['cuda_moments'] = True
    return cfg


def matched(identity, key, allow_target=False):
    cfg = identity['config']
    if (*[identity[name] for name in ('model', 'task', 'method')], cfg['seed']) != key:
        return False
    caps = (10, 50, 70, 100) if allow_target else (10, 50, 70)
    if cfg['rounds'] not in caps:
        return False
    expected = parameters(key)
    for name, value in expected.items():
        if name not in ('rounds', 'beta_series') and cfg.get(name) != value:
            return False
    return key[2] != 'ours' or cfg.get('beta_series') == BETAS[:cfg['rounds']]


def reader(path):
    return sqlite3.connect(path.as_uri() + '?mode=ro', uri=True, timeout=15)


def metadata(db):
    row = db.execute("SELECT value FROM records WHERE name='manifest'").fetchone()
    return json.loads(row[0]) if row else None


def busy_lock(path):
    if not path.is_file():
        return False
    with path.open('r') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def legacy_paths(state):
    for path in (state / 'runs').glob('zo_native*'):
        if path.name not in {RELEASE, SINGLE_DIRECTION_RELEASE}:
            yield from path.rglob('progress.sqlite')
    archive = state / 'runs/imported_autodl/51791_20261202/final/runs'
    if archive.is_dir():
        yield from archive.rglob('progress.sqlite')


def source_index(state, assigned):
    candidates = {}
    for path in legacy_paths(state):
        try:
            with reader(path) as db:
                identity = metadata(db)
                if identity is None:
                    continue
                key = tuple(identity[field] for field in ('model', 'task', 'method')) + (identity['config']['seed'],)
                if key not in assigned or not matched(identity, key):
                    continue
                count = db.execute("SELECT count(*) FROM records WHERE name GLOB 'c/*'").fetchone()[0]
                done = db.execute("SELECT 1 FROM records WHERE name='result'").fetchone() is not None
        except sqlite3.OperationalError as error:
            if 'no such table: records' not in str(error):
                raise
            continue
        if count or busy_lock(path.parent / 'lock'):
            candidates.setdefault(key, []).append((count, done, identity['config']['rounds'], path, identity))
    return candidates


def load_prefix(path, key):
    with reader(path) as db:
        if db.execute('PRAGMA quick_check').fetchone() != ('ok',):
            raise ValueError(f'checkpoint integrity failed: {path}')
        rows = dict(db.execute('SELECT name,value FROM records'))
    identity = json.loads(rows['manifest'])
    if not matched(identity, key):
        raise ValueError(f'checkpoint protocol changed: {path}')
    cfg = identity['config']
    size = cfg['models'][key[0]]
    client_keys = {name for name in rows if name.startswith('c/')}
    count = len(client_keys)
    if count > cfg['rounds'] * size or client_keys != {
        f'c/{i // size + 1}/{i % size}' for i in range(count)
    }:
        raise ValueError(f'noncontiguous checkpoint client packets: {path}')
    complete, partial = divmod(count, size)
    # A worker can stop after committing the last client but before evaluating.
    required = {f'e/{t}' for t in range(0, complete, cfg['eval_every'])}
    if not required.issubset(rows):
        raise ValueError(f'missing earlier evaluations: {path}')
    if 'result' in rows:
        result = json.loads(rows['result'])
        if partial or complete != cfg['rounds'] or result['final'] != json.loads(rows[f'e/{complete}']):
            raise ValueError(f'inconsistent checkpoint final evaluation: {path}')
    return identity, rows, complete, partial


def code_hashes(folder):
    return {name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in SOURCE_FILES}


def frozen_core(state, identity):
    expected = identity['code']
    for root in (state / 'manifests', state / 'runs/imported_autodl/51791_20261202/final/manifests', BUNDLE / 'source'):
        for path in sorted(root.glob('*/zo_native.py')):
            if hashlib.sha256(path.read_bytes()).hexdigest() == expected['zo_native.py']:
                try:
                    if code_hashes(path.parent) == expected:
                        return path.parent
                except FileNotFoundError:
                    continue
    raise FileNotFoundError(f'missing verified source bundle: {expected}')


def gpu_aggregate_core(core, key, site):
    if site not in ('desktop', 'gpuserver') or key[2] != 'A':
        return core
    original = code_hashes(core)
    previous = original['zo_native.py']
    if previous not in A_GPU_AGGREGATE:
        return core
    candidate = BUNDLE / 'source' / f'a_reuse_{previous[:16]}'
    upgraded = dict(original, **{'zo_native.py': A_GPU_AGGREGATE[previous]})
    if code_hashes(candidate) != upgraded:
        raise RuntimeError(f'unverified A aggregate bundle: {candidate}')
    return candidate


def upgrade_a_checkpoint(state, key, path, identity, core, candidate):
    log_dir = state / 'logs' / RELEASE / 'a-aggregate-upgrade'
    log_dir.mkdir(parents=True, exist_ok=True)
    label = '-'.join(map(str, key))
    with reader(path) as src, tempfile.NamedTemporaryFile(dir=log_dir, prefix=f'{label}-',
                                                          suffix='.sqlite', delete=False) as temporary:
        with sqlite3.connect(temporary.name) as backup:
            src.backup(backup)
            if backup.execute('PRAGMA quick_check').fetchone() != ('ok',):
                raise RuntimeError(f'invalid pre-upgrade checkpoint: {temporary.name}')
    # The caller holds worker.lock and CUDA is still unused in this process.
    env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               CUBLAS_WORKSPACE_CONFIG=':4096:8', TOKENIZERS_PARALLELISM='false')
    check_path = log_dir / f'{label}.log'
    with check_path.open('a') as report:
        subprocess.run([sys.executable, '-B', '-u', str(BUNDLE / 'zo_a_aggregate_check.py'),
                        str(state), key[0], key[1], str(key[3]), str(candidate)],
                       env=env, stdout=report, stderr=subprocess.STDOUT, timeout=500, check=True)
    upgraded = dict(identity, code=code_hashes(candidate))
    with sqlite3.connect(path, timeout=30) as db:
        db.execute('PRAGMA synchronous=FULL')
        db.execute('BEGIN IMMEDIATE')
        if metadata(db) != identity:
            raise RuntimeError(f'checkpoint changed during A upgrade: {path}')
        original = db.execute("SELECT value FROM records WHERE name='manifest'").fetchone()[0]
        db.execute('INSERT INTO records VALUES (?,?)', ('implementation_before_gpu_aggregate', original))
        db.execute("UPDATE records SET value=? WHERE name='manifest'", (json.dumps(upgraded),))
    print(f'Migrated A aggregation from {core} to {candidate}, backup {temporary.name}', flush=True)
    return upgraded


def local_assets(state, model):
    repo = state / 'repos/DeComFL'
    if not repo.is_dir():
        repo = state / 'acl_table1/DeComFL'
    path = state / ('opt_sst2_v1/assets/opt' if model == 'opt' else 'data/acl_table1_llama_3b')
    if not path.is_dir() and model == 'llama':
        path = state / 'acl_table1/inputs/llama'
    if not (path / 'config.json').is_file():
        raise FileNotFoundError(path)
    return repo, path.resolve()


def verify_assets(state, jobs):
    if CUDA_MOMENTS_KEYS.intersection(jobs):
        code_hashes(CUDA_MOMENTS_CORE)
    required = {
        'sst2': ('opt_sst2_v1/assets/sst2', 'validation.parquet'),
        'sst5': ('acl_table1/inputs/sst5', 'validation.jsonl'),
        'mnli': ('opt_glue_dense_v1/inputs/mnli', 'validation_matched.parquet'),
        'rte': ('opt_glue_dense_v1/inputs/rte', 'validation.parquet'),
        'qnli': ('acl_table1/inputs/qnli', 'validation.parquet'),
    }
    for name in {key[1] for key in jobs}:
        parent, validation = required[name]
        for file in (validation, 'train' + Path(validation).suffix):
            if not (state / parent / file).is_file():
                raise FileNotFoundError(state / parent / file)
    for model in {key[0] for key in jobs}:
        repo, model_path = local_assets(state, model)
        head = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
        if head != BASE['upstream']:
            raise RuntimeError(f'unexpected upstream commit: {repo}')
        if not list(model_path.glob('*.safetensors')) and not list(model_path.glob('*.bin')):
            raise FileNotFoundError(f'no model weights: {model_path}')


def complete(state, key):
    path = run_folder(state, key) / 'progress.sqlite'
    if not path.is_file():
        return False
    with reader(path) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='records'").fetchone():
            return False
        identity = metadata(db)
        if identity is None:
            return False
        if not matched(identity, key, allow_target=True) or identity['config']['rounds'] != ROUNDS:
            raise ValueError(f'invalid target manifest: {path}')
        final = dict(db.execute("SELECT name,value FROM records WHERE name IN ('result','e/100')"))
        if 'result' not in final:
            return False
        count = db.execute("SELECT count(*) FROM records WHERE name GLOB 'c/*'").fetchone()[0]
    if count != ROUNDS * identity['config']['models'][key[0]] or (
        json.loads(final['result'])['final'] != json.loads(final['e/100'])
    ):
        raise ValueError(f'incomplete round 100 result: {path}')
    return True


def runtime():
    import numpy as np
    import torch
    import triton

    if torch.cuda.device_count() != 1 or torch.ones(1, device='cuda').item() != 1:
        raise RuntimeError('select one operational CUDA device')
    return dict(torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(), sm=torch.cuda.get_device_properties(0).multi_processor_count), triton.__version__


def write_records(target, records):
    with sqlite3.connect(target, timeout=30) as db:
        db.execute('PRAGMA synchronous=FULL')
        db.execute('BEGIN IMMEDIATE')
        db.execute('CREATE TABLE IF NOT EXISTS records (name TEXT PRIMARY KEY, value TEXT NOT NULL)')
        db.executemany('INSERT INTO records VALUES (?,?)', records.items())


def run_one(state, site, key):
    folder = run_folder(state, key)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / 'progress.sqlite'
    if complete(state, key):
        return
    all_sources = source_index(state, {key}).get(key, [])
    if any(busy_lock(item[3].parent / 'lock') for item in all_sources):
        raise SystemExit(75)
    repo, model_path = local_assets(state, key[0])
    identity = None
    if target.is_file():
        with reader(target) as db:
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='records'").fetchone():
                identity = metadata(db)
    if identity is not None:
        core = frozen_core(state, identity) if identity['code'] != code_hashes(BUNDLE) else BUNDLE
        cfg = identity['config']
    elif all_sources:
        _, _, _, source, _ = max(all_sources)
        identity, rows, count, partial = load_prefix(source, key)
        origin = copy.deepcopy(identity)
        core = frozen_core(state, origin)
        method = key[2]
        if method == 'fedzo' and origin['code']['zo_native.py'] in FEDZO_RESUME:
            if any(origin['code'][name] != code_hashes(BUNDLE)[name] for name in SOURCE_FILES[1:]):
                raise ValueError('FedZO source helpers differ from the current bundle')
            core = BUNDLE
        cfg = identity['config']
        old_cap = cfg['rounds']
        cfg.update(rounds=ROUNDS, model_folder=str(model_path))
        if method == 'ours':
            cfg['beta_series'] = BETAS
        device, cfg['triton'] = runtime()
        identity.update(device, code=code_hashes(core))
        if 'result' in rows:
            rows[f'result/{old_cap}'] = rows.pop('result')
        if 'continuation' in rows:
            rows[f'continuation/{old_cap}'] = rows['continuation']
        provenance = dict(source=str(source.relative_to(state)), rounds=count, next_round_clients=partial,
                          source_manifest=origin)
        rows['continuation'] = json.dumps(provenance)
        rows['manifest'] = json.dumps(identity)
        if method == 'fedzo' and origin['code']['zo_native.py'] in FEDZO_RESUME:
            snapshot = source.parent / 'server.pt'
            if snapshot.is_file() and not (folder / snapshot.name).exists():
                import errno

                try:
                    os.link(snapshot, folder / snapshot.name)
                except OSError as error:
                    if error.errno != errno.EXDEV:
                        raise
        write_records(target, rows)
        print(f'Adopted {count} rounds and {partial} clients from {source}', flush=True)
    else:
        core = CUDA_MOMENTS_CORE if key in CUDA_MOMENTS_KEYS else BUNDLE
        cfg = dict(parameters(key), model_folder=str(model_path))
    candidate = gpu_aggregate_core(core, key, site)
    if candidate != core and identity is not None:
        # A legacy prefix can have just been copied into target in this invocation.
        with reader(target) as db:
            current = metadata(db)
            count = db.execute("SELECT count(*) FROM records WHERE name GLOB 'c/1/*'").fetchone()[0]
        if count == cfg['models'][key[0]]:
            upgrade_a_checkpoint(state, key, target, current, core, candidate)
            core = candidate
    elif identity is None and not all_sources:
        core = candidate
        runtime()
    config = folder / 'resolved-config.json'
    config.write_text(json.dumps(cfg, indent=2) + '\n')
    cmd = [sys.executable, '-u', str(core / 'zo_native.py'), str(state / 'acl_table1'),
           str(run_out(state, key)), *key[:3], '--lr', str(cfg['lr']), '--config', str(config),
           '--upstream-dir', str(repo), '--probe-restore', cfg['probe_restore']]
    if key[2] == 'fedzo' and core == BUNDLE and site != 'desktop':
        cmd.append('--scalar-checkpoint')
    if key[2] == 'ours':
        betas = folder / 'betas.json'
        betas.write_text(json.dumps(BETAS) + '\n')
        cmd.extend(('--betas', str(betas), '--server-rule', cfg['server_rule']))
        if cfg.get('server_update_samples'):
            cmd.append('--measure-server-updates')
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', CUBLAS_WORKSPACE_CONFIG=':4096:8',
                      OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
                      TOKENIZERS_PARALLELISM='false', PYTHONDONTWRITEBYTECODE='1')
    os.execv(sys.executable, cmd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('state', type=Path)
    parser.add_argument('site')
    parser.add_argument('key', nargs='?')
    parser.add_argument('--primary-stage', choices=('check', 'open'))
    parser.add_argument('--stage', choices=tuple(STAGES), default=next(iter(STAGES)))
    args = parser.parse_args()
    sites, deferred = plan()
    assigned = {tuple(row) for row in sites[args.site]['runs']}
    state = args.state.resolve()
    if args.primary_stage:
        stage = args.stage
        completed = sorted('-'.join(map(str, key)) for key in STAGES[stage][args.site] if complete(state, key))
        if args.primary_stage == 'open':
            receipt = json.load(sys.stdin)
            if receipt != stage_labels(stage) or completed != stage_labels(stage, args.site):
                parser.error(f'incomplete results for {stage}')
            if not stage_complete(state, stage):
                if stage != active_stage(state):
                    parser.error(f'{stage} is waiting for earlier stages')
                path = stage_receipt(state, stage)
                with tempfile.NamedTemporaryFile(dir=path.parent, mode='w', delete=False) as temp:
                    json.dump(receipt, temp)
                os.replace(temp.name, path)
        print(json.dumps(completed))
        return
    if args.key:
        key = next((key for key in assigned if '-'.join(map(str, key)) == args.key), None)
        if key is None:
            parser.error(f'{args.key} is not assigned to {args.site}')
        if key[2] in deferred:
            parser.exit(75, f'{args.key} is deferred\n')
        stage = active_stage(state)
        if stage is None or key not in STAGES[stage][args.site]:
            if complete(state, key):
                return
            parser.exit(75, f'{args.key} is waiting for preceding experiments\n')
        folder = run_folder(args.state, key)
        folder.mkdir(parents=True, exist_ok=True)
        # Keep the preparation lock across exec, including model loading.
        with (folder / 'worker.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.set_inheritable(lock.fileno(), True)
            run_one(args.state.resolve(), args.site, key)
    else:
        verify_assets(state, assigned)
        sources = source_index(state, assigned)
        for key, choices in sources.items():
            for _, _, _, path, identity in choices:
                frozen_core(state, identity)
                load_prefix(path, key)
        print(json.dumps(dict(site=args.site, assigned=len(assigned), checkpoints=len(sources))))


if __name__ == '__main__':
    main()
