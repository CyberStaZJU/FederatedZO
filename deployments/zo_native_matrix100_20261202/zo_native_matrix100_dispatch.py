"""Dispatch uniquely assigned 100-round jobs and refill bounded Slurm segments."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from zo_native_matrix100 import (BUNDLE, RELEASE, busy_lock, complete, plan, run_folder,
                                 verify_assets)


CONTROLLERS = {
    'zo_native_A_q1_queue.sh', 'zo_native_acl_llama_autodl.sh', 'zo_native_acl_llama_dual.py',
    'zo_native_baselines_3seeds.py', 'zo_native_extend70.sh', 'zo_native_fedzo_fedmezo_dispatch.py',
    'zo_native_formal_autodl.sh', 'zo_native_formal_autodl_followup.sh', 'zo_native_formal_desktop.sh',
    'zo_native_fedzo_fedmezo_queue.sh',
}


def output(cmd):
    return subprocess.check_output(cmd, text=True).strip()


def label(key):
    return '-'.join(map(str, key))


def report(*words):
    print(time.strftime('%Y-%m-%dT%H:%M:%S%z'), *words, flush=True)


def process_args(proc):
    try:
        return [os.fsdecode(arg) for arg in (proc / 'cmdline').read_bytes().split(b'\0') if arg]
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return []


def legacy_controllers(state, sig):
    if not sig:
        return []
    selected = []
    for proc in Path('/proc').glob('[0-9]*'):
        args = process_args(proc)
        if not args or Path(args[0]).name != 'bash' and 'python' not in Path(args[0]).name:
            continue
        script = next((part for part in args[1:] if not part.startswith('-')), '')
        if Path(script).name not in CONTROLLERS:
            continue
        if str(state) not in args and not script.startswith(str(state / 'manifests') + '/'):
            continue
        pid = int(proc.name)
        try:
            # Open a pidfd where supported so PID reuse cannot signal another command.
            with_pidfd(proc, pid, args, sig)
            selected.append(pid)
        except ProcessLookupError:
            continue
    return selected


def with_pidfd(proc, pid, args, sig):
    if hasattr(os, 'pidfd_open') and hasattr(signal, 'pidfd_send_signal'):
        fd = os.pidfd_open(pid)
        try:
            if process_args(proc) == args:
                signal.pidfd_send_signal(fd, sig)
        finally:
            os.close(fd)
    elif process_args(proc) == args:
        os.kill(pid, sig)


def legacy_keys(state):
    keys = set()
    for proc in Path('/proc').glob('[0-9]*'):
        args = process_args(proc)
        for index, script in enumerate(args):
            if not script.endswith('/zo_native.py') or len(args) < index + 6:
                continue
            data, out, model, task, method = args[index + 1:index + 6]
            if data != str(state / 'acl_table1') or RELEASE in Path(out).parts:
                continue
            seed_dir = Path(out).name
            seed = 20261130
            if seed_dir.startswith('seed-'):
                seed = int(seed_dir[5:])
            keys.add((model, task, method, seed))
    return keys


def host_gib():
    meminfo = Path('/proc/meminfo').read_text().splitlines()
    available = int(next(line.split()[1] for line in meminfo if line.startswith('MemAvailable:'))) * 1024
    cgroup = Path('/sys/fs/cgroup')
    limit = cgroup / 'memory.max'
    if limit.is_file() and (maximum := limit.read_text().strip()) != 'max':
        available = min(available, int(maximum) - int((cgroup / 'memory.current').read_text()))
    return available / 2**30


def gpu_free(state, site):
    out = output(['nvidia-smi', '--query-gpu=uuid,memory.free', '--format=csv,noheader,nounits'])
    free = {row.split(', ')[0]: int(row.split(', ')[1]) for row in out.splitlines()}
    if site == 'desktop':
        apps = output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'])
        for row in apps.splitlines():
            gpu, pid = row.split(', ')
            args = process_args(Path('/proc') / pid)
            if not any(str(state) + '/' in word for word in args):
                free.pop(gpu, None)
    return free


def required_memory(key, site):
    if key[2] == 'ours':
        return (15360, 52) if key[0] == 'llama' else (7168, 26)
    if key[0] == 'llama':
        return 15360, 28 if site == 'desktop' else 32
    return 7168, 16


def worker_cmd(state, site, key):
    return [sys.executable, '-u', str(BUNDLE / 'zo_native_matrix100.py'), str(state), site, label(key)]


def local_dispatch(state, site, jobs, logs):
    active = {}
    retries = {}
    parked = legacy_controllers(state, signal.SIGSTOP)
    for pid in parked:
        report('parked legacy controller', pid)
    report(site, 'dispatcher ready', len(jobs), 'runs')
    while jobs or active:
        try:
            for key, (gpu, process) in list(active.items()):
                if (code := process.poll()) is None:
                    continue
                del active[key]
                if code == 0 and complete(state, key):
                    report('finished', label(key))
                else:
                    retries[key] = retries.get(key, 0) + (code != 75)
                    report('worker exit', label(key), code, 'failures', retries[key])
                    if retries[key] < 3:
                        jobs.append(key)
            jobs = [key for key in jobs if not complete(state, key)]
            running = legacy_keys(state)
            accelerator = gpu_free(state, site)
            reserved = {gpu for gpu, _ in active.values()}
            ram = host_gib()
            if len(accelerator) >= 1:
                for key in jobs:
                    if key in running or busy_lock(run_folder(state, key) / 'worker.lock'):
                        continue
                    min_gpu, min_ram = required_memory(key, site)
                    device = next((gpu for gpu, free in accelerator.items() if gpu not in reserved and free >= min_gpu), None)
                    if device is None or ram < min_ram:
                        continue
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=device, OMP_NUM_THREADS='2',
                               OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1')
                    with (logs / (label(key) + '.log')).open('a') as log:
                        child = subprocess.Popen(worker_cmd(state, site, key), env=env, stdout=log,
                                                 stderr=subprocess.STDOUT)
                    active[key] = device, child
                    jobs.remove(key)
                    report('started', label(key), 'pid', child.pid, device, accelerator[device], 'MiB', round(ram, 1), 'GiB')
                    break
        except (subprocess.CalledProcessError, OSError) as error:
            report('dispatch retry', error)
        if jobs or active:
            time.sleep(35)
    if any(failures >= 3 for failures in retries.values()):
        raise SystemExit(1)


def legacy_slurm_names(key):
    model, task, method, seed = key
    if method in ('fedzo', 'fedmezo'):
        return {f'opt-{task}-fedzo-fedmezo'}
    names = {f'opt-{task}-{method}-seed-{seed}', f'zo70-opt-{task}-{method.lower()}-{seed}'}
    if seed == 20261130:
        suffix = 'A-q1' if method == 'A' else method
        names.add(f'native-opt-{task}-{suffix}')
    return names


def slurm_dispatch(state, jobs, gres, logs):
    kinds = {'4090': 2, 'a100': 2, '4090r': 1, '4070ti': 1}
    report('gpuserver dispatcher ready', len(jobs), 'runs')
    while jobs:
        jobs = [key for key in jobs if not complete(state, key)]
        try:
            online = output(['squeue', '--me', '-h', '-o', '%j'])
            names = online.splitlines()
            used = dict.fromkeys(kinds, 0)
            for key in jobs:
                name = 'z100-' + label(key)
                if name in names:
                    used[gres[label(key)]] += 1
            total = len(names)
            for key in jobs:
                name = 'z100-' + label(key)
                gpu = gres[label(key)]
                failures = list(logs.glob(f'{label(key)}-*.failed'))
                if (total >= 32 or used[gpu] >= kinds[gpu] or name in names or len(failures) >= 3
                        or legacy_slurm_names(key).intersection(names)):
                    continue
                cmd = ['sbatch', '--parsable', '--partition=gpu', '--time=03:00:00',
                       '--signal=B:USR1@180', '--no-requeue', '--cpus-per-task=4', '--mem=9216M',
                       f'--gres=gpu:{gpu}:1', f'--job-name={name}', '--open-mode=append',
                       f'--output={logs}/{name}-%j.log', f'--chdir={state}',
                       str(BUNDLE / 'zo_native_matrix100_slurm.sh'), str(state), label(key)]
                job = output(cmd)
                total += 1
                used[gpu] += 1
                report('submitted', job, label(key), gpu)
        except (subprocess.CalledProcessError, OSError) as error:
            report('Slurm dispatch retry', error)
        if jobs:
            time.sleep(45)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('state', type=Path)
    parser.add_argument('site')
    parser.add_argument('--restore-legacy', action='store_true')
    args = parser.parse_args()
    state = args.state.resolve()
    assignments = plan()[args.site]
    jobs = [tuple(row) for row in assignments['runs']]
    logs = state / 'logs' / RELEASE
    logs.mkdir(parents=True, exist_ok=True)
    with (logs / 'dispatch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.restore_legacy:
            if args.site == 'gpuserver':
                parser.error('Slurm legacy jobs are managed by Slurm')
            report('resumed legacy controllers', *legacy_controllers(state, signal.SIGCONT))
            return
        verify_assets(state, jobs)
        if args.site == 'gpuserver':
            slurm_dispatch(state, jobs, assignments['gres'], logs)
        else:
            local_dispatch(state, args.site, jobs, logs)


if __name__ == '__main__':
    main()
