"""Dispatch uniquely assigned 100-round jobs and refill bounded Slurm segments."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from zo_native_matrix100 import (BUNDLE, RELEASE, SINGLE_DIRECTION_RELEASE, STAGES, active_stage, busy_lock,
                                 complete, plan, priority_plan, run_folder, verify_assets)


CONTROLLERS = {
    'zo_native_A_q1_queue.sh', 'zo_native_acl_llama_autodl.sh', 'zo_native_acl_llama_dual.py',
    'zo_native_baselines_3seeds.py', 'zo_native_extend70.sh', 'zo_native_fedzo_fedmezo_dispatch.py',
    'zo_native_formal_autodl.sh', 'zo_native_formal_autodl_followup.sh', 'zo_native_formal_desktop.sh',
    'zo_native_fedzo_fedmezo_queue.sh',
}
MAX_WORKERS_PER_GPU = 3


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


def local_workers(state):
    keys = set()
    reserved = {}
    for proc in Path('/proc').glob('[0-9]*'):
        args = process_args(proc)
        for index, script in enumerate(args):
            if not script.endswith('/zo_native.py') or len(args) < index + 6:
                continue
            data, out, model, task, method = args[index + 1:index + 6]
            if data != str(state / 'acl_table1'):
                continue
            seed_dir = Path(out).name
            seed = 20261130
            if '--seed' in args:
                seed = int(args[args.index('--seed') + 1])
            elif seed_dir.startswith('seed-'):
                seed = int(seed_dir[5:])
            key = model, task, method, seed
            keys.add(key)
            if {RELEASE, SINGLE_DIRECTION_RELEASE}.intersection(Path(out).parts):
                try:
                    entries = (proc / 'environ').read_bytes().split(b'\0')
                except (FileNotFoundError, ProcessLookupError, PermissionError):
                    continue
                for entry in entries:
                    if entry.startswith(b'CUDA_VISIBLE_DEVICES=GPU-'):
                        reserved[int(proc.name)] = (os.fsdecode(entry.split(b'=', 1)[1]), key)
    return keys, reserved


def host_gib():
    meminfo = Path('/proc/meminfo').read_text().splitlines()
    available = int(next(line.split()[1] for line in meminfo if line.startswith('MemAvailable:'))) * 1024
    cgroup = Path('/sys/fs/cgroup')
    limit = cgroup / 'memory.max'
    if limit.is_file() and (maximum := limit.read_text().strip()) != 'max':
        available = min(available, int(maximum) - int((cgroup / 'memory.current').read_text()))
    return available / 2**30


def gpu_capacity(state, site, reserved):
    out = output(['nvidia-smi', '--query-gpu=uuid,memory.free,utilization.gpu,pci.bus_id',
                  '--format=csv,noheader,nounits'])
    info = {gpu: (int(mib), int(util) if util.isdecimal() else 100, pci)
            for gpu, mib, util, pci in (row.split(', ') for row in out.splitlines())}
    free = {gpu: values[0] for gpu, values in info.items()}
    used = {gpu: {} for gpu in free}
    apps = output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_gpu_memory',
                   '--format=csv,noheader,nounits'])
    for row in apps.splitlines():
        gpu, pid, mib = row.split(', ')
        if gpu not in used:
            continue
        used[gpu][int(pid)] = int(mib) if mib.isdecimal() else 0
        if site == 'desktop' and int(pid) not in reserved:
            args = process_args(Path('/proc') / pid)
            if not any(str(state) + '/' in word for word in args):
                free.pop(gpu, None)
    loading_ram = 0
    for pid, (gpu, key) in reserved.items():
        if gpu not in free:
            continue
        min_gpu, min_ram = required_memory(key, site)
        allocated = used[gpu].get(pid, 0)
        free[gpu] -= max(0, min_gpu - allocated)
        used[gpu][pid] = allocated
        if allocated < min_gpu / 2:
            loading_ram += min_ram
    return {gpu: (mib, len(used[gpu]), info[gpu][1], info[gpu][2])
            for gpu, mib in free.items()}, loading_ram


def placement(gpu, capacity, key, residents):
    free, count, utilization, _ = capacity[gpu]
    # Two A workers can reach the CPU-side aggregation phase at the same time.
    paired_a = key[2] == 'A' and any(device == gpu and other[2] == 'A'
                                      for device, other in residents.values())
    return count, paired_a, utilization, -free


def bind_near_gpu(cmd, pci):
    path = Path('/sys/bus/pci/devices') / pci.lower()[-12:] / 'local_cpulist'
    if not path.exists() or not shutil.which('taskset'):
        return cmd
    nearby = set()
    for part in path.read_text().strip().split(','):
        if part:
            bounds = list(map(int, part.split('-')))
            nearby.update(range(bounds[0], bounds[-1] + 1))
    allowed = os.sched_getaffinity(0)
    selected = nearby & allowed
    if not selected or selected == allowed:
        return cmd
    return ['taskset', '-c', ','.join(map(str, sorted(selected))), *cmd]


def required_memory(key, site):
    if key[2] == 'ours':
        return (15360, 52) if key[0] == 'llama' else (7168, 26)
    if key[0] == 'llama':
        return 15360, 28 if site == 'desktop' else 32
    return 7168, 16


def worker_cmd(state, site, key):
    return [sys.executable, '-u', str(BUNDLE / 'zo_native_matrix100.py'), str(state), site, label(key)]


def local_dispatch(state, site, jobs, logs, order):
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
            jobs.sort(key=order)
            running, reserved = local_workers(state)
            reserved.update({process.pid: (gpu, key) for key, (gpu, process) in active.items()})
            accelerator, loading_ram = gpu_capacity(state, site, reserved)
            ram = host_gib() - loading_ram
            if len(accelerator) >= 1:
                for key in jobs:
                    if key in running or busy_lock(run_folder(state, key) / 'worker.lock'):
                        continue
                    min_gpu, min_ram = required_memory(key, site)
                    device = min((gpu for gpu in accelerator if accelerator[gpu][0] >= min_gpu
                                  and accelerator[gpu][1] < MAX_WORKERS_PER_GPU),
                                 key=lambda gpu: placement(gpu, accelerator, key, reserved), default=None)
                    if device is None or ram < min_ram:
                        continue
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=device, OMP_NUM_THREADS='2',
                               OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1')
                    with (logs / (label(key) + '.log')).open('a') as log:
                        cmd = worker_cmd(state, site, key)
                        if site not in ('desktop', 'gpuserver'):
                            cmd = bind_near_gpu(cmd, accelerator[device][3])
                        child = subprocess.Popen(cmd, env=env, stdout=log,
                                                 stderr=subprocess.STDOUT)
                    active[key] = device, child
                    jobs.remove(key)
                    free, count, _, _ = accelerator[device]
                    report('started', label(key), 'pid', child.pid, device, free, 'MiB',
                           round(ram, 1), 'GiB', 'worker', count + 1)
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


def release_slurm_jobs(logs, keys):
    held = logs / 'primary-seed-slurm-hold.json'
    if not held.is_file():
        return
    authorized = json.loads(held.read_text())
    allowed = set()
    for key in keys:
        allowed.add('z100-' + label(key))
        allowed.update(name for name in legacy_slurm_names(key) if not name.endswith('-fedzo-fedmezo'))
    rows = output(['squeue', '--me', '-h', '-o', '%i|%j|%r'])
    for row in rows.splitlines():
        job, name, reason = row.split('|', 2)
        if reason == 'JobHeldUser' and authorized.get(job) == name and name in allowed:
            try:
                output(['scontrol', 'release', job])
                report('released secondary seed job', job, name)
            except subprocess.CalledProcessError as error:
                report('Slurm release retry', error)


def slurm_dispatch(state, jobs, gres, logs, deferred, priority_seed, authorize_release):
    kinds = {'4090': 2, 'a100': 2, '4090r': 1, '4070ti': 1}
    release_keys = [key for key in jobs if key[3] != priority_seed]
    report('gpuserver dispatcher ready', len(jobs), 'runs')
    while jobs:
        jobs = [key for key in jobs if not complete(state, key)]
        try:
            if authorize_release:
                release_slurm_jobs(logs, release_keys)
            online = output(['squeue', '--me', '-h', '-o', '%j|%r'])
            rows = [row.split('|', 1) for row in online.splitlines()]
            names = {name for name, _ in rows}
            blocking_names = {
                name for name, reason in rows
                if not ('fedzo' in deferred and name.endswith('-fedzo-fedmezo') and reason == 'JobHeldUser')
            }
            used = dict.fromkeys(kinds, 0)
            for key in jobs:
                name = 'z100-' + label(key)
                if name in names:
                    gpu = gres[label(key)]
                    used[gpu] += 1
            total = len(rows)
            for key in jobs:
                name = 'z100-' + label(key)
                gpu = gres[label(key)]
                failures = list(logs.glob(f'{label(key)}-*.failed'))
                if (total >= 32 or used[gpu] >= kinds[gpu] or name in names or len(failures) >= 3
                        or legacy_slurm_names(key).intersection(blocking_names)):
                    continue
                cmd = ['sbatch', '--parsable', '--partition=gpu', '--time=03:00:00',
                       '--signal=B:USR1@180', '--no-requeue', '--cpus-per-task=4', '--mem=9216M',
                       f'--gres=gpu:{gpu}:1', f'--job-name={name}', '--open-mode=append',
                       f'--output={logs}/{name}-%j.log', f'--chdir={state}',
                       str(BUNDLE / 'zo_native_matrix100_slurm.sh'), str(state), label(key)]
                if key[3] != priority_seed:
                    cmd.insert(1, '--nice=1500')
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
    sites, deferred = plan()
    priority, priority_seed = priority_plan()
    if priority & deferred:
        parser.error('priority methods must be enabled methods')
    assignments = sites[args.site]
    def order(key):
        return key[3] != priority_seed, key[2] not in priority, key

    jobs = [tuple(row) for row in assignments['runs'] if row[2] not in deferred]
    logs = state / 'logs' / RELEASE
    logs.mkdir(parents=True, exist_ok=True)
    with (logs / 'dispatch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.restore_legacy:
            if args.site == 'gpuserver':
                parser.error('Slurm legacy jobs are managed by Slurm')
            if deferred:
                parser.error('legacy controllers can launch deferred methods')
            report('resumed legacy controllers', *legacy_controllers(state, signal.SIGCONT))
            return
        verify_assets(state, jobs)
        while (stage := active_stage(state)) is not None:
            batch = sorted(STAGES[stage][args.site], key=order)
            report(args.site, 'stage', stage)
            if args.site == 'gpuserver':
                slurm_dispatch(state, batch, assignments['gres'], logs, deferred, priority_seed,
                               stage == next(iter(STAGES)))
            else:
                local_dispatch(state, args.site, batch, logs, order)
            report(args.site, 'waiting for completion across all sites', stage)
            while active_stage(state) == stage:
                time.sleep(45)


if __name__ == '__main__':
    main()
