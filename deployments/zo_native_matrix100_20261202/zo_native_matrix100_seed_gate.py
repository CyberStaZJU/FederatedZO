"""Advance the training schedule when every site has completed a stage."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shlex
import subprocess
import time


def stages(matrix):
    followups = tuple(matrix.get('single_direction_followups', ()))
    if len(set(followups)) != len(followups) or set(followups).intersection(matrix['deferred_methods']):
        raise ValueError('invalid method stages')
    assignments = {
        site: {tuple(row) for row in assignment['runs'] if row[2] not in matrix['deferred_methods']}
        for site, assignment in matrix['sites'].items()
    }
    result = {
        'priority-methods': {site: {key for key in keys if key[2] not in followups}
                             for site, keys in assignments.items()}
    }
    for method in followups:
        result[method] = {site: {key for key in keys if key[2] == method}
                          for site, keys in assignments.items()}
    return result


def check_site(endpoint, release, stage, mode, receipt=None):
    site, ssh, state, python = endpoint
    entry = f'{state}/manifests/{release}/zo_native_matrix100.py'
    command = shlex.join([f'{state}/{python}', '-B', entry, state, site, '--primary-stage', mode,
                          '--stage', stage])
    result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8',
                             *shlex.split(ssh), command], input=json.dumps(receipt), text=True,
                            capture_output=True, timeout=90, check=True)
    return set(json.loads(result.stdout))


def watch_stage(pool, matrix, endpoints, stage, assignments, once):
    expected = {site: {'-'.join(map(str, key)) for key in keys} for site, keys in assignments.items()}
    receipt = sorted(set().union(*expected.values()))
    released = set()
    def collect(mode):
        futures = {e[0]: pool.submit(check_site, e, matrix['release'], stage, mode, receipt)
                   for e in endpoints if e[0] not in released}
        checked = {}
        for site, future in futures.items():
            try:
                keys = future.result()
                if not keys.issubset(expected[site]):
                    raise ValueError('unexpected experiment')
                checked[site] = keys
            except (OSError, subprocess.SubprocessError, ValueError) as error:
                print(time.strftime('%FT%T%z'), site, stage, mode, error, flush=True)
        return checked

    all_complete = False
    while len(released) < len(endpoints):
        if not all_complete:
            checked = collect('check')
            progress = {site: len(keys) for site, keys in checked.items()}
            primary_labels = {key for key in receipt if key.rsplit('-', 1)[1] == str(matrix['priority_seed'])}
            primary_done = len(primary_labels.intersection(set().union(*checked.values())))
            print(time.strftime('%FT%T%z'), stage, sum(progress.values()), '/', len(receipt),
                  'main seed', primary_done, '/', len(primary_labels), progress, flush=True)
            if once:
                return
            all_complete = checked == expected
        if all_complete:
            released.update(site for site, keys in collect('open').items() if keys == expected[site])
        if len(released) < len(endpoints):
            time.sleep(120)
    print(time.strftime('%FT%T%z'), stage, 'complete on every site', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('matrix', type=Path)
    parser.add_argument('endpoints', type=Path)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    matrix = json.loads(args.matrix.read_text())
    endpoints = json.loads(args.endpoints.read_text())
    if sorted(endpoint[0] for endpoint in endpoints) != sorted(matrix['sites']):
        parser.error('endpoints must cover each site exactly once')
    with ThreadPoolExecutor(max_workers=len(endpoints)) as pool:
        for stage, assignments in stages(matrix).items():
            watch_stage(pool, matrix, endpoints, stage, assignments, args.once)
            if args.once:
                return


if __name__ == '__main__':
    main()
