"""Independent dense and replay checks for the native protocols."""
import argparse
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

from zo_native import Directions, Protocol, database, read, train
from zo_native_shared import CENTRAL_METHODS, FEDAVG_ZO_METHODS, FEDKSEED_METHODS


class Toy:
    def __init__(self, device='cpu'):
        self.flat = torch.linspace(-.15, .12, 53, dtype=torch.float64, device=device)
        self.queries = 0

    def batch(self, split, ids):
        x = torch.as_tensor(ids, device=self.flat.device)
        cols = torch.arange(len(self.flat), device=x.device, dtype=self.flat.dtype)
        return torch.cos(x[:, None] + cols / 10), x % 2

    def scores(self, x):
        self.queries += 1
        score = x @ self.flat
        return torch.stack([score, -score], 1)

    def evaluate(self, batch_size):
        return {'correct': 0, 'weights': self.flat.tolist()}


def full_noise(seed, d, width):
    parts = []
    for j, offset in enumerate(range(0, d, width)):
        rng = np.random.Generator(np.random.Philox(key=int(seed), counter=j << 64))
        parts.append(rng.standard_normal(min(width, d - offset)))
    return torch.from_numpy(np.concatenate(parts))


def check_coordinates():
    for d, n, width in [(53, 3, 7), (53, 10, 7), (3, 5, 2), (64, 8, 16)]:
        direction = Directions(d, torch.float64, width)
        for seed in (17, 20261130):
            expected = full_noise(seed, d, width)
            joined = torch.zeros_like(expected)
            coverage = torch.zeros(d)
            for block in range(n):
                selected = torch.zeros_like(expected)
                direction.apply(selected, [(seed, 1.)], block, n)
                ids = [k for k in range(d) if (k % n if k < d//n*n else n-1) == block]
                assert torch.equal(selected[ids], expected[ids])
                assert selected.count_nonzero() == len(ids)
                assert sum(x.numel() for x in direction.snapshot(selected, block, n)) == len(ids)
                coverage[ids] += 1
                joined += selected
            assert torch.equal(joined, expected) and torch.all(coverage == 1)
    print('8 coordinate fixtures: disjoint coverage, exact slices and exact reconstruction')


def check_protocol(method, device, rule='eq5_replay', restore='in-place', directions=50):
    cfg = dict(seed=20261130, rounds=3, local_steps=2, directions=directions, mu=.001, lr=.001,
               eval_every=1, eval_batch_size=2, batch_size=2, seed_pool=2, epsilon=1e-8,
               bias_loss_clip=1000.0, grad_initial=0.0,
               beta_series=[[.1, .2], [.3, .4], [.5, .6]], server_rule=rule, probe_restore=restore)
    parts = [[0, 1], [2, 3, 4], [5, 6, 7, 8]]
    task = Toy(device)
    expected = task.flat.cpu().clone()
    state = Protocol(method, task.flat, parts, cfg, 13)
    db = database(':memory:')
    train(task, parts, cfg, method, db, 13)
    first = torch.zeros_like(expected)
    second = torch.zeros_like(expected)
    for t in range(1, cfg['rounds'] + 1):
        seeds = state.schedule(t)
        if method == 'ours':
            assert np.unique(seeds).size == seeds.size
        if method in ('A', 'decomfl'):
            assert np.all(seeds == seeds[:1])
        if method in FEDKSEED_METHODS:
            assert seeds.shape[-1] == 1 and np.isin(seeds, state.pool).all()
        if method in FEDAVG_ZO_METHODS:
            assert not np.array_equal(seeds[0], seeds[1])
            assert np.all((seeds >= 0) & (seeds < 10**9))
        endpoints = []
        gradients = []
        uploads = []
        for i, rows in enumerate(seeds):
            local = expected.clone()
            rng = np.random.default_rng([cfg['seed'], t, i, 529])
            packet = read(db, f'c/{t}/{i}')
            uploads.append(packet)
            assert ('seeds' in packet) == (method != 'decomfl')
            if 'seeds' in packet:
                assert packet['seeds'] == rows.tolist()
            for k, row in enumerate(rows):
                x, y = task.batch('train', rng.choice(parts[i], 2, replace=False))
                x, y = x.cpu(), y.cpu()
                def loss(w):
                    score = x @ w
                    return F.cross_entropy(torch.stack([score, -score], 1), y)
                directions = torch.stack([full_noise(s, len(local), 13) for s in row])
                if method in ('ours', 'fedzo'):
                    if method == 'fedzo':
                        torch.testing.assert_close(torch.tensor(packet['inverse_norms'][k], dtype=directions.dtype),
                                                   directions.norm(dim=1).reciprocal())
                    directions /= torch.linalg.vector_norm(directions, dim=1, keepdim=True)
                if method == 'A':
                    block = (i + t) % 3
                    mask = [((j % 3 if j < 51 else 2) == block) for j in range(53)]
                    directions[:, ~torch.tensor(mask)] = 0.
                mu = cfg['mu']
                denom = 2 * mu if method in CENTRAL_METHODS else mu
                slopes = torch.stack([(loss(local + mu*z) -
                    (loss(local - mu*z) if method in CENTRAL_METHODS else loss(local))) / denom for z in directions])
                logged = packet['slopes'][k]
                torch.testing.assert_close(torch.tensor(logged, dtype=slopes.dtype), slopes, rtol=1e-7, atol=1e-9)
                g = slopes @ directions / len(row)
                if method == 'fedzo':
                    g *= local.numel()
                gradients.append(g)
                local -= cfg['lr'] * g
            endpoints.append(local)
        if method == 'ours':
            g = torch.stack(gradients).sum(0) / len(parts)
            if rule == 'eq6_literal':
                g /= cfg['mu']
            b1, b2 = cfg['beta_series'][t - 1]
            first = b1*first + (1-b1)*g
            second = b2*second + (1-b2)*g.square()
            expected -= cfg['lr'] * first / (second + cfg['epsilon']).sqrt()
        elif method == 'A':
            expected += torch.stack([w - expected for w in endpoints]).sum(0)
        elif method in ('decomfl', *FEDAVG_ZO_METHODS):
            expected = torch.stack(endpoints).mean(0)
        else:
            expected = sum(w*len(p) for w, p in zip(endpoints, parts)) / sum(map(len, parts))
            if method == 'fedkseed-pro':
                state.aggregate(t, None, uploads)
        torch.testing.assert_close(torch.tensor(read(db, f'e/{t}')['weights'], dtype=expected.dtype),
                                   expected, rtol=1e-7, atol=1e-9)
    step_queries = 2 * seeds.shape[-1] if method in CENTRAL_METHODS else 1 + cfg['directions']
    queries = 3 * 3 * 2 * step_queries
    assert task.queries == queries
    # Interrupt with one committed client in round two. Verify replay uses no extra queries.
    with TemporaryDirectory() as temporary:
        snapshot = Path(temporary) / 'server.pt' if method == 'fedzo' else None
        db2 = database(':memory:')
        db2.execute("CREATE TRIGGER stop BEFORE INSERT ON records WHEN NEW.name='c/2/1' BEGIN SELECT RAISE(ABORT,'test'); END")
        interrupted = Toy(device)
        try:
            train(interrupted, parts, cfg, method, db2, 13, snapshot=snapshot)
        except sqlite3.IntegrityError as e:
            assert str(e) == 'test'
        else:
            raise AssertionError('interruption missed')
        db2.execute('DROP TRIGGER stop')
        resumed = Toy(device)
        train(resumed, parts, cfg, method, db2, 13, snapshot=snapshot)
        if snapshot is not None:
            assert torch.load(snapshot, weights_only=True)['round'] == cfg['rounds']
    assert torch.equal(resumed.flat, task.flat)
    # The uncommitted client's measured step sequence is recomputed.
    assert resumed.queries + interrupted.queries == queries + 2 * step_queries
    print(method, rule if method == 'ours' else '', restore, 'dense/restart pass, queries=', queries)


def check_fedkseed_pro_sampling():
    cfg = dict(seed=19, directions=1, local_steps=1, seed_pool=4, lr=1e-6,
               bias_loss_clip=1000.0, grad_initial=0.0)
    parts = [[0], [1, 2], [3], [4]]
    weights = torch.zeros(16, dtype=torch.float64)
    pro = Protocol('fedkseed-pro', weights, parts, cfg, width=8)
    uniform = Protocol('fedkseed', weights, parts, cfg, width=8)
    assert np.array_equal(pro.schedule(1), uniform.schedule(1))
    uploads = [{'seeds': [[int(s)]], 'slopes': [[g]]}
               for s, g in zip(pro.pool[[0, 0, 1, 2]], (-2000., 500., -5., 0.), strict=True)]
    pro.aggregate(1, None, uploads)
    uniform.aggregate(1, None, uploads)
    assert pro.coefficients == uniform.coefficients
    means = np.array([np.mean(np.abs(np.clip(hist, -1000., 1000.)))
                      for hist in ([0., -2000., 500.], [0., -5.], [0., 0.], [0.])])
    raw = np.exp((means-means.min())/(means.max()+1e-10-means.min()))
    expected = raw/raw.sum()
    np.testing.assert_allclose(pro.importance.probabilities(), expected, rtol=1e-13)
    rng = np.random.default_rng([cfg['seed'], 2, 161])
    np.testing.assert_array_equal(pro.schedule(2), rng.choice(pro.pool, (len(parts), 1, 1), p=expected))
    print('FedKSeed-Pro clipped probability, equal cold start and unclipped aggregation passed')


def check_pilot_resume(device):
    cfg = dict(seed=20261130, rounds=50, local_steps=1, directions=3, mu=.001, lr=.001,
               eval_every=5, eval_batch_size=2, batch_size=2, epsilon=1e-8,
               beta_series=[[0, 0]]*5+[[.9, .99]]*45, server_rule='eq5_replay',
               probe_restore='in-place', server_update_samples=16)
    parts = [[0, 1], [2, 3]]
    db = database(':memory:')
    pilot = Toy(device)
    train(pilot, parts, cfg, 'ours', db, width=13, through_round=10)
    assert read(db, 'e/10') and read(db, 'u/10')['coordinates'] == 16
    assert read(db, 'c/11/0') is None and read(db, 'result') is None
    resumed = Toy(device)
    train(resumed, parts, cfg, 'ours', db, width=13)
    full_db = database(':memory:')
    full = Toy(device)
    train(full, parts, cfg, 'ours', full_db, width=13)
    assert torch.equal(resumed.flat, full.flat)
    assert pilot.queries + resumed.queries == full.queries
    assert dict(db.execute('SELECT * FROM records')) == dict(full_db.execute('SELECT * FROM records'))
    print('round-10 stop and resume produced identical packets, diagnostics and round-50 weights')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = p.parse_args()
    torch.set_num_threads(1)
    check_coordinates()
    for method in ('decomfl', *FEDKSEED_METHODS, 'ours'):
        check_protocol(method, args.device)
        check_protocol(method, args.device, restore='host-snapshot')
    check_protocol('ours', args.device, 'eq6_literal')
    check_protocol('A', args.device, directions=1)
    check_protocol('A', args.device, restore='host-snapshot', directions=1)
    check_protocol('fedzo', args.device)
    check_protocol('fedmezo', args.device, directions=1)
    check_fedkseed_pro_sampling()
    check_pilot_resume(args.device)
