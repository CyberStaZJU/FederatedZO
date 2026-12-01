"""Independent dense and replay checks for the four native protocol paths."""
import argparse
import sqlite3

import numpy as np
import torch
from torch.nn import functional as F

from zo_native import Directions, Protocol, database, read, train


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


def check_protocol(method, device, rule='eq6_literal', restore='in-place'):
    cfg = dict(seed=20261130, rounds=3, local_steps=2, directions=50, mu=.001, lr=.001,
               eval_every=1, eval_batch_size=2, batch_size=2, seed_pool=2, epsilon=1e-8,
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
        if method == 'fedkseed':
            assert seeds.shape[-1] == 1 and np.isin(seeds, state.pool).all()
        endpoints = []
        gradients = []
        for i, rows in enumerate(seeds):
            local = expected.clone()
            rng = np.random.default_rng([cfg['seed'], t, i, 529])
            for k, row in enumerate(rows):
                x, y = task.batch('train', rng.choice(parts[i], 2, replace=False))
                x, y = x.cpu(), y.cpu()
                def loss(w):
                    score = x @ w
                    return F.cross_entropy(torch.stack([score, -score], 1), y)
                directions = torch.stack([full_noise(s, len(local), 13) for s in row])
                if method == 'ours':
                    directions /= torch.linalg.vector_norm(directions, dim=1, keepdim=True)
                if method == 'A':
                    block = (i + t) % 3
                    mask = [((j % 3 if j < 51 else 2) == block) for j in range(53)]
                    directions[:, ~torch.tensor(mask)] = 0.
                mu = cfg['mu']
                denom = 2 * mu if method == 'fedkseed' else mu
                slopes = torch.stack([(loss(local + mu*z) -
                    (loss(local - mu*z) if method == 'fedkseed' else loss(local))) / denom for z in directions])
                packet = read(db, f'c/{t}/{i}')
                assert ('seeds' in packet) == (method != 'decomfl')
                if 'seeds' in packet:
                    assert packet['seeds'][k] == row.tolist()
                logged = packet['slopes'][k]
                torch.testing.assert_close(torch.tensor(logged, dtype=slopes.dtype), slopes, rtol=1e-7, atol=1e-9)
                g = slopes @ directions / len(row)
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
        elif method == 'decomfl':
            expected = torch.stack(endpoints).mean(0)
        else:
            expected = sum(w*len(p) for w, p in zip(endpoints, parts)) / sum(map(len, parts))
        torch.testing.assert_close(torch.tensor(read(db, f'e/{t}')['weights'], dtype=expected.dtype),
                                   expected, rtol=1e-7, atol=1e-9)
    queries = 3 * 3 * 2 * (2 if method == 'fedkseed' else 51)
    assert task.queries == queries
    # Interrupt with one committed client in round two. Verify replay uses no extra queries.
    db2 = database(':memory:')
    db2.execute("CREATE TRIGGER stop BEFORE INSERT ON records WHEN NEW.name='c/2/1' BEGIN SELECT RAISE(ABORT,'test'); END")
    interrupted = Toy(device)
    try:
        train(interrupted, parts, cfg, method, db2, 13)
    except sqlite3.IntegrityError as e:
        assert str(e) == 'test'
    else:
        raise AssertionError('interruption missed')
    db2.execute('DROP TRIGGER stop')
    resumed = Toy(device)
    train(resumed, parts, cfg, method, db2, 13)
    assert torch.equal(resumed.flat, task.flat)
    # The uncommitted client's measured step sequence is recomputed.
    assert resumed.queries + interrupted.queries == queries + 2 * (2 if method == 'fedkseed' else 51)
    print(method, rule if method == 'ours' else '', restore, 'dense/restart pass, queries=', queries)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = p.parse_args()
    torch.set_num_threads(1)
    check_coordinates()
    for method in ('A', 'decomfl', 'fedkseed', 'ours'):
        check_protocol(method, args.device)
        check_protocol(method, args.device, restore='host-snapshot')
    check_protocol('ours', args.device, 'eq5_replay')
