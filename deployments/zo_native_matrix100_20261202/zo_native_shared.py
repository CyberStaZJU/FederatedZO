"""Seed schedules, server update, and scalar checkpoints for native ZO."""
import json
import sqlite3

import numpy as np
import torch

FEDKSEED_METHODS = ('fedkseed', 'fedkseed-pro')
FEDAVG_ZO_METHODS = ('fedzo', 'fedmezo')
CENTRAL_METHODS = (*FEDKSEED_METHODS, 'fedmezo')


class SeedImportance:
    """Streaming form of the author's clipped mean, then min–max and softmax."""

    def __init__(self, seeds, clip, initial):
        self.indices = {int(seed): i for i, seed in enumerate(seeds)}
        self.clip = clip
        self.magnitude = np.full(len(seeds), min(abs(initial), clip), dtype=np.float64)
        self.samples = np.ones(len(seeds), dtype=np.int64)

    def observe(self, seed, slope):
        i = self.indices[seed]
        self.magnitude[i] += min(abs(slope), self.clip)
        self.samples[i] += 1

    def probabilities(self):
        mean = self.magnitude / self.samples
        scores = (mean - mean.min()) / (np.ptp(mean) + 1e-10)
        weights = np.exp(scores - scores.max())
        return weights / weights.sum()


def round_seeds(rng, clients, count):
    roots = rng.choice(2**31 - 1, clients, replace=False)
    seen = set()
    result = []
    for root in roots:
        local = np.random.default_rng(root)
        row = []
        while len(row) < count:
            seed = int(local.integers(0, 2**31 - 1))
            if seed not in seen:
                seen.add(seed)
                row.append(seed)
        result.append(row)
    return result


def server_update(weights, gradient, first, second, cfg, rule, scratch):
    # Replayed slopes already contain the finite-difference 1/mu.
    scale = {"eq6_literal": 1 / cfg["mu"], "eq5_replay": 1.0}[rule]
    first.mul_(cfg["beta1"]).add_(gradient, alpha=(1-cfg["beta1"]) * scale)
    second.mul_(cfg["beta2"]).addcmul_(gradient, gradient, value=(1-cfg["beta2"]) * scale**2)
    torch.add(second, cfg["epsilon"], out=scratch).sqrt_()
    weights.addcdiv_(first, scratch, value=-cfg["lr"])


def scheduled(cfg, arm, n, t):
    q, e = cfg['directions'], cfg['local_steps']
    rng = np.random.default_rng([cfg['seed'], t, 161])
    if arm == 'ours':
        return np.asarray(round_seeds(rng,n,e*q), dtype=np.int64).reshape(n,e,q)
    if arm == 'fedkseed':
        pool = np.random.default_rng([cfg['seed'], 4096]).choice(10**11, cfg['seed_pool'], replace=False)
        return rng.choice(pool, size=(n,e,q))
    # Same local-step seed at all clients, with the author's get_rng mapping.
    step_roots = rng.integers(0, 1000001, size=e)
    indexes = np.arange(q)
    derived = step_roots[:,None] * (indexes+17) + indexes
    return np.broadcast_to(derived,(n,e,q))


def database(path):
    db=sqlite3.connect(path, timeout=60)
    db.execute('PRAGMA synchronous=FULL')
    db.execute('CREATE TABLE IF NOT EXISTS records (name TEXT PRIMARY KEY, value TEXT NOT NULL)')
    db.commit()
    return db


def read(db,key):
    row=db.execute('SELECT value FROM records WHERE name=?',(key,)).fetchone()
    return json.loads(row[0]) if row else None


def save(db,key,value):
    with db:
        db.execute('INSERT INTO records VALUES (?,?)',(key,json.dumps(value,allow_nan=False)))
