"""Seed schedules, server update, and scalar checkpoints for native ZO."""
import json
import sqlite3

import numpy as np
import torch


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
