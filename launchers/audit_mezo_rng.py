"""CPU review of the pinned MeZO methods and the rebuilt ACL training entries."""
import argparse
import ast
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import acl_block_ab_train as block
import acl_table1_llama_train as llama
from acl_table1_verify import Tiny, check_method
from cezo_fl.gradient_estimators.random_gradient_estimator import RandomGradientEstimator


def check_upstream(trainer):
    tree = ast.parse(trainer.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'OurTrainer')
    methods = {'zo_perturb_parameters', 'zo_step', 'zo_update'}
    namespace = {'torch': torch, 'np': np}
    for method in cls.body:
        if getattr(method, 'name', None) in methods:
            exec(compile(ast.Module([method], type_ignores=[]), str(trainer), 'exec'), namespace)
    model = torch.nn.Sequential(torch.nn.Linear(7, 5, bias=False), torch.nn.Linear(5, 3, bias=False)).float()
    params = list(model.parameters())
    weights = lambda: torch.cat([p.detach().flatten() for p in params])
    before = weights()
    evaluations = []

    def loss(_model, _inputs):
        evaluations.append(weights())
        return evaluations[-1].square().sum()

    opt = type('AuditTrainer', (), {name: namespace[name] for name in methods})()
    opt.args = SimpleNamespace(zo_eps=.001, gradient_accumulation_steps=1, weight_decay=0)
    opt.zo_forward = loss
    opt._get_learning_rate = lambda: .01
    opt.lr_scheduler = SimpleNamespace(step=lambda: None)
    draws = []
    normal = torch.normal

    def traced_normal(*args, **kwargs):
        z = normal(*args, **kwargs)
        draws.append(z.clone().flatten())
        return z

    with patch.object(torch, 'normal', traced_normal):
        opt.zo_step(model, None)
        restored = weights()
        opt.zo_update(model)
    streams = [torch.cat(draws[i:i + len(params)]) for i in range(0, len(draws), len(params))]
    assert len(streams) == 4 and all(torch.equal(streams[0], z) for z in streams[1:])
    z = streams[0]
    eps = opt.args.zo_eps
    for observed, sign in zip(evaluations, (1, -1), strict=True):
        torch.testing.assert_close(observed, before + sign * eps * z, rtol=0, atol=1e-7)
    torch.testing.assert_close(restored, before, rtol=0, atol=1e-7)
    torch.testing.assert_close(weights(), restored - .01 * opt.projected_grad * z)
    seed = int(opt.zo_random_seed)
    flat = torch.randn(before.shape, generator=torch.Generator().manual_seed(seed))
    assert not torch.equal(flat, z)
    print('author stages=4 exact_direction=True', 'seed=', seed,
          'flat_matching_coordinates=', int((z == flat).sum()), '/', len(z),
          'restore_max_abs=', (restored - before).abs().max().item())


def check_block(seed):
    # Include the remainder rule and check exactly which full-vector draws would be used.
    n, d = 4, 51
    full = torch.randn(d, generator=torch.Generator().manual_seed(seed))
    joint = torch.empty_like(full)
    total = 0
    for i in range(n):
        coords = block.Coordinates('A', SimpleNamespace(d=d), i, n, 'cpu')
        sliced = coords.gather(full)
        def draw():
            gen = next(block.direction_stream('cpu', i, [seed]))
            return torch.empty_like(sliced).normal_(generator=gen)
        noise = draw()
        assert torch.equal(noise, draw())
        block_indices = coords.gather(torch.arange(d))
        joint[block_indices] = noise
        total += len(noise)
    assert total == d and not torch.equal(joint, full)
    print('block replay=True', 'dense_matching_coordinates=', int((joint == full).sum()), '/', d)


def check_ours(cfg):
    task = Tiny()
    row = llama.scheduled(cfg, 'ours', 2, 1)[0, 0]
    assert len(row) == 50
    est = RandomGradientEstimator(iter([torch.nn.Parameter(task.flat)]), device='cpu', torch_dtype=task.flat.dtype)
    enc, labels = task.batch('train', [1, 3, 4])
    initial = task.flat.clone()
    observed = []
    for reuse in (False, True):
        local = initial.clone()
        grad = torch.zeros_like(local)
        slopes = llama.local_step(task, local, grad, est, row, enc, labels, cfg, 'ours', reuse)
        server = initial.clone()
        first = torch.zeros_like(server)
        second = torch.zeros_like(server)
        llama.aggregate('ours', row.reshape(1, 1, -1), [[slopes]], cfg, server, est,
                        grad, local.clone(), first, second, noise_buffer=task.flat if reuse else None)
        observed.append((slopes, local, server, first, second))
    assert observed[0][0] == observed[1][0]
    assert all(torch.equal(x, y) for x, y in zip(observed[0][1:], observed[1][1:]))
    print('ours q=50 buffer reuse: slopes/local/server/m/v exact')


def inspect_records(root):
    for arm in ('ours', 'decomfl', 'fedkseed'):
        path = root / 'runs' / 'opt' / 'sst2' / arm / 'progress.sqlite'
        with sqlite3.connect(path.as_uri() + '?mode=ro', uri=True) as db:
            rows = [json.loads(row[0]) for row in db.execute(
                "SELECT value FROM records WHERE name LIKE 'c/1/%'")]
        a = np.asarray(rows, dtype=np.float64)
        assert a.shape == (20, 5, 50) and np.isfinite(a).all()
        print('OPT/SST2 r1', arm, 'zero=', np.count_nonzero(a == 0), '/', a.size,
              'median_abs_slope=', float(np.median(np.abs(a))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('trainer', type=Path)
    parser.add_argument('acl_root', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(17)
    np.random.seed(17)
    cfg = json.loads((args.acl_root / 'repro/acl_table1_50.json').read_text())
    with torch.inference_mode():
        check_upstream(args.trainer)
        check_block(17)
        check_ours(cfg)
        tiny_cfg = dict(cfg, rounds=3, eval_every=1, directions=3, local_steps=2, batch_size=2, lr=.01)
        for arm in cfg['methods']:
            check_method(tiny_cfg, arm)
    inspect_records(args.acl_root)
