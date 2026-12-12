"""Full-participation paper protocols on the ACL task adapter."""
import argparse
import fcntl
import hashlib
import json
import math
import os
import subprocess
import time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from acl_table1_tasks import ROWS, Task, client_partition
from zo_native_shared import (CENTRAL_METHODS, FEDAVG_ZO_METHODS, FEDKSEED_METHODS,
                              SeedImportance, database, read, save, scheduled, server_update)

FP32_CONFIG = Path(__file__).with_name('zo_native_fp32.json')


def participants(cfg, number):
    rng = np.random.default_rng([cfg['seed'], number, cfg.get('client_sampling_rng', 7341)])
    return sorted(rng.choice(cfg['clients'], size=cfg['active'], replace=False).tolist())


class Directions:
    """Each global tile has its own Philox counter range, independent of client or mask."""
    def __init__(self, size, dtype, width=262144):
        if size <= 0 or width <= 0:
            raise ValueError('size and tile width must be positive')
        self.size, self.dtype, self.width = size, dtype, width
        self.numpy_dtype = {torch.float32: np.float32, torch.float64: np.float64}[dtype]

    def tiles(self):
        for start in range(0, self.size, self.width):
            yield slice(start, min(start + self.width, self.size))

    def noise(self, seed, tile):
        counter = (tile.start // self.width) << 64
        rng = np.random.Generator(np.random.Philox(key=int(seed), counter=counter))
        return torch.from_numpy(rng.standard_normal(tile.stop - tile.start, self.numpy_dtype))

    @lru_cache(maxsize=8192)
    def norm(self, seed):
        squared = (self.noise(seed, tile).double().square().sum().item() for tile in self.tiles())
        return math.sqrt(math.fsum(squared))

    def slices(self, tile, block, n):
        if block is None:
            yield slice(None)
            return
        stop = self.size // n * n
        first = (block - tile.start) % n
        end = min(tile.stop, stop) - tile.start
        if first < end:
            yield slice(first, end, n)
        if block == n - 1 and tile.stop > stop:
            yield slice(max(0, stop - tile.start), None)

    def combine(self, tile, terms):
        total = torch.zeros(tile.stop - tile.start, dtype=self.dtype)
        for seed, factor in terms:
            total.add_(self.noise(seed, tile), alpha=factor)
        return total

    def snapshot(self, weights, block, n):
        return [weights[tile][section].detach().to('cpu', copy=True)
                for tile in self.tiles() for section in self.slices(tile, block, n)]

    def apply(self, weights, terms, block=None, n=1, anchor=None):
        """Set selected weights to anchor + update, or add directly if anchor is absent."""
        saved = iter(anchor) if anchor is not None else None
        for tile in self.tiles():
            delta = self.combine(tile, terms)
            for section in self.slices(tile, block, n):
                dst = weights[tile][section]
                if saved is not None:
                    dst.copy_(next(saved))
                dst.add_(delta[section].to(dst.device))


def local_step(weights, direction, seeds, loss, cfg, method, block, n):
    # Seed replay permits in-place restoration up to arithmetic rounding.
    # The snapshot mode is an exact-center numerical control.
    anchor = (direction.snapshot(weights, block, n)
              if cfg['probe_restore'] == 'host-snapshot' else None)
    central = method in CENTRAL_METHODS
    ref = None if central else loss()
    correction = weights.numel() if method == 'fedzo' else 1
    scalars = []
    terms = []
    for seed in seeds:
        scale = 1 / direction.norm(int(seed)) if method in ('ours', 'fedzo') else 1.
        direction.apply(weights, [(seed, cfg['mu'] * scale)], block, n, anchor)
        plus = loss()
        if central:
            multiplier = -2 if anchor is None else -1
            direction.apply(weights, [(seed, multiplier * cfg['mu'] * scale)], block, n, anchor)
            minus = loss()
        else:
            minus = ref
        if anchor is None:
            restore = cfg['mu'] * scale * (1 if central else -1)
            direction.apply(weights, [(seed, restore)], block, n)
        slope = (plus - minus) / ((2 if central else 1) * cfg['mu'])
        if not math.isfinite(slope):
            raise FloatingPointError(f'nonfinite slope for seed {seed}')
        scalars.append(slope)
        terms.append((seed, -cfg['lr'] * slope * scale * correction / len(seeds)))
    direction.apply(weights, terms, block, n, anchor)
    return scalars


class Protocol:
    def __init__(self, method, weights, parts, cfg, width):
        self.method, self.cfg = method, cfg
        self.set_parts(parts)
        if cfg.get('direction_backend') == 'cuda-philox':
            from zo_cuda_directions import CudaDirections
            self.direction = CudaDirections(weights.numel(), weights.dtype, weights.device)
        else:
            self.direction = Directions(weights.numel(), weights.dtype, width)
        self.base = weights.detach().to('cpu', copy=True)
        self.aggregation_buffer = (weights if method == 'A' and weights.is_cuda
                                   and cfg.get('direction_backend') == 'cuda-philox' else None)
        self.previous = []  # DeComFL's last broadcast of mean scalar rows and shared seeds.
        if method in FEDKSEED_METHODS:
            self.pool = np.random.default_rng([cfg['seed'], 4096]).choice(
                10**11, cfg['seed_pool'], replace=False)
            self.coefficients = dict.fromkeys(map(int, self.pool), 0.)
            self.importance = (
                SeedImportance(self.pool, cfg['bias_loss_clip'], cfg['grad_initial'])
                if method == 'fedkseed-pro' else None
            )
        if method == 'ours':
            moment_device = weights.device if cfg.get('cuda_moments') else self.base.device
            self.first = torch.zeros_like(self.base, device=moment_device)
            self.second = torch.zeros_like(self.base, device=moment_device)

    def set_parts(self, parts):
        self.n = len(parts)
        if self.n != self.cfg['active']:
            raise RuntimeError(f'expected {self.cfg["active"]} active clients, got {self.n}')
        self.fractions = np.full(self.n, 1.0 / self.n, dtype=float)

    def schedule(self, t):
        if self.method in FEDKSEED_METHODS:
            rng = np.random.default_rng([self.cfg['seed'], t, 161])
            probabilities = self.importance.probabilities() if self.importance else None
            if probabilities is not None and np.all(probabilities == probabilities[0]):
                probabilities = None
            return rng.choice(self.pool, size=(self.n, self.cfg['local_steps'], 1), p=probabilities)
        if self.method in FEDAVG_ZO_METHODS:
            rng = np.random.default_rng([self.cfg['seed'], t, 161])
            return rng.integers(0, 10**9, size=(self.n, self.cfg['local_steps'], self.cfg['directions']))
        family = 'ours' if self.method == 'ours' else 'decomfl'
        return scheduled(self.cfg, family, self.n, t)

    def load_client(self, weights):
        weights.copy_(self.base)
        if self.method == 'decomfl':
            for terms in self.previous:
                self.direction.apply(weights, terms)
        elif self.method in FEDKSEED_METHODS:
            terms = [(s, -self.cfg['lr'] * a) for s, a in self.coefficients.items() if a]
            if terms:
                self.direction.apply(weights, terms)

    def block(self, client, t):
        return (client + t) % self.n if self.method == 'A' else None

    def aggregate(self, t, shared_rows, uploads):
        lr = self.cfg['lr']
        values = [packet['slopes'] for packet in uploads]
        if self.method != 'decomfl':
            seeds = [packet['seeds'] for packet in uploads]
        if self.method in FEDKSEED_METHODS:
            for fraction, rows, scalars in zip(self.fractions, seeds, values, strict=True):
                for (seed,), (slope,) in zip(rows, scalars, strict=True):
                    seed = int(seed)
                    self.coefficients[seed] += fraction * slope
                    if self.importance:
                        self.importance.observe(seed, slope)
        elif self.method == 'decomfl':
            # All participating clients retain the same pre-local anchor. Deduplicate
            # that host cache here; each load_client still replays the scalar broadcast.
            for terms in self.previous:
                self.direction.apply(self.base, terms)
            means = np.mean(values, axis=0)
            self.previous = [[(s, -lr * g / len(row)) for s, g in zip(row, avg, strict=True)]
                             for row, avg in zip(shared_rows, means, strict=True)]
        elif self.method == 'A':
            # All client packets are committed. Reuse the client model until its next load.
            target = self.base
            if self.aggregation_buffer is not None:
                target = self.aggregation_buffer
                target.copy_(self.base)
            for i, (rows, scalars) in enumerate(zip(seeds, values, strict=True)):
                for row, slopes in zip(rows, scalars, strict=True):
                    terms = [(s, -lr * g / len(row)) for s, g in zip(row, slopes, strict=True)]
                    self.direction.apply(target, terms, self.block(i, t), self.n)
            if self.aggregation_buffer is not None:
                self.base.copy_(target)
        elif self.method in FEDAVG_ZO_METHODS:
            # Equal local examples per client also make KDD's sample weights uniform.
            # Reconstruct the mean of the model deltas from the deterministic directions.
            coeff = defaultdict(float)
            for packet in uploads:
                for k, (row, slopes) in enumerate(zip(packet['seeds'], packet['slopes'], strict=True)):
                    for j, (seed, slope) in enumerate(zip(row, slopes, strict=True)):
                        gain = (self.base.numel() * packet['inverse_norms'][k][j]
                                if self.method == 'fedzo' else 1.)
                        coeff[seed] += -lr * slope * gain / (self.n * len(row))
            self.direction.apply(self.base, list(coeff.items()))
        else:
            coeff = defaultdict(float)
            for rows, scalars in zip(seeds, values, strict=True):
                for row, slopes in zip(rows, scalars, strict=True):
                    for seed, slope in zip(row, slopes, strict=True):
                        coeff[int(seed)] += slope / (self.n * len(row) * self.direction.norm(int(seed)))
            beta1, beta2 = self.cfg['beta_series'][t - 1]
            step_cfg = dict(self.cfg, beta1=beta1, beta2=beta2)
            for tile in self.direction.tiles():
                grad = self.direction.combine(tile, coeff.items())
                first = self.first[tile].to(grad.device)
                second = self.second[tile].to(grad.device)
                server_update(self.base[tile], grad, first, second, step_cfg,
                              self.cfg['server_rule'], torch.empty_like(grad))
                if self.first.is_cuda:
                    self.first[tile].copy_(first)
                    self.second[tile].copy_(second)


@torch.inference_mode()
def train(task, parts, cfg, method, db, width=262144, through_round=None, snapshot=None, write_snapshot=True):
    state = Protocol(method, task.flat, [parts[i] for i in participants(cfg, 1)], cfg, width)
    last_round = cfg['rounds'] if through_round is None else through_round
    sample_count = min(cfg.get('server_update_samples', 0), state.base.numel())
    if sample_count:
        rng = np.random.default_rng([cfg['seed'], 917])
        indices = torch.from_numpy(rng.choice(state.base.numel(), sample_count, replace=False))
        initial = state.base[indices].double()
    if read(db, 'e/0') is None:
        save(db, 'e/0', task.evaluate(cfg['eval_batch_size']))
    first_round = 1
    if snapshot is not None and snapshot.exists():
        saved = torch.load(snapshot, map_location='cpu', mmap=True, weights_only=True)
        saved_round, weights = saved['round'], saved['weights']
        if (not 1 <= saved_round <= cfg['rounds'] or weights.shape != state.base.shape
                or weights.dtype != state.base.dtype or read(db, f'c/{saved_round}/{state.n - 1}') is None
                or read(db, f'e/{saved_round}') is None):
            raise RuntimeError(f'round snapshot does not match the packet checkpoint: {snapshot}')
        state.base.copy_(weights)
        del saved, weights
        first_round = saved_round + 1
        print(f'{method} loaded server weights from round {saved_round}', flush=True)
    for t in range(first_round, last_round + 1):
        round_started = time.monotonic()
        client_ids = participants(cfg, t)
        active_parts = [parts[i] for i in client_ids]
        state.set_parts(active_parts)
        seeds = state.schedule(t)
        uploads = []
        for i, rows in enumerate(seeds):
            key = f'c/{t}/{i}'
            packet = read(db, key)
            if packet is None:
                state.load_client(task.flat)
                rng = np.random.default_rng([cfg['seed'], t, i, 529])
                packet = {'slopes': [], 'client_id': int(client_ids[i])}
                packet['seeds'] = rows.tolist()
                packet['batch_indices'] = []
                for row in rows:
                    ids = rng.choice(active_parts[i], cfg['batch_size'], replace=False)
                    packet['batch_indices'].append(ids.tolist())
                    x, y = task.batch('train', ids)
                    def loss():
                        return F.cross_entropy(task.scores(x), y).item()
                    packet['slopes'].append(local_step(task.flat, state.direction, row, loss, cfg, method,
                                                       state.block(i, t), state.n))
                if method == 'fedzo':
                    packet['inverse_norms'] = [[1 / state.direction.norm(int(s)) for s in row]
                                               for row in rows]
                save(db, key, packet)
            uploads.append(packet)
        record_update = sample_count and read(db, f'u/{t}') is None
        if record_update:
            before = state.base[indices].double()
        state.aggregate(t, seeds[0] if method == 'decomfl' else None, uploads)
        if record_update:
            after = state.base[indices].double()
            step = (after-before).abs()
            if not torch.isfinite(step).all():
                raise FloatingPointError(f'nonfinite sampled weight after round {t}')
            save(db, f'u/{t}', dict(
                coordinates=sample_count,
                changed=int(torch.count_nonzero(step)),
                median_abs_step=step.median().item(),
                max_abs_step=step.max().item(),
                median_abs_from_initial=(after-initial).abs().median().item(),
                median_v_over_epsilon=state.second[indices].double().median().item()/cfg['epsilon'],
            ))
        eval_forwards = 0
        validation = None
        if t == 1 or t % cfg['eval_every'] == 0 or t == cfg['rounds']:
            state.load_client(task.flat)
            if read(db, f'e/{t}') is None:
                metrics = task.evaluate(cfg['eval_batch_size'])
                if 'loss' in metrics and not math.isfinite(metrics['loss']):
                    raise FloatingPointError(f'nonfinite validation loss after round {t}')
                save(db, f'e/{t}', metrics)
            validation = read(db, f'e/{t}')
            eval_forwards = math.ceil(validation['total'] / cfg['eval_batch_size'])
            if snapshot is not None and write_snapshot:
                pending = snapshot.with_suffix('.tmp')
                with pending.open('wb') as handle:
                    torch.save({'round': t, 'weights': state.base}, handle)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(pending, snapshot)
        save(db, f'r/{t:04d}', dict(
            round=t,
            train_forwards=state.n * cfg['local_steps'] * 2,
            eval_forwards=eval_forwards,
            validation=validation,
            seconds=time.monotonic() - round_started,
        ))
        if method in FEDAVG_ZO_METHODS:
            step_queries = 2 if method == 'fedmezo' else cfg['directions'] + 1
            queries = state.n * cfg['local_steps'] * step_queries
            peak = torch.cuda.max_memory_allocated(task.flat.device) if task.flat.is_cuda else None
            print(f'{method} completed round {t}, training_forwards={queries}, gpu_peak_bytes={peak}', flush=True)
        else:
            print(f'{method} completed round {t}', flush=True)
    return state


def main():
    p = argparse.ArgumentParser()
    p.add_argument('data_root', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('model', choices=['opt', 'llama'])
    p.add_argument('task', choices=ROWS)
    p.add_argument('method', choices=['ours', 'decomfl', *FEDKSEED_METHODS, *FEDAVG_ZO_METHODS, 'A'])
    p.add_argument('--lr', type=float, required=True)
    p.add_argument('--local-steps', type=int, help='number of sequential local optimizer steps')
    p.add_argument('--rounds', type=int)
    p.add_argument('--through-round', type=int, help='stop at this round without changing the run identity')
    p.add_argument('--scalar-checkpoint', action='store_true',
                   help='use the replayable SQLite checkpoint without writing a dense FedZO snapshot')
    p.add_argument('--measure-server-updates', action='store_true',
                   help='record actual FP32 updates at 1,024 sampled ACL server coordinates')
    p.add_argument('--batch-size', type=int)
    p.add_argument('--mu', type=float)
    p.add_argument('--config', type=Path, default=FP32_CONFIG)
    p.add_argument('--model-folder', type=Path)
    p.add_argument('--upstream-dir', type=Path)
    p.add_argument('--probe-restore', choices=['in-place', 'host-snapshot'], default='in-place')
    p.add_argument('--betas', type=Path, help='JSON array of [history_beta1, history_beta2] per round')
    p.add_argument('--server-rule', choices=['eq5_replay', 'eq6_literal'], default='eq5_replay',
                   help='ACL Ours reconstruction (default: eq5_replay, slopes already divided by mu)')
    args = p.parse_args()
    root = args.data_root.resolve()
    cfg = json.loads(args.config.read_text())
    if cfg.get('cuda_moments') and args.method != 'ours':
        p.error('CUDA server moment storage requires ACL Ours')
    if cfg.get('weight_dtype') != 'fp32' or cfg.get('direction_backend') != 'cuda-philox':
        p.error('training requires FP32 weights and the CUDA Philox direction backend')
    cfg['lr'] = args.lr
    cfg['probe_restore'] = args.probe_restore
    if args.model_folder is not None:
        cfg['model_folder'] = str(args.model_folder.resolve())
    if not math.isfinite(args.lr) or args.lr <= 0:
        p.error('lr must be finite and positive')
    for key in ('rounds', 'local_steps', 'batch_size', 'mu'):
        value = getattr(args, key)
        if value is not None:
            if value <= 0 or not math.isfinite(value):
                p.error(f'{key} must be finite and positive')
            cfg[key] = value
    if args.method == 'A' and cfg['directions'] != 1:
        p.error('single-sided A requires one direction per local step')
    if args.method in FEDKSEED_METHODS:
        cfg['directions'] = 1
        if type(cfg['seed_pool']) is not int or not 1 <= cfg['seed_pool'] <= 10**11:
            p.error('seed_pool must be an integer in [1, 10**11]')
    if args.method == 'fedmezo':
        cfg['directions'] = 1
    if args.method == 'fedkseed-pro':
        clip = cfg.setdefault('bias_loss_clip', 1000.0)
        initial = cfg.setdefault('grad_initial', 0.0)
        if not math.isfinite(clip) or clip <= 0 or not math.isfinite(initial):
            p.error('FedKSeed-Pro requires positive finite bias_loss_clip and finite grad_initial')
    through_round = cfg['rounds'] if args.through_round is None else args.through_round
    if not 1 <= through_round <= cfg['rounds']:
        p.error('--through-round must be between 1 and the configured round count')
    if args.measure_server_updates:
        if args.method != 'ours':
            p.error('--measure-server-updates requires ACL Ours')
        cfg['server_update_samples'] = 1024
    if args.method == 'ours':
        if args.betas is None:
            p.error('supply explicit per-round betas for ACL Ours')
        series = json.loads(args.betas.read_text())
        if len(series) != cfg['rounds'] or any(len(row) != 2 or not all(0 <= v < 1 for v in row) for row in series):
            p.error('expected one pair of history weights in [0,1) for each round')
        cfg.update(beta_series=series, server_rule=args.server_rule)
    if torch.cuda.device_count() != 1:
        p.error('select one CUDA device for the task adapter')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    upstream_dir = args.upstream_dir or root.parent / 'repos/DeComFL'
    upstream = subprocess.check_output(['git', '-C', str(upstream_dir), 'rev-parse', 'HEAD'], text=True).strip()
    if upstream != cfg['upstream']:
        raise RuntimeError('DeComFL revision differs from the pinned revision')
    task = Task(root, args.task, args.model, cfg)
    parts = client_partition(task.data['train']['label'], cfg['models'][args.model], cfg['alpha'], cfg['seed'])
    folder = args.output / 'zo_native' / args.model / args.task / args.method
    if args.method == 'ours' and args.server_rule == 'eq5_replay':
        folder /= args.server_rule
    folder /= str(args.lr)
    folder.mkdir(parents=True, exist_ok=True)
    import acl_table1_tasks, triton, zo_cuda_directions, zo_native_shared
    sources = [Path(module.__file__) for module in
               (acl_table1_tasks, zo_cuda_directions, zo_native_shared)]
    sources.append(Path(__file__))
    cfg['triton'] = triton.__version__
    identity = dict(config=cfg, task=args.task, model=args.model, method=args.method, torch=str(torch.__version__),
                    numpy=np.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                    sm=torch.cuda.get_device_properties(0).multi_processor_count,
                    code={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                    size=task.flat.numel(), width=262144)
    with (folder/'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = database(folder/'progress.sqlite')
        manifest = read(db, 'manifest')
        if manifest is None:
            save(db, 'manifest', identity)
        elif manifest != identity:
            raise RuntimeError('checkpoint identity mismatch')
        if read(db, 'result') is None:
            snapshot = folder / 'server.pt' if args.method == 'fedzo' else None
            train(task, parts, cfg, args.method, db, through_round=through_round, snapshot=snapshot,
                  write_snapshot=not args.scalar_checkpoint)
            if through_round == cfg['rounds']:
                metrics = {t: read(db, f'e/{t}') for t in range(1, cfg['rounds'] + 1)}
                best = max((t for t in metrics if metrics[t]), key=lambda t: metrics[t]['correct'])
                save(db, 'result', dict(final=metrics[cfg['rounds']], best=metrics[best], best_round=best))


if __name__ == '__main__':
    main()
