"""Single-direction baselines under the seed-0 FedMeZO GSM8K protocol."""
import argparse
import fcntl
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import torch

import kdd_rr_train as kdd
import zo_native_shared as native

SPLIT_SHA = "938499984c9dad7f591dd00a6a9c2bdffd7df84a630518eef7087499a6c511ce"
BETA_FILE = "zo_native_acl_annealed_0p9_0p99_betas_50.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def noise(params, seed):
    generator = torch.Generator(device=params[0].device).manual_seed(int(seed))
    for param in params:
        yield torch.randn(param.shape, generator=generator, device=param.device, dtype=param.dtype)


def inverse_norm(params, seed):
    norms = [torch.linalg.vector_norm(z, dtype=torch.float32) for z in noise(params, seed)]
    return 1.0 / torch.stack(norms).norm().item()


def probe(params, center, seed, factor):
    for dst, anchor, z in zip(params, center, noise(params, seed), strict=True):
        dst.copy_(anchor)
        dst.add_(z, alpha=factor)


@torch.inference_mode()
def run(root, method, through):
    folder = root / 'runs/gsm-native/seed-0' / method
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder / 'train.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    split = root / 'data/gsm8k-0.pt'
    if digest(split) != SPLIT_SHA:
        raise ValueError('data split changed')
    data = torch.load(split, map_location='cpu', weights_only=True)
    model, pad = kdd.build_model(root, 0)
    params = [p for p in model.parameters() if p.requires_grad]
    here = Path(__file__).resolve().parent
    betas = json.loads((here / BETA_FILE).read_text())
    cfg = dict(seed=0, lr=kdd.RATES['gsm8k'], mu=.001, directions=1, local_steps=30,
               seed_pool=4096, epsilon=1e-8)
    manifest = dict(method=method, task='gsm8k', split_sha=SPLIT_SHA, clients=3, batch_size=1,
                    model='open_llama_3b_v2', model_revision='bce5d60d3b0c68318862270ec4e794d83308d80a',
                    lora_rank=128, lora_alpha=256, lora_dropout=.05, dtype='float16',
                    server_dtype='float32', client_sizes=list(map(len, data['clients'])),
                    heldout=len(data['holdout']), trainable=sum(p.numel() for p in params),
                    server_rule='eq6_literal' if method=='ours' else None,
                    beta_series=betas+[betas[-1]]*(500-len(betas)) if method=='ours' else None,
                    early_stop_patience=0, maximum_rounds=500, eval_every=10,
                    sources={p.name:digest(p) for p in (Path(__file__), Path(kdd.__file__),
                             Path(native.__file__), here / BETA_FILE)}, **cfg)
    if len(data['clients']) != 3 or len(data['holdout']) != 75:
        raise ValueError('unexpected split')
    def loss(idx):
        x = data['input_ids'][idx][None].cuda()
        y = data['labels'][idx][None].cuda()
        return model(input_ids=x, labels=y, attention_mask=x.ne(pad)).loss.item()

    def evaluate(weights):
        torch._foreach_copy_(params, weights)
        result = math.fsum(loss(i) for i in data['holdout']) / len(data['holdout'])
        if not math.isfinite(result):
            raise FloatingPointError('nonfinite held-out loss')
        return result

    weights = [p.float() for p in params]
    checkpoint = folder / 'checkpoint.pt'
    first, second = [], []
    if method == 'ours':
        first, second = ([torch.zeros_like(w) for w in weights] for _ in range(2))
    start = 0
    coefficients = {}
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location='cuda', weights_only=True)
        if state['manifest'] != manifest:
            raise ValueError('checkpoint protocol changed')
        weights, first, second = state['weights'], state['first'], state['second']
        history, start, coefficients = state['history'], state['round'], state['coefficients']
        print('Resumed round', start, flush=True)
    else:
        history = {0:evaluate(weights)}
        kdd.atomic_save(folder/'best.pt',dict(round=0, weights=weights, heldout_loss=history[0]),True)
    kdd.atomic_save(folder/'manifest.json',manifest)
    kdd.atomic_save(folder/'metrics.json',history)
    print(json.dumps(dict(method=method, start=start, initial_loss=history[0],
                          gpu=torch.cuda.get_device_name(),torch=str(torch.__version__))),flush=True)
    for t in range(start+1, through+1):
        tick = time.monotonic()
        rows = native.scheduled(cfg, method, 3, t)
        factors = defaultdict(float)
        nonzero = 0
        queries = 0
        for client, ids in enumerate(data['clients']):
            torch._foreach_copy_(params,weights)
            samples = kdd.scheduled(0,t,client,ids,False)
            for (idx,_), (seed,) in zip(samples,rows[client],strict=True):
                seed = int(seed)
                unit = inverse_norm(params,seed) if method == 'ours' else 1.
                anchor = [p.clone() for p in params]
                if method == 'fedkseed':
                    probe(params,anchor,seed,-cfg['mu']*unit)
                negative = loss(idx)
                probe(params,anchor,seed,cfg['mu']*unit)
                positive = loss(idx)
                queries += 2
                slope = (positive-negative) / (cfg['mu'] * (2 if method=='fedkseed' else 1))
                if not math.isfinite(slope):
                    if bool((data['labels'][idx][1:] != -100).any()):
                        raise FloatingPointError((method,t,client,int(idx)))
                    slope = 0.
                nonzero += int(slope != 0.)
                probe(params,anchor,seed,-cfg['lr']*slope*unit)
                factors[seed] += slope*unit/3
        if queries != 180:
            raise RuntimeError('training budget changed')
        accumulator = [torch.zeros_like(w) for w in weights]
        for seed, factor in factors.items():
            if method == 'fedkseed':
                coefficients[seed] = coefficients.get(seed,0.) + factor
            for grad, z in zip(accumulator,noise(params,seed),strict=True):
                grad.add_(z,alpha=factor)
        if method == 'ours':
            b1, b2 = manifest['beta_series'][t-1]
            step_cfg = dict(cfg,beta1=b1,beta2=b2)
            for w,g,m,v in zip(weights,accumulator,first,second,strict=True):
                native.server_update(w,g,m,v,step_cfg,'eq6_literal',torch.empty_like(w))
        else:
            torch._foreach_add_(weights,accumulator,alpha=-cfg['lr'])
        if t == 1 or t%10 == 0 or t == through:
            previous_best = min(history.values())
            history[t] = evaluate(weights)
            if history[t] < previous_best:
                kdd.atomic_save(folder/'best.pt',dict(round=t,weights=weights,heldout_loss=history[t]),True)
            kdd.atomic_save(checkpoint,dict(round=t, weights=weights, first=first, second=second,
                            coefficients=coefficients, history=history, manifest=manifest),True)
            kdd.atomic_save(folder/'metrics.json',history)
        print(json.dumps(dict(method=method,round=t,training_forwards=queries,nonzero_slopes=nonzero,
                              heldout_loss=history.get(t),seconds=round(time.monotonic()-tick,2))),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('method',choices=['decomfl','fedkseed','ours'])
    parser.add_argument('through',type=int,choices=range(1,501),metavar='1..500')
    args = parser.parse_args()
    run(args.root,args.method,args.through)
