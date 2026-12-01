"""Measure one real native-protocol client in its own process, excluding server state."""
import argparse
import json
import math
import os
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from acl_table1_tasks import Task, client_partition
from zo_cuda_directions import CudaDirections
from zo_native import FP32_CONFIG, Protocol, local_step
from zo_native_shared import FEDKSEED_METHODS, scheduled


def reference(seed, ix):
    mask = (1 << 32) - 1
    a, b, c, d = ix & mask, ix >> 32, 0, 0
    k, h = seed & mask, seed >> 32
    for _ in range(10):
        p, q = 0xD2511F53*a, 0xCD9E8D57*c
        a, b, c, d = (q >> 32) ^ b ^ k, q & mask, (p >> 32) ^ d ^ h, p & mask
        k, h = (k + 0x9E3779B9) & mask, (h + 0xBB67AE85) & mask
    def uniform(i):
        return (i if i < 1 << 31 else mask-i) * 4.6566127342e-10
    return math.sqrt(-2*math.log(max(1e-7, uniform(a)))) * math.cos(2*math.pi*uniform(b))


def check_kernel():
    size, n, seed = 11371, 10, (1 << 35) + 17
    z = CudaDirections(size, torch.float32, torch.device('cuda'), width=777)
    full = torch.zeros(size, device='cuda')
    z.apply(full, [(seed, 1.)])
    joined = torch.zeros_like(full)
    for b in reversed(range(n)):
        z.apply(joined, [(seed, 1.)], b, n)
    assert torch.equal(full, joined)
    sample = [0, 13, 19, 777, size-1]
    torch.testing.assert_close(full[sample].cpu(), torch.tensor([reference(seed,i) for i in sample]),
                               rtol=3e-6, atol=3e-6)
    for start in [(1 << 31) + 13, (1 << 32) + 13]:
        high = z.combine(slice(start,start+11), [(seed,1.)])
        torch.testing.assert_close(high, torch.tensor([reference(seed,i) for i in range(start,start+11)]),
                                   rtol=3e-6, atol=3e-6)
    assert abs(z.norm(seed) / full.double().norm().item() - 1.) < 1e-6
    host = torch.zeros(size)
    z.apply(host, [(seed, 1.)])
    assert torch.equal(host, full.cpu())
    # Test production local update and CPU-server reconstruction from scalars.
    parts = [[0,1], [2,3,4], [5,6,7,8]]
    cfg = dict(seed=20261130, rounds=2, local_steps=2, directions=4, mu=.01, lr=.001,
               seed_pool=3, epsilon=1e-8, beta_series=[[.1,.2],[.3,.4]],
               bias_loss_clip=1000.0, grad_initial=0.0,
               server_rule='eq5_replay', probe_restore='in-place', direction_backend='cuda-philox')
    for arm in ('A', *FEDKSEED_METHODS, 'decomfl', 'ours'):
        weights = torch.linspace(-.2,.2,53,device='cuda')
        base = weights.cpu()
        arm_cfg = dict(cfg, directions=1) if arm == 'A' else cfg
        state = Protocol(arm, weights, parts, arm_cfg, width=16)
        m, v = torch.zeros_like(base), torch.zeros_like(base)
        for t in range(1,3):
            sched = state.schedule(t)
            uploads, grads = [], []
            for i, rows in enumerate(sched):
                state.load_client(weights)
                torch.testing.assert_close(weights.cpu(), base, atol=2e-6, rtol=1e-5)
                packet = {'slopes': []}
                if arm != 'decomfl':
                    packet['seeds'] = rows.tolist()
                w = base.double().clone()
                for row in rows:
                    loss = lambda: (weights.double()-i*.1).square().sum().item()/2
                    actual = local_step(weights,state.direction,row,loss,arm_cfg,arm,state.block(i,t),3)
                    zz = torch.tensor([[reference(int(s),j) for j in range(len(w))] for s in row],dtype=w.dtype)
                    if arm=='ours':
                        zz /= zz.norm(dim=1,keepdim=True)
                    if arm=='A':
                        ids=torch.arange(len(w))
                        zz[:,torch.where(ids<51,ids%3,2)!=(i+t)%3]=0
                    slopes=zz@(w-i*.1)
                    if arm not in FEDKSEED_METHODS:
                        slopes+=cfg['mu']/2*zz.square().sum(1)
                    torch.testing.assert_close(torch.tensor(actual,dtype=w.dtype), slopes, rtol=1e-4,atol=2e-5)
                    g=(slopes@zz)/len(row)
                    grads.append(g.float())
                    w-=cfg['lr']*g
                    packet['slopes'].append(actual)
                uploads.append(packet)
            state.aggregate(t,sched[0] if arm=='decomfl' else None,uploads)
            gs=torch.stack(grads).view(3,2,-1).sum(1)
            if arm=='ours':
                g=gs.mean(0)
                b1,b2=cfg['beta_series'][t-1]
                m=b1*m+(1-b1)*g
                v=b2*v+(1-b2)*g.square()
                base=base-cfg['lr']*m/(v+cfg['epsilon']).sqrt()
            elif arm=='A':
                base-=cfg['lr']*gs.sum(0)
            elif arm in FEDKSEED_METHODS:
                base-=cfg['lr']*(gs*torch.tensor([2/9,3/9,4/9])[:,None]).sum(0)
            else:
                base-=cfg['lr']*gs.mean(0)
            state.load_client(weights)
            torch.testing.assert_close(weights.cpu(), base, atol=2e-6, rtol=1e-5)
        print(arm, 'independent CUDA dense formula and scalar server replay passed',flush=True)
    print('Gaussian coordinate, >32-bit offset, norm, stride and CPU-server checks passed',flush=True)


def sample_process(peak, stop):
    pid = os.getpid()
    while not stop.is_set():
        result = subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_memory',
                                 '--format=csv,noheader,nounits'], capture_output=True, text=True)
        for line in result.stdout.splitlines():
            fields = [v.strip() for v in line.split(',')]
            if len(fields)==2 and fields[0]==str(pid) and fields[1].isdigit():
                peak[0] = max(peak[0], int(fields[1]))
        stop.wait(.5)


@torch.inference_mode()
def measure(args):
    cfg=json.loads(args.config.read_text())
    cfg.update(model_folder=str(args.weights),weight_dtype=args.dtype,probe_restore='in-place')
    method=args.method
    if method == 'A' and cfg['directions'] != 1:
        raise ValueError('single-sided A requires one direction per local step')
    task=Task(args.root,'sst2',args.model,cfg)
    n=cfg['models'][args.model]
    parts=client_partition(task.data['train']['label'],n,cfg['alpha'],cfg['seed'])
    replay=None
    if method == 'fedkseed-pro':
        replay=Protocol(method, task.flat, parts, cfg, width=262144)
        # Populate all K scalar replay slots to stress the production memory path.
        uploads=[dict(seeds=s[:,None].tolist(),
                      slopes=(np.arange(len(s), dtype=float)[:,None]+1).tolist())
                 for s in np.array_split(replay.pool,n)]
        replay.aggregate(1, None, uploads)
        seeds=replay.schedule(2)[0]
    else:
        seeds=scheduled(dict(cfg,directions=1) if method=='fedkseed' else cfg,
                        'decomfl' if method in ('A','inference') else method,n,1)[0]
    rng=np.random.default_rng([cfg['seed'],1,0,529])
    direction=CudaDirections(task.flat.numel(),task.flat.dtype,task.flat.device)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    allocated=torch.cuda.memory_allocated()
    peak,stop=[0],threading.Event()
    monitor=threading.Thread(target=sample_process,args=(peak,stop),daemon=True)
    monitor.start()
    result=[]
    try:
        if replay is not None:
            replay.load_client(task.flat)
            torch.cuda.synchronize()
        for row in seeds:
            ids=rng.choice(parts[0],cfg['batch_size'],replace=False)
            x,y=task.batch('train',ids)
            calls=0
            def loss():
                nonlocal calls
                calls+=1
                return F.cross_entropy(task.scores(x),y).item()
            started=time.monotonic()
            if method=='inference':
                baseline=loss()
                assert math.isfinite(baseline)
                slopes=[]
            else:
                slopes=local_step(task.flat,direction,row,loss,cfg,method,1 if method=='A' else None,n)
            torch.cuda.synchronize()
            expected = 2 if method in FEDKSEED_METHODS else 1 + len(slopes)
            assert calls == expected
            result.append(dict(rows=ids.tolist(),length=x['input_ids'].shape[1],queries=calls,
                               zero=sum(s==0 for s in slopes),directions=len(slopes),
                               mean_abs_slope=float(np.abs(slopes).mean()) if slopes else None,
                               seconds=time.monotonic()-started))
            print(method,args.dtype,'step',len(result),result[-1],flush=True)
    finally:
        stop.set()
        monitor.join()
    import triton, transformers
    record=dict(model={'opt':'OPT-1.3B','llama':'LLaMA-3.2-3B'}[args.model],
                task='sst2',gpu=torch.cuda.get_device_name(),params=task.flat.numel(),
                dtype=args.dtype,seed=cfg['seed'],batch_size=cfg['batch_size'],max_tokens=cfg['max_tokens'],
                lr=cfg['lr'],mu=cfg['mu'],local_steps=cfg['local_steps'],clients=n,client_index=0,round=1,
                model_revision=cfg[f'{args.model}_revision'],torch=str(torch.__version__),triton=triton.__version__,
                transformers=transformers.__version__,backend='cuda-philox',cuda=torch.version.cuda,
                method=method,steps=result,before=allocated,replay_seeds=cfg['seed_pool'] if replay else 0,
                peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved(),sampled_process_mib=peak[0] or None)
    assert record['params']=={'opt':1315758080,'llama':3212749824}[args.model]
    with args.output.open('x') as f:
        json.dump(record,f,indent=2)
    print(method,args.dtype,'peak allocated GiB',record['peak_allocated']/2**30,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    p.add_argument('--root',type=Path)
    p.add_argument('--config',type=Path,default=FP32_CONFIG)
    p.add_argument('--weights',type=Path)
    p.add_argument('--model',choices=['opt','llama'],default='llama')
    p.add_argument('--method',choices=['A','ours','decomfl',*FEDKSEED_METHODS,'inference'])
    p.add_argument('--dtype',choices=['bf16','fp32'])
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if torch.cuda.device_count()!=1:
        raise RuntimeError('select one free CUDA device')
    if args.check:
        check_kernel()
    else:
        measure(args)
