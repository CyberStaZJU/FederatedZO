"""Verify replay against the pinned FedMeZO functions and disjoint client assembly."""
import argparse
import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from kdd_rr_train import Directions, aggregate, scheduled


def verify(root,device):
    source=root/'upstream/federatedscope/llm/trainer/mezo_trainer.py'
    tree=ast.parse(source.read_text())
    functions=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in
               ('zo_perturb_parameters','zo_step')]
    trainer=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='MeZOTrainer')
    functions.append(next(x for x in trainer.body if getattr(x,'name',None)=='_hook_on_batch_backward'))
    ref={'torch':torch,'np':np}
    exec(compile(ast.Module(body=functions,type_ignores=[]),str(source),'exec'),ref)
    torch.manual_seed(0)
    base=torch.nn.Sequential(torch.nn.Linear(5,3),torch.nn.Linear(3,2)).to(device,dtype=torch.float16)
    params=list(base.parameters())
    old=[p.clone() for p in params]
    def value():
        return sum(p.float().square().sum() for p in params)
    ref['zo_forward']=lambda ctx:(None,value())
    ctx=SimpleNamespace(model=base,skip_this_batch=False,scheduler=None,lr_strategy=1e-5,
                        cfg=SimpleNamespace(train=SimpleNamespace(optimizer=SimpleNamespace(weight_decay=0.))))
    with torch.no_grad():
        ref['zo_step'](ctx)
        ref['_hook_on_batch_backward'](None,ctx)
        reference=[p.clone() for p in params]
        torch._foreach_copy_(params,old)
        d=Directions(params,None)
        seed=ctx.zo_random_seed
        d.change(seed,.001)
        plus=value()
        d.change(seed,-.002)
        slope=((plus-value())/.002).item()
        d.change(seed,.001)
        d.change(seed,1e-5,slope)
        assert slope==ctx.projected_grad and all(torch.equal(x,y) for x,y in zip(params,reference))
        assembled=[torch.full_like(p,float('nan')) for p in params]
        for block in range(3):
            torch._foreach_copy_(params,old)
            direction=Directions(params,block)
            direction.change(seed,.001)
            aggregate(assembled,params,direction,block,block)
            for param,source,slices in zip(params,old,direction.sections):
                unaffected=torch.ones(param.numel(),dtype=torch.bool,device=device)
                for s in slices:unaffected[s]=False
                assert torch.equal(param.view(-1)[unaffected],source.view(-1)[unaffected])
        torch._foreach_copy_(params,old)
        d.change(seed,.001)
        assert all(torch.equal(x,y) for x,y in zip(params,assembled))
        for t in (1,2,3):
            assert sorted((c+t-1)%3 for c in range(3))==[0,1,2]
            for c in range(3):
                a,_=zip(*scheduled(0,t,c,range(100),False))
                b,_=zip(*scheduled(0,t,c,range(100),True))
                assert a==b
    print('PASS',device,'pinned upstream update bitwise equal; disjoint masks, seed replay, aggregation and paired examples verified')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--device',default='cuda')
    args=parser.parse_args()
    verify(args.root,args.device)
