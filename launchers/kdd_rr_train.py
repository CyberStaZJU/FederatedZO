"""Paired OpenLLaMA LoRA experiments following the fixed-lr KDD configurations."""
import argparse
import fcntl
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from peft import get_peft_model, LoraConfig, TaskType
from transformers import AutoTokenizer, AutoModelForCausalLM

RATES = {'dolly':1e-5, 'alpaca':1e-5, 'gsm8k':2.5e-5, 'code':2e-5}
ARMS = ('fedmezo', 'round_robin')


def region(offset, length, block, regular):
    if block is None:
        return [slice(None)]
    end = max(0, min(length, regular-offset))
    sections = [slice((block-offset)%3, end, 3)]
    if block == 2 and end < length:
        sections.append(slice(end, length))
    return sections


class Directions:
    def __init__(self, params, block):
        self.params = params
        regular = sum(p.numel() for p in params)//3*3
        self.sections = []
        offset = 0
        for p in params:
            self.sections.append(region(offset,p.numel(),block,regular))
            offset += p.numel()

    def change(self, seed, factor, slope=None):
        torch.manual_seed(int(seed))
        for p, sections in zip(self.params,self.sections):
            noise = torch.normal(0.,1.,size=p.shape,device=p.device,dtype=p.dtype).view(-1)
            flat = p.view(-1)
            for s in sections:
                if slope is None:
                    flat[s].add_(noise[s]*factor)
                else:
                    flat[s].sub_(factor*(slope*noise[s]))


def scheduled(seed, t, client, ids, block_method):
    rng = np.random.default_rng([seed,t,client,103])
    batch_ids = rng.choice(ids,30,replace=False)
    direction_rng = np.random.default_rng([seed,t,0 if block_method else client,71])
    return zip(batch_ids,direction_rng.integers(10**9,size=30))


def aggregate(target, params, direction, block, client, weight=1/3):
    for out, p, sections in zip(target,params,direction.sections):
        if block is None:
            if client==0:
                out.copy_(p*weight)
            else:
                out.add_(p*weight)
        else:
            for s in sections:
                out.view(-1)[s].copy_(p.view(-1)[s])


def atomic_save(path, data, binary=False):
    tmp=path.with_suffix('.pending')
    if binary:
        torch.save(data,tmp)
    else:
        tmp.write_text(json.dumps(data,indent=2))
    os.replace(tmp,path)


def build_model(root, seed):
    torch.manual_seed(seed)
    model_dir=root/'verified-model'
    tokenizer=AutoTokenizer.from_pretrained(model_dir,use_fast=False,local_files_only=True)
    added=tokenizer.add_special_tokens({'pad_token':'[PAD]'}) if tokenizer.pad_token is None else 0
    # Load FP32 directly on the allocated device to fit the Slurm host RAM limit.
    base=AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.float32, device_map={"": "cuda:0"}, local_files_only=True
    )
    if added:
        base.resize_token_embeddings(len(tokenizer),mean_resizing=False)
        for embedding in (base.get_input_embeddings(),base.get_output_embeddings()):
            w=embedding.weight.data
            w[-added:].copy_(w[:-added].mean(0))
    model=get_peft_model(base,LoraConfig(task_type=TaskType.CAUSAL_LM,r=128,lora_alpha=256,lora_dropout=.05))
    model.config.use_cache=False
    return model.half().cuda().eval(),tokenizer.pad_token_id


@torch.inference_mode()
def run(root, task, seed, target_round):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    model,pad_id=build_model(root,seed)
    params=[p for p in model.parameters() if p.requires_grad]
    data=torch.load(root/'data'/f'{task}-{seed}.pt',map_location='cpu',weights_only=True)
    assert data['masked_policy']=='upstream-skip'
    lr=RATES[task]
    dirs={b:Directions(params,b) for b in (None,0,1,2)}
    experiment=root/'runs'/task/f'seed-{seed}'
    experiment.mkdir(parents=True,exist_ok=True)
    lock=(experiment/'run.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    models={}
    start={}
    histories={}
    manifest=dict(task=task,seed=seed,learning_rate=lr,clients=3,batch_size=1,local_steps=30,
                  max_rounds=500,eval_every=10,mu=.001,lora_rank=128,lora_alpha=256,
                  trainable=sum(p.numel() for p in params),source_sha256=data['raw_sha256'],
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  versions={'torch':str(torch.__version__)},gpu=torch.cuda.get_device_name(),
                  heldout=len(data['holdout']),client_sizes=list(map(len,data['clients'])))
    # All comparison arms use a fixed split and the same sample order per client.
    def batch(idx):
        x=data['input_ids'][idx][None,:].cuda()
        y=data['labels'][idx][None,:].cuda()
        return dict(input_ids=x,labels=y,attention_mask=x.ne(pad_id))

    def loss(inputs):
        return model(**inputs).loss

    def evaluate():
        vals=[float(loss(batch(i))) for i in data['holdout']]
        if not all(map(math.isfinite,vals)):
            raise FloatingPointError('nonfinite evaluation loss')
        return sum(vals)/len(vals)

    for method in ARMS:
        folder=experiment/method
        folder.mkdir(exist_ok=True)
        path=folder/'checkpoint.pt'
        if path.exists():
            state=torch.load(path,map_location='cuda',weights_only=True)
            if state['manifest']!=manifest:
                raise ValueError('checkpoint configuration differs')
            models[method]=state['weights']
            start[method]=state['round']
            histories[method]=state['history']
        else:
            models[method]=[p.clone() for p in params]
            start[method]=0
            histories[method]={}
        atomic_save(folder/'manifest.json',manifest)
    initial=None
    for t in range(min(start.values())+1,target_round+1):
        for method in ARMS:
            if t<=start[method]:
                continue
            tick=time.monotonic()
            weights=models[method]
            combined=[torch.empty_like(p) for p in weights]
            history=histories[method]
            if not history:
                torch._foreach_copy_(params,weights)
                if initial is None:
                    initial=evaluate()
                history[0]=initial
                atomic_save(experiment/method/'metrics.json',history)
            schedules=[list(scheduled(seed,t,c,ids,method=='round_robin'))
                       for c,ids in enumerate(data['clients'])]
            counts=[sum(bool((data['labels'][i][1:]!=-100).any()) for i,_ in steps) for steps in schedules]
            for client,steps in enumerate(schedules):
                block=(client+t-1)%3 if method=='round_robin' else None
                direction=dirs[block]
                torch._foreach_copy_(params,weights)
                for idx,noise_seed in steps:
                    x=batch(int(idx))
                    direction.change(noise_seed,.001)
                    plus=loss(x)
                    direction.change(noise_seed,-.002)
                    minus=loss(x)
                    slope=((plus-minus)/.002).item()
                    direction.change(noise_seed,.001)
                    if not math.isfinite(slope):
                        if not (data['labels'][idx][1:]!=-100).any():
                            continue
                        raise FloatingPointError((task,method,t,client,idx))
                    direction.change(noise_seed,lr,slope)
                aggregate(combined,params,direction,block,client,counts[client]/sum(counts))
            models[method]=combined
            if t==1 or t%10==0 or t==target_round:
                torch._foreach_copy_(params,combined)
                history[t]=evaluate()
                folder=experiment/method
                atomic_save(folder/'checkpoint.pt',dict(weights=combined,round=t,history=history,manifest=manifest),True)
                atomic_save(folder/'metrics.json',history)
            print(json.dumps(dict(task=task,method=method,round=t,train_forwards=t*180,
                                  seconds=round(time.monotonic()-tick,3),heldout_loss=history.get(t))),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('task',choices=RATES)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--through-round',type=int,choices=range(1,501),default=500,metavar='1..500')
    args=parser.parse_args()
    run(args.root,args.task,args.seed,args.through_round)
