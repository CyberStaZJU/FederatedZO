"""Prepare paired client splits and masked token sequences from the pinned FedMeZO data."""
import argparse
import hashlib
import importlib.util
import json
import random
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer


SOURCE = {
    'dolly': ('dolly.jsonl', '4b4981dc65a58e530ec86c0074ea2bd4e465615c0e80cec5218853e6ac512a9a'),
    'gsm8k': ('gsm8k.jsonl', '17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465'),
    'alpaca': ('alpaca.json', '2eddafc6b977608d778aaab8dfc7e50e547b3af9826dfb9e909d9fc362e4a419'),
    'code': ('code.json', 'bcc6be09c5366dbb5d0d943318de7e86bd224ea0eca3a0bcb6efbfb6d714013f'),
}


def module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def prepare(root, task, seed):
    filename, digest = SOURCE[task]
    raw = (root/'data'/filename).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == digest
    rows = json.loads(raw) if filename.endswith('.json') else [json.loads(x) for x in raw.splitlines()]
    if task == 'dolly':
        rows = [dict(instruction=x['instruction'], input=x['context'], output=x['response'],
                     category=x['category']) for x in rows]
    elif task == 'gsm8k':
        rows = [dict(instruction=x['question'], input=None, output=x['answer'].replace('####','The answer is'),
                     category=None) for x in rows]
    elif task == 'code':
        for x in rows:
            x['category'] = x['input']
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    src = root/'upstream'/'federatedscope'
    ds_class = module(src/'llm/dataset/llm_dataset.py').LLMDataset
    tok = AutoTokenizer.from_pretrained(root/'model', use_fast=False, model_max_length=650 if task=='code' else 1000)
    if tok.pad_token is None:
        tok.add_special_tokens({'pad_token':'[PAD]'})
    ds = ds_class(rows, tok)
    cats = np.asarray(ds.categories)
    perm = np.random.permutation(len(ds))
    split = int(.99*len(ds))
    train, test = perm[:split], perm[split:]
    if task == 'code':
        splitter = module(src/'core/splitters/utils.py').dirichlet_distribution_noniid_slice
        clients = [train[x] for x in splitter(cats[train], 3, .5)]
    elif task == 'dolly':
        groups = [train[cats[train]==cat] for cat in set(cats[train])]
        random.shuffle(groups)
        clients = [np.concatenate(groups[i::3]) for i in range(3)]
    else:
        clients = np.array_split(np.random.permutation(train),3)
    assert sorted(np.concatenate(clients).tolist()+test.tolist())==list(range(len(ds)))
    # The author skips batches with all targets masked after token truncation.
    valid = {i for i,y in enumerate(ds.labels) if (y[1:]!=-100).any().item()}
    parts = [[int(i) for i in group] for group in clients]
    holdout = [int(i) for i in test if i in valid]
    data = dict(task=task, seed=seed, clients=parts, holdout=holdout, input_ids=ds.input_ids,
                labels=ds.labels, raw_sha256=digest, skipped=len(ds)-len(valid), masked_policy='upstream-skip')
    path = root/'data'/f'{task}-{seed}.pt'
    torch.save(data, path.with_suffix('.partial'))
    path.with_suffix('.partial').replace(path)
    print(task, 'client sizes', list(map(len,parts)), 'holdout',len(holdout),'fully masked',data['skipped'],flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('task',choices=SOURCE)
    parser.add_argument('--seed',type=int,default=0)
    args=parser.parse_args()
    prepare(args.root,args.task,args.seed)
