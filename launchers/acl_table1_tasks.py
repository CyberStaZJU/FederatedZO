"""Data and candidate-word scoring for ACL Table 1."""
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

WORDS = {'sst2':['terrible','great'], 'sst5':['terrible','bad','okay','good','great'],
         'mnli':['Yes','Maybe','No'], 'rte':['Yes','No'], 'qnli':['Yes','No']}
PAIRS = {'mnli':('premise','hypothesis'), 'rte':('sentence1','sentence2'), 'qnli':('question','sentence')}
PAIR_PROMPTS = {
    'rte': ('', '\nDoes this mean that "', '" is true? Yes or No?\n'),
    'mnli': ('Suppose ', '\nCan we infer that "', '"? Yes, No, or Maybe?\n'),
    'qnli': ('Question: ', '\nSentence: ', '\nDoes this sentence answer the question? Yes or No?\n'),
}
ROWS = {'sst2':(67349,872),'sst5':(8544,1101),'mnli':(392702,9815),'rte':(2490,277),'qnli':(104743,5463)}


def load_data(root, name):
    loaded = {}
    for split, n in zip(('train','validation'), ROWS[name]):
        if name=='sst5':
            file = root/'inputs'/name/(split+'.jsonl')
            rows=[json.loads(s) for s in file.read_text().splitlines()]
            table={'text':[r['text'] for r in rows], 'label':[r['label'] for r in rows]}
        else:
            folder={'sst2':root.parent/'opt_sst2_v1/assets/sst2','qnli':root/'inputs/qnli'}.get(
                name, root.parent/'opt_glue_dense_v1/inputs'/name)
            filename='validation_matched' if name=='mnli' and split=='validation' else split
            table=pq.read_table(folder/(filename+'.parquet')).to_pydict()
        assert len(table['label'])==n and set(table['label'])==set(range(len(WORDS[name])))
        loaded[split]=table
    return loaded


def client_partition(labels, clients, alpha, seed):
    rng=np.random.default_rng(seed)
    classes=len(set(labels))
    pools=[rng.permutation(np.flatnonzero(np.asarray(labels)==i)).tolist() for i in range(classes)]
    probabilities=rng.dirichlet(np.full(classes,alpha),clients)
    clients_in_order=np.arange(len(labels)) % clients
    result=[[] for _ in range(clients)]
    for client in rng.permutation(clients_in_order):
        available = np.array([bool(pool) for pool in pools])
        prob = probabilities[client] * available
        if not prob.any():
            # Preferred classes are exhausted. Continue with the available labels.
            prob = available.astype(float)
        label=rng.choice(classes,p=prob/prob.sum())
        result[client].append(pools[label].pop())
    assert len(set(i for part in result for i in part))==len(labels)
    return result


class Task:
    def __init__(self, root, name, model_name, cfg):
        self.name=name
        self.pair_scoring = cfg.get('pair_scoring', 'legacy_suffix')
        if self.pair_scoring not in ('legacy_suffix', 'causal_label'):
            raise ValueError(f'unknown pair scoring: {self.pair_scoring}')
        if self.pair_scoring == 'causal_label' and (name not in PAIRS or model_name != 'opt'):
            raise ValueError('causal label scoring is defined for OPT sentence-pair tasks')
        self.data=load_data(root,name)
        folder=root.parent/'opt_sst2_v1/assets/opt' if model_name=='opt' else root/'inputs/llama'
        folder=Path(cfg.get('model_folder', folder))
        self.tok=AutoTokenizer.from_pretrained(folder,local_files_only=True)
        self.tok.padding_side='right'
        self.tok.truncation_side='left'
        if self.tok.pad_token_id is None:
            self.tok.pad_token=self.tok.eos_token
        self.device=torch.device('cuda')
        self.length=cfg['max_tokens']
        model=AutoModelForCausalLM.from_pretrained(folder,local_files_only=True,
                torch_dtype='auto',attn_implementation='eager').eval().requires_grad_(False)
        params=list(model.parameters())
        weight_dtype={'fp32':torch.float32,'bf16':torch.bfloat16}[cfg.get('weight_dtype','fp32')]
        self.flat=torch.empty(sum(p.numel() for p in params),dtype=weight_dtype,device='cuda')
        offset=0
        for p in params:
            dst=self.flat[offset:offset+p.numel()].view_as(p)
            dst.copy_(p)
            p.data=dst
            offset+=p.numel()
        self.model=model.to('cuda')
        self.model.config.use_cache=False
        self.backbone=self.model.base_model
        # The causal pair prompts end in a newline. OPT encodes the first label
        # after that newline without a leading space.
        label_prefix = '' if self.pair_scoring == 'causal_label' else ' '
        self.tokens=[self.tok.encode(label_prefix+w,add_special_tokens=False) for w in WORDS[name]]
        if any(len(t)!=1 for t in self.tokens):
            raise ValueError(f'candidate word has multiple tokens: {self.tokens}')
        if self.pair_scoring == 'causal_label':
            prompt = ''.join(PAIR_PROMPTS[name])
            prefix_ids = self.tok.encode(prompt)
            for word, ids in zip(WORDS[name], self.tokens, strict=True):
                if self.tok.encode(prompt+word) != prefix_ids+ids:
                    raise ValueError(f'label token does not follow the prompt: {word}')
            if len({ids[0] for ids in self.tokens}) != len(self.tokens):
                raise ValueError('candidate label tokens must be distinct')
        self.word_ids=torch.tensor([t[0] for t in self.tokens],device='cuda')

    def batch(self,split,indices):
        table=self.data[split]
        if self.name in PAIRS:
            a,b=PAIRS[self.name]
            pairs = [(table[a][i], table[b][i]) for i in indices]
            if self.pair_scoring == 'causal_label':
                enc = self.pair_label_batch(pairs)
            else:
                enc = self.pair_batch(pairs)
        else:
            field='text' if self.name=='sst5' else 'sentence'
            texts=[table[field][i].strip()+' It was' for i in indices]
            enc=self.tok(texts,return_tensors='pt',truncation=True,max_length=self.length,padding=True).to(self.device)
        labels=torch.tensor([table['label'][i] for i in indices],device=self.device)
        return enc,labels

    def pair_label_batch(self, pairs):
        prefix, middle, cue = PAIR_PROMPTS[self.name]
        fields = [(left.strip(), right.strip()) for left, right in pairs]
        prompts = [prefix+left+middle+right+cue for left, right in fields]
        encoded = self.tok(prompts, return_offsets_mapping=True, verbose=False)
        sequences = []
        for ids, offsets, (left, right) in zip(encoded['input_ids'], encoded['offset_mapping'],
                                               fields, strict=True):
            excess = len(ids) - self.length
            if excess > 0:
                left_end = len(prefix) + len(left)
                right_start = left_end + len(middle)
                spans = ((len(prefix), left_end), (right_start, right_start+len(right)))
                # Strip only field content. Keep the instructions, answer cue,
                # special tokens and at least one content token from each field.
                candidates = [[k for k, (start, end) in enumerate(offsets)
                               if lower <= start < end <= upper]
                              for lower, upper in spans]
                removed = set()
                for _ in range(excess):
                    longest = max(candidates, key=len)
                    if len(longest) <= 1:
                        raise ValueError('token budget cannot fit both fields and the answer cue')
                    removed.add(longest.pop())
                ids = [token for k, token in enumerate(ids) if k not in removed]
            sequences.append(ids)
        return self.tok.pad({'input_ids': sequences}, padding=True, return_tensors='pt').to(self.device)

    def pair_batch(self, pairs):
        candidates=[]
        starts=[]
        for left,right in pairs:
            prefix=self.tok.encode(left.strip().rstrip('?').rstrip()+'?', add_special_tokens=True)
            suffix=self.tok.encode(', '+right.strip(),add_special_tokens=False)
            # Keep the beginning of the second sentence and the end of the first.
            while len(prefix)+1+len(suffix)>self.length:
                if len(prefix)>len(suffix) and len(prefix)>2:
                    prefix.pop(1)
                else:
                    suffix.pop()
            for word in self.tokens:
                candidates.append(prefix+word+suffix)
                starts.append(len(prefix))
        enc=self.tok.pad({'input_ids':candidates},padding=True,return_tensors='pt').to(self.device)
        enc['answer_start']=torch.tensor(starts,device=self.device)
        return enc

    def scores(self,enc):
        h=self.backbone(input_ids=enc['input_ids'], attention_mask=enc['attention_mask'],
                        use_cache=False).last_hidden_state
        weight=self.model.get_output_embeddings().weight
        if 'answer_start' not in enc:
            last=h[torch.arange(len(h),device=h.device),enc['attention_mask'].sum(1)-1]
            return F.linear(last,weight.index_select(0,self.word_ids)).double()

        # Mean conditional log probability of the candidate and the observed suffix.
        positions=torch.arange(1,h.size(1),device=h.device)
        mask=(positions>=enc['answer_start'][:,None]) & enc['attention_mask'][:,1:].bool()
        features=h[:,:-1][mask]
        targets=enc['input_ids'][:,1:][mask]
        logp=torch.empty_like(targets,dtype=torch.float64)
        for j in range(0,len(targets),128):
            section=slice(j,j+128)
            logits=F.linear(features[section],weight)
            # Double precision preserves the small loss differences under unit noise.
            logp[section]=-F.cross_entropy(logits.double(),targets[section],reduction='none')
        dense=torch.zeros_like(mask,dtype=torch.float64)
        dense[mask]=logp
        return (dense.sum(1)/mask.sum(1)).view(-1,len(self.tokens))

    def evaluate(self,batch_size):
        labels=self.data['validation']['label']
        correct=0
        loss=0.
        for i in range(0,len(labels),batch_size):
            enc,y=self.batch('validation',range(i,min(i+batch_size,len(labels))))
            scores=self.scores(enc)
            correct+=int((scores.argmax(1)==y).sum().item())
            loss+=F.cross_entropy(scores,y,reduction='sum').item()
        return dict(correct=correct,total=len(labels),accuracy=correct/len(labels),loss=loss/len(labels))
