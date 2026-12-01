"""Prepare fixed OPT and GLUE snapshots in the layout used by the trial runner."""
import json
import sys
from pathlib import Path
from huggingface_hub import hf_hub_download
from acl_table1_inputs import GLUE, SST5
from shutil import copyfile
import hashlib


def fetch(root, source, revision, file, dest, dtype, expected=None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    for host in ['https://hf-mirror.com','https://huggingface.co']:
        try:
            cached=Path(hf_hub_download(source, file, repo_type=dtype, revision=revision,
                                  endpoint=host, cache_dir=str(root/'hub')))
            break
        except Exception as exc:
            print(host,source,file,type(exc).__name__,flush=True)
    else:
        raise RuntimeError(f'failed to download {source}/{file} at {revision}')
    if expected:
        sha=hashlib.sha256()
        with cached.open('rb') as fd:
            for chunk in iter(lambda:fd.read(8<<20),b''):
                sha.update(chunk)
        if sha.hexdigest()!=expected:
            raise ValueError(f'checksum mismatch: {file}')
    if not dest.exists():
        # Same filesystem as the cache. Preserve an exact reference to the verified bytes.
        import os
        try:
            os.link(cached.resolve(), dest)
        except OSError:
            copyfile(cached,dest)
    elif not dest.samefile(cached):
        import filecmp
        if not filecmp.cmp(dest,cached,shallow=False):
            raise ValueError(f'different existing input: {dest}')
    print(source,file,'ready',flush=True)


def prepare(root,model,config):
    cfg=json.loads(config.read_text())
    assets=root.parent/'opt_sst2_v1/assets'
    files=['vocab.json','merges.txt','tokenizer_config.json','special_tokens_map.json','config.json','pytorch_model.bin']
    for fname in files if model=='opt' else []:
        sha='cf7d5c970d6ddbd3b03009b397c0422e147edd5c8020d47a8d2fac0b11a3b08d' if fname.endswith('.bin') else None
        fetch(root,'facebook/opt-1.3b',cfg['opt_revision'],fname,assets/'opt'/fname,'model',sha)
    for task in ['sst2','sst5','mnli','rte','qnli']:
        for subset in ['train','validation']:
            if task=='sst5':
                name='dev' if subset=='validation' else subset
                fetch(root,'SetFit/sst5',SST5,name+'.jsonl',root/'inputs/sst5'/(subset+'.jsonl'),'dataset')
                continue
            name='validation_matched' if task=='mnli' and subset=='validation' else subset
            folders={'sst2':assets/'sst2','qnli':root/'inputs/qnli'}
            folder=folders.get(task,root.parent/'opt_glue_dense_v1/inputs'/task)
            fetch(root,'nyu-mll/glue',GLUE,f'{task}/{name}-00000-of-00001.parquet',folder/(name+'.parquet'),'dataset')

if __name__=='__main__':
    config = Path(sys.argv[3]) if len(sys.argv) > 3 else Path(__file__).with_name('zo_native_fp32.json')
    prepare(Path(sys.argv[1]).resolve(), sys.argv[2], config)
