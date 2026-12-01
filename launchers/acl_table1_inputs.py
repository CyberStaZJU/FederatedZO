"""Stage public SST-5 and QNLI files at fixed revisions; check the contents before use."""
import hashlib
import json
import sys
from pathlib import Path
import requests
import pyarrow.parquet as pq

GLUE = 'bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c'
SST5 = 'e51bdcd8cd3a30da231967c1a249ba59361279a3'

def stage(root, task, split, url, expected):
    folder = root / task
    folder.mkdir(exist_ok=True)
    name = split + ('.parquet' if task == 'qnli' else '.jsonl')
    target = folder / name
    if not target.exists():
        response = requests.get(url, timeout=(15, 120))
        response.raise_for_status()
        target.write_bytes(response.content)
    if task == 'qnli':
        table = pq.read_table(target, columns=['label'])
        labels = table['label'].to_pylist()
    else:
        labels = [json.loads(line)['label'] for line in target.read_text().splitlines()]
    if len(labels) != expected or set(labels) != set(range(2 if task=='qnli' else 5)):
        raise ValueError(f'unexpected rows or labels in {target}')
    return {'path': str(target), 'rows':len(labels), 'url':url,
            'sha256':hashlib.sha256(target.read_bytes()).hexdigest()}

if __name__ == '__main__':
    root = Path(sys.argv[1])
    records = []
    for split, source, n in [('train','train',8544),('validation','dev',1101)]:
        records.append(stage(root,'sst5',split,f'https://huggingface.co/datasets/SetFit/sst5/resolve/{SST5}/{source}.jsonl',n))
    for split, n in [('train',104743),('validation',5463)]:
        records.append(stage(root,'qnli',split,f'https://huggingface.co/datasets/nyu-mll/glue/resolve/{GLUE}/qnli/{split}-00000-of-00001.parquet',n))
    (root/'table1-inputs.json').write_text(json.dumps(records,indent=2))
    print([(r['path'],r['rows']) for r in records])
