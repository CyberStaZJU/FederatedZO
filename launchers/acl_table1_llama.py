"""Fetch the base release from ModelScope and check each file against Meta's catalog."""
import hashlib
import json
import sys
import time
from pathlib import Path
import requests

REV = '13afe5124825b4f3751f836b40dafda64c1ed062'
CAT = 'https://huggingface.co/api/models/meta-llama/Llama-3.2-3B/revision/' + REV
MS = 'https://modelscope.cn/api/v1/models/LLM-Research/Llama-3.2-3B/repo'
root = Path(sys.argv[1])
root.mkdir(exist_ok=True, parents=True)
try:
    origin = requests.get(CAT, params={'blobs':'true'}, timeout=30)
except requests.RequestException:
    origin = requests.get(CAT.replace('huggingface.co','hf-mirror.com'), params={'blobs':'true'}, timeout=30)
origin.raise_for_status()
metadata=origin.json()
assert metadata['sha']==REV
pinned_weights={
    'model-00001-of-00002.safetensors':'584d8d3e3f82f7964955174dfe5e3b1cf117a9d859f022cfdf7fcb884856e002',
    'model-00002-of-00002.safetensors':'4719a04514ec2f060240711b7c33ab21187cac730ecaba3040b7a0fd95a9cefb',
}
assert {i['rfilename']:i['lfs']['sha256'] for i in metadata['siblings']
        if i['rfilename'].endswith('.safetensors')}==pinned_weights
catalog = requests.get(MS + '/files',params={'Revision':'master','Recursive':'true'}, timeout=30)
catalog.raise_for_status()
mirror = {item['Path']:item for item in catalog.json()['Data']['Files']}
manifest = {}
for item in metadata['siblings']:
    name = item['rfilename']
    if '/' in name or name in ('.gitattributes','README.md'):
        continue
    source = mirror[name]
    target = root / name
    size = item['size']
    if source['Size'] != size or ('lfs' in item and source['Sha256'] != item['lfs']['sha256']):
        raise ValueError('mirror release differs for ' + name)
    for attempt in range(6):
        offset = target.stat().st_size if target.exists() else 0
        if offset == size:
            break
        if offset > size:
            raise ValueError('excess bytes in ' + name)
        try:
            with requests.get(MS,params={'Revision':source['Revision'],'FilePath':name,'part':offset},
                              headers={'Range':f'bytes={offset}-'} if offset else {},
                              stream=True,timeout=(15,90)) as response:
                response.raise_for_status()
                if offset and not response.headers.get('Content-Range','').startswith(f'bytes {offset}-'):
                    raise IOError('server did not resume requested range')
                with target.open('ab') as out:
                    for block in response.iter_content(4<<20):
                        out.write(block)
        except requests.RequestException as error:
            print(name, type(error).__name__, flush=True)
            time.sleep(2**attempt)
    sha = hashlib.sha256()
    git = hashlib.sha1(f'blob {size}\0'.encode())
    with target.open('rb') as handle:
        for block in iter(lambda:handle.read(8<<20),b''):
            sha.update(block)
            git.update(block)
    assert target.stat().st_size==size and source['Sha256']==sha.hexdigest(), name
    if 'lfs' not in item:
        assert git.hexdigest()==item['blobId'], name
    manifest[name] = sha.hexdigest()
    print(name, size, 'verified', flush=True)
(root/'verified.json').write_text(json.dumps({'meta_revision':REV,'sha256':manifest},indent=2))
