"""Same formal fit with lossless frozen-prefix acceleration."""
import argparse,json
from pathlib import Path
import numpy as np,torch
from . import train_task
from .prefix_cache import CachedClassifier
from .data import sha,load_image

def main():
    p=argparse.ArgumentParser()
    for name in ('project','weights','prepared','out','task','arm','authorization','prefix'):p.add_argument('--'+name,required=True)
    a=p.parse_args();cache=Path(a.prefix);manifest=json.loads((cache/'manifest.json').read_text(encoding='utf-8'))
    if manifest['data_manifest_sha256']!=sha(Path(a.prepared)/'data_manifest.json') or manifest['weights_sha256']!=sha(Path(a.weights)/'model.safetensors'):raise ValueError('Cache parent dependency')
    items={r['file_name']:r for r in manifest['items']};verified=set()
    def tensors(project,r):
        info=items[r['file_name']];path=cache/info['path']
        if r['file_name'] not in verified:
            if sha(path)!=info['sha256'] or info['image_sha256']!=r['sha256']:raise ValueError('Corrupt cache')
            verified.add(r['file_name'])
        array=np.load(path,allow_pickle=False)
        if array.shape!=(21,576,768) or array.dtype!=np.float32 or not np.isfinite(array).all():raise ValueError('Prefix format')
        return load_image(Path(project)/'train/images'/r['file_name']),torch.from_numpy(array)
    train_task.Classifier=CachedClassifier;train_task.image_tensor=tensors
    train_task.run(a.project,a.weights,a.prepared,a.out,a.task,a.arm,a.authorization)
    # Store optimization identity separately; model/result semantics are identical.
    from .data import write
    write(Path(a.out)/'prefix_binding.json',{'cache_manifest_sha256':sha(cache/'manifest.json'),'scope':'FP32 frozen-prefix cache, no label reads; immutable initial ten blocks'})
if __name__=='__main__':main()
