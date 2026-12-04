"""Correct role-to-detector dependencies for NEW pipelines; sealed P3 is unchanged."""
from pathlib import Path
import hashlib
import json

SEEDS=(20260721,20260722,20260723)
def detector_paths(branch,outer,kind,inner=None):
    if branch not in ('YN','YS') or outer not in range(5) or kind not in ('inner','outer'): raise ValueError('Invalid role')
    inners=[i for i in range(5) if i!=outer] if kind=='inner' and inner is None else [inner]
    if kind=='outer':inners=[None]
    paths=[]
    for i in inners:
        if kind=='inner' and (i not in range(5) or i==outer):raise ValueError('Invalid inner')
        role=f'inner_o{outer}_i{i}' if kind=='inner' else f'outer_o{outer}'
        group='D'+''.join(map(str,sorted((outer,i)))) if kind=='inner' else f'E{outer}'
        paths.append(f'tasks/scores/{branch}_{role}.csv')
        for seed in SEEDS:
            base=f'tasks/{branch}_{group}_seed{seed}'
            paths.extend([f'{base}/completion.json',f'{base}/train_manifest.json',f'{base}/train/weights/last.pt',f'{base}/scores/{role}.csv',f'{base}/scores/{role}.meta.json'])
    return paths
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def bind(root,branch,outer,kind,inner=None):
    root=Path(root); result={}
    for rel in detector_paths(branch,outer,kind,inner):
        p=root/rel; result[rel]=digest(p)
        if rel.endswith('completion.json'):
            c=json.loads(p.read_text(encoding='utf-8')); weight=p.parent/'train/weights/last.pt'
            if c['last_pt_sha256']!=digest(weight):raise ValueError('weight mismatch')
    return result
def verify(root,binding):
    for rel,expected in binding.items():
        if digest(Path(root)/rel)!=expected:raise ValueError('Dependency mutated: '+rel)
    return True
