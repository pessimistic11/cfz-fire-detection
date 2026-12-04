"""Lossless FP32 cache of the frozen first ten blocks; labels are not read."""
import argparse,json
from pathlib import Path
import numpy as np,torch
from .model import Classifier,set_seed,autocast
from .data import load_image,preprocess,sha,write

class CachedClassifier(Classifier):
    def prefix(self,pixels):
        v=self.vision.vision_model;h=v.embeddings(pixels)
        for layer in v.encoder.layers[:-2]:h=layer(h,None)
        return h
    def tail(self,h):
        v=self.vision.vision_model
        for layer in v.encoder.layers[-2:]:h=layer(h,None)
        f=v.head(v.post_layernorm(h))
        return self.head(torch.nn.functional.normalize(f.float(),dim=-1)).squeeze(-1)
    def forward(self,x):
        if x.ndim==3:return self.tail(x)
        return super().forward(x)
def extract(project,weights,prepared,out):
    project=Path(project);prepared=Path(prepared);out=Path(out)
    m=json.loads((prepared/'data_manifest.json').read_text(encoding='utf-8'));set_seed();model=CachedClassifier(str(weights),'frozen').cuda()
    if out.exists():raise FileExistsError('Preserve cache; verification required before reuse')
    out.mkdir(parents=True);items=[]
    for k,r in enumerate(m['records']):
        p=project/'train/images'/r['file_name']
        if sha(p)!=r['sha256']:raise ValueError('Image hash changed')
        im=load_image(p);x=torch.from_numpy(np.stack([preprocess(im,b) for b in r['views']]))
        with torch.no_grad(),autocast():hidden=torch.cat([model.prefix(x[j:j+8].cuda()).cpu() for j in range(0,21,8)])
        if hidden.dtype!=torch.float32 or hidden.shape!=(21,576,768) or not torch.isfinite(hidden).all():raise ValueError('Prefix contract')
        path=out/f'{r["file_name"]}.npy';np.save(path,hidden.numpy(),allow_pickle=False)
        items.append({'file_name':r['file_name'],'path':path.name,'sha256':sha(path),'image_sha256':r['sha256']})
        if k%50==0:print('prefix',k+1,'/1100',flush=True)
    write(out/'manifest.json',{'items':items,'data_manifest_sha256':sha(prepared/'data_manifest.json'),'weights_sha256':sha(Path(weights)/'model.safetensors'),'shape_per_image':[21,576,768],'dtype':'float32','label_dependency':False})
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('project','weights','prepared','out'):p.add_argument('--'+k,required=True)
    a=p.parse_args();extract(a.project,a.weights,a.prepared,a.out)
