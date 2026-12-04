"""Test direct-vs-split path and time real updates, no formal model retained."""
from pathlib import Path
import json,time
import numpy as np,torch
from scripts.local_visual_adaptation_20261006.prefix_cache import CachedClassifier
from scripts.local_visual_adaptation_20261006.model import set_seed,max_views,autocast
from scripts.local_visual_adaptation_20261006.data import load_image,preprocess,write
ROOT=Path(__file__).resolve().parents[1];BASE=Path('F:/AI/fire_project/runs/local_visual_adaptation_20261007/attempt2');WEIGHTS=Path('F:/AI/fire_project/dist/local_visual_adaptation_20261007/vision_weights')
def main():
    m=json.loads((BASE/'data_manifest.json').read_text(encoding='utf-8'));rr=[r for r in m['records'] if r['fold'] not in (0,4)];probes=[next(r for r in rr if r['label']==y) for y in (0,1)];cache=[];receipts=[]
    for arm in ('frozen','adapted'):
        set_seed();model=CachedClassifier(str(WEIGHTS),arm).cuda();maxdiff=0.;cache=[];prefix_seconds=0.
        for r in probes:
            im=load_image(ROOT/'train/images'/r['file_name']);x=torch.from_numpy(np.stack([preprocess(im,b) for b in r['views']]))
            torch.cuda.synchronize();start=time.perf_counter()
            with torch.no_grad(),autocast():h=torch.cat([model.prefix(x[j:j+8].cuda()).cpu() for j in range(0,21,8)])
            torch.cuda.synchronize();prefix_seconds+=time.perf_counter()-start
            assert h.dtype==torch.float32 and h.shape==(21,576,768)
            _,raw=max_views(model,x);_,split=max_views(model,h);maxdiff=max(maxdiff,float((raw-split).abs().max()));assert maxdiff<=.01
            region=torch.from_numpy(preprocess(im,r['rois'][0]['crop'])).unsqueeze(0) if r['label'] else None
            cache.append((r,h,region))
        opt=torch.optim.AdamW(model.groups(),weight_decay=.01);times=[];before=model.head.weight.detach().clone()
        for step in range(3):
            opt.zero_grad(set_to_none=True);torch.cuda.synchronize();start=time.perf_counter()
            for _ in range(4):
                for r,h,rt in cache:
                    index,_=max_views(model,h)
                    with autocast():z=model(h[index:index+1].cuda())
                    loss=torch.nn.functional.binary_cross_entropy_with_logits(z.float(),torch.tensor([float(r['label'])],device='cuda'))/8
                    if rt is not None:
                        with autocast():rz=model(rt.cuda())
                        loss=loss+.25*torch.nn.functional.binary_cross_entropy_with_logits(rz.float(),torch.ones(1,device='cuda'))/4
                    loss.backward()
            assert all(p.grad is None for p in model.vision.parameters() if not p.requires_grad)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1);opt.step();torch.cuda.synchronize();elapsed=time.perf_counter()-start
            if step:times.append(elapsed)
            print(arm,'prefix_probe_update',step+1,'seconds',elapsed,flush=True)
        assert not torch.equal(before,model.head.weight.detach())
        receipts.append({'arm':arm,'direct_split_logit_max_diff':maxdiff,'prefix_seconds_two_images':prefix_seconds,'measured_8image_update_seconds':times,'seconds_per_image':sum(times)/len(times)/8,'prefix_dtype':'float32','weights_discarded':True})
        del model,opt;torch.cuda.empty_cache()
    write(BASE/'prefix_probe_20261007.json',{'pass':True,'scope':'two-image D04 TRAIN-side engineering; no formal F1; no dataset I/O timing','receipts':receipts,'gpu':torch.cuda.get_device_name()})
if __name__=='__main__':main()
