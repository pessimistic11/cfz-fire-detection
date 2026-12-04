"""Disposable real optimizer engineering probe on TRAIN-side images only."""
from pathlib import Path
import json,time,math
import numpy as np,torch
from scripts.local_visual_adaptation_20261006.data import sha,load_image,preprocess,write
from scripts.local_visual_adaptation_20261006.model import Classifier,set_seed,max_views,autocast
BASE=Path('F:/AI/fire_project/runs/local_visual_adaptation_20261007/attempt2')
ROOT=Path(__file__).resolve().parents[1]
WEIGHTS=Path('F:/AI/fire_project/models/siglip2-base-patch16-384_f775b65a_20261002')
def main():
    m=json.loads((BASE/'data_manifest.json').read_text(encoding='utf-8'));rr=[r for r in m['records'] if r['fold'] not in (0,4)]
    # A declared three-source D04 engineering subset, not selected from old errors.
    probes=[next(r for r in rr if r['label']==y) for y in (0,1)]
    cached=[]
    for r in probes:
        im=load_image(ROOT/'train/images'/r['file_name']); tensors=torch.from_numpy(np.stack([preprocess(im,b) for b in r['views']]))
        region=torch.from_numpy(preprocess(im,r['rois'][0]['crop'])).unsqueeze(0) if r['label'] else None
        cached.append((r,tensors,region))
    receipts=[]
    for arm in ('frozen','adapted'):
        set_seed();model=Classifier(str(WEIGHTS),arm).cuda(); opt=torch.optim.AdamW(model.groups(),weight_decay=.01);before=model.head.weight.detach().clone();times=[]
        # Warmup one update, then two measured effective batches of eight images.
        for update in range(3):
            opt.zero_grad(set_to_none=True);torch.cuda.synchronize();start=time.perf_counter();loss_value=0.
            for _ in range(4):
                for r,x,rt in cached:
                    picked,_=max_views(model,x)
                    with autocast():z=model(x[picked:picked+1].cuda())
                    loss=torch.nn.functional.binary_cross_entropy_with_logits(z.float(),torch.tensor([float(r['label'])],device='cuda'))/8
                    if rt is not None:
                        with autocast():rz=model(rt.cuda())
                        loss=loss+.25*torch.nn.functional.binary_cross_entropy_with_logits(rz.float(),torch.ones(1,device='cuda'))/4
                    loss.backward();loss_value+=float(loss.detach())
            assert all(p.grad is None for p in model.vision.parameters() if not p.requires_grad)
            grad=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1)
            assert torch.isfinite(grad);opt.step();torch.cuda.synchronize();elapsed=time.perf_counter()-start
            if update:times.append(elapsed)
            print(arm,'probe_update',update+1,'8images_seconds',elapsed,flush=True)
        assert not torch.equal(before,model.head.weight.detach())
        receipts.append({'arm':arm,'measured_8image_seconds':times,'mean_seconds_per_image':sum(times)/len(times)/8,'optimizer_updates':3,'weights_discarded':True,'gpu_peak_bytes':torch.cuda.max_memory_allocated(),'note':'Cached CPU tensors, repeated two TRAIN-side images; excludes real dataset I/O and cannot predict RTX3090 time precisely'})
        del model,opt;torch.cuda.empty_cache()
    write(BASE/'optimizer_benchmark_20261007.json',{'scope':'engineering only, D04 train-side subset; no formal F1','gpu':torch.cuda.get_device_name(),'receipts':receipts})
if __name__=='__main__':main()
