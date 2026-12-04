"""Real pretrained forward/backward probe, never retained as a candidate fit."""
import argparse,json,time,platform
from pathlib import Path
import torch
from .data import load_image,preprocess,views,sha,write,prepare
from .model import Classifier,set_seed,autocast,max_views

ROOT=Path(__file__).resolve().parents[2]
WEIGHTS=Path('F:/AI/fire_project/models/siglip2-base-patch16-384_f775b65a_20261002')
OUT=Path('F:/AI/fire_project/runs/local_visual_adaptation_20261007/attempt2')
def smoke():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise RuntimeError('CUDA BF16 required')
    data=json.loads((OUT/'data_manifest.json').read_text(encoding='utf-8'))
    for p,h in data['dependencies'].items():
        if sha(p)!=h:raise ValueError('Preparation mutated: '+p)
    folder=OUT/'engineering_attempt1'
    if folder.exists():raise FileExistsError('Preserve previous engineering attempt')
    folder.mkdir();set_seed()
    model=Classifier(str(WEIGHTS),'adapted').cuda(); params=[n for n,p in model.named_parameters() if p.requires_grad]
    assert all(n.startswith('head.') or '.encoder.layers.10.' in n or '.encoder.layers.11.' in n for n in params)
    probes=[next(r for r in data['records'] if r['label']==c) for c in (0,1)]
    all_scores=[];route_diff=0.;single_diff=0.;start=time.perf_counter()
    for r in probes:
        image=load_image(ROOT/'train/images'/r['file_name']); tensor=torch.from_numpy(__import__('numpy').stack([preprocess(image,v) for v in r['views']]))
        index,batch=max_views(model,tensor)
        with torch.no_grad(),autocast(): single=model(tensor[index:index+1].cuda()).float().cpu()
        single_diff=max(single_diff,float(abs(single[0]-batch[index])))
        with autocast(): routed=model(tensor[index:index+1].cuda())
        route_diff=max(route_diff,float(abs(routed.detach().float().cpu()[0]-batch[index])))
        loss=torch.nn.functional.binary_cross_entropy_with_logits(routed.float(),torch.tensor([float(r['label'])],device='cuda'))
        if r['label']:
            crop=r['rois'][0]['crop'];rt=torch.from_numpy(preprocess(image,crop)).unsqueeze(0).cuda()
            with autocast():rl=model(rt)
            loss=loss+.25*torch.nn.functional.binary_cross_entropy_with_logits(rl.float(),torch.ones(1,device='cuda'))
        loss.backward();all_scores.append({'file_name':r['file_name'],'view_logits':batch.tolist(),'max_index':index,'loss':float(loss.detach())})
    torch.cuda.synchronize();elapsed=time.perf_counter()-start
    assert all(p.grad is None for p in model.vision.parameters() if not p.requires_grad)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.head.parameters())
    train_grad=[n for n,p in model.vision.named_parameters() if p.requires_grad and p.grad is not None and bool(p.grad.abs().sum())]
    assert any('layers.10.' in n for n in train_grad) and any('layers.11.' in n for n in train_grad)
    # Batch-shape BF16 numerical differences are disclosed; image label consistency
    # requires a frozen threshold later. This engineering gate is logits only.
    assert single_diff<=.01 and route_diff<=.01
    torch.save(model.state_dict(),folder/'reload_probe.pt')
    with torch.no_grad(),autocast(): before=model(torch.from_numpy(preprocess(load_image(ROOT/'train/images'/probes[0]['file_name']),probes[0]['views'][0])).unsqueeze(0).cuda()).float().cpu()
    model.load_state_dict(torch.load(folder/'reload_probe.pt',weights_only=True))
    with torch.no_grad(),autocast():after=model(torch.from_numpy(preprocess(load_image(ROOT/'train/images'/probes[0]['file_name']),probes[0]['views'][0])).unsqueeze(0).cuda()).float().cpu()
    assert torch.equal(before,after)
    write(folder/'receipt_20261007.json',{'pass':True,'scope':'two-image forward/backward and reload only; no optimizer updates, no formal scores','torch':torch.__version__,'python':platform.python_version(),'gpu':torch.cuda.get_device_name(),'gpu_total_bytes':torch.cuda.get_device_properties(0).total_memory,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'seconds_two_images':elapsed,'trainable_parameters':params,'trainable_count':sum(p.numel() for p in model.parameters() if p.requires_grad),'single_batch_logit_max_diff':single_diff,'max_route_logit_diff':route_diff,'reload_equal':True,'probes':all_scores})
    print('ENGINEERING_PASS',json.dumps({'seconds':elapsed,'peak_GB':torch.cuda.max_memory_allocated()/1e9,'single_batch_diff':single_diff}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','smoke']);a=p.parse_args()
    if a.stage=='prepare':prepare(ROOT,WEIGHTS,OUT)
    else:smoke()
