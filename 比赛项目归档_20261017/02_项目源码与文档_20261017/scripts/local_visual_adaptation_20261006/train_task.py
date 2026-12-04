"""One explicit formal fit after cloud engineering and scope authorization.

Not invoked by prepare/smoke/pack. Last checkpoint only, no validation selection.
"""
import argparse,json,math,random,time
from pathlib import Path
import numpy as np
import torch
from .data import sha,load_image,preprocess,write,task_members
from .model import Classifier,set_seed,autocast,max_views

def image_tensor(project,r):
    image=load_image(Path(project)/'train/images'/r['file_name'])
    return image,torch.from_numpy(np.stack([preprocess(image,b) for b in r['views']]))
def run(project,weights,prepared,out,task_id,arm,authorization):
    prepared=Path(prepared);out=Path(out);receipt=json.loads(Path(authorization).read_text(encoding='utf-8'))
    if receipt.get('scope')!='local_visual_adaptation_20261006_30_fits' or not receipt.get('human_confirmed'):raise ValueError('This new formal scope needs its own recorded user authorization')
    gate=json.loads((prepared/'engineering_attempt1/receipt_20261007.json').read_text(encoding='utf-8'))
    if not gate.get('pass'):raise ValueError('Cloud engineering gate required')
    manifest=json.loads((prepared/'data_manifest.json').read_text(encoding='utf-8'))
    for p,h in manifest['dependencies'].items():
        if sha(p)!=h:raise ValueError('Changed prepared dependency: '+p)
    task=next(t for t in manifest['tasks'] if t['task']==task_id); members=set(task['train_members'])
    if set(task_members(manifest['records'],task['excluded_folds']))!=members:raise ValueError('Training membership')
    rr=[r for r in manifest['records'] if r['file_name'] in members]
    if out.exists():raise FileExistsError('Fit destination exists; independently verify completion or preserve failed attempt')
    out.mkdir(parents=True);write(out/'train_manifest.json',{'task':task,'arm':arm,'data_manifest_sha256':sha(prepared/'data_manifest.json'),'authorization_sha256':sha(Path(authorization))})
    set_seed();model=Classifier(str(weights),arm).cuda();optimizer=torch.optim.AdamW(model.groups(),weight_decay=.01,betas=(.9,.999),eps=1e-8)
    updates_per_epoch=math.ceil(math.ceil(len(rr)/4)/2);total=updates_per_epoch*20;warm=max(1,math.ceil(total*.05))
    def factor(step):return (step+1)/warm if step<warm else .5*(1+math.cos(math.pi*(step-warm)/max(1,total-warm)))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,factor);optimizer.zero_grad(set_to_none=True);step=0;start=time.perf_counter()
    history=(out/'optimizer_steps.csv').open('x',encoding='utf-8');history.write('epoch,step,head_lr,backbone_lr,loss,grad_norm,seconds\n')
    for epoch in range(1,21):
        order=list(range(len(rr)));random.Random(20261006+epoch).shuffle(order);batches=[order[k:k+4] for k in range(0,len(order),4)]
        for group_start in range(0,len(batches),2):
            group=batches[group_start:group_start+2];count=sum(map(len,group));positive_count=sum(rr[j]['label'] for batch in group for j in batch);loss_value=0.
            for batch in group:
                for j in batch:
                    r=rr[j];im,tensor=image_tensor(project,r);picked,_=max_views(model,tensor)
                    with autocast():z=model(tensor[picked:picked+1].cuda())
                    loss=torch.nn.functional.binary_cross_entropy_with_logits(z.float(),torch.tensor([r['label']],device='cuda',dtype=torch.float32))/count
                    if r['label']:
                        region=r['rois'][(epoch-1)%len(r['rois'])]; rt=torch.from_numpy(preprocess(im,region['crop'])).unsqueeze(0).cuda()
                        with autocast():rz=model(rt)
                        loss=loss+.25*torch.nn.functional.binary_cross_entropy_with_logits(rz.float(),torch.ones(1,device='cuda'))/positive_count
                    if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
                    loss.backward();loss_value+=float(loss.detach())
            norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.)
            if not torch.isfinite(norm):raise ValueError('Nonfinite gradient')
            lrs=[g['lr'] for g in optimizer.param_groups];optimizer.step();scheduler.step();optimizer.zero_grad(set_to_none=True);step+=1
            history.write(f'{epoch},{step},{lrs[0]},{lrs[1] if len(lrs)>1 else 0},{loss_value},{float(norm)},{time.perf_counter()-start}\n');history.flush()
        print(task_id,arm,'epoch',epoch,'updates',step,flush=True)
    history.close();assert step==total
    torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},out/'last.pt')
    write(out/'completion.json',{'task':task_id,'arm':arm,'epochs':20,'optimizer_steps':step,'last_sha256':sha(out/'last.pt'),'training_manifest_sha256':sha(out/'train_manifest.json'),'seconds':time.perf_counter()-start,'trainable_parameters':[n for n,p in model.named_parameters() if p.requires_grad]})
    score_records=[r for r in manifest['records'] if r['fold'] in task['excluded_folds']];predictions=[]
    for r in score_records:
        _,tensor=image_tensor(project,r);picked,z=max_views(model,tensor)
        predictions.append({'file_name':r['file_name'],'fold':r['fold'],'view_logits':z.tolist(),'max_index':picked,'image_score':float(torch.sigmoid(z[picked]))})
    write(out/'scores.json',{'task':task_id,'arm':arm,'last_sha256':sha(out/'last.pt'),'rows':predictions})
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('project','weights','prepared','out','task','arm','authorization'):p.add_argument('--'+name,required=True)
    a=p.parse_args();run(a.project,a.weights,a.prepared,a.out,a.task,a.arm,a.authorization)
