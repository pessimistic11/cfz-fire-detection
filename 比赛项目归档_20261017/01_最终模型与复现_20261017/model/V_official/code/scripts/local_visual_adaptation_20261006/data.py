"""Deterministic full-frame views and train-only official ROI supervision."""
from pathlib import Path
import math,json,csv,hashlib
import numpy as np
from PIL import Image,ImageOps

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False)
def views(w,h):
    if w<1 or h<1:raise ValueError('dimensions')
    out=[(0,0,w,h)]
    for ratio,n in ((.6,2),(.3,4)):
        cw=min(w,math.ceil(w*ratio));ch=min(h,math.ceil(h*ratio))
        for yi in range(n):
            for xi in range(n):
                x=math.floor(xi*(w-cw)/(n-1)+.5); y=math.floor(yi*(h-ch)/(n-1)+.5)
                out.append((x,y,x+cw,y+ch))
    return out
def roi(box,w,h):
    x,y,bw,bh=map(float,box);cx=x+bw/2;cy=y+bh/2
    return (max(0,math.floor(cx-.75*bw)),max(0,math.floor(cy-.75*bh)),min(w,math.ceil(cx+.75*bw)),min(h,math.ceil(cy+.75*bh)))
def load_image(p):
    with Image.open(p) as image:return ImageOps.exif_transpose(image).convert('RGB')
def preprocess(image,box):
    im=image.crop(tuple(box));w,h=im.size
    if not w or not h:raise ValueError('Empty region')
    s=384/max(w,h);nw=max(1,min(384,math.floor(w*s+.5)));nh=max(1,min(384,math.floor(h*s+.5)))
    im=im.resize((nw,nh),Image.Resampling.BILINEAR);canvas=Image.new('RGB',(384,384),(128,128,128));canvas.paste(im,((384-nw)//2,(384-nh)//2))
    return (np.asarray(canvas,dtype=np.float32).transpose(2,0,1)/255-.5)/.5
def task_members(records,excluded):
    excluded=set(excluded)
    if len(excluded) not in (1,2) or not excluded<=set(range(5)):raise ValueError('Invalid exclusion')
    return [r['file_name'] for r in records if r['fold'] not in excluded]
def train_rois(records,members):
    allowed=set(members)
    return {r['file_name']:r['rois'] for r in records if r['file_name'] in allowed and r['label']==1}
def prepare(project,weights,out):
    project=Path(project);out=Path(out)
    if out.exists():raise FileExistsError('Preserve existing preparation')
    lab=json.loads((project/'train/train_image.json').read_text(encoding='utf-8'))
    coco=json.loads((project/'train/train_coco.json').read_text(encoding='utf-8'))
    with (project/'data/n3_20260820/official1100_grouped_folds.csv').open(encoding='utf-8') as f:split=list(csv.DictReader(f))
    image_by_name={r['file_name']:r for r in coco['images']}; ann={r['id']:[] for r in coco['images']}
    for a in coco['annotations']:
        if a['category_id']!=0 or a.get('iscrowd',0):raise ValueError('Unexpected annotation contract')
        ann[a['image_id']].append(a)
    assert len(split)==1100 and len(lab)==1100 and len(image_by_name)==1100 and sum(lab.values())==864 and len(coco['annotations'])==1445
    records=[]; deps={}; clipping=[]
    for row in split:
        n=row['file_name'];p=project/'train/images'/n
        if sha(p)!=row['sha256']:raise ValueError('Image SHA: '+n)
        im=load_image(p); w,h=im.size;meta=image_by_name[n]
        if (w,h)!=(meta['width'],meta['height']):raise ValueError('COCO orientation/dimensions: '+n)
        aa=sorted(ann[meta['id']],key=lambda a:a['id'])
        if bool(aa)!=bool(lab[n]) or int(row['label'])!=lab[n]:raise ValueError('Image label/box mapping')
        rr=[]
        for a in aa:
            x,y,bw,bh=a['bbox']
            xx=max(0,x);yy=max(0,y);right=min(w,x+bw);bottom=min(h,y+bh)
            if bw<=0 or bh<=0 or right<=xx or bottom<=yy:raise ValueError('Empty official box intersection')
            clipped=[xx,yy,right-xx,bottom-yy];excess=max(0,-x,-y,x+bw-w,y+bh-h)
            if excess:clipping.append({'file_name':n,'annotation_id':a['id'],'original':a['bbox'],'intersection':clipped,'excess_pixels':excess,'kind':'real' if excess>1e-9 else 'floating_point'})
            rr.append({'annotation_id':a['id'],'official_bbox':a['bbox'],'intersection_bbox':clipped,'crop':roi(clipped,w,h)})
        records.append({'file_name':n,'label':lab[n],'fold':int(row['fold']),'source_family':row['source_family'],'width':w,'height':h,'sha256':row['sha256'],'views':views(w,h),'rois':rr})
    assert sum(r['kind']=='real' for r in clipping)==4
    for p in [project/'train/train_image.json',project/'train/train_coco.json',project/'data/n3_20260820/official1100_grouped_folds.csv',Path(weights)/'config.json',Path(weights)/'model.safetensors',project/'configs/local_visual_adaptation_20261006/protocol.json',project/'docs/coordination/官方框监督局部视觉微调协议_20261006.md',project/'docs/coordination/官方框监督局部视觉微调协议_工程修订1_20261007.md']+list((project/'scripts/local_visual_adaptation_20261006').glob('*.py')):
        deps[str(p)]=sha(p)
    tasks=[]
    for excluded in [[o] for o in range(5)]+[[o,i] for o in range(5) for i in range(o+1,5)]:
        members=task_members(records,excluded);tasks.append({'task':'E'+str(excluded[0]) if len(excluded)==1 else 'D'+''.join(map(str,excluded)),'excluded_folds':excluded,'train_members':members,'n_train':len(members),'n_train_rois':sum(len(v) for v in train_rois(records,members).values())})
    write(out/'data_manifest.json',{'records':records,'tasks':tasks,'dependencies':deps,'views_total':1100*21,'official_rois':1445,'official_box_clipping':clipping,'formal_training_started':False})
    print('PREPARED1100images,1445boxes,23100fixedviews,15partitions')
