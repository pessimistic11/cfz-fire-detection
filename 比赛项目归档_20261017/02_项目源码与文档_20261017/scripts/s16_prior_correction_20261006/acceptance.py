"""Independent scalar head/threshold reimplementation, no experiment imports."""
import csv
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
RUN=Path('F:/AI/fire_project/runs/s16_prior_correction_20261006/attempt2')
OLD=Path('F:/AI/fire_project/runs/metric_advancement_cloud_results_20261003/extracted/run_attempt2')
def load(p): return json.loads(p.read_text(encoding='utf-8'))
def csvrows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def scalar_sigmoid(z):
    return 1/(1+math.exp(-z)) if z>=0 else math.exp(z)/(1+math.exp(z))
def scan(data):
    u=sorted({float(r['s']) for r in data}); ts=[(u[0]/2,u[0])]
    for a,b in zip(u[:-1],u[1:]):
        mid=(a+b)/2; ts.append((mid if mid>a else b,b-a))
    a=u[-1]; mid=(a+1)/2
    ts.append((mid if mid>a else math.nextafter(a,math.inf),1-a))
    best=None
    for t,w in ts:
        tp=fp=fn=tn=0
        for r in data:
            y=int(r['y']); p=float(r['s'])>=t
            if y and p:tp+=1
            elif y:fn+=1
            elif p:fp+=1
            else:tn+=1
        key=(Fraction(2*tp,max(1,2*tp+fp+fn)),Fraction(tp,max(1,tp+fn)),w,-t)
        if best is None or key>best[0]:best=(key,t)
    return best[1]
def main():
    frozen=load(RUN/'frozen.json'); manifest=load(RUN/'result/manifest.json'); checks=0
    for path,h in frozen['dependencies'].items():assert digest(Path(path))==h; checks+=1
    for path,h in manifest.items():assert digest(RUN/path)==h; checks+=1
    # Numpy is used only to decode numeric cache; scalar equations and scan are separate.
    import numpy as np
    names=load(OLD/'input/input_mapping.json')['file_name']; vc=np.load(OLD/'semantic/view_cosines.npy',allow_pickle=False)
    xi={n:[float(v) for v in vc[j,0,:]]+[max(float(vc[j,k,t]) for k in range(1,5)) for t in range(8)] for j,n in enumerate(names)}
    labels=load(ROOT/'train/train_image.json'); fold={r['file_name']:int(r['fold']) for r in csvrows(ROOT/'data/n3_20260820/official1100_grouped_folds.csv')}; result=load(RUN/'result/report.json')
    roles={}; maxdiff=0.
    for hp in sorted((OLD/'heads/S16').glob('*.json')):
        head=load(hp); seen=csvrows(RUN/'roles'/f'{hp.stem}.csv'); train=head['train_members']; o=head['outer']; i=head['inner'] if head['kind']=='inner' else None
        assert set(train)=={n for n in names if fold[n]!=o and fold[n]!=i}; assert len(train)==len(set(train))
        assert {r['file_name'] for r in seen}=={n for n in names if fold[n]==(i if i is not None else o)}
        pos=sum(labels[n] for n in train); offset=math.log(pos/(len(train)-pos)); roles[hp.stem]={}
        for r in seen:
            n=r['file_name']; z=math.fsum((xi[n][j]-head['scaler']['mean'][j])/head['scaler']['scale'][j]*head['coef'][0][j] for j in range(16))+head['intercept'][0]
            diff=max(abs(z-float(r['logit'])),abs(scalar_sigmoid(z)-float(r['raw'])),abs(scalar_sigmoid(z-offset)-float(r['corrected'])))
            maxdiff=max(maxdiff,diff); assert diff<=1e-12; assert abs(float(r['training_prior'])-pos/len(train))<1e-15
            roles[hp.stem][n]=r; checks+=1
    for arm in ('raw','corrected'):
        out=csvrows(RUN/'result'/f'{arm}_outer_predictions.csv'); assert len(out)==1100 and len({r['file_name'] for r in out})==1100
        for o in range(5):
            pool=[{'s':r[arm],'y':labels[n]} for i in range(5) if i!=o for n,r in roles[f'S16_inner_o{o}_i{i}'].items()]
            t=scan(pool); chosen=result['decisions'][o]['arms'][arm]['threshold']; assert t==chosen
            # Independent scalar scores must also produce the exact selected threshold decisions.
            for r in out:
                if int(r['fold'])!=o:continue
                n=r['file_name']; assert float(r['score'])==float(roles[f'S16_outer_o{o}'][n][arm]); assert int(r['pred'])==int(float(r['score'])>=t); assert int(r['true_label'])==labels[n]; checks+=1
        c={k:sum(int(r['true_label'])==y and int(r['pred'])==p for r in out) for k,y,p in [('tp',1,1),('fp',0,1),('fn',1,0),('tn',0,0)]}
        assert all(c[k]==result['arms'][arm]['overall'][k] for k in c); checks+=1
    report={'pass':True,'checks':checks,'scalar_max_abs_diff':maxdiff,'scope':'cache/head scoring and selection; no new backbone extraction or production model acceptance'}
    with (RUN/'acceptance.json').open('x',encoding='utf-8') as f:json.dump(report,f,indent=2)
    print(json.dumps(report))
if __name__=='__main__':main()
