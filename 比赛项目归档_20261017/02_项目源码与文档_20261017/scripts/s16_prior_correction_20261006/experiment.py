"""CPU-only freeze/evaluate with immutable P3 inputs. No old runner imports."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import sys
from fractions import Fraction
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

PROJECT = Path(__file__).resolve().parents[2]
RECOVERED = Path('F:/AI/fire_project/runs/metric_advancement_cloud_results_20261003')
SOURCE = RECOVERED/'extracted/run_attempt2'
OUTPUT = Path('F:/AI/fire_project/runs/s16_prior_correction_20261006/attempt2')
PROTOCOL = PROJECT/'docs/coordination/S16训练先验校正冻结协议_工程修订1_20261006.md'
N3 = Path('F:/AI/fire_project/c_drive_archive_20260830/runs/n3_20260820/recovered/extracted/n3_runs_20260820/calibration/pooled_oof_predictions.csv')
CORE = {
    PROJECT/'train/train_image.json': '47bdc7d7bcd4a94d8bdb532e25722121b6e36746a1dd2718f0aa620e957b6c4c',
    PROJECT/'train/train_coco.json': '990a3853354b03ed626e8226fa0565792af9239d580a82c38cb81194125c8e33',
    PROJECT/'data/n3_20260820/official1100_grouped_folds.csv': '30b9510b4b0f81cf6a1bcdbf41cdc71374090a78d6965c4cbc24c0c7e6b3a55d',
    N3: 'dcecd4abb0adf8ea61d521d63317dc43d5824665a6a1baa65d5d0c2943bf88d0',
}
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()
def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def write(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as f: json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
def rows(path):
    with open(path,encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def csvwrite(path,data):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    with Path(path).open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
def check_hash(path,expected):
    if sha(path)!=expected: raise ValueError('SHA mismatch: '+str(path))
def sigmoid(z):
    z=np.asarray(z,dtype=np.float64); out=np.empty_like(z); pos=z>=0
    out[pos]=1/(1+np.exp(-z[pos])); e=np.exp(z[~pos]); out[~pos]=e/(1+e)
    return out
def prior_shift(head,labels):
    ys=[labels[n] for n in head['train_members']]; p=sum(ys); n=len(ys)
    if p==0 or p==n: raise ValueError('Single-class training prior')
    return p/n, math.log(p/(n-p))
def counts(labels,preds):
    return {k:int(sum(y==a and p==b for y,p in zip(labels,preds))) for k,a,b in [('tp',1,1),('fp',0,1),('fn',1,0),('tn',0,0)]}
def fractions(c):
    return Fraction(2*c['tp'],max(1,2*c['tp']+c['fp']+c['fn'])),Fraction(c['tp'],max(1,c['tp']+c['fn']))
def select(scores,labels):
    scores=np.asarray(scores,dtype=np.float64); labels=np.asarray(labels,dtype=np.int64)
    if scores.ndim!=1 or len(scores)!=len(labels) or not len(scores) or set(labels)!={0,1}: raise ValueError('Invalid calibration pool')
    if not np.isfinite(scores).all() or scores.min()<0 or scores.max()>1: raise ValueError('Invalid scores')
    u=np.unique(scores); candidates=[(float(u[0])/2,float(u[0]),'all_positive')]
    for lo,hi in zip(u[:-1],u[1:]):
        t=float((lo+hi)/2); candidates.append((t if t>lo else float(hi),float(hi-lo),'middle'))
    hi=float(u[-1]); t=(hi+1)/2 if hi<1 else float(np.nextafter(1.,np.inf))
    if t<=hi: t=float(np.nextafter(hi,np.inf))
    candidates.append((t,1-hi,'all_negative'))
    best=None
    for t,width,kind in candidates:
        c=counts(labels,(scores>=t).astype(int)); f,r=fractions(c); key=(f,r,width,-t)
        if best is None or key>best[0]: best=(key,{'threshold':t,'plateau_width':width,'kind':kind,'confusion':c})
    return {**best[1],'n_candidates':len(candidates)}
def metrics(data):
    y=[int(r['true_label']) for r in data]; p=[int(r['pred']) for r in data]; c=counts(y,p); f,r=fractions(c)
    both=set(y)=={0,1}; negatives=c['tn']+c['fp']; positives=c['tp']+c['fn']
    return {**c,'n':len(y),'f1':float(f) if positives else None,'recall':float(r) if positives else None,
            'specificity':c['tn']/negatives if negatives else None,
            'roc_auc':float(roc_auc_score(y,[float(x['score']) for x in data])) if both else None,
            'pr_auc':float(average_precision_score(y,[float(x['score']) for x in data])) if both else None}
def load_inputs():
    lab=read(PROJECT/'train/train_image.json'); tab=rows(PROJECT/'data/n3_20260820/official1100_grouped_folds.csv')
    fold={r['file_name']:int(r['fold']) for r in tab}; fam={r['file_name']:r['source_family'] for r in tab}
    names=read(SOURCE/'input/input_mapping.json')['file_name']
    if len(names)!=1100 or len(set(names))!=1100 or set(names)!=set(lab) or set(lab)!=set(fold): raise ValueError('Member mapping')
    if names!=read(SOURCE/'semantic/extraction_meta.json')['file_order']: raise ValueError('Feature order')
    vc=np.load(SOURCE/'semantic/view_cosines.npy',allow_pickle=False)
    if vc.shape!=(1100,5,8) or vc.dtype!=np.float32 or not np.isfinite(vc).all(): raise ValueError('Feature cache')
    x=np.concatenate((vc[:,0,:],vc[:,1:,:].max(axis=1)),axis=1).astype(np.float64)
    return lab,fold,fam,names,x
def head_paths():
    return sorted((SOURCE/'heads/S16').glob('*.json'))
def freeze():
    if OUTPUT.exists(): raise FileExistsError('Run exists; preserve it')
    for p,h in CORE.items(): check_hash(p,h)
    members=read(RECOVERED/'matrix_results_20261003_members.json')['members']
    known={r['path']:r['sha256'] for r in members}
    needed=[SOURCE/'input/input_mapping.json',SOURCE/'semantic/extraction_meta.json',SOURCE/'semantic/view_cosines.npy',SOURCE/'evaluation/ablation_S16.csv',SOURCE/'protocol/frozen_protocol.json']
    hp=head_paths()
    if len(hp)!=25: raise ValueError('Expected25heads')
    for p in hp: needed.extend([p,p.with_name(p.stem+'_scores.npy')])
    dep={}
    for p in needed:
        rel=p.relative_to(RECOVERED/'extracted').as_posix()
        if rel not in known: raise ValueError('Not in authenticated recovered manifest '+rel)
        check_hash(p,known[rel]); dep[str(p)]=known[rel]
    for p in list(Path(__file__).parent.glob('*.py'))+[PROTOCOL,RECOVERED/'matrix_results_20261003_members.json',PROJECT/'configs/image_classifier_20261001/protocol.json']:
        dep[str(p)]=sha(p)
    dep.update({str(p):h for p,h in CORE.items()})
    lab,fold,_,names,x=load_inputs(); validated=[]
    for p in hp:
        h=read(p); o=h['outer']; i=h['inner'] if h['kind']=='inner' else None
        train=[n for n in names if fold[n]!=o and fold[n]!=i]; score=[n for n in names if fold[n]==(i if i is not None else o)]
        if set(h['train_members'])!=set(train) or set(h['score_members'])!=set(score) or len(h['train_members'])!=len(train) or len(h['score_members'])!=len(score): raise ValueError('Head leakage/duplicates')
        if sorted(h['member_sources'])!=sorted(set(fold[n] for n in train)) or h['classes']!=[0,1]: raise ValueError('Head training sources/classes')
        if h['frozen_protocol_sha256']!=sha(SOURCE/'protocol/frozen_protocol.json'): raise ValueError('Head protocol')
        scaler=h['scaler']; xt=x[[names.index(n) for n in h['train_members']]]
        if np.max(np.abs(xt.mean(axis=0)-scaler['mean']))>1e-12 or np.max(np.abs(xt.var(axis=0)-scaler['var']))>1e-12: raise ValueError('Scaler recompute')
        pi,_=prior_shift(h,lab); validated.append({'head':str(p),'pi':pi,'n_train':len(train),'n_score':len(score)})
    import sklearn
    write(OUTPUT/'frozen.json',{'protocol_sha256':sha(PROTOCOL),'dependencies':dep,'heads':validated,'environment':{'python':sys.version,'platform':platform.platform(),'numpy':np.__version__,'sklearn':sklearn.__version__},'reference_prior':0.5,'candidate_f1_gate':0.894130,'known_evaluation_exposure':'P3 results and post-hoc oracle inspired selection; not blind'})
    print('FROZEN',len(dep),'dependencies,25heads')
def verify_freeze():
    f=read(OUTPUT/'frozen.json')
    for p,h in f['dependencies'].items(): check_hash(p,h)
    return f
def evaluate():
    verify_freeze()
    if (OUTPUT/'result').exists(): raise FileExistsError('Result exists, no overwrite')
    lab,fold,fam,names,x=load_inputs(); idx={n:i for i,n in enumerate(names)}; role={}; agreement=0.
    for p in head_paths():
        h=read(p); mn=h['score_members']; xi=x[[idx[n] for n in mn]]
        z=((xi-np.array(h['scaler']['mean']))/np.array(h['scaler']['scale']))@np.array(h['coef'][0])+h['intercept'][0]
        raw=sigmoid(z); pi,offset=prior_shift(h,lab); corrected=sigmoid(z-offset)
        saved=dict(np.load(p.with_name(p.stem+'_scores.npy'),allow_pickle=True).tolist())
        if set(saved)!=set(mn): raise ValueError('Saved scores mapping')
        diff=max(abs(float(raw[j])-float(saved[n])) for j,n in enumerate(mn)); agreement=max(agreement,diff)
        if diff>1e-12: raise ValueError('Head probability recompute')
        data=[{'file_name':n,'logit':float(z[j]),'raw':float(raw[j]),'corrected':float(corrected[j]),'training_prior':pi} for j,n in enumerate(mn)]
        role[p.stem]={r['file_name']:r for r in data}; csvwrite(OUTPUT/'roles'/f'{p.stem}.csv',data)
    out={'raw':[],'corrected':[]}; decisions=[]
    for o in range(5):
        d={'outer':o,'arms':{},'outer_labels_flipped_unchanged':True}
        for arm in out:
            pool=[]
            for i in range(5):
                if i!=o: pool.extend(role[f'S16_inner_o{o}_i{i}'].values())
            if {r['file_name'] for r in pool}!={n for n in names if fold[n]!=o} or len(pool)!=sum(fold[n]!=o for n in names): raise ValueError('Inner coverage')
            decision=select([r[arm] for r in pool],[lab[r['file_name']] for r in pool]); d['arms'][arm]=decision
            flipped={n:(1-y if fold[n]==o else y) for n,y in lab.items()}
            if decision!=select([r[arm] for r in pool],[flipped[r['file_name']] for r in pool]): raise ValueError('Threshold leakage')
            for i in range(5):
                if i!=o:
                    h=read(SOURCE/'heads/S16'/f'S16_inner_o{o}_i{i}.json')
                    if prior_shift(h,lab)!=prior_shift(h,flipped): raise ValueError('Prior leakage')
            h=read(SOURCE/'heads/S16'/f'S16_outer_o{o}.json')
            if prior_shift(h,lab)!=prior_shift(h,flipped): raise ValueError('Outer prior leakage')
            for r in role[f'S16_outer_o{o}'].values():
                n=r['file_name']; s=r[arm]; t=decision['threshold']
                out[arm].append({'file_name':n,'fold':o,'source_family':fam[n],'true_label':lab[n],'score':s,'threshold':t,'pred':int(s>=t)})
        decisions.append(d)
    original={r['file_name']:r for r in rows(SOURCE/'evaluation/ablation_S16.csv')}
    for r in out['raw']:
        old=original[r['file_name']]
        if r['pred']!=int(old['pred']) or abs(r['score']-float(old['score']))>1e-12 or abs(r['threshold']-float(old['threshold']))>1e-12: raise ValueError('Baseline reproduction')
    n3={r['file_name']:int(float(r['ensemble_score'])>=0.03267567345) for r in rows(N3)}
    raw={r['file_name']:r['pred'] for r in out['raw']}; disputes=set(read(PROJECT/'configs/image_classifier_20261001/protocol.json')['label_disputes'])
    report={'raw_recompute_max_abs_diff':agreement,'arms':{},'decisions':decisions,'scope':'source-isolated internal validation, not blind or official','n3_protocol_note':'N3 historical pooled OOF threshold; current nested inner thresholds differ'}
    for arm,data in out.items():
        if len(data)!=1100 or len({r['file_name'] for r in data})!=1100: raise ValueError('Outer coverage')
        csvwrite(OUTPUT/'result'/f'{arm}_outer_predictions.csv',data)
        report['arms'][arm]={'overall':metrics(data),'per_source':{str(o):metrics([r for r in data if r['fold']==o]) for o in range(5)},'exclude_disputed':metrics([r for r in data if r['file_name'] not in disputes])}
    migration=[]
    for r in out['corrected']:
        n=r['file_name']; migration.append({**r,'raw_pred':raw[n],'n3_pred':n3[n]})
    csvwrite(OUTPUT/'result/error_migration.csv',migration)
    c=report['arms']['corrected']['overall']; ok=Fraction(2*c['tp'],2*c['tp']+c['fp']+c['fn'])>=Fraction(894130,1000000)
    report['verdict']='QUALIFIED_PENDING_ACCEPTANCE' if ok else 'KEEP_N3'; report['pooled_auc_note']='Pooled AUC diagnostic only: role score scales vary'
    write(OUTPUT/'result/report.json',report)
    write(OUTPUT/'result/manifest.json',{str(p.relative_to(OUTPUT)):sha(p) for p in sorted(OUTPUT.rglob('*')) if p.is_file()})
    print(report['verdict'],json.dumps({k:v['overall'] for k,v in report['arms'].items()}))
if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('stage',choices=['freeze','evaluate','verify']); args=parser.parse_args()
    {'freeze':freeze,'evaluate':evaluate,'verify':verify_freeze}[args.stage]()
