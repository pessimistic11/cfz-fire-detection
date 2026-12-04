"""Independent acceptance: scalar head equations, brute-force threshold scan.

Does not import pipeline or threshold. Decodes numeric cache with NumPy only;
all selection, membership, detector aggregation and counts are reimplemented.
"""
from __future__ import annotations
import csv
import hashlib
import itertools
import json
import math
from fractions import Fraction
from pathlib import Path
from .common import PROJECT, SOURCE, N3, SEEDS, IntegrityError

def load(p):
    def hook(pairs):
        d={}
        for k,v in pairs:
            if k in d:raise IntegrityError('Duplicate JSON key')
            d[k]=v
        return d
    return json.loads(Path(p).read_text(encoding='utf-8'),object_pairs_hook=hook)

def csvrows(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def require(condition,message):
    if not condition:raise IntegrityError('Independent acceptance: '+message)

def counts(data,t=None):
    result={'tp':0,'fp':0,'fn':0,'tn':0}
    for r in data:
        y=int(r['y']);p=int(float(r['s'])>=t) if t is not None else int(r['p'])
        result[('tp' if p else 'fn') if y else ('fp' if p else 'tn')]+=1
    return result

def scan(scores,labels):
    """Brute force every plateau, unlike grouped incremental main scanner."""
    require(len(scores)==len(labels) and len(scores)>0 and set(labels)=={0,1},'calibration classes')
    u=sorted(set(float(s) for s in scores))
    require(all(math.isfinite(s) and 0<=s<=1 for s in u),'finite scores')
    ts=[(u[0]/2,u[0])]
    for a,b in zip(u[:-1],u[1:]):
        t=(a+b)/2;ts.append((t if t>a else b,b-a))
    a=u[-1];t=(a+1)/2;ts.append((t if t>a else math.nextafter(a,math.inf),1-a))
    data=[{'y':int(y),'s':float(s)} for s,y in zip(scores,labels)];best=None
    for t,w in ts:
        c=counts(data,t)
        key=(Fraction(2*c['tp'],max(1,2*c['tp']+c['fp']+c['fn'])),Fraction(c['tp'],c['tp']+c['fn']),w,-t)
        if best is None or key>best[0]:best=(key,t,c)
    return {'threshold':best[1],'confusion':best[2]}

def expected_dependency_paths(outer,inner):
    """Independent derivation; no helper imports that could repeat its bug."""
    role=f'outer_o{outer}' if inner is None else f'inner_o{outer}_i{inner}'
    group=f'E{outer}' if inner is None else 'D'+''.join(str(x) for x in sorted((outer,inner)))
    out={f'tasks/scores/YN_{role}.csv'}
    for seed in SEEDS:
        base=f'tasks/YN_{group}_seed{seed}'
        out.update({f'{base}/completion.json',f'{base}/train_manifest.json',f'{base}/train/weights/last.pt',
                    f'{base}/scores/{role}.csv',f'{base}/scores/{role}.meta.json'})
    return out

def score_dict(p,expected):
    rs=csvrows(p);ns=[r['file_name'] for r in rs]
    require(len(ns)==len(set(ns)) and set(ns)==set(expected) and len(ns)==len(expected),'scored members')
    result={r['file_name']:float(r['score']) for r in rs}
    require(all(math.isfinite(v) and 0<=v<=1 for v in result.values()),'scored values')
    return result

def sigmoid(z):
    if z>=0:return 1/(1+math.exp(-z))
    e=math.exp(z);return e/(1+e)

def _save(p,d):
    Path(p).parent.mkdir(parents=True,exist_ok=True)
    with Path(p).open('x',encoding='utf-8') as f:json.dump(d,f,indent=2,ensure_ascii=False,allow_nan=False)

def accept(run_root):
    run_root=Path(run_root)
    if (run_root/'acceptance.json').exists():
        a=load(run_root/'acceptance.json');v=load(run_root/'evaluation/verdict.json')
        require(v['acceptance_sha256']==digest(run_root/'acceptance.json'),'completed acceptance identity')
        for p,h in a['accepted_output_hashes'].items():require(digest(run_root/p)==h,'completed output mutated')
        for p,h in load(run_root/'prepared.json')['dependencies'].items():require(digest(p)==h,'completed input mutated')
        print('REUSED completed independent acceptance, hashes valid')
        return a
    frozen=load(run_root/'prepared.json');report=load(run_root/'evaluation/report.json');checks=0
    require(frozen['candidate']=='F0' and frozen['formula']=='(YN_score + uncorrected_S16_score) / 2','candidate contract')
    for p,h in frozen['dependencies'].items():require(digest(p)==h,'dependency mutated '+p);checks+=1
    manifest=load(run_root/'evaluation/manifest.json')
    for p,h in manifest.items():require(digest(run_root/p)==h,'evaluation mutated '+p);checks+=1
    labels=load(PROJECT/'train/train_image.json')
    table=csvrows(PROJECT/'data/n3_20260820/official1100_grouped_folds.csv')
    fold={r['file_name']:int(r['fold']) for r in table};fam={r['file_name']:r['source_family'] for r in table};ih={r['file_name']:r['sha256'] for r in table}
    require(all(type(y) is int and y in (0,1) for y in labels.values()),'official binary types')
    require(set(labels)==set(fold) and len(labels)==1100 and sum(labels.values())==864,'official coverage')
    names=load(SOURCE/'input/input_mapping.json')['file_name']
    require(len(names)==1100 and len(set(names))==1100 and set(names)==set(labels),'feature member mapping')
    em=load(SOURCE/'semantic/extraction_meta.json')
    require(em['file_order']==names and em['members_sha256']==ih,'feature provenance')
    import numpy as np
    vc=np.load(SOURCE/'semantic/view_cosines.npy',allow_pickle=False)
    require(vc.shape==(1100,5,8) and vc.dtype==np.float32 and np.isfinite(vc).all(),'feature cache')
    features={n:[float(x) for x in vc[j,0,:]]+[max(float(vc[j,k,t]) for k in range(1,5)) for t in range(8)] for j,n in enumerate(names)}
    lh=load(SOURCE/'input/labels_sha256.json');roles={};maxdiff=0.
    for o in range(5):
        expected_inner=set()
        for i in range(5):
            if i!=o:expected_inner.update(expected_dependency_paths(o,i))
        for kind,expected in [('inner',expected_inner),('outer',expected_dependency_paths(o,None))]:
            binding=frozen['detector_bindings'][str(o)][kind]
            require(set(binding)==expected,'Dij vs Eo dependency binding')
            for p,h in binding.items():require(digest(SOURCE/p)==h,'real bound model identity');checks+=1
        for i in [j for j in range(5) if j!=o]+[None]:
            role=f'outer_o{o}' if i is None else f'inner_o{o}_i{i}'
            excluded={o} if i is None else {o,i};train={n for n in names if fold[n] not in excluded}
            scored={n for n in names if fold[n]==(o if i is None else i)}
            group=f'E{o}' if i is None else 'D'+''.join(str(v) for v in sorted((o,i)))
            singles=[]
            for seed in SEEDS:
                task='YN_'+group+'_seed'+str(seed);base=SOURCE/'tasks'/task
                c=load(base/'completion.json');m=load(base/'train_manifest.json')
                require(len(c['train_members'])==len(train) and len(set(c['train_members']))==len(train) and set(c['train_members'])==train,'detector exclusion/duplicates')
                require(set(c['members'])==train and c['train_members_sha256']=={n:ih[n] for n in train} and m['train_members_sha256']==c['train_members_sha256'],'detector member hashes')
                require(m['train_members_n']==len(train) and m['epochs_done']==50,'actual detector training contract')
                require(c['manifest_sha256']==digest(base/'train_manifest.json') and c['last_pt_sha256']==digest(base/'train/weights/last.pt') and m['last_pt_sha256']==c['last_pt_sha256'],'actual weight/manifest hash')
                for n in train:
                    require(c['members'][n]=={'image_sha256':ih[n],'label_sha256':lh[Path(n).stem+'.txt']},'training label hash');checks+=1
                p=base/'scores'/f'{role}.csv';sm=load(p.with_suffix('.meta.json'))
                require(sm['last_pt_sha256']==c['last_pt_sha256'] and sm['csv_sha256']==digest(p) and sm['role_id']==role,'model/score chain')
                require(len(sm['score_files'])==len(scored) and set(sm['score_files'])==scored,'single-score source role')
                singles.append(score_dict(p,scored));checks+=5
            yn=score_dict(SOURCE/'tasks/scores'/f'YN_{role}.csv',scored)
            hp=SOURCE/'heads/S16'/f'S16_{role}.json';head=load(hp)
            require(len(head['train_members'])==len(train) and len(set(head['train_members']))==len(train) and set(head['train_members'])==train,'head exclusion/duplicates')
            require(len(head['score_members'])==len(scored) and set(head['score_members'])==scored and head['classes']==[0,1],'head score/classes')
            require(sorted(head['member_sources'])==sorted(set(fold[n] for n in train)),'head source role')
            for j in range(16):
                mean=math.fsum(features[n][j] for n in head['train_members'])/len(train)
                var=math.fsum((features[n][j]-mean)**2 for n in head['train_members'])/len(train)
                require(abs(mean-head['scaler']['mean'][j])<=1e-12 and abs(var-head['scaler']['var'][j])<=1e-12,'independent train-only scaler');checks+=1
            arr=np.load(hp.with_name(hp.stem+'_scores.npy'),allow_pickle=True)
            require(len(arr)==len(scored) and len({str(r[0]) for r in arr})==len(scored) and {str(r[0]) for r in arr}==scored,'saved head members')
            s16={str(n):float(s) for n,s in arr};roles[role]={}
            for n in sorted(scored):
                z=math.fsum((features[n][j]-head['scaler']['mean'][j])/head['scaler']['scale'][j]*head['coef'][0][j] for j in range(16))+head['intercept'][0]
                diff=max(abs(sigmoid(z)-s16[n]),abs(math.fsum(d[n] for d in singles)/3-yn[n]))
                maxdiff=max(maxdiff,diff);require(diff<=1e-12,'independent scalar score')
                roles[role][n]={'YN':yn[n],'S16':s16[n],'F0':(yn[n]+s16[n])/2};checks+=1
    inner_saved=csvrows(run_root/'evaluation/inner_scores.csv')
    require(len(inner_saved)==4400 and len({(int(r['outer']),int(r['inner']),r['file_name']) for r in inner_saved})==4400,'inner prediction coverage')
    for r in inner_saved:
        o,i=int(r['outer']),int(r['inner']);n=r['file_name'];role=f'inner_o{o}_i{i}'
        require(fold[n]==i and int(r['true_label'])==labels[n] and r['source_family']==fam[n],'inner prediction mapping')
        require(float(r['score'])==roles[role][n]['F0'] and float(r['yn_score'])==roles[role][n]['YN'] and float(r['s16_score'])==roles[role][n]['S16'],'saved inner scores');checks+=1
    outputs={};anchors={b:{r['file_name']:r for r in csvrows(SOURCE/'evaluation'/f'ablation_{b}.csv')} for b in ['YN','S16']}
    for arm in ['F0','YN','S16']:
        p=run_root/'evaluation'/('outer_predictions.csv' if arm=='F0' else f'control_{arm}.csv')
        out=csvrows(p);require(len(out)==1100 and len({r['file_name'] for r in out})==1100 and {r['file_name'] for r in out}==set(labels),'outer prediction coverage')
        for o in range(5):
            pool=[(n,d[arm]) for i in range(5) if i!=o for n,d in roles[f'inner_o{o}_i{i}'].items()]
            require({n for n,s in pool}=={n for n in names if fold[n]!=o} and len(pool)==len(set(n for n,s in pool)),'threshold pool separation')
            sel=scan([s for n,s in pool],[labels[n] for n,s in pool])
            chosen=load(run_root/f'selection/outer{o}.json')['arms'][arm]
            require(sel['threshold']==chosen['threshold'] and sel['confusion']==chosen['confusion'],'independent threshold equality')
            flip={n:1-y if fold[n]==o else y for n,y in labels.items()}
            require(scan([s for n,s in pool],[flip[n] for n,s in pool])==sel,'outer-label perturbation')
            for r in out:
                if int(r['fold'])!=o:continue
                n=r['file_name'];score=roles[f'outer_o{o}'][n][arm]
                require(fold[n]==o and int(r['true_label'])==labels[n] and r['source_family']==fam[n],'outer mapping')
                require(float(r['score'])==score and float(r['threshold'])==sel['threshold'] and int(r['pred'])==int(score>=sel['threshold']),'outer score/prediction')
                require(float(r['yn_score'])==roles[f'outer_o{o}'][n]['YN'] and float(r['s16_score'])==roles[f'outer_o{o}'][n]['S16'],'outer component fields')
                if arm!='F0':
                    old=anchors[arm][n];require(int(r['pred'])==int(old['pred']) and float(r['score'])==float(old['score']) and float(r['threshold'])==float(old['threshold']),'single-branch anchor')
                checks+=1
        c=counts([{'y':labels[r['file_name']],'p':int(r['pred'])} for r in out])
        claimed=report['overall'] if arm=='F0' else report['controls'][arm]['overall']
        require(all(c[k]==claimed[k] for k in c),'integer confusion')
        outputs[arm]=out;checks+=1
    f0=outputs['F0'];c=counts([{'y':int(r['true_label']),'p':int(r['pred'])} for r in f0])
    passing=Fraction(2*c['tp'],2*c['tp']+c['fp']+c['fn'])>=Fraction(894130,1000000)
    require(passing==report['gate_pass'],'screening gate')
    production_sha=None
    if passing:
        pc=load(run_root/'evaluation/production_calibration.json')
        sel=scan([float(r['score']) for r in f0],[int(r['true_label']) for r in f0])
        require(pc['threshold']==sel['threshold'] and pc['confusion']==sel['confusion'],'production source-OOF calibration')
        require(pc['n']==1100 and pc['scores_sha256']==digest(run_root/'evaluation/outer_predictions.csv') and 'NOT generalization' in pc['scope'],'calibration provenance/claim')
        production_sha=digest(run_root/'evaluation/production_calibration.json');checks+=3
    else:require(not (run_root/'evaluation/production_calibration.json').exists(),'failed candidate must not get production calibration')
    n3={r['file_name']:int(float(r['ensemble_score'])>=0.03267567345) for r in csvrows(N3)}
    fa=[];nb=[]
    for o in range(5):
        sub=[r for r in f0 if int(r['fold'])==o]
        fa.append(counts([{'y':int(r['true_label']),'p':int(r['pred'])} for r in sub]))
        nb.append(counts([{'y':int(r['true_label']),'p':n3[r['file_name']]} for r in sub]))
    saved_boot=load(run_root/'evaluation/source_resampling_3125.json');bd=saved_boot['delta_f1_by_lexicographic_draw']
    require(len(bd)==3125,'family resampling count')
    for j,draw in enumerate(itertools.product(range(5),repeat=5)):
        ca={k:sum(fa[i][k] for i in draw) for k in fa[0]};cb={k:sum(nb[i][k] for i in draw) for k in nb[0]}
        if ca['tp']+ca['fn']==0 or cb['tp']+cb['fn']==0:require(bd[j] is None,'single-class resample handling')
        else:
            delta=2*ca['tp']/(2*ca['tp']+ca['fp']+ca['fn'])-2*cb['tp']/(2*cb['tp']+cb['fp']+cb['fn'])
            require(abs(delta-bd[j])<1e-15,'paired family resampling');checks+=1
    # AUC/report recomputation uses sklearn as a metric library, never main helpers.
    from sklearn.metrics import roc_auc_score,average_precision_score
    for o in range(5):
        sub=[r for r in f0 if int(r['fold'])==o]; ys=[int(r['true_label']) for r in sub];ss=[float(r['score']) for r in sub]
        cl=report['per_source'][str(o)]
        if len(set(ys))<2:require(cl['roc_auc'] is None and cl['pr_auc'] is None and cl['f1'] is None,'all-negative source metrics')
        else:require(abs(cl['roc_auc']-roc_auc_score(ys,ss))<1e-15 and abs(cl['pr_auc']-average_precision_score(ys,ss))<1e-15,'source AUC')
        checks+=1
    acceptance={'pass':True,'checks':checks,'scalar_max_abs_diff':maxdiff,'candidate':'F0','screening_gate_pass':passing,
                'accepted_output_hashes':manifest,'prepared_sha256':digest(run_root/'prepared.json'),
                'scope':'Independent membership, hashes, scalar reuse, threshold, prediction, source AUC, family resampling and conditional production OOF calibration; no production backbone inference claim'}
    _save(run_root/'acceptance.json',acceptance)
    verdict={'verdict':'QUALIFIED_FOR_FINAL_FIT' if passing else 'KEEP_N3','candidate':'F0','gate_pass':passing,'acceptance_pass':True,
             'overall':report['overall'],'scope':report['scope'],'production_calibration_sha256':production_sha,
             'acceptance_sha256':digest(run_root/'acceptance.json'),'prepared_sha256':digest(run_root/'prepared.json'),
             'default_model':'N3 remains unchanged','new_gpu_training':0,'official_test_inference':False}
    _save(run_root/'evaluation/verdict.json',verdict)
    print(json.dumps(verdict,ensure_ascii=False))
    return acceptance
