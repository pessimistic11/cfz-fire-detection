"""F0 prepare/evaluate. Fixed mean; no fitting, search, GPU or old runner."""
from __future__ import annotations
import itertools
import json
import math
import platform
import sys
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from scripts.s16_prior_correction_20261006 import dependencies as detector_dependencies
from .common import (PROJECT, SOURCE, RECOVERED, N3, CORE, SEEDS, OWN_SOURCE_FILES,
                     IntegrityError, sha, check_hash, read, write, rows, csvwrite,
                     unique_members, valid_scores, confusion, derived, fusion, gate, role_ids)
from .threshold import select

MANIFEST_SHA = 'cfc5e60234163794a04f6ceb756faa03613d7237e6db459acf1e93aef703480a'
SCOPE = '来源隔离内部验证，反复研究过的数据；非独立盲测、非官方测试成绩'

def inputs():
    labels = read(PROJECT/'train/train_image.json')
    if any(type(y) is not int or y not in (0,1) for y in labels.values()):
        raise IntegrityError('Official label type')
    table = rows(PROJECT/'data/n3_20260820/official1100_grouped_folds.csv')
    names = read(SOURCE/'input/input_mapping.json')['file_name']
    unique_members(names, labels, 'official map')
    unique_members([r['file_name'] for r in table], names, 'source CSV')
    if len(names) != 1100 or sum(labels.values()) != 864:
        raise IntegrityError('Official counts')
    fold = {r['file_name']:int(r['fold']) for r in table}
    fam = {r['file_name']:r['source_family'] for r in table}
    image_sha = {r['file_name']:r['sha256'] for r in table}
    if set(fold.values()) != set(range(5)) or any(int(r['label']) != labels[r['file_name']] for r in table):
        raise IntegrityError('Fold/label mapping')
    return labels, names, fold, fam, image_sha

def features(names, image_sha):
    meta = read(SOURCE/'semantic/extraction_meta.json')
    if meta['file_order'] != names or meta['members_sha256'] != image_sha:
        raise IntegrityError('Feature mapping or image hashes')
    cos = np.load(SOURCE/'semantic/view_cosines.npy', allow_pickle=False)
    if cos.shape != (1100,5,8) or cos.dtype != np.float32 or not np.isfinite(cos).all():
        raise IntegrityError('Corrupt feature cache')
    return np.concatenate((cos[:,0,:], cos[:,1:,:].max(axis=1)), axis=1).astype(np.float64)

def role_members(names, fold, outer, inner):
    excluded = {outer} if inner is None else {outer,inner}
    if outer not in range(5) or (inner is not None and (inner not in range(5) or inner == outer)):
        raise IntegrityError('Invalid role')
    return ([n for n in names if fold[n] not in excluded],
            [n for n in names if fold[n] == (outer if inner is None else inner)])

def validate_detector(role, outer, inner, names, fold, image_sha, label_sha):
    train, score = role_members(names, fold, outer, inner)
    group = f'E{outer}' if inner is None else 'D'+''.join(map(str,sorted((outer,inner))))
    single = []
    for seed in SEEDS:
        task = 'YN_'+group+'_seed'+str(seed)
        base = SOURCE/'tasks'/task
        c, m = read(base/'completion.json'), read(base/'train_manifest.json')
        unique_members(c['train_members'],train,task)
        unique_members(list(c['train_members_sha256']),train,task+' image hashes')
        unique_members(list(c['members']),train,task+' labeled members')
        if c['task_id'] != task or m['task_id'] != task or m['train_members_n'] != len(train):
            raise IntegrityError('Detector task identity/count')
        expected_image_sha = {n:image_sha[n] for n in train}
        if c['train_members_sha256'] != expected_image_sha or m['train_members_sha256'] != expected_image_sha:
            raise IntegrityError('Detector training image hashes')
        for n in train:
            if c['members'][n] != {'image_sha256':image_sha[n], 'label_sha256':label_sha[Path(n).stem+'.txt']}:
                raise IntegrityError('Detector training label hashes')
        if c['manifest_sha256'] != sha(base/'train_manifest.json') or c['last_pt_sha256'] != m['last_pt_sha256']:
            raise IntegrityError('Completion/manifest identity')
        if c['frozen_protocol_sha256'] != sha(SOURCE/'protocol/frozen_protocol.json') or m['frozen_protocol_sha256'] != c['frozen_protocol_sha256']:
            raise IntegrityError('Detector protocol')
        p = base/'scores'/f'{role}.csv'
        sm = read(p.with_suffix('.meta.json'))
        check_hash(p, sm['csv_sha256'])
        if sm['last_pt_sha256'] != c['last_pt_sha256'] or sm['task_id'] != task or sm['role_id'] != role:
            raise IntegrityError('Score/model binding')
        unique_members(sm['score_files'],score,'score manifest')
        single.append(valid_scores(rows(p),score))
    agg = SOURCE/'tasks/scores'/f'YN_{role}.csv'
    am = read(agg.with_suffix('.meta.json'))
    check_hash(agg,am['csv_sha256'])
    if am['role_id'] != role or am['n_files'] != len(score) or len(am['seeds']) != 3:
        raise IntegrityError('Seed aggregation metadata')
    for j, record in enumerate(am['seeds']):
        task = 'YN_'+group+'_seed'+str(SEEDS[j])
        if record['task_id'] != task or record['seed'] != SEEDS[j] or record['csv_sha256'] != sha(SOURCE/'tasks'/task/'scores'/f'{role}.csv'):
            raise IntegrityError('Seed aggregation binding')
    values = valid_scores(rows(agg),score)
    maxdiff = max(abs(values[n]-float(np.mean([d[n] for d in single],dtype=np.float64))) for n in score)
    if maxdiff > 1e-12:
        raise IntegrityError('Three-seed recompute mismatch')
    return values, maxdiff

def validate_head(role, outer, inner, names, fold, x):
    hpath = SOURCE/'heads/S16'/f'S16_{role}.json'
    h = read(hpath); train, score = role_members(names,fold,outer,inner)
    unique_members(h['train_members'],train,'head train')
    unique_members(h['score_members'],score,'head score')
    expected_sources = sorted(set(fold[n] for n in train))
    if h['classes'] != [0,1] or sorted(h['member_sources']) != expected_sources or h['outer'] != outer or h['inner'] != inner or h['branch'] != 'S16':
        raise IntegrityError('Head identity/classes/sources')
    if h['n_train'] != len(train) or h['n_score'] != len(score) or h['frozen_protocol_sha256'] != sha(SOURCE/'protocol/frozen_protocol.json'):
        raise IntegrityError('Head counts/protocol')
    index = {n:i for i,n in enumerate(names)}
    xt = x[[index[n] for n in h['train_members']]]
    sc = h['scaler']; mean=np.asarray(sc['mean']); var=np.asarray(sc['var']); scale=np.asarray(sc['scale'])
    if mean.shape != (16,) or scale.shape != (16,) or np.any(scale <= 0) or sc['n_features_in'] != 16:
        raise IntegrityError('Scaler shape')
    if np.max(np.abs(xt.mean(axis=0)-mean)) > 1e-12 or np.max(np.abs(xt.var(axis=0)-var)) > 1e-12:
        raise IntegrityError('Training-only scaler mismatch')
    if np.max(np.abs(scale-np.where(var == 0,1,np.sqrt(var)))) > 1e-12:
        raise IntegrityError('Scaler scale mismatch')
    saved = np.load(hpath.with_name(hpath.stem+'_scores.npy'),allow_pickle=True)
    if saved.ndim != 2 or saved.shape[1] != 2:
        raise IntegrityError('Head saved score shape')
    values = valid_scores([{'file_name':str(n), 'score':float(s)} for n,s in saved],score)
    xs = x[[index[n] for n in h['score_members']]]
    z = ((xs-mean)/scale) @ np.asarray(h['coef'][0]) + h['intercept'][0]
    raw = np.empty_like(z); positive = z >= 0
    raw[positive] = 1/(1+np.exp(-z[positive])); e=np.exp(z[~positive]);raw[~positive]=e/(1+e)
    maxdiff = max(abs(values[n]-float(raw[j])) for j,n in enumerate(h['score_members']))
    if maxdiff > 1e-12:
        raise IntegrityError('S16 head recompute')
    return values, maxdiff

def verified_roles():
    labels,names,fold,fam,image_sha = inputs()
    x = features(names,image_sha); label_sha=read(SOURCE/'input/labels_sha256.json')
    roles, detail = {}, []
    for o,i,r in role_ids():
        yn, yd = validate_detector(r,o,i,names,fold,image_sha,label_sha)
        s16, sd = validate_head(r,o,i,names,fold,x)
        roles[r] = [{'file_name':n, 'fold':fold[n], 'source_family':fam[n], 'true_label':labels[n],
                     'yn_score':yn[n], 's16_score':s16[n], 'score':fusion(yn[n],s16[n])} for n in sorted(yn)]
        detail.append({'role_id':r, 'outer':o, 'inner':i, 'score_fold':o if i is None else i,
                       'n_train':len(role_members(names,fold,o,i)[0]), 'n_score':len(yn),
                       'yn_recompute_max_diff':yd, 's16_recompute_max_diff':sd})
    return labels,names,fold,fam,roles,detail

def verify_prepared(run_root):
    f = read(run_root/'prepared.json')
    if f['formula'] != '(YN_score + uncorrected_S16_score) / 2' or f['candidate'] != 'F0':
        raise IntegrityError('Fixed protocol changed')
    for path,digest in f['dependencies'].items():
        check_hash(path,digest)
    for o in range(5):
        detector_dependencies.verify(SOURCE,f['detector_bindings'][str(o)]['inner'])
        detector_dependencies.verify(SOURCE,f['detector_bindings'][str(o)]['outer'])
    return f

def prepare(run_root):
    run_root=Path(run_root)
    if run_root.exists():
        if (run_root/'prepared.json').exists():
            verify_prepared(run_root)
            print('REUSED prepared, hashes valid')
            return read(run_root/'prepared.json')
        raise FileExistsError('Existing unfinished run preserved; choose a new attempt')
    manifest=RECOVERED/'matrix_results_20261003_members.json'
    check_hash(manifest,MANIFEST_SHA)
    entries=read(manifest)['members']; archive={}
    for r in entries:
        if r['path'] in archive:
            raise IntegrityError('Recovered manifest duplicate')
        archive[r['path']]=r['sha256']
    dep={str(p):h for p,h in CORE.items()}
    for p,h in CORE.items():check_hash(p,h)
    bindings={}; rels={'input/input_mapping.json','input/labels_sha256.json','input/members_sha256.json',
                      'semantic/extraction_meta.json','semantic/view_cosines.npy','protocol/frozen_protocol.json',
                      'evaluation/ablation_YN.csv','evaluation/ablation_S16.csv'}
    for o in range(5):
        bindings[str(o)]={'inner':detector_dependencies.bind(SOURCE,'YN',o,'inner'),
                          'outer':detector_dependencies.bind(SOURCE,'YN',o,'outer')}
        rels.update(bindings[str(o)]['inner']);rels.update(bindings[str(o)]['outer'])
    for o,i,r in role_ids():
        rels.update({f'heads/S16/S16_{r}.json',f'heads/S16/S16_{r}_scores.npy',f'tasks/scores/YN_{r}.meta.json'})
    for rel in sorted(rels):
        p=SOURCE/rel; expected=archive.get('run_attempt2/'+rel)
        if expected is None:raise IntegrityError('Dependency absent from authenticated archive: '+rel)
        check_hash(p,expected);dep[str(p)]=expected
    dep[str(manifest)]=MANIFEST_SHA
    for name in OWN_SOURCE_FILES:
        p=Path(__file__).parent/name;dep[str(p)]=sha(p)
    p=PROJECT/'scripts/s16_prior_correction_20261006/dependencies.py';dep[str(p)]=sha(p)
    p=PROJECT/'configs/image_classifier_20261001/protocol.json';dep[str(p)]=sha(p)
    labels,names,fold,fam,image_sha=inputs()
    for n in names:
        p=PROJECT/'train/images'/n;check_hash(p,image_sha[n]);dep[str(p)]=image_sha[n]
    if read(SOURCE/'input/members_sha256.json') != image_sha:
        raise IntegrityError('Training preparation member hashes')
    _,_,_,_,roles,details=verified_roles()
    import sklearn
    prepared={'schema_version':1,'candidate':'F0','formula':'(YN_score + uncorrected_S16_score) / 2',
              'fit_count':0,'source_root':str(SOURCE),'n_inner_roles':20,'n_outer_roles':5,
              'threshold_rule':'exact F1, Recall, widest score-free interval, lower representative; >=',
              'gate_f1':'0.894130','dependencies':dep,'detector_bindings':bindings,'roles':details,
              'environment':{'python':sys.version,'platform':platform.platform(),'numpy':np.__version__,'sklearn':sklearn.__version__},
              'scope':SCOPE,'known_evaluation_exposure':'P3, S16 correction and pooled-label fusion oracle already studied; fixed F0 chosen before this nested evaluation',
              'code_ownership':'Production/predict/package extensions are separately frozen; these seven evaluation modules are sealed here'}
    write(run_root/'prepared.json',prepared)
    write(run_root/'protocol.json',{k:prepared[k] for k in ['schema_version','candidate','formula','threshold_rule','gate_f1','scope','known_evaluation_exposure']})
    print('PREPARED',len(dep),'dependencies, 20 inner+5 outer; no new fit')
    return prepared

def metric_rows(data):
    c=confusion([int(r['true_label']) for r in data],[int(r['pred']) for r in data])
    result=derived(c);y=[int(r['true_label']) for r in data];scores=[float(r['score']) for r in data]
    both=set(y)=={0,1}
    result.update(roc_auc=float(roc_auc_score(y,scores)) if both else None,
                  pr_auc=float(average_precision_score(y,scores)) if both else None,
                  auc_applicable=both, f1_applicable=sum(y)>0)
    return result

def select_outer(roles, outer, labels=None, column='score'):
    pool=[r for i in range(5) if i!=outer for r in roles[f'inner_o{outer}_i{i}']]
    unique_members([r['file_name'] for r in pool], [r['file_name'] for r in pool], 'inner pool')
    y=[int((labels[r['file_name']] if labels is not None else r['true_label'])) for r in pool]
    return select([float(r[column]) for r in pool],y)

def source_resampling(data,n3):
    a=[];b=[]
    for o in range(5):
        subset=[r for r in data if int(r['fold'])==o]
        a.append(confusion([int(r['true_label']) for r in subset],[int(r['pred']) for r in subset]))
        b.append(confusion([int(r['true_label']) for r in subset],[n3[r['file_name']] for r in subset]))
    vals=[]
    for draw in itertools.product(range(5),repeat=5):
        aa={k:sum(a[i][k] for i in draw) for k in a[0]};bb={k:sum(b[i][k] for i in draw) for k in b[0]}
        da,db=derived(aa),derived(bb)
        if da['f1'] is None or db['f1'] is None:vals.append(None)
        else:vals.append(da['f1']-db['f1'])
    valid=[v for v in vals if v is not None]
    q=np.quantile(np.asarray(valid,dtype=np.float64),[0.025,0.975],method='linear')
    return {'draws':3125,'valid_draws':len(valid),'not_applicable_draws':len(vals)-len(valid),
            'delta_f1_mean':float(np.mean(valid)), 'delta_f1_interval_95':[float(x) for x in q],
            'positive_delta_fraction':sum(x>0 for x in valid)/len(valid),
            'note':'Exhaustive five-family sampling with replacement; only five families, auxiliary evidence; N3 calibration protocol differs'}, vals

def evaluate(run_root):
    run_root=Path(run_root);prepared=verify_prepared(run_root)
    if (run_root/'evaluation').exists():
        manifest=read(run_root/'evaluation/manifest.json')
        for rel,d in manifest.items():check_hash(run_root/rel,d)
        print('REUSED completed evaluation, hashes valid')
        return read(run_root/'evaluation/report.json')
    labels,names,fold,fam,roles,details=verified_roles()
    baseline={b:{r['file_name']:r for r in rows(SOURCE/'evaluation'/f'ablation_{b}.csv')} for b in ('YN','S16')}
    results={b:[] for b in ('F0','YN','S16')};decisions=[];inner_rows=[]
    for o in range(5):
        for i in range(5):
            if i!=o:
                inner_rows.extend({'outer':o,'inner':i,**r} for r in roles[f'inner_o{o}_i{i}'])
        decision={'outer':o,'arms':{},'prepared_sha256':sha(run_root/'prepared.json'),
                  'inner_dependency_sha256':sha(SOURCE/f'heads/S16/S16_inner_o{o}_i{(o+1)%5}.json'),
                  'dependency_binding':prepared['detector_bindings'][str(o)],'outer_labels_flipped_unchanged':True}
        flipped={n:(1-y if fold[n]==o else y) for n,y in labels.items()}
        for arm,column in [('F0','score'),('YN','yn_score'),('S16','s16_score')]:
            chosen=select_outer(roles,o,labels,column)
            if chosen != select_outer(roles,o,flipped,column):raise IntegrityError('Outer-label leakage')
            decision['arms'][arm]=chosen
            t=chosen['threshold']
            for r in roles[f'outer_o{o}']:
                rr={**r,'score':float(r[column]),'threshold':t,'pred':int(float(r[column])>=t)}
                if arm!='F0':
                    old=baseline[arm][r['file_name']]
                    if rr['pred'] != int(old['pred']) or rr['threshold'] != float(old['threshold']) or rr['score'] != float(old['score']):
                        raise IntegrityError('Single-branch anchor mismatch '+arm)
                results[arm].append(rr)
        write(run_root/f'selection/outer{o}.json',decision);decisions.append(decision)
    for arm,data in results.items():
        unique_members([r['file_name'] for r in data],names,arm+' outer coverage')
        csvwrite(run_root/'evaluation'/('outer_predictions.csv' if arm=='F0' else f'control_{arm}.csv'),data)
    csvwrite(run_root/'evaluation/inner_scores.csv',inner_rows)
    n3={r['file_name']:int(float(r['ensemble_score'])>=0.03267567345) for r in rows(N3)}
    n3c=confusion([labels[n] for n in names],[n3[n] for n in names])
    if n3c != {'tp':818,'fp':158,'fn':46,'tn':78}:raise IntegrityError('N3 anchor')
    data=results['F0'];disputes=set(read(PROJECT/'configs/image_classifier_20261001/protocol.json')['label_disputes'])
    migration=[];counts={'FP_to_TN':0,'TN_to_FP':0,'FN_to_TP':0,'TP_to_FN':0,'unchanged':0}
    for r in data:
        y,p,old=int(r['true_label']),int(r['pred']),n3[r['file_name']]
        tag='unchanged'
        if old!=p:tag={ (0,1,0):'FP_to_TN',(0,0,1):'TN_to_FP',(1,0,1):'FN_to_TP',(1,1,0):'TP_to_FN'}[(y,old,p)]
        counts[tag]+=1;migration.append({**r,'n3_pred':old,'migration_vs_n3':tag})
    csvwrite(run_root/'evaluation/error_migration.csv',migration)
    boot,draws=source_resampling(data,n3)
    write(run_root/'evaluation/source_resampling_3125.json',{'summary':boot,'delta_f1_by_lexicographic_draw':draws})
    overall=metric_rows(data);passing=gate(overall)
    report={'candidate':'F0','formula':prepared['formula'],'overall':overall,
            'per_source':{str(o):metric_rows([r for r in data if r['fold']==o]) for o in range(5)},
            'controls':{arm:{'overall':metric_rows(results[arm]),'per_source':{str(o):metric_rows([r for r in results[arm] if r['fold']==o]) for o in range(5)}} for arm in ('YN','S16')},
            'migration_vs_n3':counts,'n3_anchor':derived(n3c),
            'n3_protocol_note':'Historical pooled OOF global threshold vs F0 outer-specific inner OOF; screening not strict matched-protocol significance proof',
            'exclude_disputed':metric_rows([r for r in data if r['file_name'] not in disputes]),'disputed_files':sorted(disputes),
            'source_resampling':boot,'role_recompute':details,'gate_pass':passing,'gate_f1':0.894130,
            'scope':SCOPE,'pooled_auc_note':'Mixed role score scales; pooled AUC diagnostic, per-source AUC primary',
            'no_extra_gate':'Recall, FP and source F1 are report only; no veto thresholds',
            'prepared_sha256':sha(run_root/'prepared.json')}
    write(run_root/'evaluation/report.json',report)
    write(run_root/'evaluation/gate.json',{'gate_pass':passing,'overall':overall,'status':'PENDING_INDEPENDENT_ACCEPTANCE'})
    if passing:
        cal=select([r['score'] for r in data],[int(r['true_label']) for r in data])
        write(run_root/'evaluation/production_calibration.json',{
            'candidate':'F0','threshold':cal['threshold'],'confusion':cal['confusion'],'threshold_rule':prepared['threshold_rule'],
            'n':1100,'score_source':'Fixed F0 source OOF from Eo YN + outer S16; each image excluded from both base models',
            'scores_sha256':sha(run_root/'evaluation/outer_predictions.csv'),'prepared_sha256':sha(run_root/'prepared.json'),
            'scope':'Final production calibration only; confusion is NOT generalization performance',
            'status':'REQUIRES_INDEPENDENT_ACCEPTANCE_AND_FINAL_FIT','decision':cal})
    seal={}
    for p in sorted((run_root/'evaluation').iterdir()):
        if p.is_file():seal[p.relative_to(run_root).as_posix()]=sha(p)
    for o in range(5):p=run_root/f'selection/outer{o}.json';seal[p.relative_to(run_root).as_posix()]=sha(p)
    write(run_root/'evaluation/manifest.json',seal)
    print('EVALUATED',json.dumps({'overall':overall,'gate_pass':passing,'status':'PENDING_INDEPENDENT_ACCEPTANCE'}))
    return report
