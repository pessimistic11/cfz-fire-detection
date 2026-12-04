from __future__ import annotations

import argparse
import copy
import random
import time
from pathlib import Path
import numpy as np

from scripts.image_classifier_20261001.common import (
    complete_stage,new_stage,protocol_hash,read_json,read_csv,sha256,verified_stage,write_json,write_csv,
)
from scripts.image_classifier_20261001.metrics import choose_threshold
from scripts.local_fire_patch_r1_20261001 import runner as local
from scripts.local_fire_patch_r1_20261001.acceptance import metrics,compare_dict

PRIOR=local.ROOT
ROOT=Path('F:/AI/fire_project/runs/dino_hard_negative_patch_20261001')
BUNDLE=local.BUNDLE


def fixed_protocol():
    p=local.fixed_protocol()
    p.update(experiment='dino_training_only_hard_negative_20261001',
             negative_patches='16 uniform plus 16 highest seed-logit excluding uniform; one replacement pass',
             negative_uniform_count=16,negative_hard_count=16,mining_passes=1,
             mining_seed='sealed prior exact corresponding train-member head, never full-data head',
             mining_order='FP64 unsquashed logit descending, patch index ascending',
             calibration_change=False,aggregation_change=False,gpu_forward_required=False,
             evaluation_budget_seconds=1800,verification_budget_seconds=1800,
             validation_claim='source-isolated internal validation on repeatedly studied data; fixed training-only hard-negative replacement')
    return p


def source_hashes():
    paths=[Path(__file__),Path(__file__).parent/'__init__.py',Path(local.__file__),
           Path('scripts/local_fire_patch_r1_20261001/acceptance.py')]
    paths += [Path('scripts/image_classifier_20261001')/name for name in ['common.py','evaluation.py','metrics.py']]
    return {str(path.resolve()):sha256(path) for path in paths}


def prepare(root=ROOT):
    rows,p,oldinputs=local.context(PRIOR);verified_stage(PRIOR)
    if read_json('configs/hard_negative_patch_20261001/protocol.json')!=fixed_protocol():
        raise ValueError('new protocol differs from implementation')
    stage=new_stage(Path(root)/'preparation')
    if any(len(r['valid_indices'])<32 for r in rows if r['label']==0):
        raise ValueError('actual negative images cannot preserve the old 32-patch budget')
    seeds=[]
    for outer in range(5):
        for inner in [i for i in range(5) if i!=outer]+[None]:
            train,held=local.partition(rows,outer,inner)
            path=PRIOR/'evaluation'/f'fold{outer}'/('outer.json' if inner is None else f'inner{inner}.json')
            seed=read_json(path);validate_seed(rows,train,seed)
            if seed['held_names']!=[rows[i]['file_name'] for i in held]: raise ValueError('old seed held-member mismatch')
            seeds.append({'outer':outer,'inner':inner,'path':str(path),'sha256':sha256(path),
                          'training_images':len(train),'seed_patch_count':seed['head']['patch_sample_count']})
    inputs={'protocol':protocol_hash(fixed_protocol()),'source_hashes':source_hashes(),
            'prior_root_seal':sha256(PRIOR/'complete.json'),'prior_feature_seal':sha256(PRIOR/'features/complete.json'),
            'prior_members':sha256(PRIOR/'preparation/members.json'),'seeds':seeds,
            'labels':sha256(Path('train/train_image.json')),'coco':sha256(Path('train/train_coco.json')),
            'plan_sha256':sha256('docs/coordination/DINO训练侧困难负区域验证计划_20261001.md')}
    write_json(stage/'protocol.json',fixed_protocol());write_json(stage/'members.json',rows)
    write_json(stage/'input_record.json',inputs)
    complete_stage(stage,inputs)
    return {'prepared':str(stage),'images':len(rows),'seeds_verified':len(seeds),'new_gpu_forward':False}


def context(root):
    stage=Path(root)/'preparation';inputs=read_json(stage/'input_record.json');verified_stage(stage,inputs)
    if inputs['source_hashes']!=source_hashes() or inputs['protocol']!=protocol_hash(fixed_protocol()):
        raise ValueError('frozen code or protocol changed')
    for path,key in [(PRIOR/'complete.json','prior_root_seal'),(PRIOR/'features/complete.json','prior_feature_seal'),
                     (PRIOR/'preparation/members.json','prior_members'),(Path('train/train_image.json'),'labels'),
                     (Path('train/train_coco.json'),'coco'),(Path('docs/coordination/DINO训练侧困难负区域验证计划_20261001.md'),'plan_sha256')]:
        if sha256(path)!=inputs[key]:raise ValueError('frozen input reference changed: '+str(path))
    for seed in inputs['seeds']:
        if sha256(seed['path'])!=seed['sha256']:raise ValueError('initial mining head changed')
    return read_json(stage/'members.json'),read_json(stage/'protocol.json'),inputs


def cache(rows):
    oldinputs=read_json(PRIOR/'preparation/input_record.json')
    return local.load_features(PRIOR,rows,oldinputs)


def validate_seed(rows,train,seed):
    names=[rows[i]['file_name'] for i in train]
    if seed['train_names']!=names:raise ValueError('mining seed must have exactly the current training members')
    actual=seed['head']['training_patch_members']
    if [r['file_name'] for r in actual]!=names:raise ValueError('seed patch/scaler members disagree')
    for i,r in zip(train,actual):
        if r['label']!=rows[i]['label'] or r['indices']!=rows[i]['train_indices']:
            raise ValueError('seed label/patch supervision differs from frozen uniform protocol')
    if seed['head']['classes']!=[0,1]:raise ValueError('invalid seed class order')


def logits(values,head,reference=False):
    values=np.asarray(values,dtype=np.float64)
    mean,scale,coef=[np.asarray(head[k],dtype=np.float64) for k in ['mean','scale','coef']]
    if values.ndim!=2 or values.shape[1]!=len(coef) or not np.isfinite(values).all():
        raise ValueError('invalid mining features')
    if (scale<=0).any() or not np.isfinite(np.r_[mean,scale,coef,head['intercept']]).all():
        raise ValueError('invalid mining head')
    result=((values-mean)/scale)@coef+head['intercept'] if reference else values@(coef/scale)+head['intercept']-mean@(coef/scale)
    if not np.isfinite(result).all():raise ValueError('nonfinite mining logits')
    return result


def select_negative(valid,scores,uniform_count=16,hard_count=16):
    if len(set(valid))!=len(valid) or not valid:raise ValueError('invalid valid-patch list')
    scores=np.asarray(scores,dtype=np.float64)
    if scores.shape!=(len(valid),) or not np.isfinite(scores).all():raise ValueError('invalid mining scores')
    uniform=[valid[j] for j in np.linspace(0,len(valid)-1,min(uniform_count,len(valid)),dtype=int)]
    positions=np.lexsort((np.asarray(valid,dtype=int),-scores))
    candidates=[int(valid[j]) for j in positions if valid[j] not in uniform]
    hard=candidates[:hard_count]
    selected=sorted(uniform+hard)
    if len(set(selected))!=len(selected) or len(selected)!=min(uniform_count+hard_count,len(valid)):
        raise ValueError('negative patch replacement budget mismatch')
    return selected,uniform,hard


def mine(tokens,rows,train,seed,p,reference=False):
    validate_seed(rows,train,seed)
    changed=list(rows);audit=[]
    for i in train:
        row=rows[i]
        if row['label']!=0:continue
        valid=row['valid_indices'];values=logits(tokens[i,valid],seed['head'],reference=reference)
        selected,uniform,hard=select_negative(valid,values,p['negative_uniform_count'],p['negative_hard_count'])
        if len(selected)!=len(row['train_indices']):raise ValueError('per-image patch count changed')
        changed[i]={**row,'train_indices':selected};byindex=dict(zip(valid,map(float,values)))
        audit.append({'file_name':row['file_name'],'uniform_indices':uniform,'hard_indices':hard,'selected_indices':selected,
                      'uniform_logits':[byindex[j] for j in uniform],'hard_logits':[byindex[j] for j in hard],
                      'seed_logit_max':float(values.max()),'valid_patches':len(valid)})
    return changed,audit


def seed_for(inputs,outer,inner):
    matches=[r for r in inputs['seeds'] if r['outer']==outer and r['inner']==inner]
    if len(matches)!=1:raise ValueError('ambiguous/missing mining seed')
    return matches[0]


def build_verdict(predictions,baseline,p):
    old={r['file_name']:r for r in baseline}
    if len(old)!=len(baseline) or set(old)!={r['file_name'] for r in predictions}:raise ValueError('baseline members mismatch')
    for row in predictions:
        b=old[row['file_name']]
        if int(b['true_label'])!=int(row['true_label']) or b['source_family']!=row['source_family'] or int(b['fold'])!=int(row['fold']):
            raise ValueError('baseline source/label mismatch')
    candidate,reference=metrics(predictions),metrics(predictions,old)
    if tuple(reference[n] for n in ['tp','fp','fn','tn'])!=(818,158,46,78):raise ValueError('N3 confusion anchor failed')
    families=[];nonworse=0;matrix=[]
    for fold in range(5):
        part=[r for r in predictions if int(r['fold'])==fold];a,b=metrics(part),metrics(part,old)
        applicable=bool(a['positive'] and a['negative'])
        nonworse+=int(applicable and a['f1']>=b['f1'])
        families.append({'fold':fold,'source_family':part[0]['source_family'],'candidate':a,'n3':b,'gate_applicable':applicable})
        matrix.append([[a[n] for n in ['tp','fp','fn','tn']],[b[n] for n in ['tp','fp','fn','tn']]])
    rng=random.Random(20261001);values=[];matrix=np.asarray(matrix,dtype=np.int64)
    for _ in range(2000):
        counts=matrix[[rng.randrange(5) for _ in range(5)]].sum(axis=0)
        a,b=counts[0],counts[1]
        if a[0]+a[2] and b[0]+b[2]:
            values.append(float(2*a[0]/(2*a[0]+a[1]+a[2])-2*b[0]/(2*b[0]+b[1]+b[2])))
    values.sort();interval=[values[int(len(values)*.025)],values[min(len(values)-1,int(len(values)*.975))]] if values else None
    gates={'f1':candidate['f1']>=p['gate_f1'],'recall':candidate['recall']>=p['recall_floor'],
           'fewer_fp':candidate['fp']<p['gate_fp_exclusive'],'families':nonworse>=p['gate_nonworse_families']}
    transitions={'FP_to_TN':0,'TN_to_FP':0,'FN_to_TP':0,'TP_to_FN':0}
    for r in predictions:
        y=int(r['true_label']);before=int(old[r['file_name']]['pred']);after=int(r['pred'])
        if y==0 and before==1 and after==0:transitions['FP_to_TN']+=1
        if y==0 and before==0 and after==1:transitions['TN_to_FP']+=1
        if y==1 and before==0 and after==1:transitions['FN_to_TP']+=1
        if y==1 and before==1 and after==0:transitions['TP_to_FN']+=1
    sensitivity=[r for r in predictions if r['file_name'] not in p['label_disputes']]
    return {'candidate':candidate,'n3_reference':reference,'families':families,'nonworse_mixed_families':nonworse,
            'gates':gates,'metric_gates_pass':all(gates.values()),'transitions':transitions,
            'excluding_label_disputes':{'candidate':metrics(sensitivity),'n3':metrics(sensitivity,old)},
            'source_bootstrap':{'resamples':2000,'valid':len(values),'seed':20261001,'delta_f1_95_ci':interval,
                                'caution':'five previously studied sources and different N3 threshold protocol; descriptive only'},
            'comparison_disclosure':'N3 pooled global OOF threshold vs nested source thresholds; not independent blind test'}


def evaluate(root=ROOT):
    root=Path(root);rows,p,inputs=context(root);local.versions(local.HEAD_VERSIONS)
    stage_inputs={'preparation':sha256(root/'preparation/complete.json'),'baseline':sha256(BUNDLE/'baseline.csv')}
    if (root/'evaluation/complete.json').exists():
        verified_stage(root/'evaluation',stage_inputs);return {'reused':True,**read_json(root/'evaluation/verdict.json')}
    tokens=cache(rows);stage=new_stage(root/'evaluation');start=time.monotonic();fits=0
    try:
        predictions=[]
        for outer in range(5):
            fold=new_stage(stage/f'fold{outer}');train,held=local.partition(rows,outer);inner_scores={}
            for inner in [i for i in range(5) if i!=outer]+[None]:
                if time.monotonic()-start>p['evaluation_budget_seconds']:raise TimeoutError('evaluation budget exceeded')
                current_train,val=local.partition(rows,outer,inner)
                seedref=seed_for(inputs,outer,inner);seed=read_json(seedref['path'])
                changed,mining=mine(tokens,rows,current_train,seed,p)
                head=local.fit_local(tokens,changed,current_train,p);fits+=1
                if head['patch_sample_count']!=seed['head']['patch_sample_count']:raise ValueError('total training budget changed')
                scores,peaks=local.score_images(tokens,rows,val,head)
                saved={'train_names':[rows[i]['file_name'] for i in current_train],
                       'held_names':[rows[i]['file_name'] for i in val],'mining_seed':seedref,'mining':mining,'head':head,
                       'predictions':[{'file_name':rows[i]['file_name'],'score':s,'peak_patch':j} for i,s,j in zip(val,scores,peaks)]}
                write_json(fold/('outer.json' if inner is None else f'inner{inner}.json'),saved)
                if inner is not None:inner_scores.update(zip(val,scores))
                else:
                    if set(inner_scores)!=set(train):raise ValueError('inner OOF coverage mismatch')
                    cal=choose_threshold([rows[i]['label'] for i in train],[inner_scores[i] for i in train],p['recall_floor'])
                    foldrows=[{'file_name':rows[i]['file_name'],'true_label':rows[i]['label'],'fold':outer,
                               'source_family':rows[i]['source_family'],'score':s,'threshold':cal['threshold'],
                               'pred':int(s>=cal['threshold']),'peak_patch':j} for i,s,j in zip(val,scores,peaks)]
                    write_json(fold/'calibration.json',{**cal,'predictions':[{'file_name':rows[i]['file_name'],
                               'label':rows[i]['label'],'score':inner_scores[i]} for i in train]})
                    write_csv(fold/'predictions.csv',foldrows);predictions.extend(foldrows)
                print('HARD_NEGATIVE_FIT',outer,inner,'train',len(current_train),'negative_mined',len(mining),flush=True)
        if len(predictions)!=1100 or len({r['file_name'] for r in predictions})!=1100:raise ValueError('outer coverage invalid')
        predictions.sort(key=lambda r:r['file_name']);baseline=read_csv(BUNDLE/'baseline.csv')
        result=build_verdict(predictions,baseline,p)
        result.update(verdict='CANDIDATE_METRIC_PASS_PENDING_INFERENCE' if result['metric_gates_pass'] else 'KEEP_N3',
                      fit_count=fits,seconds=time.monotonic()-start,default_submission='N3',
                      gpu_forward=False,mining_passes=1,head_packages=local.HEAD_VERSIONS)
        old={r['file_name']:r for r in baseline};migration=[]
        for row in predictions:
            label=row['true_label'];b=old[row['file_name']];before=('TP' if label else 'FP') if int(b['pred']) else ('FN' if label else 'TN')
            after=('TP' if label else 'FP') if row['pred'] else ('FN' if label else 'TN')
            migration.append({**row,'n3_score':b['ensemble_score'],'n3_pred':int(b['pred']),'transition':before+'_to_'+after})
        write_json(stage/'verdict.json',result);write_csv(stage/'outer_predictions.csv',predictions)
        write_csv(stage/'error_migration.csv',migration);complete_stage(stage,stage_inputs);return result
    except Exception as e:
        write_json(stage/'failed.json',{'type':type(e).__name__,'message':str(e),'fits_completed':fits});raise


def verify(root=ROOT):
    root=Path(root);rows,p,inputs=context(root);verified_stage(root/'evaluation');tokens=cache(rows)
    stage=new_stage(root/'verification');start=time.monotonic();checks=[];allouter=[]
    try:
        for outer in range(5):
            train,held=local.partition(rows,outer);inner_scores={}
            for inner in [i for i in range(5) if i!=outer]+[None]:
                if time.monotonic()-start>p['verification_budget_seconds']:raise TimeoutError('verification budget exceeded')
                tr,val=local.partition(rows,outer,inner);folder=root/'evaluation'/f'fold{outer}'
                saved=read_json(folder/('outer.json' if inner is None else f'inner{inner}.json'))
                assert saved['train_names']==[rows[i]['file_name'] for i in tr]
                assert saved['held_names']==[rows[i]['file_name'] for i in val]
                ref=seed_for(inputs,outer,inner);assert saved['mining_seed']==ref;seed=read_json(ref['path'])
                changed,recomputed=mine(tokens,rows,tr,seed,p,reference=True)
                for actual,expected in zip(saved['mining'],recomputed):
                    for key in ['file_name','uniform_indices','hard_indices','selected_indices','valid_patches']:
                        assert actual[key]==expected[key],(outer,inner,key)
                    for key in ['uniform_logits','hard_logits','seed_logit_max']:
                        np.testing.assert_allclose(actual[key],expected[key],rtol=0,atol=1e-10)
                assert len(saved['mining'])==len(recomputed)
                x,y,w,members=local.train_matrix(tokens,changed,tr);head=saved['head']
                assert members==head['training_patch_members']
                total=float(w.sum());mean=(w@x)/total;delta=x-mean
                var=np.einsum('i,ij,ij->j',w,delta,delta)/total;scale=np.sqrt(var);scale[scale==0]=1
                np.testing.assert_allclose(mean,head['mean'],rtol=1e-10,atol=1e-10)
                np.testing.assert_allclose(scale,head['scale'],rtol=1e-10,atol=1e-10)
                assert abs(total-head['weighted_n_samples'])<1e-7
                assert head['patch_sample_count']==seed['head']['patch_sample_count']
                del x,y,w,delta
                scores,_=local.score_images(tokens,rows,val,head,reference=True)
                assert [r['file_name'] for r in saved['predictions']]==saved['held_names']
                np.testing.assert_allclose(scores,[r['score'] for r in saved['predictions']],rtol=0,atol=1e-10)
                if inner is not None:
                    inner_scores.update(zip(val,[r['score'] for r in saved['predictions']]))
                else:
                    cal=choose_threshold([rows[i]['label'] for i in train],[inner_scores[i] for i in train],p['recall_floor'])
                    expected=read_json(folder/'calibration.json');assert cal=={k:expected[k] for k in cal}
                    current=read_csv(folder/'predictions.csv')
                    for i,row,stored_score in zip(val,current,saved['predictions']):
                        assert row['file_name']==rows[i]['file_name'] and int(row['true_label'])==rows[i]['label']
                        assert int(row['fold'])==outer and row['source_family']==rows[i]['source_family']
                        assert float(row['score'])==stored_score['score']
                        assert float(row['threshold'])==cal['threshold'] and int(row['pred'])==int(float(row['score'])>=cal['threshold'])
                    allouter.extend(current)
                checks.append({'outer':outer,'inner':inner,'training_images':len(tr),'validation_images':len(val),
                               'seed_members_verified':True,'mining_ranking_recomputed':True,'weighted_scaler_and_scores_verified':True})
                print('HARD_NEGATIVE_VERIFY',outer,inner,flush=True)
        allouter.sort(key=lambda r:r['file_name'])
        assert len(allouter)==1100 and len({r['file_name'] for r in allouter})==1100
        assert allouter==read_csv(root/'evaluation/outer_predictions.csv')
        recomputed=build_verdict(allouter,read_csv(BUNDLE/'baseline.csv'),p);stored=read_json(root/'evaluation/verdict.json')
        compare_dict(recomputed['candidate'],stored['candidate']);assert recomputed['gates']==stored['gates']
        assert recomputed['families']==stored['families'] and recomputed['source_bootstrap']==stored['source_bootstrap']
        assert recomputed['excluding_label_disputes']==stored['excluding_label_disputes']
        # Separate plain integer confusion and F1/recall equations, independent of the summary helper.
        counts={'tp':0,'fp':0,'fn':0,'tn':0}
        for row in allouter:
            y=int(row['true_label']);pred=int(row['pred']);counts[('tp' if y else 'fp') if pred else ('fn' if y else 'tn')]+=1
        assert counts=={k:stored['candidate'][k] for k in counts}
        assert 2*counts['tp']/(2*counts['tp']+counts['fp']+counts['fn'])==stored['candidate']['f1']
        assert counts['tp']/(counts['tp']+counts['fn'])==stored['candidate']['recall']
        report={'verified':True,'fits':len(checks),'checks':checks,'confusion':counts,'seconds':time.monotonic()-start,
                'scope':'recompute seed membership, expanded FP64 mining logits, selected patches, weighted moments, explicit model scores, thresholds and integer metrics; no LR refitting',
                'metrics_and_bootstrap':'summary helper rechecked; integer confusion/F1/recall separately counted',
                'default_submission':'N3','official_labels_unchanged':True}
        write_json(stage/'verification.json',report);complete_stage(stage,{'evaluation_seal':sha256(root/'evaluation/complete.json')});return report
    except Exception as e:
        write_json(stage/'failed.json',{'type':type(e).__name__,'message':str(e)});raise


def engineering(root=ROOT):
    root=Path(root);rows,p,inputs=context(root);verified_stage(root/'verification');stage=new_stage(root/'engineering_checks')
    verified_stage(PRIOR/'smoke');smoke=read_json(PRIOR/'smoke/smoke.json')
    byname={r['file_name']:r for r in rows};selected=[byname[n] for n in smoke['file_names']]
    a=np.load(PRIOR/'smoke/batched.npy',allow_pickle=False)[:,1:,:]
    b=np.load(PRIOR/'smoke/single.npy',allow_pickle=False)[:,1:,:];checks=[]
    for i,row in enumerate(selected):
        folder=root/'evaluation'/f"fold{row['fold']}";head=read_json(folder/'outer.json')['head']
        threshold=read_json(folder/'calibration.json')['threshold']
        x,_=local.score_images(a,selected,[i],head);y,_=local.score_images(b,selected,[i],head,reference=True)
        if int(x[0]>=threshold)!=int(y[0]>=threshold):raise ValueError('real single/batch labels disagree')
        checks.append({'file_name':row['file_name'],'labels_identical':True,'score_abs_difference':abs(x[0]-y[0])})
    reused=evaluate(root);assert reused['reused']
    report={'passed':True,'real_images':len(checks),'checks':checks,'new_gpu_forward':False,
            'evaluation_reused_without_new_fits':True,'token_source':'sealed prior real encoder single/batch/reload arrays',
            'model_source':'new held-source outer heads reloaded from disk; not a production final model'}
    write_json(stage/'checks.json',report);complete_stage(stage,{'verification_seal':sha256(root/'verification/complete.json')});return report


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','evaluate','verify','engineering']);parser.add_argument('--root',type=Path,default=ROOT)
    args=parser.parse_args();result=globals()[args.stage](args.root)
    print(__import__('json').dumps(result,ensure_ascii=False,allow_nan=False),flush=True)


if __name__=='__main__':main()
