"""Independent acceptance retry; never refits or changes the frozen candidate.

The first checker stopped during comparison's repeated generator-based bootstrap.
This checker uses direct weighted moments, explicit saved-head scoring and NumPy
confusion counts; its bootstrap needs only per-source confusion matrices.
"""
from pathlib import Path
import random
import time
import numpy as np
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score
from scripts.image_classifier_20261001.common import (
    read_csv,read_json,write_json,sha256,verified_stage,new_stage,complete_stage,
)
from scripts.image_classifier_20261001.metrics import choose_threshold
from .runner import ROOT,BUNDLE,context,load_features,partition,train_matrix,score_images,extract


def metrics(part,baseline=None):
    y=np.array([int(r['true_label']) for r in part],dtype=int)
    if baseline is None:
        p=np.array([int(r['pred']) for r in part],dtype=int)
        score=np.array([float(r['score']) for r in part],dtype=float)
    else:
        p=np.array([int(baseline[r['file_name']]['pred']) for r in part],dtype=int)
        score=np.array([float(baseline[r['file_name']]['ensemble_score']) for r in part],dtype=float)
    tp=int(np.count_nonzero((y==1)&(p==1)));fp=int(np.count_nonzero((y==0)&(p==1)))
    fn=int(np.count_nonzero((y==1)&(p==0)));tn=int(np.count_nonzero((y==0)&(p==0)))
    positive,negative=tp+fn,fp+tn
    value={'n':len(part),'positive':positive,'negative':negative,'tp':tp,'fp':fp,'fn':fn,'tn':tn,
           'precision':tp/(tp+fp) if tp+fp else 0.0,'recall':tp/positive if positive else None,
           'specificity':tn/negative if negative else None,
           'f1':2*tp/(2*tp+fp+fn) if positive else None,
           'positive_rate':(tp+fp)/len(part),'roc_auc':None,'pr_auc':None,'average_precision':None}
    if positive and negative:
        precision,recall,_=precision_recall_curve(y,score)
        value.update(roc_auc=float(roc_auc_score(y,score)),pr_auc=float(auc(recall,precision)),
                     average_precision=float(average_precision_score(y,score)))
    return value


def compare_dict(actual,expected):
    assert actual.keys()==expected.keys()
    for key in actual:
        if isinstance(actual[key],float):
            assert abs(actual[key]-expected[key])<=1e-12, (key,actual[key],expected[key])
        else: assert actual[key]==expected[key],key


def verify_independently(root=ROOT):
    root=Path(root);rows,p,inputs=context(root);tokens=load_features(root,rows,inputs)
    verified_stage(root/'evaluation');stage=new_stage(root/'verification_attempt2');start=time.monotonic()
    all_outer=[];checks=[]
    try:
        for outer in range(5):
            train,held=partition(rows,outer);inner_scores={}
            for inner in [i for i in range(5) if i!=outer]+[None]:
                if time.monotonic()-start>p['verification_budget_seconds']:raise TimeoutError('verification budget exceeded')
                expected_train,expected_val=partition(rows,outer,inner)
                path=root/'evaluation'/f'fold{outer}'/('outer.json' if inner is None else f'inner{inner}.json')
                saved=read_json(path);head=saved['head']
                assert saved['train_names']==[rows[i]['file_name'] for i in expected_train]
                assert saved['held_names']==[rows[i]['file_name'] for i in expected_val]
                x,y,w,members=train_matrix(tokens,rows,expected_train)
                assert members==head['training_patch_members']
                total=float(w.sum());mean=(w@x)/total;delta=x-mean
                variance=np.einsum('i,ij,ij->j',w,delta,delta)/total
                scale=np.sqrt(variance);scale[scale==0]=1
                np.testing.assert_allclose(mean,head['mean'],rtol=1e-10,atol=1e-10)
                np.testing.assert_allclose(scale,head['scale'],rtol=1e-10,atol=1e-10)
                assert abs(total-head['weighted_n_samples'])<1e-7
                del x,y,w,delta
                scores,_=score_images(tokens,rows,expected_val,head,reference=True)
                if inner is None:
                    current=read_csv(root/'evaluation'/f'fold{outer}/predictions.csv')
                    assert [r['file_name'] for r in current]==saved['held_names']
                    np.testing.assert_allclose(scores,[float(r['score']) for r in current],rtol=0,atol=1e-10)
                    selected=choose_threshold([rows[i]['label'] for i in train],[inner_scores[i] for i in train],p['recall_floor'])
                    calibration=read_json(root/'evaluation'/f'fold{outer}/calibration.json')
                    assert selected=={k:calibration[k] for k in selected}
                    for i,row in zip(expected_val,current):
                        assert row['file_name']==rows[i]['file_name']
                        assert int(row['true_label'])==rows[i]['label']
                        assert int(row['fold'])==outer and row['source_family']==rows[i]['source_family']
                        assert float(row['threshold'])==selected['threshold']
                        assert int(row['pred'])==int(float(row['score'])>=selected['threshold'])
                    all_outer.extend(current)
                else:
                    assert [r['file_name'] for r in saved['predictions']]==saved['held_names']
                    np.testing.assert_allclose(scores,[r['score'] for r in saved['predictions']],rtol=0,atol=1e-10)
                    inner_scores.update(zip(expected_val,[r['score'] for r in saved['predictions']]))
                checks.append({'outer':outer,'inner':inner,'train_images':len(expected_train),'held_images':len(expected_val),
                               'weighted_scaler_verified':True,'independent_score_formula_verified':True})
                print('LOCAL_PATCH_INDEPENDENT_VERIFY',outer,inner,flush=True)
        assert len(all_outer)==1100 and len({r['file_name'] for r in all_outer})==1100
        all_outer.sort(key=lambda r:r['file_name'])
        assert all_outer==read_csv(root/'evaluation/outer_predictions.csv')
        stored=read_json(root/'evaluation/verdict.json')
        baseline={r['file_name']:r for r in read_csv(BUNDLE/'baseline.csv')}
        for row in all_outer:
            old=baseline[row['file_name']]
            assert int(old['true_label'])==int(row['true_label'])
            assert old['source_family']==row['source_family'] and int(old['fold'])==int(row['fold'])
        candidate=metrics(all_outer);reference=metrics(all_outer,baseline)
        compare_dict(candidate,stored['candidate']);compare_dict(reference,stored['n3_reference'])
        family_confusions=[];nonworse=0
        for fold in range(5):
            part=[r for r in all_outer if int(r['fold'])==fold]
            a,b=metrics(part),metrics(part,baseline)
            compare_dict(a,stored['families'][fold]['candidate']);compare_dict(b,stored['families'][fold]['n3'])
            if a['positive'] and a['negative'] and a['f1']>=b['f1']:nonworse+=1
            family_confusions.append([[a[n] for n in ['tp','fp','fn','tn']], [b[n] for n in ['tp','fp','fn','tn']]])
        gates={'f1':candidate['f1']>=p['gate_f1'],'recall':candidate['recall']>=p['recall_floor'],
               'fewer_fp':candidate['fp']<p['gate_fp_exclusive'],'families':nonworse>=p['gate_nonworse_families']}
        assert gates==stored['gates'] and nonworse==stored['nonworse_mixed_families']
        rng=random.Random(20261001);values=[];matrix=np.asarray(family_confusions,dtype=np.int64)
        for _ in range(2000):
            total=matrix[[rng.randrange(5) for _ in range(5)]].sum(axis=0)
            atp,afp,afn,atn=map(int,total[0]);btp,bfp,bfn,btn=map(int,total[1])
            if atp+afn and btp+bfn:
                values.append(2*atp/(2*atp+afp+afn)-2*btp/(2*btp+bfp+bfn))
        values.sort();interval=[values[int(len(values)*.025)],values[min(len(values)-1,int(len(values)*.975))]]
        np.testing.assert_allclose(interval,stored['source_bootstrap']['delta_f1_95_ci'],rtol=0,atol=1e-12)
        sensitivity=[r for r in all_outer if r['file_name'] not in p['label_disputes']]
        compare_dict(metrics(sensitivity),stored['excluding_label_disputes']['candidate'])
        compare_dict(metrics(sensitivity,baseline),stored['excluding_label_disputes']['n3'])
        report={'verified':True,'fits':len(checks),'checks':checks,'candidate_metrics':candidate,
                'gates':gates,'source_bootstrap_verified':True,'sensitivity_verified':True,
                'scope':'weighted moments, explicit saved-head scoring, numpy confusion matrices, sklearn AUC and source count bootstrap; no LR refitting',
                'seconds':time.monotonic()-start,'default_submission':'N3','official_labels_unchanged':True,
                'failed_previous_attempt':'verification/failed.json','previous_failure_cause':'unexpected runtime TypeError in repeated generator-based metric bootstrap; root cause not proven'}
        write_json(stage/'verification.json',report)
        complete_stage(stage,{'evaluation_seal':sha256(root/'evaluation/complete.json'),'acceptance_code':sha256(__file__)})
        return report
    except Exception as e:
        write_json(stage/'failed.json',{'type':type(e).__name__,'message':str(e)});raise


def engineering_checks(root=ROOT):
    root=Path(root);rows,p,inputs=context(root)
    verified_stage(root/'verification_attempt2');verified_stage(root/'smoke',inputs)
    stage=new_stage(root/'engineering_checks');smoke=read_json(root/'smoke/smoke.json')
    byname={r['file_name']:r for r in rows};selected=[byname[n] for n in smoke['file_names']]
    a=np.load(root/'smoke/batched.npy',allow_pickle=False)[:,1:,:]
    b=np.load(root/'smoke/single.npy',allow_pickle=False)[:,1:,:];checks=[]
    for j,row in enumerate(selected):
        folder=root/'evaluation'/f"fold{row['fold']}";head=read_json(folder/'outer.json')['head']
        threshold=read_json(folder/'calibration.json')['threshold']
        sa,_=score_images(a,selected,[j],head);sb,_=score_images(b,selected,[j],head,reference=True)
        assert int(sa[0]>=threshold)==int(sb[0]>=threshold)
        checks.append({'file_name':row['file_name'],'single_batch_labels_identical':True,'score_abs_difference':abs(sa[0]-sb[0])})
    # Actual cache restore check in the CPU-only environment: returns before a CUDA model is created.
    reused=extract(root);assert reused['reused']
    report={'passed':True,'checks':checks,'real_images':len(checks),
            'valid_feature_cache_reused_without_cuda_forward':True,'final_production_inference':'not applicable: metric gates failed',
            'model_source':'reloaded held-source outer heads, not final production head'}
    write_json(stage/'checks.json',report)
    complete_stage(stage,{'verification_seal':sha256(root/'verification_attempt2/complete.json'),'acceptance_code':sha256(__file__)})
    return report


if __name__=='__main__':
    import json
    result=verify_independently()
    print(json.dumps({'verified':result['verified'],'fits':result['fits'],'metrics':result['candidate_metrics']},ensure_ascii=False),flush=True)
    engineering=engineering_checks()
    print(json.dumps(engineering,ensure_ascii=False),flush=True)
