from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import sys
import time
from collections import Counter
from pathlib import Path

from scripts.image_classifier_20261001.common import (
    check_rows, complete_stage, default_protocol, new_stage, protocol_hash,
    read_csv, read_json, sha256, verified_stage, write_csv, write_json,
)
from scripts.image_classifier_20261001.evaluation import (
    comparison, fit_head, head_record, nested_oof, record_scores,
)
from scripts.image_classifier_20261001.metrics import choose_threshold, summarize

BUNDLE = Path('F:/AI/fire_project/dist/dino_classifier_20261001/bundle')
PRIOR = Path('F:/AI/fire_project/runs/dino_cloud_20261001_recovered')
PACKAGES = ['torch','torchvision','transformers','huggingface-hub','safetensors','numpy','scipy','scikit-learn','Pillow']
ENCODER_VERSIONS = {'torch':'2.11.0+cu128','torchvision':'0.26.0+cu128','transformers':'4.57.6',
    'huggingface-hub':'0.36.2','safetensors':'0.8.0','numpy':'2.4.4','scipy':'1.17.1','scikit-learn':'1.9.0','Pillow':'11.3.0'}
HEAD_VERSIONS = {'numpy':'1.26.4','scipy':'1.13.1','scikit-learn':'1.5.2'}


def fixed_protocol():
    p=default_protocol()
    p.update(experiment='dino_cls_patchmean_local_20261001',feature='concat_last_cls_and_mean_all_last_patch_tokens',feature_dim=1536,
        controls=['same_forward_cls_768'],extra_hyperparameter_search=False,
        patch_pooling={'exclude_cls':True,'include_padding_patches':True,'tokens':1369,'order':['cls','patch_mean'],
            'layer':'post-final-layernorm last_hidden_state','mean_dtype':'float32'},
        local_encoder_packages=ENCODER_VERSIONS,local_head_packages=HEAD_VERSIONS,
        attention_implementation='eager',device_policy='local CUDA only, no paid cloud restart',
        prior_cls_max_abs_tolerance=1e-3,batch_max_abs_tolerance=1e-3,
        feature_budget_seconds=1800,validation_claim='new source-isolated internal experiment after error review; previously studied data')
    return p


def source_hashes():
    files=[Path(__file__),Path(__file__).parent/'__init__.py']
    files += [Path('scripts/image_classifier_20261001')/name for name in ['common.py','features.py','evaluation.py','metrics.py','bundle.py']]
    return {str(p.resolve()):sha256(p) for p in files}


def versions(expected):
    actual={name:importlib.metadata.version(name) for name in expected}
    if actual!=expected: raise ValueError('runtime versions differ from frozen protocol: '+str(actual))
    return actual


def prepare(root):
    from scripts.image_classifier_20261001.bundle import verify_bundle
    verify_bundle(BUNDLE);verified_stage(PRIOR)
    p=fixed_protocol()
    saved=read_json('configs/image_classifier_patch_20261001/protocol.json')
    if saved!=p: raise ValueError('protocol file differs from fixed implementation')
    stage=new_stage(root)
    rows=read_json(BUNDLE/'image_manifest.json');check_rows(rows)
    if len(rows)!=1100 or sum(r['label'] for r in rows)!=864: raise ValueError('official membership changed')
    write_json(stage/'protocol.json',p);write_json(stage/'members.json',rows)
    write_json(stage/'input_record.json',{'bundle':str(BUNDLE),'bundle_manifest_sha256':sha256(BUNDLE/'bundle_manifest.json'),
        'prior':str(PRIOR),'prior_seal_sha256':sha256(PRIOR/'complete.json'),
        'prior_cls_sha256':sha256(PRIOR/'unpacked/results/features/features.npy'),
        'official_labels_sha256':sha256(BUNDLE/'train_image.json'),'encoder_sha256':sha256(BUNDLE/'model/model.safetensors'),
        'source_hashes':source_hashes(),'authorized_scope':'user asked to continue after AI review; one local free-GPU fixed comparison',
        'started_before_new_results':True,'paid_cloud_started':False,'ai_review_used_as_labels_or_training_subset':False})
    complete_stage(stage,{'protocol':protocol_hash(p),'source_hashes':source_hashes()})
    return {'prepared':str(stage),'images':len(rows),'candidate_dim':1536,'control_dim':768}


def context(root):
    root=Path(root);verified_stage(root,{'protocol':protocol_hash(fixed_protocol()),'source_hashes':source_hashes()})
    p=read_json(root/'protocol.json');rows=read_json(root/'members.json')
    record=read_json(root/'input_record.json')
    if sha256(BUNDLE/'bundle_manifest.json')!=record['bundle_manifest_sha256'] or sha256(PRIOR/'complete.json')!=record['prior_seal_sha256']:
        raise ValueError('input references changed')
    # Verify only the explicitly allowed official files and public encoder used in this new run.
    for row in rows:
        if sha256(BUNDLE/row['bundle_path'])!=row['sha256']: raise ValueError('image changed: '+row['file_name'])
    if sha256(BUNDLE/'model/model.safetensors')!=record['encoder_sha256']: raise ValueError('encoder changed')
    return rows,p,record


def load_encoder():
    os.environ['USE_TF']='0';os.environ['USE_FLAX']='0';os.environ['HF_HUB_OFFLINE']='1'
    versions(ENCODER_VERSIONS)
    import torch
    from transformers import AutoModel
    if not torch.cuda.is_available(): raise RuntimeError('local CUDA required; no silent CPU/cloud fallback')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    model=AutoModel.from_pretrained(str(BUNDLE/'model'),local_files_only=True,attn_implementation='eager').to(device='cuda:0',dtype=torch.float32).eval()
    for parameter in model.parameters(): parameter.requires_grad_(False)
    return model


def pool_tokens(tokens):
    import torch
    if tokens.ndim!=3 or tokens.shape[1:]!=(1370,768): raise ValueError('expected CLS plus 1369 patch tokens at 518')
    if tokens.dtype!=torch.float32 or not torch.isfinite(tokens).all(): raise ValueError('nonfinite/non-FP32 token matrix')
    return torch.cat((tokens[:,0,:],tokens[:,1:,:].mean(dim=1)),dim=1)


def encode(paths,model,p,initial_batch=8,deadline=None):
    import numpy as np
    import torch
    from scripts.image_classifier_20261001.features import pixel_array
    if initial_batch not in (8,4,2,1): raise ValueError('invalid batch')
    batches=[n for n in (8,4,2,1) if n<=initial_batch];bi=0;offset=0;vectors=[];oom=[]
    start=time.monotonic();torch.cuda.reset_peak_memory_stats()
    while offset<len(paths):
        if deadline is not None and time.monotonic()>deadline: raise TimeoutError('local extraction budget reached')
        batch=batches[bi];selected=paths[offset:offset+batch];x=tokens=z=None
        try:
            x=torch.from_numpy(np.stack([pixel_array(path,p['preprocessing']) for path in selected])).to('cuda:0')
            with torch.inference_mode():
                tokens=model(pixel_values=x).last_hidden_state
                z=pool_tokens(tokens).detach().cpu().numpy()
            if z.shape!=(len(selected),1536) or not np.isfinite(z).all(): raise ValueError('invalid pooled features')
        except torch.cuda.OutOfMemoryError:
            x=tokens=z=None;torch.cuda.empty_cache();oom.append({'offset':offset,'batch':batch});bi+=1
            if bi==len(batches): raise
            continue
        vectors.append(z);offset+=len(selected);x=tokens=None
        if offset%80==0 or offset==len(paths): print(f'EXTRACT_LOCAL {offset}/{len(paths)} batch={batch}',flush=True)
    return np.concatenate(vectors),{'images':len(paths),'seconds':time.monotonic()-start,'final_batch':batches[bi],
        'oom_events':oom,'peak_allocated_bytes':torch.cuda.max_memory_allocated()}


def smoke(root,output):
    import numpy as np
    import torch
    rows,p,record=context(root)
    stage=new_stage(output)
    try:
        selected=[]
        for fold in range(5):
            group=[r for r in rows if r['fold']==fold]
            for label in (0,1):
                found=next((r for r in group if r['label']==label),None)
                if found: selected.append(found)
        paths=[BUNDLE/r['bundle_path'] for r in selected]
        model=load_encoder();batched,perf=encode(paths,model,p,8)
        del model;torch.cuda.empty_cache();model=load_encoder()
        single,_=encode(paths,model,p,1)
        maximum=float(np.max(np.abs(single-batched)))
        cloud_rows=read_json(PRIOR/'unpacked/results/features/members.json')
        index={r['file_name']:i for i,r in enumerate(cloud_rows)}
        reference=np.load(PRIOR/'unpacked/results/features/features.npy',allow_pickle=False)
        prior_max=float(np.max(np.abs(batched[:,:768]-reference[[index[r['file_name']] for r in selected]])))
        report={'passed':maximum<=p['batch_max_abs_tolerance'] and prior_max<=p['prior_cls_max_abs_tolerance'],
            'images':[r['file_name'] for r in selected],'single_batch_reload_max_abs':maximum,'prior_cloud_cls_max_abs':prior_max,
            'feature_dim':1536,'control_dim':768,'performance':perf,'device':torch.cuda.get_device_name(0),
            'python':platform.python_version(),'packages':versions(ENCODER_VERSIONS),
            'claim':'real-image extraction engineering check; no classifier performance inferred'}
        np.save(stage/'batched_features.npy',batched,allow_pickle=False);np.save(stage/'single_features.npy',single,allow_pickle=False)
        write_json(stage/'smoke.json',report)
        if not report['passed']: raise ValueError('smoke or prior CLS anchor failed')
        complete_stage(stage,{'prepared':sha256(Path(root)/'complete.json'),'encoder':record['encoder_sha256']})
        return report
    except Exception as exc:
        write_json(stage/'failed.json',{'type':type(exc).__name__,'message':str(exc)});raise


def extract(root,smoke_dir,output):
    import numpy as np
    rows,p,record=context(root);verified_stage(smoke_dir,{'prepared':sha256(Path(root)/'complete.json'),'encoder':record['encoder_sha256']})
    if not read_json(Path(smoke_dir)/'smoke.json')['passed']: raise ValueError('smoke not passed')
    inputs={'prepared':sha256(Path(root)/'complete.json'),'encoder':record['encoder_sha256'],'smoke':sha256(Path(smoke_dir)/'complete.json')}
    if (Path(output)/'complete.json').exists(): verified_stage(output,inputs);return {'reused':True}
    stage=new_stage(output)
    try:
        start=time.monotonic();model=load_encoder()
        vectors,perf=encode([BUNDLE/r['bundle_path'] for r in rows],model,p,8,start+p['feature_budget_seconds'])
        old_members=read_json(PRIOR/'unpacked/results/features/members.json')
        if old_members!=[{'file_name':r['file_name'],'sha256':r['sha256']} for r in rows]: raise ValueError('prior CLS cache order changed')
        old=np.load(PRIOR/'unpacked/results/features/features.npy',allow_pickle=False)
        prior_difference=float(np.max(np.abs(vectors[:,:768]-old)))
        if prior_difference>p['prior_cls_max_abs_tolerance']: raise ValueError('full CLS anchor exceeded frozen tolerance')
        np.save(stage/'features.npy',vectors,allow_pickle=False)
        write_json(stage/'members.json',old_members);write_json(stage/'performance.json',{**perf,'prior_cloud_cls_max_abs':prior_difference})
        write_json(stage/'environment.json',{'python':platform.python_version(),'packages':versions(ENCODER_VERSIONS),
            'device':'local NVIDIA RTX4060 Laptop 8GB','cloud_restart':False,'feature_runtime_differs_from_previous_cloud':True})
        complete_stage(stage,inputs);return {**perf,'prior_cloud_cls_max_abs':prior_difference}
    except Exception as exc:
        write_json(stage/'failed.json',{'type':type(exc).__name__,'message':str(exc)});raise


def load_features(root,feature_dir):
    import numpy as np
    rows,p,_=context(root);verified_stage(feature_dir)
    saved=read_json(Path(feature_dir)/'complete.json')['inputs']
    if saved['prepared']!=sha256(Path(root)/'complete.json'): raise ValueError('feature preparation differs')
    if read_json(Path(feature_dir)/'members.json')!=[{'file_name':r['file_name'],'sha256':r['sha256']} for r in rows]: raise ValueError('feature/member mismatch')
    x=np.load(Path(feature_dir)/'features.npy',allow_pickle=False)
    if x.shape!=(1100,1536) or not np.isfinite(x).all(): raise ValueError('invalid cache matrix')
    return x,rows,p


def evaluate(root,feature_dir,output):
    versions(HEAD_VERSIONS)
    x,rows,p=load_features(root,feature_dir)
    inputs={'prepared':sha256(Path(root)/'complete.json'),'features':sha256(Path(feature_dir)/'complete.json')}
    if (Path(output)/'complete.json').exists(): verified_stage(output,inputs);return read_json(Path(output)/'decision.json')
    stage=new_stage(output)
    try:
        results={};baseline=read_csv(BUNDLE/'baseline.csv')
        for name,values,dim in [('cls_control',x[:,:768],768),('cls_patchmean',x,1536)]:
            folder=new_stage(stage/name);config={**p,'feature_dim':dim}
            predictions,fits=nested_oof(values,rows,config,folder)
            result=comparison(predictions,baseline,config)
            result.update(fit_count=len(fits),feature_dim=dim,head_packages=versions(HEAD_VERSIONS),
                verdict='METRIC_PASS_PENDING_FINAL_INFERENCE' if result['metric_gates_pass'] else 'KEEP_N3',
                inference_checks_pass=False,validation_claim=p['validation_claim'])
            write_csv(folder/'outer_predictions.csv',predictions);write_json(folder/'fit_audit.json',fits);write_json(folder/'verdict.json',result)
            write_json(folder/'protocol.json',config);complete_stage(folder,{'features':inputs['features'],'protocol':protocol_hash(config)})
            results[name]=result
        before={r['file_name']:r for r in read_csv(stage/'cls_control/outer_predictions.csv')}
        n3={r['file_name']:r for r in baseline}
        migrations=[]
        for row in read_csv(stage/'cls_patchmean/outer_predictions.csv'):
            b=before[row['file_name']];old=n3[row['file_name']]
            status=lambda label,pred:('TP' if label else 'FP') if pred else ('FN' if label else 'TN')
            label=int(row['true_label']);pred=int(row['pred'])
            migrations.append({**row,'control_score':b['score'],'control_pred':b['pred'],'n3_score':old['ensemble_score'],'n3_pred':old['pred'],
                'control_transition':status(label,int(b['pred']))+'_to_'+status(label,pred),
                'n3_transition':status(label,int(old['pred']))+'_to_'+status(label,pred)})
        write_csv(stage/'paired_migration.csv',migrations)
        c=results['cls_control']['candidate'];a=results['cls_patchmean']['candidate']
        decision={'candidate':'cls_patchmean','verdict':results['cls_patchmean']['verdict'],
            'candidate_metrics':a,'same_forward_cls_control_metrics':c,'gates':results['cls_patchmean']['gates'],
            'delta_vs_same_forward_cls':{k:a[k]-c[k] for k in ['f1','recall','specificity','roc_auc','pr_auc','fp','fn']},
            'fit_count':50,'control_not_eligible_for_new_candidate':True,'default_submission':'N3',
            'selection':'one fixed candidate; no selecting between representations or retuning from results',
            'paid_cloud_started':False,'runtime_disclosure':'encoder differs from historic cloud; same-forward CLS control, pinned original head runtime; numerical CLS anchor required',
            'ai_reviews_not_used_as_training_labels':True}
        write_json(stage/'decision.json',decision);complete_stage(stage,inputs);return decision
    except Exception as exc:
        write_json(stage/'failed.json',{'type':type(exc).__name__,'message':str(exc)});raise


def verify(root,feature_dir,evaluation_dir,output):
    """Reconstruct all train-side scalers, calibration membership and decisions."""
    import numpy as np
    versions(HEAD_VERSIONS);x,rows,p=load_features(root,feature_dir);stage=new_stage(output)
    evaluation_dir=Path(evaluation_dir);verified_stage(evaluation_dir,{'prepared':sha256(Path(root)/'complete.json'),'features':sha256(Path(feature_dir)/'complete.json')})
    by_name={r['file_name']:i for i,r in enumerate(rows)};checks={}
    for name,features,dim in [('cls_control',x[:,:768],768),('cls_patchmean',x,1536)]:
        folder=evaluation_dir/name;config={**p,'feature_dim':dim};verified_stage(folder)
        fits=read_json(folder/'fit_audit.json');predictions=read_csv(folder/'outer_predictions.csv')
        if len(fits)!=25 or len({(f['outer'],f['inner']) for f in fits})!=25: raise ValueError('invalid fit coverage')
        if len(predictions)!=1100 or len({r['file_name'] for r in predictions})!=1100 or {r['file_name'] for r in predictions}!=set(by_name): raise ValueError('outer coverage')
        for fold in range(5):
            train={r['file_name'] for r in rows if r['fold']!=fold};held=set(by_name)-train
            calibration=read_json(folder/f'fold{fold}/calibration.json');inner=calibration['inner_predictions']
            if len(inner)!=len(train) or set(calibration['member_names'])!=train or {r['file_name'] for r in inner}!=train: raise ValueError('threshold leakage/coverage')
            if any(r['label']!=rows[by_name[r['file_name']]]['label'] for r in inner): raise ValueError('inner label mismatch')
            threshold=choose_threshold([r['label'] for r in inner],[r['score'] for r in inner],p['recall_floor'])['threshold']
            if threshold!=calibration['threshold']: raise ValueError('threshold not reproduced')
            inner_scores={r['file_name']:r['score'] for r in inner}
            for fit in [f for f in fits if f['outer']==fold]:
                excluded={fold} if fit['inner'] is None else {fold,fit['inner']}
                expected_train={r['file_name'] for r in rows if r['fold'] not in excluded}
                expected_val=held if fit['inner'] is None else {r['file_name'] for r in rows if r['fold']==fit['inner']}
                if set(fit['train_names'])!=expected_train or set(fit['validation_names'])!=expected_val: raise ValueError('source leakage')
                train_x=features[[by_name[n] for n in fit['train_names']]].astype(np.float64)
                mean=train_x.mean(0);var=train_x.var(0);scale=np.sqrt(var)
                eps=np.finfo(float).eps;bound=len(train_x)*eps*var+(len(train_x)*mean*eps)**2;scale[var<=bound]=1
                np.testing.assert_allclose(mean,fit['head']['mean'],atol=1e-12,rtol=0);np.testing.assert_allclose(scale,fit['head']['scale'],atol=1e-12,rtol=0)
                scores=record_scores(features[[by_name[n] for n in fit['validation_names']]],fit['head'])
                expected={r['file_name']:float(r['score']) for r in predictions if int(r['fold'])==fold} if fit['inner'] is None else inner_scores
                np.testing.assert_allclose(scores,[expected[n] for n in fit['validation_names']],atol=1e-12,rtol=0)
            for row in [r for r in predictions if int(r['fold'])==fold]:
                member=rows[by_name[row['file_name']]]
                if int(row['true_label'])!=member['label'] or row['source_family']!=member['source_family']: raise ValueError('outer labels/source mismatch')
                if float(row['threshold'])!=threshold or int(row['pred'])!=int(float(row['score'])>=threshold): raise ValueError('prediction boundary')
        result=comparison(predictions,read_csv(BUNDLE/'baseline.csv'),config)
        stored=read_json(folder/'verdict.json')
        for k,v in result.items():
            if stored[k]!=v: raise ValueError('metrics/gates differ: '+k)
        # Independent integer confusion calculation, separate from summarize().
        labels=np.array([int(r['true_label']) for r in predictions]);pred=np.array([int(r['pred']) for r in predictions])
        counts={'tp':int(((labels==1)&(pred==1)).sum()),'fp':int(((labels==0)&(pred==1)).sum()),'fn':int(((labels==1)&(pred==0)).sum()),'tn':int(((labels==0)&(pred==0)).sum())}
        if any(counts[k]!=result['candidate'][k] for k in counts): raise ValueError('confusion mismatch')
        checks[name]={'verified':True,'fits':25,'images':1100,'confusion':counts,'gates':result['gates']}
    report={'verified':True,'fits':50,'representations':checks,'official_labels_unchanged':True,'default_submission':'N3'}
    write_json(stage/'verification.json',report);complete_stage(stage,{'evaluation':sha256(evaluation_dir/'complete.json'),'features':sha256(Path(feature_dir)/'complete.json')})
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['prepare','smoke','extract','evaluate','verify'])
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--output',type=Path)
    parser.add_argument('--smoke',type=Path);parser.add_argument('--features',type=Path);parser.add_argument('--evaluation',type=Path)
    args=parser.parse_args()
    if args.stage=='prepare':result=prepare(args.root)
    elif args.output is None:parser.error('--output required')
    elif args.stage=='smoke':result=smoke(args.root,args.output)
    elif args.stage=='extract':result=extract(args.root,args.smoke,args.output)
    elif args.stage=='evaluate':result=evaluate(args.root,args.features,args.output)
    else:result=verify(args.root,args.features,args.evaluation,args.output)
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))


if __name__=='__main__':
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
    main()
