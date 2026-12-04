from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

from scripts.image_classifier_20261001.common import (
    check_rows, complete_stage, default_protocol, new_stage, protocol_hash,
    read_csv, read_json, sha256, verified_stage, write_csv, write_json,
)
from scripts.image_classifier_20261001.evaluation import comparison, head_record, record_scores
from scripts.image_classifier_20261001.metrics import choose_threshold, summarize
from scripts.image_classifier_patch_20261001.runner import (
    BUNDLE, ENCODER_VERSIONS, HEAD_VERSIONS, PRIOR, load_encoder, versions,
)

ROOT = Path('F:/AI/fire_project/runs/dino_local_fire_patch_20261001_r1')
REVIEW = Path('F:/AI/fire_project/reviews/ai_visual_review_20261001')


def fixed_protocol():
    p = default_protocol()
    p.update(experiment='dino_box_supervised_local_patch_l2_r1_20261001', feature='l2_normalized_post_layernorm_patch_tokens',
             feature_dim=768, token_count=1369, patch_size=14, token_grid=37, patch_normalization='per-token L2, float64 norm then float32 output; zero norm rejected',
             attention_implementation='eager', local_encoder_packages=ENCODER_VERSIONS,
             local_head_packages=HEAD_VERSIONS, max_training_patches_per_image=32,
             positive_patch_min_box_fraction=0.25, positive_box_representative='best overlap per box, then coverage descending, index ascending',
             negative_patches='uniform deterministic indices of content-intersecting patches',
             valid_patch='positive area intersection with rounded content rectangle; exclude all-padding patches; no bbox at inference',
             weighting='equal image mass within class, equal positive/negative total mass, sum weights equals training patches',
             scaler='weighted training patches only', image_score='max positive probability over valid content patches',
             bbox_coordinates='EXIF-oriented image; clip derived boxes, never change official annotations',
             extra_hyperparameter_search=False, feature_budget_seconds=1800,
             evaluation_budget_seconds=1800, verification_budget_seconds=1800,
             batch_max_abs_tolerance=1e-3, cls_anchor_max_abs_tolerance=1e-3,
             device_policy='local CUDA only; no paid cloud restart',
             validation_claim='source-isolated internal validation on repeatedly studied data; bbox-supervised new fixed configuration')
    return p


def source_hashes():
    paths = [Path(__file__), Path(__file__).parent/'__init__.py']
    paths += [Path('scripts/image_classifier_20261001')/n for n in ['common.py','features.py','evaluation.py','metrics.py','bundle.py']]
    paths += [Path('scripts/image_classifier_patch_20261001/runner.py'), Path('scripts/local_fire_patch_20261001/runner.py')]
    return {str(p.resolve()):sha256(p) for p in paths}


def geometry(width, height, size=518, patch=14):
    if width <= 0 or height <= 0 or size % patch:
        raise ValueError('invalid image geometry')
    ratio = min(size/width, size/height)
    rw, rh = max(1,min(size,round(width*ratio))), max(1,min(size,round(height*ratio)))
    left, top = (size-rw)//2, (size-rh)//2
    grid = size//patch
    valid = [j for j in range(grid*grid)
             if (j%grid)*patch < left+rw and (j%grid+1)*patch > left
             and (j//grid)*patch < top+rh and (j//grid+1)*patch > top]
    if not valid:
        raise ValueError('no valid content patches')
    return {'oriented_size':[width,height], 'resized_size':[rw,rh], 'offset':[left,top], 'valid_indices':valid}


def supervision_indices(g, boxes, label, maximum=32, fraction=0.25):
    import numpy as np
    valid = g['valid_indices']
    if label == 0:
        if boxes:
            raise ValueError('official negative contains fire boxes')
        count = min(maximum,len(valid))
        return [valid[i] for i in np.linspace(0,len(valid)-1,count,dtype=int)], []
    if label != 1 or not boxes:
        raise ValueError('official positive lacks fire boxes')
    width,height = g['oriented_size']; rw,rh = g['resized_size']; left,top = g['offset']
    max_area = {j:0.0 for j in valid}; representatives=[]; clipped=[]
    for box in boxes:
        x,y,w,h = map(float,box)
        if not np.isfinite([x,y,w,h]).all() or w<=0 or h<=0:
            raise ValueError('nonfinite/empty official bbox')
        x0,y0,x1,y1 = max(0,x),max(0,y),min(width,x+w),min(height,y+h)
        if x1<=x0 or y1<=y0:
            raise ValueError('bbox outside image')
        if [x0,y0,x1-x0,y1-y0] != [x,y,w,h]:
            clipped.append({'original':list(box),'derived':[x0,y0,x1-x0,y1-y0]})
        bx0,by0,bx1,by1 = left+x0*rw/width,top+y0*rh/height,left+x1*rw/width,top+y1*rh/height
        areas={j:max(0,min(bx1,(j%37+1)*14)-max(bx0,(j%37)*14))*max(0,min(by1,(j//37+1)*14)-max(by0,(j//37)*14)) for j in valid}
        best=max(valid,key=lambda j:(areas[j],-j))
        if areas[best]<=0:
            raise ValueError('fire bbox has no overlap with valid patch')
        if best not in representatives: representatives.append(best)
        for j in valid: max_area[j]=max(max_area[j],areas[j])
    if len(representatives)>maximum:
        raise ValueError('fixed patch cap cannot retain one representative per box')
    eligible=sorted((j for j in valid if max_area[j]/196>=fraction and j not in representatives),key=lambda j:(-max_area[j],j))
    selected=representatives+eligible[:maximum-len(representatives)]
    return sorted(selected),clipped


def prepare(root=ROOT):
    from PIL import Image, ImageOps
    from scripts.image_classifier_20261001.bundle import verify_bundle
    verify_bundle(BUNDLE); verified_stage(PRIOR); verified_stage(REVIEW)
    p=fixed_protocol()
    if read_json('configs/local_fire_patch_r1_20261001/protocol.json')!=p:
        raise ValueError('protocol mismatch')
    stage=new_stage(Path(root)/'preparation')
    rows=read_json(BUNDLE/'image_manifest.json'); check_rows(rows)
    labels=read_json('train/train_image.json'); coco=read_json('train/train_coco.json')
    if coco['categories']!=[{'id':0,'name':'fire','supercategory':'yd'}]: raise ValueError('unexpected official categories')
    byname={r['file_name']:r for r in coco['images']}; boxes={r['id']:[] for r in coco['images']}
    for annotation in coco['annotations']:
        if annotation['category_id']!=0: raise ValueError('not a fire bbox')
        boxes[annotation['image_id']].append(annotation['bbox'])
    audit=[]; enriched=[]
    for row in rows:
        filename=row['file_name']; meta=byname[filename]
        if labels[filename]!=row['label']: raise ValueError('official label mismatch')
        with Image.open(BUNDLE/row['bundle_path']) as im:
            orientation=int(im.getexif().get(274,1)); raw_size=list(im.size); oriented=ImageOps.exif_transpose(im)
            if oriented.size!=(meta['width'],meta['height']): raise ValueError('COCO and oriented pixels disagree: '+filename)
            g=geometry(*oriented.size)
        selected,clipped=supervision_indices(g,boxes[meta['id']],row['label'])
        enriched.append({**row,**g,'train_indices':selected,'fire_boxes':boxes[meta['id']]})
        audit.append({'file_name':filename,'label':row['label'],'raw_size':raw_size,'orientation':orientation,
                      'oriented_size':g['oriented_size'],'fire_boxes':len(boxes[meta['id']]),
                      'valid_patches':len(g['valid_indices']),'training_patches':len(selected),'derived_box_clipping':clipped})
    inputs={'protocol':protocol_hash(p),'source_hashes':source_hashes(),
            'image_manifest':sha256(BUNDLE/'image_manifest.json'),'bundle_manifest':sha256(BUNDLE/'bundle_manifest.json'),
            'encoder':sha256(BUNDLE/'model/model.safetensors'),'labels':sha256(Path('train/train_image.json')),
            'coco':sha256(Path('train/train_coco.json')),'prior_seal':sha256(PRIOR/'complete.json'),
            'review_seal':sha256(REVIEW/'complete.json')}
    write_json(stage/'protocol.json',p);write_json(stage/'members.json',enriched)
    write_json(stage/'geometry_audit.json',audit);write_json(stage/'input_record.json',inputs)
    complete_stage(stage,inputs)
    return {'prepared':str(stage),'images':len(rows),'training_patches':sum(len(r['train_indices']) for r in enriched)}


def context(root):
    root=Path(root);stage=root/'preparation';record=read_json(stage/'input_record.json');verified_stage(stage,record)
    if record['source_hashes']!=source_hashes() or record['protocol']!=protocol_hash(fixed_protocol()):
        raise ValueError('frozen code/protocol changed')
    for path,key in [(BUNDLE/'image_manifest.json','image_manifest'),(BUNDLE/'bundle_manifest.json','bundle_manifest'),
                     (BUNDLE/'model/model.safetensors','encoder'),(Path('train/train_image.json'),'labels'),
                     (Path('train/train_coco.json'),'coco'),(PRIOR/'complete.json','prior_seal'),(REVIEW/'complete.json','review_seal')]:
        if sha256(path)!=record[key]: raise ValueError('input hash changed: '+str(path))
    rows=read_json(stage/'members.json')
    for row in rows:
        if sha256(BUNDLE/row['bundle_path'])!=row['sha256']: raise ValueError('official input pixels changed')
    return rows,read_json(stage/'protocol.json'),record


def normalize_patches(values):
    import numpy as np
    if values.ndim!=3 or values.shape[-1]!=768 or values.dtype!=np.float32 or not np.isfinite(values).all():
        raise ValueError('invalid patch normalization input')
    wide=values.astype(np.float64)
    norms=np.linalg.norm(wide,axis=-1,keepdims=True)
    if (norms<=1e-12).any(): raise ValueError('zero-norm patch rejected')
    return (wide/norms).astype(np.float32)


def encode_patch_batches(paths,model,p,initial_batch=8,deadline=None):
    import numpy as np
    import torch
    from scripts.image_classifier_20261001.features import pixel_array
    if initial_batch not in (8,4,2,1): raise ValueError('invalid batch')
    sizes=[n for n in (8,4,2,1) if n<=initial_batch];bi=0;offset=0
    while offset<len(paths):
        if deadline is not None and time.monotonic()>deadline: raise TimeoutError('feature budget exceeded')
        x=out=None;batch=sizes[bi]
        try:
            x=torch.from_numpy(np.stack([pixel_array(path,p['preprocessing']) for path in paths[offset:offset+batch]])).to('cuda:0')
            with torch.inference_mode(): out=model(pixel_values=x).last_hidden_state.detach().cpu().numpy()
            if out.dtype!=np.float32 or out.shape!=(len(x),1370,768) or not np.isfinite(out).all():
                raise ValueError('nonfinite/non-FP32/wrong patch tokens')
            out[:,1:,:]=normalize_patches(out[:,1:,:])
        except torch.cuda.OutOfMemoryError:
            x=out=None;torch.cuda.empty_cache();bi+=1
            if bi==len(sizes): raise
            print('OOM_LOWER_BATCH',sizes[bi],flush=True);continue
        yield offset,out,batch
        offset+=len(out);x=out=None


def smoke(root=ROOT):
    import numpy as np
    rows,p,inputs=context(root);stage=new_stage(Path(root)/'smoke')
    selected=[]
    for fold in range(5):
        for label in (0,1):
            found=next((r for r in rows if r['fold']==fold and r['label']==label),None)
            if found: selected.append(found)
    paths=[BUNDLE/r['bundle_path'] for r in selected]
    model=load_encoder();batched=np.concatenate([x for _,x,_ in encode_patch_batches(paths,model,p)])
    del model
    model=load_encoder();single=np.concatenate([x for _,x,_ in encode_patch_batches(paths,model,p,1)])
    maximum=float(np.max(np.abs(batched-single)))
    if maximum>p['batch_max_abs_tolerance']: raise ValueError('single/batch/reload patch mismatch')
    report={'file_names':[r['file_name'] for r in selected],'patch_max_abs':maximum,'encoder_reloaded':True,
            'selection':'first official member per source/label, not selected by model score'}
    np.save(stage/'batched.npy',batched,allow_pickle=False);np.save(stage/'single.npy',single,allow_pickle=False)
    write_json(stage/'smoke.json',report);complete_stage(stage,inputs)
    return report


def extract(root=ROOT):
    import importlib.metadata
    import platform
    import numpy as np
    root=Path(root);rows,p,inputs=context(root)
    if (root/'features/complete.json').exists():
        verified_stage(root/'features',inputs);return {'reused':True}
    verified_stage(root/'smoke',inputs);stage=new_stage(root/'features')
    try:
        import torch
        torch.cuda.reset_peak_memory_stats();start=time.monotonic();model=load_encoder()
        tokens=np.lib.format.open_memmap(stage/'patches.npy',mode='w+',dtype=np.float32,shape=(len(rows),1369,768))
        cls=np.empty((len(rows),768),dtype=np.float32)
        for offset,values,batch in encode_patch_batches([BUNDLE/r['bundle_path'] for r in rows],model,p,deadline=start+p['feature_budget_seconds']):
            tokens[offset:offset+len(values)]=values[:,1:,:];cls[offset:offset+len(values)]=values[:,0,:]
            if (offset+len(values))%80==0 or offset+len(values)==len(rows):
                tokens.flush();print('LOCAL_PATCH_EXTRACT',offset+len(values),'/',len(rows),'batch',batch,flush=True)
        tokens.flush();del tokens
        old=np.load(PRIOR/'unpacked/results/features/features.npy',allow_pickle=False)
        oldmembers=read_json(PRIOR/'unpacked/results/features/members.json');index={r['file_name']:i for i,r in enumerate(oldmembers)}
        anchor=float(np.max(np.abs(cls-old[[index[r['file_name']] for r in rows]])))
        if anchor>p['cls_anchor_max_abs_tolerance']: raise ValueError('historic CLS anchor exceeds fixed tolerance')
        np.save(stage/'cls_anchor.npy',cls,allow_pickle=False)
        report={'images':len(rows),'seconds':time.monotonic()-start,'last_batch':batch,
                'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'historic_cls_max_abs':anchor}
        write_json(stage/'performance.json',report)
        write_json(stage/'members.json',[{'file_name':r['file_name'],'sha256':r['sha256']} for r in rows])
        write_json(stage/'environment.json',{'python':platform.python_version(),'gpu':torch.cuda.get_device_name(0),
                   'packages':{name:importlib.metadata.version(name) for name in ENCODER_VERSIONS},
                   'tf32':False,'dtype':'FP32','cache':'unlabelled frozen encoder tokens',
                   'pip_freeze':__import__('subprocess').run([__import__('sys').executable,'-m','pip','freeze'],capture_output=True,text=True,check=True).stdout})
        complete_stage(stage,inputs);return report
    except Exception as e:
        write_json(stage/'failed.json',{'type':type(e).__name__,'message':str(e)});raise


def load_features(root,rows,inputs):
    import numpy as np
    stage=Path(root)/'features';verified_stage(stage,inputs)
    if read_json(stage/'members.json')!=[{'file_name':r['file_name'],'sha256':r['sha256']} for r in rows]:
        raise ValueError('feature member mismatch')
    x=np.load(stage/'patches.npy',mmap_mode='r',allow_pickle=False)
    if x.dtype!=np.float32 or x.shape!=(len(rows),1369,768): raise ValueError('invalid patch cache')
    # Scan one image at a time, never allocate a whole-cache finite mask.
    for image in x:
        if not np.isfinite(image).all(): raise ValueError('nonfinite cached tokens')
    return x


def train_matrix(tokens,rows,train):
    import numpy as np
    if len(set(train))!=len(train): raise ValueError('duplicate training member')
    counts={label:sum(rows[i]['label']==label for i in train) for label in (0,1)}
    if not all(counts.values()): raise ValueError('training requires both image classes')
    total=sum(len(rows[i]['train_indices']) for i in train)
    x=np.empty((total,768),dtype=np.float64);y=np.empty(total,dtype=int);w=np.empty(total,dtype=np.float64)
    offset=0;members=[]
    for i in train:
        row=rows[i];indices=row['train_indices'];n=len(indices);label=row['label']
        if not n or set(indices)-set(row['valid_indices']): raise ValueError('invalid training patch indices')
        x[offset:offset+n]=tokens[i,indices];y[offset:offset+n]=label
        weight=total/(2*counts[label]*n);w[offset:offset+n]=weight
        members.append({'file_name':row['file_name'],'indices':indices,'label':label,'weight_per_patch':weight})
        offset+=n
    if not np.isfinite(x).all(): raise ValueError('nonfinite training patches')
    return x,y,w,members


def fit_local(tokens,rows,train,p):
    import numpy as np
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.exceptions import ConvergenceWarning
    x,y,w,members=train_matrix(tokens,rows,train)
    scaler=StandardScaler().fit(x,sample_weight=w)
    classifier=LogisticRegression(**p['head'])
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning)
        classifier.fit(scaler.transform(x),y,sample_weight=w)
    class Holder: pass
    holder=Holder();holder.named_steps={'scaler':scaler,'classifier':classifier}
    record=head_record(holder)
    record.update(training_patch_members=members,weighted_n_samples=float(scaler.n_samples_seen_),
                  patch_sample_count=len(x),trained_image_count=len(train))
    # Verify serialized probabilities against the actual fitted sklearn object before discarding it.
    reference=classifier.predict_proba(scaler.transform(x[:17]))[:,1]
    if not np.allclose(reference,record_scores(x[:17],record),rtol=0,atol=1e-12):
        raise ValueError('serialized training head mismatch')
    return record


def score_images(tokens,rows,indices,record,reference=False):
    import numpy as np
    from scipy.special import expit
    mean,scale,coef=[np.asarray(record[n],dtype=np.float64) for n in ['mean','scale','coef']]
    if record['classes']!=[0,1] or (scale<=0).any() or not np.isfinite(np.r_[mean,scale,coef,record['intercept']]).all():
        raise ValueError('invalid head')
    fused=coef/scale;intercept=record['intercept']-float(mean@fused)
    scores=[];peaks=[]
    for i in indices:
        valid=rows[i]['valid_indices']
        values=np.asarray(tokens[i,valid],dtype=np.float64)
        if not np.isfinite(values).all(): raise ValueError('nonfinite scoring tokens')
        probabilities=record_scores(values,record) if reference else expit(values@fused+intercept)
        maximum=int(np.argmax(probabilities));scores.append(float(probabilities[maximum]));peaks.append(valid[maximum])
    return scores,peaks


def partition(rows,outer,inner=None):
    held_sources={outer} if inner is None else {outer,inner}
    train=[i for i,r in enumerate(rows) if r['fold'] not in held_sources]
    validation=[i for i,r in enumerate(rows) if r['fold']==(outer if inner is None else inner)]
    if {rows[i]['source_family'] for i in train}&{rows[i]['source_family'] for i in validation}:
        raise ValueError('source leakage')
    return train,validation


def evaluate(root=ROOT):
    root=Path(root);rows,p,inputs=context(root);versions(HEAD_VERSIONS)
    input_keys={'preparation':sha256(root/'preparation/complete.json'),'features':sha256(root/'features/complete.json'),
                'baseline':sha256(BUNDLE/'baseline.csv')}
    if (root/'evaluation/complete.json').exists():
        verified_stage(root/'evaluation',input_keys);return read_json(root/'evaluation/verdict.json')
    tokens=load_features(root,rows,inputs);stage=new_stage(root/'evaluation');start=time.monotonic()
    try:
        predictions=[];fitcount=0
        for outer in range(5):
            fold=new_stage(stage/f'fold{outer}');train,held=partition(rows,outer);inner_scores={}
            for inner in range(5):
                if inner==outer: continue
                if time.monotonic()-start>p['evaluation_budget_seconds']: raise TimeoutError('evaluation budget exceeded')
                inner_train,val=partition(rows,outer,inner);head=fit_local(tokens,rows,inner_train,p)
                scores,peaks=score_images(tokens,rows,val,head)
                write_json(fold/f'inner{inner}.json',{'train_names':[rows[i]['file_name'] for i in inner_train],
                        'held_names':[rows[i]['file_name'] for i in val],'head':head,
                        'predictions':[{'file_name':rows[i]['file_name'],'score':s,'peak_patch':j} for i,s,j in zip(val,scores,peaks)]})
                inner_scores.update(zip(val,scores));fitcount+=1
                print('LOCAL_PATCH_FIT','outer',outer,'inner',inner,'patches',head['patch_sample_count'],flush=True)
            if set(inner_scores)!=set(train): raise ValueError('inner OOF coverage mismatch')
            calibration=choose_threshold([rows[i]['label'] for i in train],[inner_scores[i] for i in train],p['recall_floor'])
            if time.monotonic()-start>p['evaluation_budget_seconds']: raise TimeoutError('evaluation budget exceeded')
            head=fit_local(tokens,rows,train,p);fitcount+=1
            scores,peaks=score_images(tokens,rows,held,head)
            foldrows=[{'file_name':rows[i]['file_name'],'true_label':rows[i]['label'],'fold':outer,
                       'source_family':rows[i]['source_family'],'score':s,'threshold':calibration['threshold'],
                       'pred':int(s>=calibration['threshold']),'peak_patch':j} for i,s,j in zip(held,scores,peaks)]
            write_json(fold/'outer.json',{'train_names':[rows[i]['file_name'] for i in train],
                                       'held_names':[rows[i]['file_name'] for i in held],'head':head})
            write_json(fold/'calibration.json',{**calibration,'predictions':[{'file_name':rows[i]['file_name'],
                        'label':rows[i]['label'],'score':inner_scores[i]} for i in train]})
            write_csv(fold/'predictions.csv',foldrows);predictions.extend(foldrows)
            print('LOCAL_PATCH_OUTER',outer,'threshold',calibration['threshold'],flush=True)
        if len(predictions)!=1100 or len({r['file_name'] for r in predictions})!=1100: raise ValueError('outer coverage invalid')
        predictions.sort(key=lambda r:r['file_name'])
        result=comparison(predictions,read_csv(BUNDLE/'baseline.csv'),p)
        result.update(verdict='CANDIDATE_METRIC_PASS_PENDING_INFERENCE' if result['metric_gates_pass'] else 'KEEP_N3',
                      fit_count=fitcount,seconds=time.monotonic()-start,default_submission='N3',
                      supervision='official fire boxes only for training members; held-image score never uses bbox or label',
                      production_inference_acceptance='pending if metric gates pass; otherwise not applicable')
        baseline={r['file_name']:r for r in read_csv(BUNDLE/'baseline.csv')};migration=[]
        for row in predictions:
            b=baseline[row['file_name']];y=row['true_label'];old=int(b['pred'])
            before=('TP' if y else 'FP') if old else ('FN' if y else 'TN')
            after=('TP' if y else 'FP') if row['pred'] else ('FN' if y else 'TN')
            migration.append({**row,'n3_score':b['ensemble_score'],'n3_pred':old,'transition':before+'_to_'+after})
        write_csv(stage/'outer_predictions.csv',predictions);write_csv(stage/'error_migration.csv',migration)
        write_json(stage/'verdict.json',result);complete_stage(stage,input_keys);return result
    except Exception as e:
        write_json(stage/'failed.json',{'type':type(e).__name__,'message':str(e),'seconds':time.monotonic()-start});raise


def verify(root=ROOT):
    import numpy as np
    root=Path(root);rows,p,inputs=context(root);tokens=load_features(root,rows,inputs)
    verified_stage(root/'evaluation');stage=new_stage(root/'verification');start=time.monotonic()
    index={r['file_name']:i for i,r in enumerate(rows)};checks=[];all_outer=[]
    try:
        for outer in range(5):
            train,held=partition(rows,outer);inner_scores={}
            for inner in [i for i in range(5) if i!=outer]+[None]:
                if time.monotonic()-start>p['verification_budget_seconds']: raise TimeoutError('verification budget exceeded')
                expected_train,expected_val=partition(rows,outer,inner)
                path=root/'evaluation'/f'fold{outer}'/('outer.json' if inner is None else f'inner{inner}.json')
                saved=read_json(path);head=saved['head']
                assert saved['train_names']==[rows[i]['file_name'] for i in expected_train]
                assert saved['held_names']==[rows[i]['file_name'] for i in expected_val]
                x,y,w,members=train_matrix(tokens,rows,expected_train)
                assert members==head['training_patch_members']
                # Direct weighted moments, independent of sklearn StandardScaler fitting.
                total=float(w.sum());mean=(w@x)/total
                delta=x-mean;variance=np.einsum('i,ij,ij->j',w,delta,delta)/total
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
                    calibration=choose_threshold([rows[i]['label'] for i in train],[inner_scores[i] for i in train],p['recall_floor'])
                    saved_cal=read_json(root/'evaluation'/f'fold{outer}/calibration.json')
                    assert calibration['threshold']==saved_cal['threshold']
                    for i,r in zip(expected_val,current):
                        assert int(r['true_label'])==rows[i]['label'] and int(r['pred'])==int(float(r['score'])>=calibration['threshold'])
                    all_outer.extend(current)
                else:
                    assert [r['file_name'] for r in saved['predictions']]==saved['held_names']
                    np.testing.assert_allclose(scores,[r['score'] for r in saved['predictions']],rtol=0,atol=1e-10)
                    # For exact threshold boundary checks retain the accepted saved rounding, after independent numeric score validation.
                    inner_scores.update(zip(expected_val,[r['score'] for r in saved['predictions']]))
                checks.append({'outer':outer,'inner':inner,'train_images':len(expected_train),'held_images':len(expected_val),
                               'weighted_scaler_verified':True,'score_reference_verified':True})
                print('LOCAL_PATCH_VERIFY',outer,inner,flush=True)
        if len(all_outer)!=1100 or len({r['file_name'] for r in all_outer})!=1100: raise ValueError('verified outer coverage invalid')
        result=comparison(all_outer,read_csv(BUNDLE/'baseline.csv'),p);stored=read_json(root/'evaluation/verdict.json')
        assert result['candidate']==stored['candidate'] and result['gates']==stored['gates']
        tp=sum(int(r['true_label'])==1 and int(r['pred'])==1 for r in all_outer)
        fp=sum(int(r['true_label'])==0 and int(r['pred'])==1 for r in all_outer)
        fn=sum(int(r['true_label'])==1 and int(r['pred'])==0 for r in all_outer)
        tn=sum(int(r['true_label'])==0 and int(r['pred'])==0 for r in all_outer)
        assert (tp,fp,fn,tn)==tuple(stored['candidate'][n] for n in ['tp','fp','fn','tn'])
        report={'verified':True,'fits':len(checks),'checks':checks,'confusion':{'tp':tp,'fp':fp,'fn':fn,'tn':tn},
                'scope':'independent weighted moments and explicit scaler/model scoring; not independent LR refitting',
                'seconds':time.monotonic()-start,'official_labels_unchanged':True,'default_submission':'N3'}
        write_json(stage/'verification.json',report);complete_stage(stage,{'evaluation_seal':sha256(root/'evaluation/complete.json')});return report
    except Exception as e:
        write_json(stage/'failed.json',{'type':type(e).__name__,'message':str(e)});raise


def engineering(root=ROOT):
    import numpy as np
    root=Path(root);rows,p,inputs=context(root);verified_stage(root/'smoke',inputs);verified_stage(root/'verification')
    stage=new_stage(root/'engineering_checks');record=read_json(root/'smoke/smoke.json')
    index={r['file_name']:i for i,r in enumerate(rows)};selected=[rows[index[n]] for n in record['file_names']]
    a=np.load(root/'smoke/batched.npy',allow_pickle=False)[:,1:,:];b=np.load(root/'smoke/single.npy',allow_pickle=False)[:,1:,:]
    checks=[]
    for j,row in enumerate(selected):
        fold=row['fold'];saved=read_json(root/'evaluation'/f'fold{fold}/outer.json');head=saved['head']
        threshold=read_json(root/'evaluation'/f'fold{fold}/calibration.json')['threshold']
        sa,pa=score_images(a,selected,[j],head);sb,pb=score_images(b,selected,[j],head,reference=True)
        if int(sa[0]>=threshold)!=int(sb[0]>=threshold): raise ValueError('real image single/batch labels disagree')
        checks.append({'file_name':row['file_name'],'single_batch_labels_identical':True,
                       'score_max_abs':abs(sa[0]-sb[0]),'single_peak_patch':pb[0],'batch_peak_patch':pa[0]})
    report={'passed':True,'real_images':len(checks),'checks':checks,'source':'reloaded held-source outer models, not a final production model',
            'production_inference_acceptance':'not applicable unless all metric gates pass'}
    write_json(stage/'checks.json',report);complete_stage(stage,{'smoke':sha256(root/'smoke/complete.json'),
                                                             'evaluation':sha256(root/'evaluation/complete.json')});return report


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','smoke','extract','evaluate','verify','engineering'])
    parser.add_argument('--root',type=Path,default=ROOT);args=parser.parse_args()
    result=globals()[args.stage](args.root)
    print(__import__('json').dumps(result,ensure_ascii=False,allow_nan=False),flush=True)


if __name__=='__main__': main()
