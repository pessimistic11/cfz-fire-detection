"""CPU-only cache-bound color veto; uncertain replay never vetoes a positive."""
import argparse
import csv
import importlib.util
import json
import math
import sys
from pathlib import Path
from datetime import datetime, timezone

RULE = 'whole_zero_red_veto; otherwise exact_replay_only_roi_zero_red_veto; other positives preserved'


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def may_veto_roi(old_score, replay_score, roi_red_pixels):
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in (old_score, replay_score)):
        raise ValueError('Invalid score')
    if type(roi_red_pixels) is not int or roi_red_pixels < 0:
        raise ValueError('Invalid pixel count')
    return (old_score >= .55 and replay_score >= .55 and
            abs(old_score-replay_score) <= 1e-6 and roi_red_pixels == 0)


def export(protocol_path, out):
    root = Path(__file__).resolve().parents[2]
    helper = root/'scripts/red_pixel_veto_20261017/run.py'
    w = load_module(helper, 'whole_color_export_helper')
    p = w.load_json(protocol_path)
    if p['scope'] != 'roi_red_pixel_veto_safe_20261017' or p['rule'] != RULE:
        raise ValueError('Wrong frozen safe rule')
    for entry in p['sources']:
        if w.sha_file(entry['path']) != entry['sha256']:
            raise ValueError('Source differs: '+entry['path'])
    objects = {k:w.load_json(v['path'],v['sha256']) for k,v in p['json_inputs'].items()}
    audit = objects['reviewed_diagnostic_audit']
    if audit['pass'] is not True or audit['errors'] or audit['counts']['total'] != 1093:
        raise ValueError('Full independent diagnostic acceptance required')
    baseline, manifest = objects['baseline'], objects['manifest']
    records = w.validate_baseline(baseline, manifest)
    if len(records) != 5313 or sum(baseline.values()) != 1199:
        raise ValueError('Wrong baseline counts')
    score_spec = p['score_csv']
    scores = w.read_scores(dict(score_spec, column='old_visual_score'), records)
    if any(baseline[n] != int(scores[n] >= .55) for n in baseline):
        raise ValueError('Original T055 labels disagree with original CSV')
    progress = p['diagnostic_progress']
    if w.sha_file(progress['path']) != progress['sha256'] or audit['progress_sha256'] != progress['sha256']:
        raise ValueError('Diagnostic progress SHA differs')
    def canonical(value):
        return w.sha_bytes(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode())
    diagnostic={}
    with Path(progress['path']).open(encoding='utf-8') as stream:
        for line in stream:
            item=json.loads(line,object_pairs_hook=w.unique_pairs)
            row=item['row'];name=row['file_name']
            if name in diagnostic or item['row_sha256'] != canonical(row) or item['binding_sha256'] != audit['binding_sha256']:
                raise ValueError('Diagnostic row/member/hash differs')
            if row['old_score'] != scores[name]:
                raise ValueError('Reference score differs')
            diagnostic[name]=row
    if len(diagnostic) != 1093:
        raise ValueError('Diagnostic coverage incomplete')
    out.mkdir(parents=True,exist_ok=False)
    w.write_json(out/'started_20261017.json',{'status':'RUNNING','protocol_sha256':w.sha_file(protocol_path),'rule':RULE})
    candidate=dict(baseline); decisions=[];removed=[];new_removed=[];fallback=[]
    images_root=Path(p['images_root'])
    whole_names=[];view_names=[]
    for name in sorted(n for n in baseline if baseline[n] == 1):
        image=w.load_verified_rgb(images_root,records[name])
        full=w.red_pixels_rgb(image)
        row=diagnostic.get(name)
        reason='';box=None;index=None;replay=None;region=None
        if full == 0:
            if row is not None:
                raise ValueError('Unexpected diagnostic for whole-zero image')
            candidate[name]=0;reason='whole_image_zero_red';whole_names.append(name)
        else:
            if row is None:
                raise ValueError('Missing nonzero whole-image diagnostic')
            if row['image_sha256'] != records[name]['sha256'] or (row['width'],row['height']) != image.size or row['whole_red_pixels'] != full:
                raise ValueError('Image identity or whole count differs')
            logits=row['view_logits']
            if len(logits) != 21 or not all(math.isfinite(z) for z in logits):
                raise ValueError('Bad logits')
            index=max(range(21),key=lambda i:logits[i]);box=row['view_box'];replay=row['replay_score']
            z=logits[index];expected=1/(1+math.exp(-z)) if z>=0 else math.exp(z)/(1+math.exp(z))
            if index != row['max_index'] or replay != expected:
                raise ValueError('Bad first argmax/score')
            region=w.red_pixels_rgb(image.crop(tuple(box)))
            if region != row['roi_red_pixels']:
                raise ValueError('ROI color differs')
            if may_veto_roi(scores[name],replay,region):
                candidate[name]=0;reason='exact_replay_roi_zero_red';view_names.append(name)
            elif abs(scores[name]-replay)>1e-6 or replay<.55:
                reason='unreliable_replay_preserve_baseline';fallback.append(name)
            else:
                reason='exact_replay_roi_has_red'
        decision={'file_name':name,'image_sha256':records[name]['sha256'],'old_visual_score':scores[name],
            'replay_score':replay,'whole_red_pixels':full,'roi_red_pixels':region,'max_index':index,
            'view_box':box,'reason':reason,'baseline_label':1,'candidate_label':candidate[name]}
        decisions.append(decision)
        if candidate[name] == 0:
            item=dict(decision,selected_box=box,origin='whole_image' if box is None else 'selected_view',roi_red_pixels=0)
            removed.append(item)
            if box is not None:new_removed.append(item)
    if set(diagnostic) != set(n for n in baseline if baseline[n] == 1 and n not in whole_names):
        raise ValueError('Diagnostic member set differs')
    w.validate_baseline(candidate,manifest)
    if any(candidate[n] != 0 for n in baseline if baseline[n] == 0):
        raise ValueError('Original negative changed')
    w.write_json(out/'decisions_20261017.json',{'count':len(decisions),'records':decisions})
    w.write_json(out/'removed_images_20261017.json',{'count':len(removed),'records':removed})
    w.write_json(out/'new_local_removed_images_20261017.json',{'count':len(new_removed),'records':new_removed})
    w.write_json(out/'fallback_preserved_20261017.json',{'count':len(fallback),'file_names':fallback,'rule':'All non-exact replay positives are preserved'})
    gallery=load_module(root/'scripts/roi_red_pixel_veto_20261017/gallery.py','roi_safe_gallery')
    gallery_result=gallery.export_gallery(out,images_root,records,removed)
    # Make the new reliability rule visible in the existing gallery template.
    page=out/gallery_result['html']
    content=page.read_text(encoding='utf-8')
    content=content.replace('<body>','<body><p style="padding:12px;background:#fff3cd">本版统一规则：分数误差超过1e-6或重放标签不一致时，保留原判火，不触发局部否决。原T055及分数不改；本图库没有官方真值。最高响应窗口不是火焰检测框。</p>',1)
    page.write_text(content,encoding='utf-8')
    candidate_path=out/'V_official_T055_SAFE_ROI_RED_VETO_20261017.json'
    w.write_json(candidate_path,candidate)
    artifacts={f.relative_to(out).as_posix():{'sha256':w.sha_file(f),'bytes':f.stat().st_size} for f in sorted(out.rglob('*')) if f.is_file()}
    receipt={'status':'EXPORTED_PENDING_INDEPENDENT_REVIEW','rule':RULE,'protocol_sha256':w.sha_file(protocol_path),
        'total':len(candidate),'original_positive':sum(baseline.values()),'positive':sum(candidate.values()),
        'negative':len(candidate)-sum(candidate.values()),'whole_image_removed':len(whole_names),
        'new_local_removed':len(view_names),'total_removed':len(removed),'fallback_preserved':len(fallback),
        'diagnostic_source_sha256':progress['sha256'],'artifacts':artifacts,'gallery':gallery_result,
        'original_scores_replaced':False,'old_window_recovered':False,'rev2_accepted':False,
        'official_score':None,'uploaded':False,'GPU_forward':False,'created_at_utc':datetime.now(timezone.utc).isoformat()}
    w.write_json(out/'export_receipt_20261017.json',receipt)
    if 'torch' in sys.modules:raise ValueError('Unexpected torch import')
    print(json.dumps({k:receipt[k] for k in ('positive','negative','whole_image_removed','new_local_removed','fallback_preserved')},ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--protocol',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    export(args.protocol,args.out)
