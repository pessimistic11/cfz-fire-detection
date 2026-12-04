"""Prepare and preserve a separate AI visual review; never change official labels."""
from __future__ import annotations

import argparse
import csv
import html
import json
import random
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from .common import complete_stage, new_stage, read_csv, read_json, sha256, verified_stage, write_csv, write_json


def prepare(output):
    output = new_stage(output)
    root = Path('F:/AI/fire_project/runs/dino_cloud_20261001_recovered')
    migration = root/'unpacked/results/evaluation/error_migration.csv'
    images = Path('F:/AI/fire_project/datasets/official_train_flat_20260922')
    official = read_json(Path.cwd()/'train/train_image.json')
    members = {r['file_name']: r for r in read_csv(Path.cwd()/'data/n3_20260820/official1100_grouped_folds.csv')}
    rows = read_csv(migration)
    assert len(rows) == 1100 and len({r['file_name'] for r in rows}) == 1100
    rows = [r for r in rows if r['pred'] != r['true_label'] or r['n3_pred'] != r['true_label']]
    assert len(rows) == 317
    random.Random(20261001).shuffle(rows)
    manifest = []
    for index, row in enumerate(rows, 1):
        name = row['file_name']
        assert int(row['true_label']) == official[name]
        path = images/name
        assert sha256(path) == members[name]['sha256']
        with Image.open(path) as raw:
            size = ImageOps.exif_transpose(raw).size
        manifest.append(dict(row, review_id=f'R{index:03d}', image_path=str(path), image_sha256=members[name]['sha256'], width=size[0], height=size[1], sheet=f'sheet_{(index-1)//16+1:02d}.jpg', official_label_unchanged=True, historical_review_not_used_as_new_visual_evidence=True))
    write_json(output/'manifest.json', manifest)
    write_csv(output/'复审清单_初始.csv', manifest)
    sheets = output/'contact_sheets'; sheets.mkdir()
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 22)
    for start in range(0, len(manifest), 16):
        group = manifest[start:start+16]
        canvas = Image.new('RGB', (2560, 1720), (235,235,235))
        draw = ImageDraw.Draw(canvas)
        for slot, row in enumerate(group):
            x,y = (slot%4)*640,(slot//4)*430
            with Image.open(row['image_path']) as raw:
                img = ImageOps.exif_transpose(raw).convert('RGB')
                img.thumbnail((630, 385), Image.Resampling.LANCZOS)
            canvas.paste(img, (x+(640-img.width)//2,y+35+(385-img.height)//2))
            draw.text((x+10,y+5),f"{row['review_id']} | {row['width']}x{row['height']}", font=font, fill=(0,0,0))
        canvas.save(sheets/group[0]['sheet'], quality=96, subsampling=0)
    write_json(output/'review_protocol.json', {'scope':'union of N3 and DINO outer errors, 317 official training images', 'reviewer':'Codex AI visual review; not human adjudication', 'image_presentation':'unaltered full frame, EXIF orientation, aspect-preserving contact sheets; ambiguous items revisited using original images', 'first_pass_display':'review ID and dimensions only; model scores, official labels and historical semantics absent from image panels', 'visual_fire_values':['yes','no','uncertain'], 'confidence':'subjective high/medium/low; not calibrated probability', 'official_labels_modified':False, 'models_or_thresholds_modified':False, 'selection_bias':'error-selected subset, not representative test or new generalization evidence', 'input_predictions_sha256':sha256(migration)})
    return {'images': len(manifest), 'sheets':20, 'output':str(output)}


def append_decisions(output, records, revision=False, revision_method='original pixel crop second look after full-frame first pass'):
    output = Path(output)
    if (output/'complete.json').exists():
        raise ValueError('review already sealed; use a separate follow-up directory')
    allowed = {r['review_id'] for r in read_json(output/'manifest.json')}
    path = output/('revisions.jsonl' if revision else 'decisions.jsonl')
    previous = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()] if path.exists() else []
    existing = {r['review_id'] for r in previous}
    checked=[]
    for values in records:
        # ID, fire, confidence, dominant category, visual evidence, quality tags, original-view-needed
        rid, fire, confidence, category, evidence, tags, zoom = values
        if rid not in allowed or (not revision and rid in existing): raise ValueError('unknown or duplicate review ID')
        if fire not in {'yes','no','uncertain'} or confidence not in {'high','medium','low'}: raise ValueError('invalid review decision')
        if not evidence or not isinstance(tags,list) or type(zoom) is not bool: raise ValueError('invalid evidence record')
        checked.append({'review_id':rid,'visual_fire':fire,'confidence':confidence,'category':category,'visual_evidence':evidence,'quality_tags':tags,'needs_original_view':zoom,'review_method':revision_method if revision else 'full-frame contact sheet first look','reviewer':'Codex AI visual review'})
        existing.add(rid)
    with path.open('a', encoding='utf-8') as handle:
        for row in checked: handle.write(json.dumps(row,ensure_ascii=False)+'\n')
    return {'appended':len(checked),'records_in_file':len(previous)+len(checked)}


def semantic_group(decision):
    """Presentation categories only; never produce official labels or scores."""
    tags = set(decision['quality_tags'])
    category = decision['category']
    if decision['visual_fire'] == 'yes':
        if tags & {'tiny','small_target','small_flame','far_scene'} or any(x in category for x in ('小火','微小','远处','遮挡')):
            return '可见火焰：小火/远处/遮挡'
        return '可见火焰：其它'
    if tags & {'overexposure','overexposed','glare'} or '过曝' in category:
        return '过曝/强亮源'
    if tags & {'incandescent_material','embers'} or '炽热' in category:
        return '炽热物/余烬'
    if tags & {'synthetic_or_overlay','display_screen'} or any(x in category for x in ('图形','合成','屏幕')):
        return '图形/屏幕/合成'
    if tags & {'lamp','vehicle_light','sunset','sunlight','lightning'} or '灯光' in category:
        return '灯光/反射/自然光'
    if 'sparks' in tags:
        return '火花/烟雾'
    if tags & {'smoke','steam'} or any(x in category for x in ('烟','蒸汽')):
        return '烟雾/蒸汽'
    if tags & {'reflection','red_object'} or any(x in category for x in ('暖色','反光')):
        return '暖色物体/反光'
    return '其它/细节不足'


def review_csv(path, rows, fields):
    # UTF-8 BOM makes the Chinese observations readable in desktop Excel.
    with Path(path).open('w',encoding='utf-8-sig',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key:json.dumps(row.get(key),ensure_ascii=False) if isinstance(row.get(key),(list,dict)) else row.get(key,'') for key in fields})


def finalize(output):
    output=Path(output)
    if (output/'complete.json').exists():
        verified_stage(output)
        return {'already_complete':True,'output':str(output)}
    manifest=read_json(output/'manifest.json')
    first=[json.loads(x) for x in (output/'decisions.jsonl').read_text(encoding='utf-8').splitlines()]
    revisions=[json.loads(x) for x in (output/'revisions.jsonl').read_text(encoding='utf-8').splitlines()]
    ids={r['review_id'] for r in manifest}
    if len(ids)!=317 or len(first)!=317 or {r['review_id'] for r in first}!=ids:
        raise ValueError('317 unique first-pass observations required')
    initial={r['review_id']:r for r in first}
    latest=dict(initial)
    counts=Counter()
    for row in revisions:
        if row['review_id'] not in ids: raise ValueError('unknown revision member')
        latest[row['review_id']]=row
        counts[row['review_id']]+=1
    if any(row['needs_original_view'] for row in latest.values()):
        raise ValueError('original-image follow-ups still pending')
    zoom_ids={r['review_id'] for r in first if r['needs_original_view']}
    if not zoom_ids <= set(counts): raise ValueError('requested second looks missing')
    cloud=Path('F:/AI/fire_project/runs/dino_cloud_20261001_recovered')
    cloud_seal=verified_stage(cloud)
    bundle=Path('F:/AI/fire_project/dist/dino_classifier_20261001/bundle')
    official=read_json(Path.cwd()/'train/train_image.json')
    members=read_csv(Path.cwd()/'data/n3_20260820/official1100_grouped_folds.csv')
    if len(official)!=1100 or len(members)!=1100: raise ValueError('official member count changed')
    if sha256(Path.cwd()/'train/train_image.json')!=sha256(bundle/'train_image.json'):
        raise ValueError('official label bytes changed')
    if sha256(Path.cwd()/'train/train_coco.json')!=sha256(bundle/'train_coco.json'):
        raise ValueError('official COCO bytes changed')
    image_dir=Path('F:/AI/fire_project/datasets/official_train_flat_20260922')
    for row in members:
        if sha256(image_dir/row['file_name'])!=row['sha256']:
            raise ValueError('official image changed: '+row['file_name'])
    preserved=read_json(Path('F:/AI/fire_project/audits/preservation_20261001_after_cloud/preservation_audit.json'))
    for path,digest in preserved['n3_hashes'].items():
        if sha256(Path.cwd()/path)!=digest: raise ValueError('N3 asset changed: '+path)
    frozen=Path.cwd()/'configs/frozen_candidates/20260830_n3_submission_baseline.json'
    if sha256(frozen)!=preserved['n3_frozen_manifest_sha256']: raise ValueError('N3 freeze changed')
    migration=cloud/'unpacked/results/evaluation/error_migration.csv'
    if sha256(migration)!=read_json(output/'review_protocol.json')['input_predictions_sha256']:
        raise ValueError('paired predictions changed')
    paired=read_csv(migration)
    expected={r['file_name'] for r in paired if r['pred']!=r['true_label'] or r['n3_pred']!=r['true_label']}
    if {r['file_name'] for r in manifest}!=expected: raise ValueError('error union scope changed')
    historical={r['file_name']:r for r in read_csv(Path('F:/AI/fire_project/runs/diagnosis_20261001_final/error_cross_table.csv'))}
    disputes={'raw_fire_relabel_dp_20662.jpg','raw_fire_relabel_dp_20550.jpg'}
    rows=[]
    for member in manifest:
        rid=member['review_id']; decision=latest[rid]
        official_label=official[member['file_name']]
        if official_label!=int(member['true_label']): raise ValueError('label association changed')
        fire=decision['visual_fire']
        agrees='uncertain' if fire=='uncertain' else ('agrees' if (fire=='yes')==bool(official_label) else 'visibility_disagreement')
        row=dict(member,**decision,official_label=official_label,official_comparison=agrees,
            semantic_group=semantic_group(decision),revision_count=counts[rid],
            first_pass_visual_fire=initial[rid]['visual_fire'],first_pass_confidence=initial[rid]['confidence'],
            first_pass_evidence=initial[rid]['visual_evidence'],
            prior_user_adjudication_preserved=member['file_name'] in disputes,
            historical_semantic_category=historical.get(member['file_name'],{}).get('semantic_category',''),
            historical_review_origin=historical.get(member['file_name'],{}).get('review_origin',''),
            next_action='保留既有用户裁决及官方标签' if member['file_name'] in disputes else ('原图证据不足，保留不确定与官方标签' if fire=='uncertain' else ('仅列明火可见性差异，保留官方标签' if agrees=='visibility_disagreement' else '诊断证据已记录')),
            review_label_usage='diagnostic observation only; not an official label or model target')
        rows.append(row)
    fields=list(rows[0])
    write_json(output/'reviewed_records.json',rows)
    review_csv(output/'复审清单_已完成.csv',rows,fields)
    review_csv(output/'不确定样本.csv',[r for r in rows if r['visual_fire']=='uncertain'],fields)
    review_csv(output/'明火可见性与官方标签差异_非改标.csv',[r for r in rows if r['official_comparison']=='visibility_disagreement'],fields)
    cross=[]
    for dimension in ('transition','source_family','semantic_group'):
        for value in sorted({r[dimension] for r in rows}):
            group=[r for r in rows if r[dimension]==value]
            stat=Counter(r['visual_fire'] for r in group)
            cross.append({'dimension':dimension,'value':value,'n':len(group),'yes':stat['yes'],'no':stat['no'],'uncertain':stat['uncertain'],
                'official_positive':sum(r['official_label'] for r in group),
                'visibility_disagreement':sum(r['official_comparison']=='visibility_disagreement' for r in group)})
    review_csv(output/'复审分类交叉统计.csv',cross,list(cross[0]))
    summary={'scope_images':len(rows),'n3_error_images':204,'dino_error_images':265,'dino_new_errors':113,
        'official_positive':sum(r['official_label'] for r in rows),'official_negative':sum(not r['official_label'] for r in rows),
        'visual_fire':dict(Counter(r['visual_fire'] for r in rows)),
        'comparison':dict(Counter(r['official_comparison'] for r in rows)),
        'first_pass_images':len(first),'initial_original_followup_images':len(zoom_ids),
        'revised_unique_images':len(counts),'revision_records':len(revisions),
        'visual_decision_changed_images':sum(r['visual_fire']!=r['first_pass_visual_fire'] for r in rows),
        'post_label_comparison_followup_images':14,
        'semantic_groups':dict(Counter(r['semantic_group'] for r in rows)),
        'official_labels_modified':False,'models_thresholds_or_features_modified':False,
        'reviewer':'Codex AI visual review, not human adjudication',
        'no_definition':'未见可确认明火；不代表证明不存在燃烧或应改为负标签',
        'confidence_definition':'主观视觉判断，不是校准概率',
        'selection_bias':'N3/DINO errors only; first pass hides labels/scores, later disagreement review knows official labels; not blind evaluation',
        'cloud_results_sealed_files_verified':len(cloud_seal['files']),
        'cross_statistics':cross}
    write_json(output/'summary.json',summary)
    acceptance={'reviewed_images':317,'original_followups_complete':True,'official_images_sha256_verified':1100,
        'official_labels_sha256':sha256(Path.cwd()/'train/train_image.json'),
        'official_coco_sha256':sha256(Path.cwd()/'train/train_coco.json'),
        'n3_frozen_manifest_sha256':sha256(frozen),'n3_assets_hashes_unchanged':True,
        'cloud_complete_sha256':sha256(cloud/'complete.json'),'cloud_seal_still_valid':True,
        'review_code_sha256':sha256(Path(__file__)),
        'data_moved_deleted_or_relabeled':False,'gpu_started':False}
    write_json(output/'review_acceptance.json',acceptance)
    cards=[]
    labels={'yes':'可见火焰','no':'未见可确认明火','uncertain':'不确定'}
    for row in rows:
        esc=lambda x:html.escape(str(x),quote=True)
        src='../../datasets/official_train_flat_20260922/'+row['file_name']
        caption=f"{row['review_id']} · {labels[row['visual_fire']]} · {row['confidence']}"
        cards.append(f'''<article data-fire="{esc(row['visual_fire'])}" data-transition="{esc(row['transition'])}" data-status="{esc(row['official_comparison'])}" data-search="{esc(row['file_name']+' '+row['category']+' '+row['source_family'])}">
<h2>{esc(caption)}</h2><a href="{esc(src)}" target="_blank"><img loading="lazy" src="{esc(src)}" alt="{esc(row['review_id'])}完整原图"></a>
<p class="name">{esc(row['file_name'])}</p><p>{esc(row['visual_evidence'])}</p><p>{esc(row['semantic_group'])} · {esc(row['source_family'])}</p>
<details><summary>标签、预测及审核依据</summary><p>官方标签：{row['official_label']}，保持原值。N3→DINO：{esc(row['transition'])}。</p><p>N3分数 {esc(row['n3_score'])}；DINO分数 {esc(row['score'])}，阈值 {esc(row['threshold'])}。</p><p>最终查看方式：{esc(row['review_method'])}。</p><p>首轮：{esc(row['first_pass_evidence'])}；修订记录 {row['revision_count']} 条。</p><p>{esc(row['next_action'])}</p><p>SHA256 {esc(row['image_sha256'])}</p></details></article>''')
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>AI视觉复审清单</title>
<style>body{margin:24px;background:#f4f5f7;color:#17202c;font:16px system-ui}h1{font-size:28px}header{max-width:1100px}nav{display:flex;flex-wrap:wrap;gap:10px;position:sticky;top:0;background:#f4f5f7;padding:12px 0}input,select{padding:10px;font:inherit;border:1px solid #bac3cc;border-radius:7px}main{display:grid;grid-template-columns:repeat(auto-fill,minmax(350px,1fr));gap:16px}article{background:white;border-radius:12px;padding:16px}article[hidden]{display:none}h2{font-size:18px}img{width:100%;height:260px;object-fit:contain;background:#e9edf2}.name{overflow-wrap:anywhere;font-size:13px}details{font-size:13px;overflow-wrap:anywhere}summary{cursor:pointer}p{line-height:1.65}#count{padding:10px}</style>
<header><h1>AI视觉复审 · 317张</h1><p>逐图观察由Codex AI完成。仅覆盖N3与DINO错误并集；这不是独立盲测或人工终审。官方标签与模型全部保持原值。点击图片查看完整原图。</p><p>“未见可确认明火”是画面可见性结论；烟雾、过曝、炽热物或遮挡不能直接据此改标。主观置信度不是校准概率。</p></header>
<nav><input id="search" placeholder="搜索文件名、类别、来源"><select id="fire"><option value="">全部视觉判断</option><option value="yes">可见火焰</option><option value="no">未见可确认明火</option><option value="uncertain">不确定</option></select><select id="status"><option value="">全部标签对照</option><option value="agrees">观察与标签一致</option><option value="visibility_disagreement">可见性差异（非改标）</option><option value="uncertain">不确定</option></select><select id="transition"><option value="">全部错误迁移</option>'''
    page+=''.join(f'<option>{html.escape(x)}</option>' for x in sorted({r['transition'] for r in rows}))
    page+='</select><span id="count"></span></nav><main>'+''.join(cards)+'</main>'
    page+='''<script>const controls=['search','fire','status','transition'].map(id=>document.getElementById(id));function filter(){const [q,f,s,t]=controls.map(x=>x.value.toLowerCase());let n=0;for(const a of document.querySelectorAll('article')){a.hidden=!((!q||a.dataset.search.toLowerCase().includes(q))&&(!f||a.dataset.fire===f)&&(!s||a.dataset.status===s)&&(!t||a.dataset.transition.toLowerCase()===t));if(!a.hidden)n++;}document.getElementById('count').textContent=n+' / 317张';}controls.forEach(x=>x.addEventListener('input',filter));filter();</script></html>'''
    (output/'复审图库.html').write_text(page,encoding='utf-8')
    complete_stage(output,{'paired_predictions_sha256':sha256(migration),'official_labels_sha256':acceptance['official_labels_sha256'],
        'n3_frozen_manifest_sha256':sha256(frozen),'review_code_sha256':acceptance['review_code_sha256']})
    verified_stage(output)
    return summary


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--finalize',action='store_true')
    a=p.parse_args()
    result=finalize(a.output) if a.finalize else prepare(a.output)
    print(json.dumps(result,ensure_ascii=False))
