"""Fixed-rule CPU comparison; visual material has no manually supplied labels."""
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageOps,ImageDraw
cv2.setNumThreads(1)
ROOT=Path(__file__).resolve().parents[2]
OUT=Path('F:/AI/fire_project/reviews/last_submission_visual_review_20261017/attempt1_20261017')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(path,expected):
    if sha(path)!=expected:raise ValueError('Input hash mismatch')
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def write(path,value):
    with path.open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2);f.write('\n')
def views(w,h):
    result=[(0,0,w,h)]
    for ratio,n in ((.6,2),(.3,4)):
        cw,ch=math.ceil(w*ratio),math.ceil(h*ratio)
        for yi in range(n):
            for xi in range(n):
                x=math.floor(xi*(w-cw)/(n-1)+.5);y=math.floor(yi*(h-ch)/(n-1)+.5)
                result.append((x,y,x+cw,y+ch))
    return result
def sigmoid(z):return 1/(1+math.exp(-z)) if z>=0 else math.exp(z)/(1+math.exp(z))
OUT.mkdir(parents=True,exist_ok=False)
# Freeze the small set of global rules before measuring their changed members.
write(OUT/'comparison_protocol_20261017.json',{'fixed_candidates':['A=T055 AND original whole-image red rule','B=T070 AND original whole-image red rule','C=A AND no positive-view-red-evidence veto, exact replay only'],
 'thresholds':[.55,.70],'hsv':'(H<=10 or H>=170),S>=80,V>=80,count>=1',
 'C_positive_view':'sigmoid(logit)>=0.55, any of fixed21 including full frame',
 'C_unreliable_score':'preserve original A label','manual_labels':False,'search_other_thresholds':False,
 'GPU':False,'auto_upload':False,'purpose':'diagnostic comparison of uniform methods; not official performance'})
folder=Path('F:/AI/fire_project/runs/visual_threshold_candidates_20261016/attempt1_20261016/submission_ready_20261016')
t55=read(folder/'V_official_T055_20261016.json','e8d8ceadac0ad71b0a563ce599ada409c5e53ba5c3fcf5f614ecde4a550a8970')
t70=read(folder/'V_official_T070_20261016.json','de566f7e739f98e260805cf1b205079f30db6c7437a64369c901b73932153df7')
whole=read('F:/AI/fire_project/runs/red_pixel_veto_20261017/attempt1_20261017/candidate/V_official_T055_RED_VETO_20261017.json','e351ce5f62ee1dfb25f4796d8016f5b2a137d3474bdbbfaff51db79ada45ddee')
manifest=read('F:/AI/fire_project/runs/official_test_release_20261014/attempt1_20261014/test_manifest_20261014.json','733ca129ac78a682fb3d32b1a284a96859e4990e03f449709c71e5ca1f5198b7')
records={r['file_name']:r for r in manifest['records']}
score_path=Path('F:/AI/fire_project/runs/competition_day_20261014/B_inference/formal_attempt1_20261014/final/predictions_20261014.csv')
if sha(score_path)!='f2506df15b016a51393cb181d09dac58e041ba6ea3f699c19789800faa4012d9':raise ValueError('Score SHA')
with score_path.open(encoding='utf-8-sig',newline='') as f:scores={r['file_name']:float(r['old_visual_score']) for r in csv.DictReader(f)}
for n in records:
    if t55[n]!=int(scores[n]>=.55) or t70[n]!=int(scores[n]>=.70):raise ValueError('Threshold derivation')
candidateB={n:int(t70[n] and whole[n]) for n in t55}
cache=Path('F:/AI/fire_project/runs/roi_red_pixel_veto_20261017/diagnostic_attempt3_20261017/diagnostic_progress_20261017.jsonl')
if sha(cache)!='ff2bc13879fd7eb60ef100bff2a31fa0dbcc2b2f6a2748c4a41d14b969058fb3':raise ValueError('Cache SHA')
rows={v['row']['file_name']:v['row'] for v in (json.loads(l) for l in cache.read_text(encoding='utf-8').splitlines())}
candidateC=dict(whole);view_checks=[]
image_root=Path('F:/AI/火灾/数据集/算法1  测试集及结果提交说明/火情测试集图像')
def rgb(name):
    raw=(image_root/name).read_bytes();rec=records[name]
    if hashlib.sha256(raw).hexdigest()!=rec['sha256'] or len(raw)!=rec['bytes']:raise ValueError('Image SHA')
    with Image.open(io.BytesIO(raw)) as im:return ImageOps.exif_transpose(im).convert('RGB')
for name,row in rows.items():
    if row['roi_red_pixels']!=0 or abs(row['old_score']-row['replay_score'])>1e-6 or row['replay_score']<.55:continue
    image=rgb(name);hsv=cv2.cvtColor(np.array(image),cv2.COLOR_RGB2HSV)
    mask=(((hsv[...,0]<=10)|(hsv[...,0]>=170))&(hsv[...,1]>=80)&(hsv[...,2]>=80))
    counts=[];positive=[]
    for i,box in enumerate(views(*image.size)):
        x1,y1,x2,y2=box;counts.append(int(mask[y1:y2,x1:x2].sum()))
        if sigmoid(row['view_logits'][i])>=.55:positive.append(i)
    evidence=[i for i in positive if counts[i]>0]
    if not evidence:candidateC[name]=0
    view_checks.append({'file_name':name,'image_sha256':records[name]['sha256'],'positive_views':positive,'red_counts_21':counts,
                        'red_positive_views':evidence,'C_preserved':bool(evidence),'max_index':row['max_index']})
write(OUT/'multiview_color_evidence_20261017.json',{'count':len(view_checks),'records':view_checks})
# T070's 40 removed predictions are displayed without assigning visual truth.
delta=sorted(n for n in t55 if t55[n]==1 and t70[n]==0)
sheets=OUT/'T070_delta_sheets';sheets.mkdir()
for start in range(0,len(delta),12):
    sheet=Image.new('RGB',(1440,1320),'white')
    for k,name in enumerate(delta[start:start+12]):
        tile=Image.new('RGB',(480,330),'#eeeeee');draw=ImageDraw.Draw(tile)
        draw.text((8,6),f'#{start+k+1:02d} T055=1 -> T070=0  score={scores[name]:.9f}',fill='black')
        draw.text((8,24),name,fill='black')
        draw.text((8,42),f'whole-red candidate keeps={whole[name]}',fill='black')
        im=ImageOps.contain(rgb(name),(460,265));tile.paste(im,((480-im.width)//2,60+(265-im.height)//2))
        sheet.paste(tile,((k%3)*480,(k//3)*330))
    sheet.save(sheets/f'T070_delta_sheet_{start//12+1:02d}_20261017.png')
write(OUT/'T070_delta_manifest_20261017.json',{'count':len(delta),'file_names':delta})
summary={}
for key,candidate in [('A',whole),('B',candidateB),('C',candidateC)]:
    if set(candidate)!=set(records) or any(type(v)is not int or v not in (0,1) for v in candidate.values()):raise ValueError('Submission schema')
    summary[key]={'positive':sum(candidate.values()),'negative':len(candidate)-sum(candidate.values()),
                  'removed_from_T055':sum(t55[n]==1 and candidate[n]==0 for n in t55)}
# New rules remain comparison artifacts, not automatic submission releases.
write(OUT/'B_T070_whole_red_comparison_20261017.json',candidateB)
write(OUT/'C_T055_multiview_red_comparison_20261017.json',candidateC)
write(OUT/'summary_20261017.json',{'candidates':summary,'T070_removed_count':len(delta),
 'T070_removed_already_whole_veto':sum(whole[n]==0 for n in delta),
 'C_extra_removed':sorted(n for n in whole if whole[n]==1 and candidateC[n]==0),
 'C_rescued_vs_single_ROI':sum(v['C_preserved'] for v in view_checks),'official_scores_unknown':True,'manual_labels':False,'uploaded':False})
print(json.dumps(read(OUT/'summary_20261017.json',sha(OUT/'summary_20261017.json')),ensure_ascii=True))
