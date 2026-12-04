"""Supplemental dependency engineering check and full-frame review sheets."""
from pathlib import Path
import csv,json,hashlib
from PIL import Image,ImageOps,ImageDraw,ImageFont
from scripts.s16_prior_correction_20261006.dependencies import bind,verify

ROOT=Path(__file__).resolve().parents[1]
RUN=Path('F:/AI/fire_project/runs/s16_prior_correction_20261006/attempt1')
OLD=Path('F:/AI/fire_project/runs/metric_advancement_cloud_results_20261003/extracted/run_attempt2')
REVIEW=Path('F:/AI/fire_project/reviews/P3_remaining_visual_review_20261006')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def write(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:json.dump(d,f,ensure_ascii=False,indent=2)
def dependencies():
    check=read(Path('F:/AI/fire_project/audits/P3_closeout_20261006/inner_detector_dependency_supplement_20261006.json'))
    new=[]
    for ref in check['references']:
        got=bind(OLD,ref['branch'],ref['outer'],'inner'); expected=set()
        for role in ref['actual_inner_dependencies']:
            expected.add(role['aggregated_score_csv'])
            for task in role['tasks']:expected.update(task['dependencies'])
        assert set(got)==expected; assert verify(OLD,got)
        new.append({'branch':ref['branch'],'outer':ref['outer'],'kind':'inner','files':got})
    write(RUN/'engineering/detector_dependency_verification.json',{'pass':True,'bindings':new,'note':'New reusable binding checked against independently archived actual Dij dependencies; original runner unchanged.'})
    print('DEPENDENCIES',len(new),'inner roles checked')
def sheets():
    with Path('F:/AI/fire_project/audits/P3_result_review_20261006/error_review_queue_20261006.csv').open(encoding='utf-8-sig') as f:q=list(csv.DictReader(f))
    unknown=[r for r in q if r['historical_visual_fire']=='未复审'];assert len(unknown)==32
    with (ROOT/'data/n3_20260820/official1100_grouped_folds.csv').open(encoding='utf-8') as f:source={r['file_name']:r for r in csv.DictReader(f)}
    REVIEW.mkdir(parents=True,exist_ok=False); manifest=[]
    # Full frames, numbered only on the contact sheet. No overlay of labels/bboxes.
    for group in range(8):
        sheet=Image.new('RGB',(1600,1200),(240,240,240));draw=ImageDraw.Draw(sheet)
        for slot,r in enumerate(unknown[4*group:4*group+4]):
            n=r['file_name'];p=ROOT/'train/images'/n; assert digest(p)==source[n]['sha256']
            with Image.open(p) as im:im=ImageOps.exif_transpose(im).convert('RGB');dims=im.size;im.thumbnail((780,550))
            x=(slot%2)*800+(800-im.width)//2;y=(slot//2)*600+35+(550-im.height)//2;sheet.paste(im,(x,y))
            rid=4*group+slot+1;draw.text(((slot%2)*800+12,(slot//2)*600+8),str(rid)+' '+n,fill=(0,0,0))
            manifest.append({'review_id':rid,'file_name':n,'image_path':str(p),'sha256':source[n]['sha256'],'width':dims[0],'height':dims[1],'sheet':f'sheet{group+1}.jpg','official_label_unchanged':True})
        sheet.save(REVIEW/f'sheet{group+1}.jpg',quality=96)
    write(REVIEW/'manifest.json',{'scope':'AI visibility review; non-blind explanation only; no relabeling','images':manifest})
    print('REVIEW',32,'images,8sheets')
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['dependencies','sheets']);a=p.parse_args();globals()[a.stage]()
