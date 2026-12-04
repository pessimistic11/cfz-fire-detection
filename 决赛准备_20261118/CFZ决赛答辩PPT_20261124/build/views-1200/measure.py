from pathlib import Path
from PIL import Image, ImageOps
import hashlib, json, math, runpy
project = Path.cwd()
prep = project.parent
work = project/'build'/'views-1200'
cache = prep/'多尺度视图复核_20261124/A_视图分数/out/A_21视图分数_20261124.jsonl'
replay = prep/'答辩研究_1200图组合回放_20261125/result_1200.json'
old_view = prep/'答辩算法证据_20261124/视觉视图数量对照_20261124.json'
measure = runpy.run_path(str(old_view.with_name('复算视觉视图数量对照_20261124.py')))['measure']
def read(file):
    return json.loads(file.read_text(encoding='utf-8-sig'))
full = read(replay)
rows = full['rows']
labels = {row['id']:row for row in rows}
cache_rows = [json.loads(line) for line in cache.read_text(encoding='utf-8-sig').splitlines() if line]
counts=(1,5,21)
assert len(rows) == len(labels) == len(cache_rows) == full['full']['images'] == 1200
assert set(labels)=={item['id'] for item in cache_rows}
cases, scored = {}, []
max_diff = 0.0
for item in cache_rows:
    k = item['id']
    label = labels[k]
    assert label['sha256'] == item['sha256'], k
    w, h = item['width'], item['height']
    boxes, logits = item['boxes'], item['logits']
    assert len(boxes)==len(logits)==21 and boxes[0]==[0,0,w,h], k
    for start, end, ratio in ((1,5,.6),(5,21,.3)):
        assert {(x2-x1, y2-y1) for x1,y1,x2,y2 in boxes[start:end]}=={(math.ceil(w*ratio),math.ceil(h*ratio))}, k
    assert all(math.isfinite(score) for score in logits)
    scores = {str(n):1/(1+math.exp(-max(logits[:n]))) for n in counts}
    predictions = {n:int(prob>=.55) for n,prob in scores.items()}
    diff = abs(scores['21']-label['p'])
    max_diff = max(max_diff,diff)
    assert diff < 0.00001 and predictions['21']==label['visual'], (k,diff)
    highest = logits.index(max(logits))
    row = dict(image_id=k,image_sha256=item['sha256'],label=label['label'],split=label['split'],label_source=label['label_source'],
        small_fire=label['small_fire']==1,scores=scores,predictions=predictions,highest_view_index=highest)
    if row['label'] in (0,1):
        scored.append(row)
    if k in ('D296','D724','D189','R170','D424'):
        assert highest > 0
        cases[k] = dict(row, highest_view_box=boxes[highest], pixel_size=[w,h])
assert len(scored)==1190
metrics={str(n):measure(scored,n) for n in counts}
for key in ('tp','fp','fn','tn','small_hits','small_total'):
    assert metrics['21'][key]==full['full']['metrics']['visual'][key], key
old = read(old_view)['groups']['historical_D']
old_ids={row['image_id'] for row in old['rows']}
subset=[row for row in scored if row['image_id'] in old_ids]
assert len(subset)==284 and {str(n):measure(subset,n) for n in counts}==old['metrics']
d = cases['D724']
assert d['label']==0 and d['predictions']['1']==0 and d['predictions']['21']==1
for k, entry in cases.items():
    original=Path('F:/AI/离线火情规则研究_1200张_20261123/原图')/entry['split']/(k+'.jpg')
    assert hashlib.sha256(original.read_bytes()).hexdigest()==entry['image_sha256']
    with Image.open(original) as image:
        assert list(ImageOps.exif_transpose(image).size)==entry['pixel_size']
    assert entry['label_source']=='human' and entry['predictions']['1']==0 and entry['predictions']['21']==1
    entry['original']=str(original)
result=dict(images=len(rows), scored=len(scored), uncertain=len(rows)-len(scored),
    threshold=.55, metrics=metrics, cases=cases, max_visual_score_difference=max_diff,
    inputs={str(file):hashlib.sha256(file.read_bytes()).hexdigest() for file in (cache,replay,old_view)})
(work/'视图数量对照_1200.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(metrics,ensure_ascii=False))
print(json.dumps(d,ensure_ascii=False))



