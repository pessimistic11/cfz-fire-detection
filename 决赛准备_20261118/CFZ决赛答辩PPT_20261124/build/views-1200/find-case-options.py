import json, math
from pathlib import Path
p=Path.cwd().parent
def read(f):return json.loads(f.read_text(encoding='utf-8-sig'))
run=read(p/'答辩研究_1200图组合回放_20261125/result_1200.json')
index=read(Path.cwd()/'output/答辩素材包_20261125/真实样本/样本索引.json')
print('CURATED',[(a['id'],a.get('subject','')) for a in index['research_images']])
log={j['id']:j for l in (p/'多尺度视图复核_20261124/A_视图分数/out/A_21视图分数_20261124.jsonl').read_text(encoding='utf-8-sig').splitlines() if l.strip() for j in [json.loads(l)]}
rows={r['id']:r for r in run['rows']}
for group in (1,0):
    print('\n',group)
    for k,r in rows.items():
        l=log[k]['logits']
        s1=1/(1+math.exp(-l[0]))
        if r['label_source']!='human' or r['label']!=group or (group==1 and not r['small_fire']) or s1>=.55 or r['p']<.55: continue
        if group==0 and k not in ('D424','D724') and not any(a['id']==k for a in index['research_images']): continue
        if group==1 and not (r['p']>=.85 and s1<.35): continue
        print(k,r['split'],round(s1,3),round(r['p'],3),log[k]['argmax_index'])

