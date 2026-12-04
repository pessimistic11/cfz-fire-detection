import csv, json, re
from collections import Counter, defaultdict
from pathlib import Path

root=Path('F:/AI/比赛项目归档_20261017')
fold_file=root/'01_最终模型与复现_20261017/data/official1100/official1100_grouped_folds.csv'
source=root/'02_项目源码与文档_20261017/docs/coordination/reports/metric_advancement/达标候选B阶段生产交付与V_official后验登记_20261008.md'
report=source.read_text(encoding='utf-8-sig').split('## 3. V_official 透明后验登记')[1].split('## 4.')[0]
match=re.search(r'tp(\d+)/fp(\d+)/fn(\d+)/tn(\d+)',report)
tp,fp,fn,tn=map(int,match.groups())
recorded_f1, recorded_recall=map(float,re.search(r'F1 ([\d.]+)、Recall ([\d.]+)',report).groups())
threshold=float(re.search(r'\*\*阈值\*\*：\x60([\d.]+)\x60',report).group(1))
groups=defaultdict(set)
with fold_file.open(encoding='utf-8-sig',newline='') as fi:
    rows=list(csv.DictReader(fi))
labels=Counter(row['label'] for row in rows)
sizes=Counter(row['fold'] for row in rows)
for row in rows: groups[row['fold']].add(row['source_family'])
assert len(rows)==tp+fp+fn+tn==1100
assert tp+fn==labels['1'] and fp+tn==labels['0']
assert len(groups)==len({next(iter(names)) for names in groups.values() if len(names)==1})==5
f1=2*tp/(2*tp+fp+fn)
recall=tp/(tp+fn)
assert abs(f1-recorded_f1)<1e-8 and abs(recall-recorded_recall)<1e-6
result=dict(tp=tp,fp=fp,fn=fn,tn=tn,f1=f1,recall=recall,total=len(rows),
            fold_sizes=[sizes[i] for i in sorted(sizes)],threshold=threshold,source=str(source),fold_csv=str(fold_file))
Path('build/visual-validation/evidence.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(f'OOF {tp}/{fp}/{fn}/{tn}; fold sizes {result["fold_sizes"]}')

