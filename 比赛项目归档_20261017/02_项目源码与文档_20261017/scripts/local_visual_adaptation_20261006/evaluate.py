"""Fixed adapted arm nested calibration; frozen arm comparison only."""
import argparse,csv,json,math
from fractions import Fraction
from pathlib import Path
from .data import sha,write

def confusion(data):
    c={k:sum(int(r['true_label'])==y and int(r['pred'])==p for r in data) for k,y,p in [('tp',1,1),('fp',0,1),('fn',1,0),('tn',0,0)]}
    p=c['tp']+c['fn'];n=c['tn']+c['fp'];den=2*c['tp']+c['fp']+c['fn']
    return {**c,'f1':2*c['tp']/den if p else None,'recall':c['tp']/p if p else None,'specificity':c['tn']/n if n else None}
def threshold(scores,labels):
    if len(scores)!=len(labels) or set(labels)!={0,1} or not all(math.isfinite(s) and 0<=s<=1 for s in scores):raise ValueError('Calibration pool')
    u=sorted(set(scores));ts=[(u[0]/2,u[0])]
    for lo,hi in zip(u[:-1],u[1:]):
        t=(lo+hi)/2;ts.append((t if t>lo else hi,hi-lo))
    last=u[-1];t=(last+1)/2;ts.append((t if t>last else math.nextafter(last,math.inf),1-last))
    best=None
    for t,width in ts:
        c=confusion([{'true_label':y,'pred':int(s>=t)} for s,y in zip(scores,labels)])
        key=(Fraction(2*c['tp'],max(1,2*c['tp']+c['fp']+c['fn'])),Fraction(c['tp'],c['tp']+c['fn']),width,-t)
        if best is None or key>best[0]:best=(key,{'threshold':t,'plateau_width':width,'confusion':c})
    return best[1]
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def load_fit(matrix,arm,task,expected_train,expected_score):
    folder=matrix/f'{arm}_{task}'; comp=read(folder/'completion.json');manifest=read(folder/'train_manifest.json');score=read(folder/'scores.json')
    if comp['arm']!=arm or comp['task']!=task or manifest['arm']!=arm or score['arm']!=arm:raise ValueError('Fit identity')
    if comp['last_sha256']!=sha(folder/'last.pt') or score['last_sha256']!=comp['last_sha256'] or comp['training_manifest_sha256']!=sha(folder/'train_manifest.json'):raise ValueError('Fit hash')
    if set(manifest['task']['train_members'])!=set(expected_train) or len(manifest['task']['train_members'])!=len(expected_train):raise ValueError('Training membership')
    names=[r['file_name'] for r in score['rows']]
    if set(names)!=set(expected_score) or len(names)!=len(set(names)):raise ValueError('Scoring membership')
    for r in score['rows']:
        z=r['view_logits'];s=r['image_score']
        if len(z)!=21 or not all(math.isfinite(v) for v in z) or not math.isfinite(s) or not 0<=s<=1:raise ValueError('Invalid score')
        index=max(range(21),key=lambda j:z[j]);val=z[index];prob=1/(1+math.exp(-val)) if val>=0 else math.exp(val)/(1+math.exp(val))
        if index!=r['max_index'] or abs(prob-s)>1e-7:raise ValueError('Max evidence mismatch')
    files={p.name:sha(p) for p in [folder/'last.pt',folder/'completion.json',folder/'train_manifest.json',folder/'scores.json']}
    return {r['file_name']:r['image_score'] for r in score['rows']},files
def evaluate(prepared,matrix,out):
    prepared=Path(prepared);matrix=Path(matrix);out=Path(out)
    if out.exists():raise FileExistsError('Do not overwrite evaluation')
    m=read(prepared/'data_manifest.json');rmap={r['file_name']:r for r in m['records']};allnames=set(rmap);fits={};dependencies={}
    for arm in ('frozen','adapted'):
        for task in m['tasks']:
            excluded=task['excluded_folds'];score_names={n for n,r in rmap.items() if r['fold'] in excluded}
            got,files=load_fit(matrix,arm,task['task'],allnames-score_names,score_names);fits[(arm,task['task'])]=got;dependencies[f'{arm}_{task["task"]}']=files
    predictions={};decisions=[]
    for arm in ('frozen','adapted'):
        data=[]
        for o in range(5):
            inner={}
            for i in range(5):
                if i!=o:
                    task='D'+''.join(map(str,sorted((o,i))));inner.update({n:s for n,s in fits[(arm,task)].items() if rmap[n]['fold']==i})
            expected={n for n,r in rmap.items() if r['fold']!=o}
            if set(inner)!=expected:raise ValueError('Inner OOF coverage')
            decision=threshold(list(inner.values()),[rmap[n]['label'] for n in inner]);t=decision['threshold']
            decisions.append({'arm':arm,'outer':o,**decision,'inner_tasks':['D'+''.join(map(str,sorted((o,i)))) for i in range(5) if i!=o]})
            for n,s in fits[(arm,f'E{o}')].items():
                r=rmap[n];data.append({'file_name':n,'fold':o,'source_family':r['source_family'],'true_label':r['label'],'score':s,'threshold':t,'pred':int(s>=t)})
        if len(data)!=1100 or {r['file_name'] for r in data}!=allnames:raise ValueError('Outer coverage')
        predictions[arm]=data
    out.mkdir(parents=True)
    for arm,data in predictions.items():
        with (out/f'{arm}_outer_predictions.csv').open('x',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    c=confusion(predictions['adapted']);qualified=Fraction(2*c['tp'],2*c['tp']+c['fp']+c['fn'])>=Fraction(894130,1000000)
    write(out/'report.json',{'scope':'source-isolated internal validation; not official or blind','verdict':'QUALIFIED_PENDING_INDEPENDENT_ACCEPTANCE' if qualified else 'KEEP_N3','arms':{a:{'overall':confusion(d),'per_source':{str(o):confusion([r for r in d if r['fold']==o]) for o in range(5)}} for a,d in predictions.items()},'decisions':decisions,'model_dependencies':dependencies,'note':'Other AUC, migration, bootstrap and production checks remain required before final acceptance; no baseline substitution'})
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('prepared','matrix','out'):p.add_argument('--'+key,required=True)
    a=p.parse_args();evaluate(a.prepared,a.matrix,a.out)
