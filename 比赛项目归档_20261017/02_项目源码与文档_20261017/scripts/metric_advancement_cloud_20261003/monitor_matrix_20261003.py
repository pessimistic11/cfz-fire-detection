"""Read-only compact matrix snapshot; no retries, labels, or quality metrics."""
import argparse,hashlib,json,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--task-root',type=Path,required=True);a=p.parse_args()
root=a.task_root;run=root/'run_attempt2';plan=json.loads((run/'tasks/dry_run_plan.json').read_text())
expected=[t for branch in plan['archs'].values() for t in branch]
assert len(expected)==90 and len({t['task_id'] for t in expected})==90
complete=[];failed=[];active=[];invalid=[]
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
for task in expected:
    folder=run/'tasks'/task['task_id'];comp=folder/'completion.json'
    if comp.exists():
        c=json.loads(comp.read_text());model=folder/'train/weights/last.pt';manifest=folder/'train_manifest.json'
        if not model.exists() or not manifest.exists() or sha(model)!=c['last_pt_sha256'] or sha(manifest)!=c['manifest_sha256'] or c['frozen_protocol_sha256']!='a8d681676197bf58a6acc29513ba28d124e1bda4dda89665fc3e2555965bc573':invalid.append(task['task_id'])
        else:complete.append(task['task_id'])
    elif (folder/'train_failed.json').exists():failed.append(task['task_id'])
    elif folder.exists():
        epochs=0
        csv=folder/'train/results.csv'
        if csv.exists():epochs=max(0,len(csv.read_text().splitlines())-1)
        active.append({'task_id':task['task_id'],'epochs_written':epochs})
launch=root/'matrix_launch_20261003.json';exitfile=root/'matrix_exit_20261003.json'
meta=json.loads(launch.read_text()) if launch.exists() else None
record={'completed':len(complete),'expected':90,'invalid':invalid,'failed':failed,'active':active,
        'role_csv_count':len(list((run/'tasks/scores').glob('*.csv'))) if (run/'tasks/scores').exists() else 0,
        'launch':meta,'exit':json.loads(exitfile.read_text()) if exitfile.exists() else None,
        'elapsed_gpu_cost_estimate_yuan':max(0,time.time()-meta['started_at_unix'])/3600*1.45 if meta else 0,
        'note':'Wall clock cost estimate, instance remains chargeable after job ends; no model quality evaluated'}
print(json.dumps(record,indent=2))
