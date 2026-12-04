"""D01 real training members, six epochs, engineering-only timing after warmup."""
import csv,json,os,sys,time
from pathlib import Path
root=Path(sys.argv[1]);sys.path.insert(0,str(root/'project'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8');os.environ.setdefault('OMP_NUM_THREADS','4')
from scripts.metric_advancement_20261002 import detector_train,protocol,splits
run=root/'run_attempt2';protocol.require_stage(run,'freeze')
images=Path(protocol.load_json(run/'input/resolved_paths.json')['images_dir_resolved'])
weights=Path(protocol.load_json(run/'protocol/weights_lock.json')['yolo_assets_dir'])
summary={}
for arch,branch in [('yolo11n','YN'),('yolo11s','YS')]:
    task=next(t for t in splits.detector_task_graph(arch)['tasks'] if t['excluded']==[0,1] and t['seed']==20260721)
    task=dict(task,task_id='STEADY_PROBE_'+branch)
    directory=run/'environment/steady_probe'/branch
    if directory.exists():raise RuntimeError('Probe attempt exists; preserve it')
    def build(rr,t,im):
        mapping=protocol.load_json(rr/'input/input_mapping.json')
        files=sorted(f for s in t['member_sources'] for f in mapping['by_fold'][str(s)])
        ds=directory/'dataset';ds.mkdir(parents=True,exist_ok=False)
        detector_train._link_dir(im,ds/'images');detector_train._link_dir(rr/'input/yolo_labels',ds/'labels')
        (ds/'train.txt').write_text('\n'.join(str(ds/'images'/f) for f in files)+'\n')
        (ds/'data.yaml').write_text(f'path: {ds}\ntrain: {ds}/train.txt\nval: {ds}/train.txt\nnc: 1\nnames:\n  0: fire\n')
        return {'ds_dir':ds,'train_members':files}
    started=time.monotonic()
    status=detector_train._train_task(run,task,images,weights,task_dir=directory,dataset_builder=build,epochs=6)
    rows=list(csv.DictReader(open(directory/'train/results.csv')))
    cumulative=[float(row['time']) for row in rows]
    seconds=[cumulative[0]]+[b-a for a,b in zip(cumulative,cumulative[1:])]
    assert len(seconds)==6
    steady=sum(seconds[-2:])/2
    summary[branch]={'n_images':task['expected_train_images'],'epochs':6,'epoch_seconds':seconds,
                     'steady_seconds_per_image_epoch':steady/task['expected_train_images'],
                     'wall_seconds':time.monotonic()-started,'status':status,
                     'note':'Engineering estimate; real D01 members; last two epochs after three warmup epochs; no performance metrics for selection'}
    protocol.dump_json(summary,run/'environment/steady_probe/results_20261003.json')
    print('STEADY_PROBE',branch,json.dumps(summary[branch]),flush=True)
