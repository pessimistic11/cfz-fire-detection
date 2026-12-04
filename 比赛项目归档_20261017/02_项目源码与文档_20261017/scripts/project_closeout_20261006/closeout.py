"""Local P3 closeout: explicit snapshots, preservation and post-hoc dependency seal.

Never edits original experiment outputs or frozen runner modules.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, shutil, subprocess
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
OUT = Path('F:/AI/fire_project/audits/P3_closeout_20261006')
RESULTS = Path('F:/AI/fire_project/runs/metric_advancement_cloud_results_20261003')
RUN = RESULTS/'extracted/run_attempt2'
ENTRY_FILES = ['README.md','AGENTS.md','CLAUDE.md','docs/coordination/项目当前状态.md',
               'docs/coordination/文档索引.md','configs/project_maintenance/naming_policy_20261002.json']
HISTORY = ['docs/coordination/'+f'{n}_20261003.md' for n in ['项目规范','项目当前状态','文档索引']]

def load(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def write(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:json.dump(d,f,ensure_ascii=False,indent=2)
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def csv_rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def record(p):return {'path':p.as_posix(),'size_bytes':p.stat().st_size,'sha256':digest(p)}

def preservation():
    baseline=load(PROJECT/'configs/frozen_candidates/20260830_n3_submission_baseline.json')
    expected=load(RUN/'input/core_hashes.json')
    checks=[]; files=[]
    def inspect(p,h):
        r=record(p);files.append(r);checks.append({'path':p.as_posix(),'ok':r['sha256']==h})
    inspect(PROJECT/'train/train_image.json',expected['labels_json'])
    inspect(PROJECT/'train/train_coco.json',expected['coco_json'])
    inspect(PROJECT/'configs/frozen_candidates/20260830_n3_submission_baseline.json',expected['n3_baseline_json'])
    for v in baseline['weights']:inspect(PROJECT/v['repo_path'],v['sha256'])
    for v in baseline['configs']:inspect(PROJECT/v['path'],v['sha256'])
    split=csv_rows(PROJECT/'data/n3_20260820/official1100_grouped_folds.csv')
    labels=load(PROJECT/'train/train_image.json');coco=load(PROJECT/'train/train_coco.json')
    check_names={r['file_name'] for r in split}
    assert len(split)==len(check_names)==1100 and check_names==set(labels)
    assert all(type(v) is int and v in [0,1] for v in labels.values()) and sum(labels.values())==864
    ids={r['id']:r['file_name'] for r in coco['images']}
    assert len(ids)==1100 and set(ids.values())==check_names and len(coco['annotations'])==1445
    annotated={ids[a['image_id']] for a in coco['annotations'] if a['category_id']==0}
    assert annotated=={fn for fn,y in labels.items() if y==1}
    for r in split:
        fn=r['file_name'];assert Path(fn).name==fn
        inspect(PROJECT/'train/images'/fn,r['sha256'])
        assert labels[fn]==int(r['label'])
    extra=[PROJECT/x for x in ['scripts/school_selection/unified_infer.py','scripts/school_selection/official_json.py',
                              'scripts/school_selection/gradio_app.py','启动演示.bat',*HISTORY]]
    extra += [RESULTS/'matrix_results_20261003.tar.gz',RESULTS/'matrix_results_20261003_members.json',
              RESULTS/'P3_execution_receipt_20261003.json',RESULTS/'README.md',
              RUN/'protocol/frozen_protocol.json',RUN/'evaluation/verdict.json',RUN/'evaluation/outer_predictions.csv']
    for p in extra:files.append(record(p))
    return {'date':'2026-10-06','checks':checks,'all_match_frozen':all(x['ok'] for x in checks),
            'official_images':1100,'positives':864,'negatives':236,'fire_annotations':1445,'files':files}

def before():
    OUT.mkdir(parents=True,exist_ok=False)
    manifest=[]
    for name in ENTRY_FILES:
        src=PROJECT/name;dst=OUT/'entry_snapshot'/name
        dst.parent.mkdir(parents=True,exist_ok=True)
        with dst.open('xb') as f:f.write(src.read_bytes())
        r=record(src);assert digest(dst)==r['sha256']
        manifest.append({**r,'snapshot_path':dst.as_posix(),'snapshot_verified':True})
    for command,name in [(['git','status','--porcelain=v1','-z','--untracked-files=all'],'git_status_before_20261006.bin'),
                         (['git','rev-parse','HEAD'],'git_head_before_20261006.txt')]:
        with (OUT/name).open('xb') as f:f.write(subprocess.run(command,cwd=PROJECT,check=True,capture_output=True).stdout)
    write(OUT/'entry_snapshot_manifest_20261006.json',manifest)
    p=preservation();write(OUT/'preservation_before_20261006.json',p)
    assert p['all_match_frozen']
    print('SNAPSHOT_VERIFIED; official images, labels, source split and N3 preserved')

def validate_dependencies(root,manifest):
    errors=[]
    if manifest.get('binding_scope')!='post-hoc archival supplement; does not replace original decision seals':
        errors.append('invalid scope')
    for r in manifest['files']:
        rel=Path(r['path'])
        if rel.is_absolute() or '..' in rel.parts or any(x.lower() in {'.git','private','blind','lockbox','.ssh'} for x in rel.parts):
            errors.append('unsafe member');continue
        p=root/rel
        if not p.is_file() or p.is_symlink() or any(parent.is_symlink() for parent in p.parents if parent!=root):
            errors.append(r['path']);continue
        if p.stat().st_size!=r['size_bytes'] or digest(p)!=r['sha256']:errors.append(r['path'])
    return errors

def bind():
    assert load(OUT/'entry_snapshot_manifest_20261006.json')
    references=[]; names=set()
    for branch in ['YN','YS']:
        for o in range(5):
            d=load(RUN/f'selection/outer{o}/decision.json')
            roles=[]
            names.add(f'selection/outer{o}/decision.json')
            for i in range(5):
                if i==o:continue
                role=f'inner_o{o}_i{i}'; agg=f'tasks/scores/{branch}_{role}.csv';names.add(agg)
                tasks=[]
                for seed in [20260721,20260722,20260723]:
                    tid=f'{branch}_D{min(o,i)}{max(o,i)}_seed{seed}'
                    paths=[f'tasks/{tid}/{rel}' for rel in ['completion.json','train_manifest.json','train/weights/last.pt',f'scores/{role}.csv',f'scores/{role}.meta.json']]
                    names.update(paths);tasks.append({'task_id':tid,'dependencies':paths})
                roles.append({'inner':i,'aggregated_score_csv':agg,'tasks':tasks})
            references.append({'branch':branch,'outer':o,'original_decision_sha':d['decision_sha'],
                               'original_recorded_model_hashes':d['branch_model_sha'][branch],'actual_inner_dependencies':roles})
    files=[]
    for name in sorted(names):
        r=record(RUN/name);r['path']=name;files.append(r)
    manifest={'date':'2026-10-06','original_frozen_protocol_sha256':digest(RUN/'protocol/frozen_protocol.json'),
              'binding_scope':'post-hoc archival supplement; does not replace original decision seals',
              'root':RUN.as_posix(),'references':references,'files':files}
    errors=validate_dependencies(RUN,manifest);assert not errors,errors
    target=OUT/'inner_detector_dependency_supplement_20261006.json';write(target,manifest)
    write(OUT/'dependency_verification_20261006.json',{'ok':not errors,'files':len(files),'detector_outer_decisions':len(references),'manifest_sha256':digest(target),'errors':errors})
    print(f'DEPENDENCY_SUPPLEMENT_VERIFIED {len(files)} files; 10 detector decisions')

def after():
    before_record=load(OUT/'preservation_before_20261006.json')
    current=preservation(); previous={v['path']:v for v in before_record['files']}
    unchanged=all(v==previous[v['path']] for v in current['files'])
    current['unchanged_vs_before']=unchanged
    write(OUT/'preservation_after_20261006.json',current)
    assert unchanged and current['all_match_frozen']
    manifest=load(OUT/'inner_detector_dependency_supplement_20261006.json')
    assert not validate_dependencies(RUN,manifest)
    snap=load(OUT/'entry_snapshot_manifest_20261006.json')
    extra=OUT/'entry_snapshot_extra_20261006.json'
    if extra.exists():snap+=load(extra)
    updates=[]
    for v in snap:
        p=Path(v['path']);updates.append({'path':v['path'],'old_sha256':v['sha256'],'new_sha256':digest(p),
                                         'snapshot_path':v['snapshot_path'],'reason':'P3 closeout entries; current evidence and dated links'})
    write(OUT/'entry_updates_20261006.json',updates)
    with (OUT/'git_status_after_20261006.bin').open('xb') as f:
        f.write(subprocess.run(['git','status','--porcelain=v1','-z','--untracked-files=all'],cwd=PROJECT,check=True,capture_output=True).stdout)
    print('PRESERVATION_AFTER_PASS; old documents, official data, N3, entry code and recovered result package unchanged')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['before','bind','after']);args=ap.parse_args()
    {'before':before,'bind':bind,'after':after}[args.phase]()
