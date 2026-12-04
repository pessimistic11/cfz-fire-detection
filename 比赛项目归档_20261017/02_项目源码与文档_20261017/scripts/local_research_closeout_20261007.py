"""Explicit entry snapshot and protected-asset recheck for local research delivery."""
import argparse,json,shutil,subprocess,csv
from pathlib import Path
from scripts.local_visual_adaptation_20261006.data import sha,write
ROOT=Path(__file__).resolve().parents[1];OUT=Path('F:/AI/fire_project/audits/local_research_closeout_20261007')
ENTRIES=['README.md','AGENTS.md','CLAUDE.md','docs/PROJECT_STRUCTURE.md','docs/coordination/项目当前状态.md','docs/coordination/文档索引.md','configs/project_maintenance/naming_policy_20261002.json']
def before():
    if OUT.exists():raise FileExistsError('Preserve earlier closeout')
    OUT.mkdir(parents=True);saved=[]
    for rel in ENTRIES:
        p=ROOT/rel;q=OUT/'entry_snapshot'/rel;q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,q)
        assert sha(p)==sha(q);saved.append({'path':str(p),'snapshot':str(q),'sha256':sha(q),'size_bytes':q.stat().st_size})
    write(OUT/'entry_snapshot_manifest_20261007.json',{'files':saved,'verified':True})
    (OUT/'git_status_before_20261007.bin').write_bytes(subprocess.run(['git','status','--porcelain=v1','-uall'],cwd=ROOT,capture_output=True,check=True).stdout)
    print('SNAPSHOT7verified')
def finish():
    from scripts.s16_prior_correction_20261006.experiment import CORE
    checks=[]
    for p,h in CORE.items():checks.append({'path':str(p),'sha256':sha(p),'ok':sha(p)==h})
    with (ROOT/'data/n3_20260820/official1100_grouped_folds.csv').open(encoding='utf-8') as f:records=list(csv.DictReader(f))
    for r in records:
        p=ROOT/'train/images'/r['file_name'];h=sha(p);checks.append({'path':str(p),'sha256':h,'ok':h==r['sha256']})
    # The authoritative baseline record carries weight hashes; avoid hand-copied drift.
    baseline=json.loads((ROOT/'configs/frozen_candidates/20260830_n3_submission_baseline.json').read_text(encoding='utf-8'))
    for r in baseline['weights']+baseline['configs']:
        p=ROOT/(r.get('repo_path') or r['path']);h=sha(p);checks.append({'path':str(p),'sha256':h,'ok':h==r['sha256']})
    checks.append({'path':str(ROOT/'configs/frozen_candidates/20260830_n3_submission_baseline.json'),'sha256':sha(ROOT/'configs/frozen_candidates/20260830_n3_submission_baseline.json'),'ok':sha(ROOT/'configs/frozen_candidates/20260830_n3_submission_baseline.json')=='15c1f598a9b8d34140e1c0aacbd7c45c6e1cf38c32c586a7892b2440b872ef87'})
    old=Path('F:/AI/fire_project/audits/P3_closeout_20261006')
    historic=json.loads((old/'preservation_before_20261006.json').read_text(encoding='utf-8'))
    # Explicit old protected list; already-scoped official assets and old seals only.
    for r in historic['files']:
        p=Path(r['path']);h=sha(p);checks.append({'path':str(p),'sha256':h,'ok':h==r['sha256']})
    # Previous closeout's protected manifest schema is read explicitly for SHA records.
    with (OUT/'git_status_after_20261007.bin').open('xb') as f:f.write(subprocess.run(['git','status','--porcelain=v1','-uall'],cwd=ROOT,capture_output=True,check=True).stdout)
    write(OUT/'protected_assets_20261007.json',{'pass':all(r['ok'] for r in checks),'checks':checks,'n3_baseline_sha256':sha(ROOT/'configs/frozen_candidates/20260830_n3_submission_baseline.json')})
    if not all(r['ok'] for r in checks):raise ValueError('Protected official inputs changed')
    print('PROTECTED',len(checks),'checks pass')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['before','finish']);a=p.parse_args();globals()[a.stage]()
