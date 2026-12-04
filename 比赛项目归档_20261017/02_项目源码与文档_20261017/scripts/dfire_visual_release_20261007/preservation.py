"""Explicit protected-asset hash checks and current-entry snapshots; no scans."""
import json
import shutil
import subprocess
from pathlib import Path

from .review import OUTPUT, SOURCE, sha, write_json

ROOT = Path(__file__).resolve().parents[2]
AUDIT = Path('F:/AI/fire_project/audits/dfire_visual_release_20261007/attempt1')
BASELINE = Path('F:/AI/fire_project/audits/rev2_review_cleanup_20261007/attempt1/protected_assets_after_20261007.json')
ENTRIES = ('README.md','AGENTS.md','CLAUDE.md', 'docs/coordination/项目规范_20261007.md',
           'docs/coordination/项目当前状态_20261007.md','docs/coordination/文档索引_20261007.md',
           'docs/coordination/项目目录与资产索引_20261007.md')


def protected(destination):
    document = json.loads(BASELINE.read_text(encoding='utf8'))
    checks=[]
    seen={}
    for row in document['checks']:
        path=Path(row['path'])
        lowered={p.casefold() for p in path.parts}
        if lowered & {'.git','private','blind','lockbox','.ssh','credentials'}:
            raise ValueError('Protected content must not be read')
        key=str(path).casefold()
        digest=seen.setdefault(key,sha(path)) if key not in seen else seen[key]
        if digest != row['sha256']:
            raise ValueError('Official/N3 asset changed: '+str(path))
        checks.append({'path':str(path),'sha256':digest,'pass':True})
    write_json(destination, {'pass':True,'entries':len(checks),'unique_paths':len(seen),
                            'baseline_sha256':sha(BASELINE),'checks':checks})


def snapshot():
    AUDIT.mkdir(parents=True,exist_ok=False)
    records=[]
    for name in ENTRIES:
        original=ROOT/name
        target=AUDIT/'entry_snapshot'/name
        target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('xb') as out:
            out.write(original.read_bytes())
        if sha(original)!=sha(target):
            raise ValueError('Entry snapshot changed')
        records.append({'path':str(original),'snapshot':str(target),'sha256':sha(original)})
    write_json(AUDIT/'entry_snapshot_manifest_20261007.json',{'files':records})
    result=subprocess.run(['git','status','--short','--untracked-files=no'],cwd=ROOT,capture_output=True,check=True)
    (AUDIT/'git_status_before_20261007.txt').write_bytes(result.stdout)
    protected(AUDIT/'protected_before_20261007.json')


if __name__=='__main__':
    snapshot()
