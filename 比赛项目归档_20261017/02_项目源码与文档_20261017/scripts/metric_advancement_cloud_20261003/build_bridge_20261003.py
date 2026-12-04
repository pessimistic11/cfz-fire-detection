"""Explicit small cloud bridge; preserves previously sealed local sources."""
import hashlib, json, tarfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
DIST = Path('F:/AI/fire_project/dist/metric_advancement_P3_20261003')
RUN = Path('F:/AI/fire_project/runs/metric_advancement_rev1_attempt4_20261003')
OUT = DIST / 'cloud_bridge_fix1_20261003.tar.gz'
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    manifest = json.loads((DIST/'upload_manifest_20261003.json').read_text(encoding='utf-8'))
    chosen = []
    for item in manifest['archives'][0]['files']:
        name = item['path']
        if name.startswith('project/') or name.startswith('local_reference/protocol/'):
            chosen.append((Path(item['source_path']), name, item['sha256']))
    for seed in [20260721,20260722,20260723]:
        p=PROJECT/f'models/n3_final/seed{seed}.pt'
        chosen.append((p,f'project/models/n3_final/seed{seed}.pt',digest(p)))
    for rel in ['train/train_image.json', 'train/train_coco.json', 'data/n3_20260820/official1100_grouped_folds.csv']:
        p = PROJECT/rel
        if not any(n == 'project/'+rel for _,n,_ in chosen):
            chosen.append((p,'project/'+rel,digest(p)))
    for rel in ['input/members_sha256.json','input/labels_sha256.json']:
        p = RUN/rel;chosen.append((p,'reference/'+rel,digest(p)))
    lock = json.loads((RUN/'protocol/weights_lock.json').read_text(encoding='utf-8'))
    for name, info in lock['siglip']['files'].items():
        if info['size'] < 100000:
            p = Path(lock['siglip']['local_dir'])/name
            chosen.append((p,'models/siglip/'+name, info['sha256']))
    for name in ['cloud_prepare_20261003.py','cloud_install_20261003.sh']:
        p=Path(__file__).parent/name;chosen.append((p,'deployment/'+name,digest(p)))
    if OUT.exists():raise RuntimeError('Bridge target exists')
    if len({n for _,n,_ in chosen})!=len(chosen):raise RuntimeError('Duplicate member')
    for p,n,sha in chosen:
        if digest(p)!=sha:raise RuntimeError('Source changed: '+n)
    with tarfile.open(OUT,'w:gz') as tar:
        for p,n,_ in chosen:tar.add(p,arcname=n,recursive=False)
    receipt={'archive':str(OUT),'sha256':digest(OUT),'size_bytes':OUT.stat().st_size,
             'local_seal_sha256':manifest['local_seal_sha256'],
             'files':[{'path':n,'sha256':sha} for p,n,sha in chosen]}
    (DIST/'cloud_bridge_manifest_fix1_20261003.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in receipt.items() if k!='files'}))
if __name__=='__main__':main()
