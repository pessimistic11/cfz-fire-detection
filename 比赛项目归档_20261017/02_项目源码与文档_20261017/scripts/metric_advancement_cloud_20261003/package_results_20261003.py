"""Recovery-only package of owned run; omit linked data and duplicate best weights."""
import hashlib,json,os,sys,tarfile
from pathlib import Path
root=Path(sys.argv[1]);name=sys.argv[2]
if not name.endswith('_20261003.tar.gz') or Path(name).name!=name:raise RuntimeError('Use fresh dated archive basename')
out=root/name
if out.exists():raise RuntimeError('Existing result archive; refuse overwrite')
files=[];skipped=[]
for rel in ['run_attempt2','project/scripts/metric_advancement_20261002','deployment']:
    for directory,dirs,names in os.walk(root/rel,followlinks=False):
        for n in list(dirs):
            p=Path(directory)/n
            if n in {'private','blind','lockbox','.git','__pycache__'} or p.is_symlink():dirs.remove(n);skipped.append(str(p.relative_to(root)))
        for n in names:
            p=Path(directory)/n
            if p.is_symlink():skipped.append(str(p.relative_to(root)));continue
            if n=='best.pt':skipped.append(str(p.relative_to(root)));continue
            if p.is_file():files.append(p)
for p in root.iterdir():
    if p.is_file() and p.suffix in {'.log','.json','.txt'}:files.append(p)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
receipt={'members':[{'path':str(p.relative_to(root)),'size_bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(set(files))],'skipped_links_or_duplicate_best':skipped,'note':'Package only after active job exits; fixed initialization already exists locally'}
manifest=root/(name[:-7]+'_members.json')
if manifest.exists():raise RuntimeError('Existing members manifest')
with open(manifest,'x') as f:json.dump(receipt,f,indent=2)
with tarfile.open(out,'w:gz') as t:
    for p in sorted(set(files))+[manifest]:t.add(p,arcname=str(p.relative_to(root)),recursive=False)
print(json.dumps({'archive':name,'size_bytes':out.stat().st_size,'sha256':sha(out),'n_files':len(set(files))}),flush=True)
