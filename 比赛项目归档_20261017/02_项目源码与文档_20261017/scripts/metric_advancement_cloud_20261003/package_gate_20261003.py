"""Explicit owned stage evidence package, skipping dataset links and large fixed init."""
import hashlib,json,os,sys,tarfile
from pathlib import Path
root=Path(sys.argv[1]);out=root/'engineering_gate_recovery_20261003.tar.gz'
if out.exists():raise RuntimeError('Recovery archive exists')
files=[];skipped=[]
for rel in ['run_attempt2/input','run_attempt2/protocol','run_attempt2/environment','run_attempt2/status','project/scripts/metric_advancement_20261002','local_reference/source_before_cloud_patch','local_reference/source_before_siglip_path_fix','deployment']:
    base=root/rel
    for directory,dirs,names in os.walk(base,followlinks=False):
        for name in list(dirs):
            p=Path(directory)/name
            if name in {'private','blind','lockbox','.git','__pycache__'} or p.is_symlink():dirs.remove(name);skipped.append(str(p.relative_to(root)))
        for name in names:
            p=Path(directory)/name
            if p.is_file() and not p.is_symlink() and 'steady_probe' not in p.parts:files.append(p)
for p in root.iterdir():
    if p.is_file() and p.suffix in {'.json','.log','.txt'}:files.append(p)
files=sorted(set(files))
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
receipt={'members':[{'path':str(p.relative_to(root)),'sha256':sha(p),'size_bytes':p.stat().st_size} for p in files],'skipped_links_or_caches':skipped}
manifest=root/'gate_recovery_members_20261003.json'
with open(manifest,'x') as f:json.dump(receipt,f,indent=2)
with tarfile.open(out,'w:gz') as t:
    for p in files+[manifest]:t.add(p,arcname=str(p.relative_to(root)),recursive=False)
print(json.dumps({'archive':out.name,'sha256':sha(out),'size_bytes':out.stat().st_size,'members':len(files)}),flush=True)
