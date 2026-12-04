"""Public pinned downloads, SHA validation; never emit redirected signed URLs."""
import hashlib,json,sys,time,urllib.request
from pathlib import Path
root=Path(sys.argv[1]);lock=json.loads((root/'local_reference/protocol/weights_lock.json').read_text())
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def fetch(url,target,expected):
    if target.exists():
        if sha(target)!=expected:raise RuntimeError('Existing weight hash mismatch: '+target.name)
        print('VERIFIED',target.name,flush=True);return
    part=target.with_name(target.name+'.part')
    if part.exists():raise RuntimeError('Failed download preserved; fresh attempt required')
    print('DOWNLOAD',target.name,flush=True)
    try:
        with urllib.request.urlopen(url,timeout=60) as src,open(part,'xb') as dst:
            while True:
                block=src.read(8*1024*1024)
                if not block:break
                dst.write(block)
    except Exception as exc:
        raise RuntimeError('Download failed '+target.name+' '+type(exc).__name__) from None
    if sha(part)!=expected:raise RuntimeError('Downloaded hash mismatch '+target.name)
    part.rename(target);print('VERIFIED',target.name,flush=True)
for name,info in lock['siglip']['files'].items():
    fetch('https://hf-mirror.com/'+lock['siglip']['repo_id']+'/resolve/'+lock['siglip']['revision']+'/'+name,
          root/'models/siglip'/name,info['sha256'])
info=lock['yolo_assets']['yolo11s.pt']
fetch('https://gh-proxy.com/'+info['source'],root/'models/yolo/yolo11s.pt',info['sha256'])
(root/'weights_download_complete_20261003.json').write_text(json.dumps({'complete':True,'revision':lock['siglip']['revision']})+'\n')
