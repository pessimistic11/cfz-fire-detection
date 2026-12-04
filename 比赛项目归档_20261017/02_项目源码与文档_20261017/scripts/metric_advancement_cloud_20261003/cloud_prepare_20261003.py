"""Verify each old official image before explicitly copying into new owned root."""
import hashlib,json,os,shutil,sys
from pathlib import Path
root=Path(sys.argv[1]);old=Path('/root/autodl-tmp/fire-dino-20261001/bundle')
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
members=json.loads((root/'reference/input/members_sha256.json').read_text())
dest=root/'project/train/images';dest.mkdir(exist_ok=False)
for name, expected in members.items():
    if Path(name).name!=name:raise RuntimeError('Unsafe image name')
    src=old/'images'/name
    if not src.is_file() or src.is_symlink() or sha(src)!=expected:raise RuntimeError('Image mismatch: '+name)
    os.link(src,dest/name)
    if sha(dest/name)!=expected:raise RuntimeError('Copy hash mismatch')
anchor=root/'project/reference';anchor.mkdir(exist_ok=False)
baseline=old/'baseline.csv'
if sha(baseline)!='dcecd4abb0adf8ea61d521d63317dc43d5824665a6a1baa65d5d0c2943bf88d0':raise RuntimeError('N3 anchor mismatch')
shutil.copyfile(baseline,anchor/'pooled_oof_predictions.csv')
yolo=root/'models/yolo';yolo.mkdir(exist_ok=False)
lock=json.loads((root/'local_reference/protocol/weights_lock.json').read_text())
src=Path('/root/autodl-tmp/fire-hn-yolo-20261001-2047/bundle/yolo11n.pt')
if sha(src)!=lock['yolo_assets']['yolo11n.pt']['sha256']:raise RuntimeError('YOLO init mismatch')
shutil.copyfile(src,yolo/src.name)
receipt={'n_images':len(members),'method':'individual hard links after SHA256 verification; source bytes unchanged',
         'baseline_sha256':sha(baseline),'yolo11n_sha256':sha(src)}
(root/'data_reuse_receipt_20261003.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt),flush=True)
