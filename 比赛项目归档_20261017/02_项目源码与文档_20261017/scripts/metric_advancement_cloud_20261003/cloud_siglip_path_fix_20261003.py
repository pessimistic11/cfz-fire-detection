"""Cloud-copy SigLIP default path remap through immutable weight lock."""
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1]);module=root/'project/scripts/metric_advancement_20261002'
old='Path(f"F:/AI/fire_project/models/siglip2-base-patch16-384_{protocol.SIGLIP_REVISION[:8]}_20261002")'
new='Path(protocol.load_json(run_root / "protocol" / "weights_lock.json")["siglip"]["local_dir"])'
backup=root/'local_reference/source_before_siglip_path_fix';backup.mkdir(exist_ok=False)
receipt={'reason':'Mechanical cloud-only path remap; unchanged model/preprocessing/fits','files':[]}
for name in ['smoke.py','semantic.py']:
    p=module/name;data=p.read_bytes();text=data.decode('utf-8');assert text.count(old)==1
    (backup/name).write_bytes(data);changed=text.replace(old,new).encode('utf-8');p.write_bytes(changed)
    receipt['files'].append({'module':name,'old_sha256':hashlib.sha256(data).hexdigest(),'new_sha256':hashlib.sha256(changed).hexdigest()})
(root/'siglip_path_fix_receipt_20261003.json').write_text(json.dumps(receipt,indent=2)+'\n')
