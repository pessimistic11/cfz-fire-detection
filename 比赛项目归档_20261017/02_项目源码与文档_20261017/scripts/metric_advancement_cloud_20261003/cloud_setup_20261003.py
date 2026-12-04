"""Cloud-only mechanical remap, original source hash recorded before fresh seal."""
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1]);project=root/'project'
module=project/'scripts/metric_advancement_20261002'
receipt={'reason':'Linux N3 anchor path and smoke status summary correction; no ML parameter changes','files':[]}
for name,old,new in [
 ('protocol.py','F:/AI/fire_project/c_drive_archive_20260830/runs/n3_20260820/recovered/extracted/n3_runs_20260820/calibration/pooled_oof_predictions.csv',str(project/'reference/pooled_oof_predictions.csv')),
 ('smoke.py','{k: {"reuse": v["reuse_status"] for k, v in formal.items()}}','{k: {"reuse": v["reuse_status"]} for k, v in formal.items()}')]:
    p=module/name;data=p.read_bytes();text=data.decode('utf-8')
    if text.count(old)!=1:raise RuntimeError('Mechanical patch unexpected source: '+name)
    backup=root/'local_reference/source_before_cloud_patch';backup.mkdir(parents=True,exist_ok=True)
    with open(backup/name,'xb') as f:f.write(data)
    changed=text.replace(old,new).encode('utf-8');p.write_bytes(changed)
    receipt['files'].append({'module':name,'old_sha256':hashlib.sha256(data).hexdigest(),'new_sha256':hashlib.sha256(changed).hexdigest(),'old_text':old,'new_text':new})
(root/'cloud_mechanical_patch_receipt_20261003.json').write_text(json.dumps(receipt,indent=2)+'\n')
print('CLOUD_MECHANICAL_PATCH_COMPLETE',flush=True)
