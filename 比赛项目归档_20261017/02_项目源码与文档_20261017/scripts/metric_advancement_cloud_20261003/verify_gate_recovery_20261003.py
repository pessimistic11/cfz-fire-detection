"""Local independent archive/hash/config audit; does not report model quality."""
import hashlib,json,tarfile
from pathlib import Path
base=Path('F:/AI/fire_project/runs/metric_advancement_cloud_20261003_0947')
archive=base/'engineering_gate_recovery_20261003.tar.gz';dest=base/'recovered_gate_20261003'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(archive)=='4b2f7e4aabdd2afe5d6067482b65e42656a23567f0c74f9f6366339c3fcc1e83'
extract_needed=not dest.exists()
if extract_needed:dest.mkdir(exist_ok=False)
with tarfile.open(archive) as tar:
    members=tar.getmembers()
    assert all(m.isfile() and not m.name.startswith('/') and '..' not in m.name.split('/') for m in members)
    assert len({m.name for m in members})==len(members)
    if extract_needed:tar.extractall(dest,filter='data')
manifest=json.loads((dest/'gate_recovery_members_20261003.json').read_text(encoding='utf-8'))
for item in manifest['members']:
    p=dest/item['path'];assert p.stat().st_size==item['size_bytes'] and sha(p)==item['sha256'],item['path']
run=dest/'run_attempt2';local=Path('F:/AI/fire_project/runs/metric_advancement_rev1_attempt4_20261003')
cloud=json.loads((run/'protocol/frozen_protocol.json').read_text(encoding='utf-8'))
original=json.loads((local/'protocol/frozen_protocol.json').read_text(encoding='utf-8'))
mechanical={'n3_anchor','detector_expanded','environment_locks','environment_lock_files','wheel_hashes','pip_reports','library_source_hashes','code_hashes','freeze_gate'}
assert set(cloud)==set(original)
for k in cloud:
    if k not in mechanical:assert cloud[k]==original[k],k
for k in cloud['n3_anchor']:
    if k!='authoritative_oof':assert cloud['n3_anchor'][k]==original['n3_anchor'][k],k
assert json.loads((run/'input/core_hashes.json').read_text())==json.loads((local/'input/core_hashes.json').read_text())
for name,expected in cloud['code_hashes'].items():assert sha(dest/'project/scripts/metric_advancement_20261002'/name)==expected
for rel,expected in cloud['environment_lock_files'].items():assert sha(run/rel)==expected,rel
log=[json.loads(s) for s in (run/'protocol/freeze_log.jsonl').read_text().splitlines() if s.strip()]
assert len(log)==1 and log[0]['previous_sha'] is None
assert sha(run/'protocol/frozen_protocol.json')==log[0]['frozen_protocol_sha256']==sha(run/'protocol/seals/frozen_protocol_rev1.json')
tests=json.loads((run/'environment/local_regression_receipt.json').read_text())
assert tests['exit_code']==0 and tests['code_hashes']==cloud['code_hashes']
assert sha(run/'environment/local_regression.log')==tests['log_sha256']
assert '68 passed' in (run/'environment/local_regression.log').read_text()
for stage in ['prepare','verify','lock-weights','smoke','freeze']:
    assert json.loads((run/'status'/f'{stage}.json').read_text())['status']=='COMPLETE'
formal=json.loads((run/'environment/formal_path_smoke.json').read_text(encoding='utf-8'))
assert set(formal)=={'YN','YS'} and all(v['n_score']==486 and v['reuse_status']=='REUSED' for v in formal.values())
receipt={'status':'PASS','archive_sha256':sha(archive),'members_verified':len(manifest['members']),
         'cloud_seal_sha256':sha(run/'protocol/frozen_protocol.json'),
         'local_reference_seal_sha256':sha(local/'protocol/frozen_protocol.json'),
         'algorithm_fields_equal':True,'core_input_hashes_equal':True,'regression_tests':68,
         'formal_detector_tasks_started':0,'claim':'engineering audit only; no F1/Recall result'}
(base/'gate_independent_check_20261003.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
