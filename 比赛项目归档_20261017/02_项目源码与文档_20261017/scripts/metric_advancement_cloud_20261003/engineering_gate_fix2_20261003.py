"""Preparation, true regression receipt, engineering smoke and new cloud seal only."""
import hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
root=Path(sys.argv[1]);runtime=Path(sys.argv[2]);project=root/'project';run=root/'run_attempt2'
gpu=runtime/'gpu/bin/python';cpu=runtime/'cpu/bin/python'
env=dict(os.environ,OMP_NUM_THREADS='4',CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONUNBUFFERED='1')
def call(stage,python,*args,extra=None):
    print('START',stage,flush=True)
    log=root/(stage+'_attempt2_20261003.log')
    if log.exists():raise RuntimeError('Existing stage log: '+stage)
    with open(log,'x') as f:
        result=subprocess.run([str(python),*map(str,args)],cwd=project,env=extra or env,stdout=f,stderr=subprocess.STDOUT)
    print('END',stage,'exit',result.returncode,flush=True)
    if result.returncode:raise RuntimeError('Stage failed '+stage)
def cli(stage,*args):call(stage,gpu,'-m','scripts.metric_advancement_20261002.runner',stage,'--run-root',run,*args)
cli('prepare');cli('verify')
expected_core=json.loads((root/'reference/input/core_hashes.json').read_text())
assert json.loads((run/'input/core_hashes.json').read_text())==expected_core
cli('lock-weights','--siglip-dir',root/'models/siglip','--yolo-dir',root/'models/yolo')
original=json.loads((root/'local_reference/protocol/weights_lock.json').read_text())
locked=json.loads((run/'protocol/weights_lock.json').read_text())
assert original['siglip']['files']==locked['siglip']['files']
for n,info in original['yolo_assets'].items():assert locked['yolo_assets'][n]['sha256']==info['sha256']
test_files=['tests/test_metric_advancement_20261002.py','tests/test_metric_advancement_fixes_20261002.py',
            'tests/test_metric_advancement_reload_20261002.py','tests/test_metric_advancement_nan_guard_20261003.py',
            'tests/test_metric_advancement_names_20261003.py','tests/test_metric_advancement_batch_20261003.py']
cpuenv=dict(env,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
call('regression',cpu,'-m','pytest','-q',*test_files,extra=cpuenv)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
environment=run/'environment'
shutil.copyfile(root/'regression_attempt2_20261003.log',environment/'local_regression.log')
receipt={'exit_code':0,'test_files_sha256':{n:sha(project/n) for n in test_files},
         'code_hashes':{p.name:sha(p) for p in sorted((project/'scripts/metric_advancement_20261002').glob('*.py'))},
         'log_sha256':sha(environment/'local_regression.log'),'executed_on':'fresh cloud CPU environment'}
(environment/'local_regression_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
for name in ['torch','gpu','cpu']:
    shutil.copyfile(root/(name+'_install_report_20261003.json'),environment/('pip_install_report_'+name+'_20261003.json'))
cli('smoke','--engineering-only')
assert json.loads((run/'status/smoke.json').read_text())['status']=='COMPLETE'
cli('freeze','--cpu-env',cpu)
(root/'engineering_gate_complete_20261003.json').write_text(json.dumps({'complete':True,'formal_detector_tasks_started':0,'run_root':str(run)})+'\n')
print('ENGINEERING_GATE_COMPLETE; NO FORMAL MATRIX STARTED',flush=True)
