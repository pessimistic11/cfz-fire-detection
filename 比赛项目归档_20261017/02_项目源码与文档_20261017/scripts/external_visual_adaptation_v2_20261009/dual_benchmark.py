"""Real serial pair versus three concurrent pairs, with identical initialization/updates."""
import os
import math
import subprocess
import sys
import time
from pathlib import Path

from .common import CONTRACT, EXTERNAL_TASK, InputError, NumericFailure, read, sha, write
from .lifecycle import identity


def compare_worker(reference, candidate):
    """No simulated admission: compare actual routes/loss/all gradients/final tensors/logits."""
    import torch
    from .numerics import compare_loss, compare_state_dicts, compare_view_logits, compare_argmax
    reference,candidate=Path(reference),Path(candidate)
    a=read(reference/'worker_receipt_20261009.json'); b=read(candidate/'worker_receipt_20261009.json')
    if any(a.get(key)!=b.get(key) for key in ('task','members','updates','external_encoder_sha256','reference_head_sha256')):
        raise NumericFailure('Serial/dual worker identity changed')
    for root,receipt in ((reference,a),(candidate,b)):
        if receipt.get('pass') is not True or receipt.get('updates')!=12 or sha(root/'last.pt')!=receipt['last_sha256']:
            raise NumericFailure('Benchmark checkpoint/receipt damaged')
    differences={'loss':0.,'gradient':0.,'parameter':0.,'logit':0.}
    if len(a['logs']) != 12 or len(b['logs']) != 12:
        raise NumericFailure('Missing benchmark optimizer updates')
    for left,right in zip(a['logs'],b['logs']):
        if left['step']!=right['step'] or left['members']!=right['members'] or left['routes']!=right['routes']:
            raise NumericFailure('Serial/dual routes or update membership differ')
        differences['loss']=max(differences['loss'],compare_loss(left['loss'],right['loss'],what='dual-group-loss'))
        for root,row in ((reference,left),(candidate,right)):
            if sha(root/row['gradient_file'])!=row['gradient_sha256']:
                raise NumericFailure('Benchmark gradient artifact damaged')
        grads_a=torch.load(reference/left['gradient_file'],weights_only=True,map_location='cpu')
        grads_b=torch.load(candidate/right['gradient_file'],weights_only=True,map_location='cpu')
        differences['gradient']=max(differences['gradient'],compare_state_dicts(grads_a,grads_b,what='dual-gradient'))
    differences['parameter']=compare_state_dicts(
        torch.load(reference/'last.pt',weights_only=True,map_location='cpu'),
        torch.load(candidate/'last.pt',weights_only=True,map_location='cpu'),what='dual-updated-parameter')
    if len(a['scoring'])!=8 or len(b['scoring'])!=8:
        raise NumericFailure('Benchmark RGB scoring sample count')
    for left,right in zip(a['scoring'],b['scoring']):
        if left['file_name']!=right['file_name']:
            raise NumericFailure('Benchmark scoring members differ')
        compare_argmax(left['max_index'],right['max_index'],what='dual-RGB-argmax')
        differences['logit']=max(differences['logit'],compare_view_logits(left['view_logits'],right['view_logits'],what='dual-RGB'))
    return differences


def admission(serial_seconds, dual_seconds, comparisons):
    if len(dual_seconds)!=3 or len(comparisons)!=3 or not math.isfinite(serial_seconds) \
            or serial_seconds<=0 or any(not math.isfinite(s) or s<=0 for s in dual_seconds):
        raise InputError('A real serial pair and three dual pairs are required')
    speedups=[serial_seconds/value for value in dual_seconds]
    return {'pass':True,'admitted':all(value>=1.20 for value in speedups),
        'serial_wall_seconds':serial_seconds,'dual_wall_seconds':dual_seconds,'speedups':speedups,
        'comparisons':comparisons,'fallback':'serial if speed is insufficient; numeric mismatch stops',
        'formal_training_started':False}


def run(args):
    from .data import validate_official_prepared,official_task_expectations
    from .engineering import engineering_sample
    from .schedule import single_training_slot
    out=Path(args.out)
    if out.exists():
        raise InputError('Preserve the dual benchmark attempt')
    state=read(Path(args.external_encoder).parent/'state.json')
    if state.get('phase')!='VERIFIED' or state.get('task')!=EXTERNAL_TASK \
            or state['artifacts'].get('last.pt')!=sha(args.external_encoder):
        raise InputError('Dual benchmark requires the VERIFIED new external initialization')
    if sha(args.reference_head)!=read(args.seal)['reference_head_sha256']:
        raise InputError('Dual benchmark reference head differs from the seal')
    records=validate_official_prepared(args.prepared)['records']
    tasks=official_task_expectations(records)
    out.mkdir(parents=True)
    jobs={}
    for task in ('D02','D12'):
        trainset=set(tasks[task]['train_members'])
        sample=engineering_sample([r for r in records if r['file_name'] in trainset],limit=96)
        # Fixed randomized I/O order, identical across all serial and dual workers.
        import random
        random.Random(CONTRACT['seed']+1).shuffle(sample)
        jobs[task]={'scope':'external_visual_adaptation_v2_20261009_dual_job', 'task':task,
            **identity(args.project),'project':str(Path(args.project).resolve()),
            'weights':str(Path(args.weights).resolve()),'prepared':str(Path(args.prepared).resolve()),
            'cache':str(Path(args.cache).resolve()),'cache_manifest_sha256':sha(Path(args.cache)/'manifest.json'),
            'images_root':str(Path(args.images_root).resolve()),'external_encoder':str(Path(args.external_encoder).resolve()),
            'external_encoder_sha256':sha(args.external_encoder),'reference_head':str(Path(args.reference_head).resolve()),
            'reference_head_sha256':sha(args.reference_head),'seal':str(Path(args.seal).resolve()),
            'ledger':str(Path(args.ledger).resolve()),'members':[r['file_name'] for r in sample]}
    environment=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONUTF8='1')
    def launch(group,task):
        path=out/(group+'_'+task+'_job_20261009.json')
        worker=out/(group+'_'+task)
        write(path,{**jobs[task],'out':str(worker.resolve())})
        log=(out/(group+'_'+task+'_process_20261009.log')).open('x',encoding='utf8')
        process=subprocess.Popen([sys.executable,'-m','scripts.external_visual_adaptation_v2_20261009.benchmark_worker',
            '--job',str(path.resolve())],cwd=args.project,env=environment,stdout=log,stderr=subprocess.STDOUT)
        return process,log
    def finish(process,log):
        try:
            code=process.wait()
        finally:
            log.close()
        if code:
            raise NumericFailure('Real benchmark worker failed; keep site, do not switch execution paths')
    with single_training_slot(args.runs_root,args.owner,'BENCHMARK_DUAL'):
        started=time.perf_counter()
        for task in jobs:
            finish(*launch('serial',task))
        serial=time.perf_counter()-started
        serial_training=sum(read(out/('serial_'+task)/'worker_receipt_20261009.json')['training_seconds'] for task in jobs)
        times=[]; comparisons=[]; training_windows=[]
        for attempt in range(1,4):
            group=f'dual{attempt}'; started=time.perf_counter()
            workers=[launch(group,task) for task in jobs]
            failures=[]
            for worker in workers:
                try: finish(*worker)
                except NumericFailure as exc: failures.append(str(exc))
            if failures:
                raise NumericFailure('; '.join(failures))
            times.append(time.perf_counter()-started)
            workers_measured=[read(out/(group+'_'+task)/'worker_receipt_20261009.json') for task in jobs]
            training_windows.append(max(r['training_ended_monotonic'] for r in workers_measured)
                -min(r['training_started_monotonic'] for r in workers_measured))
            comparisons.append({task:compare_worker(out/('serial_'+task),out/(group+'_'+task)) for task in jobs})
    worker_evidence={}
    for group in ('serial','dual1','dual2','dual3'):
        for task in jobs:
            directory=out/(group+'_'+task)
            measured=read(directory/'worker_receipt_20261009.json')
            worker_evidence[directory.name]={'receipt_sha256':sha(directory/'worker_receipt_20261009.json'),
                'last_sha256':measured['last_sha256'], 'gradient_sha256':{
                    step['gradient_file']:step['gradient_sha256'] for step in measured['logs']},
                'training_seconds':measured['training_seconds'],'peak_gpu_allocated_bytes':measured['peak_gpu_allocated_bytes']}
    receipt={**admission(serial,times,comparisons),**identity(args.project),
        'scope':'external_visual_adaptation_v2_20261009_dual_benchmark',
        'external_encoder_sha256':sha(args.external_encoder),'reference_head_sha256':sha(args.reference_head),
        'cache_manifest_sha256':sha(Path(args.cache)/'manifest.json'),'task_pair':['D02','D12'],
        'image_count_per_task':96,'updates_per_task':12,'measurements_per_task':4,
        'measurement_basis':'whole pair wall time including cold process/load/hash/IO/ROI/update/score/write',
        'serial_update_seconds':serial_training,'dual_update_window_seconds':training_windows,
        'update_window_speedups':[serial_training/value for value in training_windows],
        'root':str(out.resolve()),'members':{task:job['members'] for task,job in jobs.items()}}
    receipt['worker_evidence']=worker_evidence
    write(out/'dual_benchmark_receipt_20261009.json',receipt)
    return receipt
