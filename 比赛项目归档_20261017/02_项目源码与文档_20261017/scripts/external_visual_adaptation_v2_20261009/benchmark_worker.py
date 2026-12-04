"""Internal real-GPU worker for the frozen 96-image/12-update dual benchmark."""
import argparse
import time
from pathlib import Path

from .common import CONTRACT, EXTERNAL_TASK, InputError, read, sha, write, require_sealed_execution
from .lifecycle import identity, validate_seal


def run(job_path):
    import torch
    from scripts.local_visual_adaptation_20261006.model import set_seed
    from .model import build_model, optimizer, runtime_lock, validate_runtime_lock, frozen_tensor_shas
    from .cache import open_prefix_cache
    from .data import validate_official_prepared, official_task_expectations
    from .train import update, rgb_logits, checked_image, run_budget_state
    job = read(job_path)
    if job.get('scope') != 'external_visual_adaptation_v2_20261009_dual_job':
        raise InputError('Internal benchmark job scope')
    for key,value in identity(job['project']).items():
        if job.get(key) != value:
            raise InputError('Benchmark source/plan changed')
    seal = require_sealed_execution(job['seal'])
    validate_seal(seal, stage='external', project=job['project'], prepared=job['prepared'],
                  namespace='official1100', weights=job['weights'])
    for key in ('external_encoder', 'reference_head'):
        if sha(job[key]) != job[key + '_sha256']:
            raise InputError('Benchmark initialization/head changed')
    out = Path(job['out'])
    if out.exists():
        raise InputError('Preserve benchmark worker attempt')
    out.mkdir(parents=True)
    records = validate_official_prepared(job['prepared'])['records']
    row = official_task_expectations(records)[job['task']]
    by_name = {r['file_name']:r for r in records}
    members = job['members']
    if len(members) != 96 or len(set(members)) != 96 or not set(members) <= set(row['train_members']):
        raise InputError('Benchmark 96-member training-side isolation')
    if sha(Path(job['cache'])/'manifest.json') != job['cache_manifest_sha256']:
        raise InputError('Benchmark cache manifest changed')
    reader, cache_receipt = open_prefix_cache(job['cache'],job['prepared'],job['weights'],records,
        namespace='official1100',verify_all=True,verify_members=members)
    set_seed(CONTRACT['seed'])
    model = build_model(job['weights'],external_encoder=job['external_encoder'],reference_head=job['reference_head']).cuda()
    lock = runtime_lock(model); validate_runtime_lock(lock)
    if model.prefix_identity() != reader.manifest['prefix_parameter_sha256']:
        raise InputError('Benchmark initialization/cache prefix mismatch')
    frozen_before = frozen_tensor_shas(model)
    opt = optimizer(model)
    from .common import schedule_factor
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt,lambda step:schedule_factor(step,row['updates']))
    logs = []
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
    started = time.perf_counter()
    for start in range(0,96,8):
        group = [by_name[name] for name in members[start:start+8]]
        if run_budget_state(job['ledger'],confirmed_range=seal['range'])['stop']:
            raise InputError('Benchmark range/global cost guard stopped')
        opt.zero_grad(set_to_none=True)
        loss,norm,routes = update(model,opt,group,1,job['images_root'],reader,capture_gradients=True)
        scheduler.step()
        gradient_path = out/f'gradients_step{start//8+1}.pt'
        torch.save(model._engineering_gradients,gradient_path)
        logs.append({'step':start//8+1,'members':members[start:start+8],'loss':loss,'grad_norm':norm,
            'routes':routes,'gradient_file':gradient_path.name,'gradient_sha256':sha(gradient_path)})
    torch.cuda.synchronize(); training_seconds = time.perf_counter()-started
    if frozen_before != frozen_tensor_shas(model):
        raise InputError('Benchmark moved frozen tensors')
    state = {name:value.detach().cpu() for name,value in model.state_dict().items()}
    torch.save(state,out/'last.pt')
    scoring=[]
    for name in members[:8]:
        record=by_name[name]; image=checked_image(job['images_root'],record)
        picked,logits=rgb_logits(model,image,record)
        cached_pick,cached_logits=reader.selection(model,record)
        if picked != cached_pick or float((logits-cached_logits).abs().max()) > 1e-4:
            raise InputError('Benchmark updated RGB/cache route differs')
        scoring.append({'file_name':name,'max_index':picked,'view_logits':logits.tolist()})
    result={'pass':True,'task':job['task'],'members':members,'updates':12,'logs':logs,'scoring':scoring,
        'last_sha256':sha(out/'last.pt'),'training_seconds':training_seconds,
        'training_started_monotonic':started,'training_ended_monotonic':started+training_seconds,
        'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated(),'runtime_lock':lock,
        'external_encoder_sha256':job['external_encoder_sha256'], 'reference_head_sha256':job['reference_head_sha256'],
        'cache_receipt':cache_receipt,'formal_training_started':False}
    write(out/'worker_receipt_20261009.json',result)
    return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--job',required=True)
    run(parser.parse_args().job)
