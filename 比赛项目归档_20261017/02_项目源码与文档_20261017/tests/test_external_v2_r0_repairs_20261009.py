"""R0 regression/integration tests. Synthetic outputs below are engineering fixtures only."""
import csv
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.external_visual_adaptation_v2_20261009 import common, inputs, lifecycle, evaluate, accept
from scripts.external_visual_adaptation_v2_20261009 import model, recovery, schedule
from scripts.external_visual_adaptation_v2_20261009.__main__ import main, build_parser, _gpu_stage

ROOT = Path(__file__).resolve().parents[1]
OLD = Path('F:/AI/fire_project/runs/local_visual_adaptation_rev2_20261007_cloud_20261007')


def save(path, value):
    common.write(path, value)
    return path


def test_reference_head_loads_real_head_keys(tmp_path):
    import torch
    import numpy as np
    head = torch.nn.Linear(3, 1)
    state = {name:value.detach().clone() for name,value in head.state_dict().items()}
    aggregate, shas = common.head_initial_sha({name:value.numpy() for name,value in state.items()})
    payload = {'head_state': state, 'meta': {'head_initial_sha256': aggregate,
        'tensors': {name:{'sha256': shas[name]} for name in state}}}
    file = tmp_path / 'head.pt'
    torch.save(payload, file)
    target = SimpleNamespace(head=torch.nn.Linear(3, 1))
    assert inputs.apply_reference_head(target, file) == aggregate
    assert all(torch.equal(state[name], target.head.state_dict()[name]) for name in state)
    wrong = SimpleNamespace(head=torch.nn.Linear(4, 1))
    with pytest.raises(common.InputError):
        inputs.apply_reference_head(wrong, file)


def test_prefix_digest_normalizes_complete_model_and_rejects_empty():
    import torch
    bare = {'embeddings.weight': torch.tensor([1., 2.]), 'encoder.layers.0.weight': torch.tensor([3.])}
    complete = {'vision.vision_model.' + name:value for name,value in bare.items()}
    complete['head.bias'] = torch.tensor([9.])
    assert model._prefix_identity_from_state(complete) == model._prefix_identity_from_state(bare)
    with pytest.raises(common.InputError):
        model._prefix_identity_from_state({'head.bias': torch.tensor([1.])})


def test_resume_binding_excludes_measurement_timestamp_only(tmp_path, monkeypatch):
    prepared, weights = tmp_path / 'prepared', tmp_path / 'weights'
    prepared.mkdir(); weights.mkdir()
    save(prepared / 'data_manifest.json', {'records': []})
    (weights / 'config.json').write_bytes(b'config')
    (weights / 'model.safetensors').write_bytes(b'weight')
    env = {'recorded_at_utc': 'first', 'torch': 'frozen'}
    monkeypatch.setattr(common, 'environment', lambda: dict(env))
    a = common.shared_binding(prepared, weights, project=ROOT)
    env['recorded_at_utc'] = 'second'
    assert common.shared_binding(prepared, weights, project=ROOT) == a
    env['torch'] = 'changed'
    assert common.shared_binding(prepared, weights, project=ROOT) != a


def test_stage_seal_prepared_directory_and_hyphen_flags(tmp_path):
    weights = tmp_path / 'weights'; weights.mkdir()
    (weights / 'config.json').write_bytes(b'config')
    (weights / 'model.safetensors').write_bytes(b'weight')
    prepared = tmp_path / 'prepared'; prepared.mkdir()
    file = save(prepared / 'data_manifest.json', {'records': []})
    verification = save(tmp_path / 'verified.json', {'scope': common.SCOPE + '_verification',
        'pass': True, 'environment_scope': 'execution', 'checks_sha256': 'a'*64,
        'external_prepared_sha256': common.sha(file)})
    ledger = tmp_path / 'ledger.json'; common.new_ledger(ledger)
    quote = save(tmp_path / 'quote.json', {'scope': common.SCOPE, 'human_confirmed': True,
        'gpu_cap_yuan': 3, 'forecast_hours': 1, 'hourly_gpu_cny': 1.88})
    output = tmp_path / 'seal.json'
    args = ['seal', '--verification', str(verification), '--weights', str(weights),
        '--stage', 'engineering', '--external-prepared', str(prepared),
        '--ledger', str(ledger), '--budget-range', str(quote), '--project', str(ROOT), '--out', str(output)]
    assert main(args) == 0
    seal = common.read(output)
    assert seal['external_prepared_sha256'] == common.sha(file)
    lifecycle.validate_seal(seal, stage='engineering', prepared=prepared,
        namespace='external2000', weights=weights, project=ROOT)
    with pytest.raises(common.AuthorizationFailure):
        lifecycle.validate_seal(seal, stage='external', project=ROOT)


def test_reviews_bind_real_scope_identity_and_output(tmp_path):
    path = save(tmp_path / 'r1.json', {'scope': common.SCOPE + '_review', 'review_id': 'R1',
        'decision': 'REVIEW_PASS', 'reviewer': 'independent-reviewer', 'evidence': ['receipt'],
        'bindings': {'external_encoder_sha256': 'a'*64}})
    lifecycle.require_review(path, 'R1', {'external_encoder_sha256': 'a'*64})
    with pytest.raises(common.AuthorizationFailure):
        lifecycle.require_review(path, 'R2', {'external_encoder_sha256': 'a'*64})
    with pytest.raises(common.AuthorizationFailure):
        lifecycle.require_review(path, 'R1', {'external_encoder_sha256': 'b'*64})


def test_cached_train_entry_claims_real_task_and_releases_on_failure(tmp_path, monkeypatch):
    from scripts.external_visual_adaptation_v2_20261009 import train
    from scripts.metric_advancement_execution_20261007 import budget
    seal = {'range': {'gpu_cap_yuan': 10, 'hourly_gpu_cny': 1.88, 'range_start_spent_gpu_cny': 33}}
    monkeypatch.setattr(common, 'require_sealed_execution', lambda path: seal)
    # __main__ imports this function; patch its bound global too.
    import scripts.external_visual_adaptation_v2_20261009.__main__ as cli
    monkeypatch.setattr(cli, 'require_sealed_execution', lambda path: seal)
    monkeypatch.setattr(lifecycle, 'validate_seal', lambda *a, **k: None)
    monkeypatch.setattr(common, 'budget_admission', lambda *a, **k: {})
    monkeypatch.setattr(budget, 'load_json', lambda path: {'historical_gpu_cny': '33',
        'sessions': [{'ended_at_utc':None,'hourly_gpu_cny':'1.88'}]})
    monkeypatch.setattr(budget, 'spent', lambda ledger: budget.money(0))
    calls = []
    def run(**kwargs):
        calls.append(kwargs)
        assert (tmp_path / 'claims/claim_D02.json').is_file()
        assert (tmp_path / 'active_training.json').is_file()
        raise common.InputError('synthetic scoring failure')
    monkeypatch.setattr(train, 'run', run)
    args = build_parser().parse_args(['train', '--task', 'D02', '--cache', 'real-prefix',
        '--runs-root', str(tmp_path), '--owner', 'owner', '--ledger', 'ledger',
        '--forecast-hours', '1', '--hourly-gpu-cny', '1.88', '--seal', 'seal'])
    with pytest.raises(common.InputError):
        _gpu_stage(args)
    assert calls[0]['cache_root'] == 'real-prefix'
    assert not (tmp_path / 'claims/claim_D02.json').exists()
    assert not (tmp_path / 'active_training.json').exists()


def test_serial_slot_refuses_unmeasured_parallelism(tmp_path):
    with schedule.single_training_slot(tmp_path, 'owner', 'D02'):
        with pytest.raises(common.InputError):
            with schedule.single_training_slot(tmp_path, 'owner', 'D12'):
                pytest.fail('parallel slot admitted')


def test_two_training_slots_require_same_reviewed_benchmark(tmp_path):
    with schedule.training_slot(tmp_path,'owner','D02',maximum=2,admission_sha256='a'*64):
        with schedule.training_slot(tmp_path,'owner','D12',maximum=2,admission_sha256='a'*64):
            with pytest.raises(common.InputError):
                with schedule.training_slot(tmp_path,'owner','D23',maximum=2,admission_sha256='a'*64):
                    pytest.fail('third slot admitted')
        with pytest.raises(common.InputError):
            with schedule.single_training_slot(tmp_path,'owner','D23'):
                pytest.fail('unreviewed serial entry mixed with dual slots')
        with pytest.raises(common.InputError):
            with schedule.training_slot(tmp_path,'owner','D23',maximum=2,admission_sha256='b'*64):
                pytest.fail('different initialization/benchmark admitted')
    assert not (tmp_path/'active_training.json').exists()
    assert not (tmp_path/'active_training_slot2.json').exists()


def test_real_dual_admission_uses_three_timings_and_slow_fallback():
    from scripts.external_visual_adaptation_v2_20261009.dual_benchmark import admission
    assert admission(100,[60,65,70],[{}, {}, {}])['admitted']
    assert not admission(100,[60,85,70],[{}, {}, {}])['admitted']
    with pytest.raises(common.InputError):
        admission(100,[60,70],[{},{}])
    for invalid in (float('nan'), float('inf'), 0.):
        with pytest.raises(common.InputError):
            admission(invalid,[60,65,70],[{}, {}, {}])
        with pytest.raises(common.InputError):
            admission(100,[60,invalid,70],[{}, {}, {}])


def test_dual_worker_comparison_rejects_gradient_route_and_checkpoint_corruption(tmp_path):
    import torch
    from scripts.external_visual_adaptation_v2_20261009.dual_benchmark import compare_worker
    reference=tmp_path/'serial'; candidate=tmp_path/'dual'
    for root in (reference,candidate):
        root.mkdir(); torch.save({'head.bias':torch.tensor([.1])},root/'last.pt')
        logs=[]
        for step in range(1,13):
            file=root/f'gradient{step}.pt';torch.save({'head.bias':torch.tensor([.1])},file)
            logs.append({'step':step,'members':['a.jpg']*8,'loss':.5,'routes':[{'max_index':0}],
                'gradient_file':file.name,'gradient_sha256':common.sha(file)})
        save(root/'worker_receipt_20261009.json',{'pass':True,'task':'D02','members':['a.jpg']*96,
            'updates':12,'external_encoder_sha256':'a'*64,'reference_head_sha256':'b'*64,'logs':logs,
            'scoring':[{'file_name':f'a{i}.jpg','max_index':0,'view_logits':[0.]*21} for i in range(8)],
            'last_sha256':common.sha(root/'last.pt')})
    assert all(value==0 for value in compare_worker(reference,candidate).values())
    file=candidate/'gradient1.pt';torch.save({'head.bias':torch.tensor([.2])},file)
    receipt=common.read(candidate/'worker_receipt_20261009.json')
    receipt['logs'][0]['gradient_sha256']=common.sha(file)
    common.write(candidate/'worker_receipt_20261009.json',receipt,replace=True)
    with pytest.raises(common.NumericFailure):
        compare_worker(reference,candidate)


def test_dual_receipt_binds_new_initialization_and_cache(tmp_path):
    encoder=tmp_path/'encoder.pt'; encoder.write_bytes(b'new init')
    head=tmp_path/'head.pt'; head.write_bytes(b'head')
    cache=tmp_path/'cache';cache.mkdir();save(cache/'manifest.json',{'prefix':True})
    differences={task:{'loss':0.,'gradient':0.,'parameter':0.,'logit':0.} for task in ('D02','D12')}
    path=save(tmp_path/'receipt.json',{'scope':common.SCOPE+'_dual_benchmark','pass':True,'admitted':True,
        **lifecycle.identity(ROOT),'external_encoder_sha256':common.sha(encoder),'reference_head_sha256':common.sha(head),
        'cache_manifest_sha256':common.sha(cache/'manifest.json'),'serial_wall_seconds':100,
        'dual_wall_seconds':[60,65,70],'task_pair':['D02','D12'],'image_count_per_task':96,'updates_per_task':12,
        'comparisons':[differences]*3})
    assert schedule.validate_dual_receipt(path,project=ROOT,external_encoder=encoder,reference_head=head,cache_root=cache)['maximum']==2
    receipt=common.read(path)
    receipt['dual_wall_seconds'][0]=float('nan')
    # Adversarial numeric overflow remains valid JSON, unlike the NaN constant
    # already rejected by the shared reader; the admission guard must catch it.
    import json
    path.write_text(json.dumps(receipt).replace('NaN','1e999'),encoding='utf8')
    with pytest.raises(common.InputError):
        schedule.validate_dual_receipt(path,project=ROOT,external_encoder=encoder,reference_head=head,cache_root=cache)
    receipt['dual_wall_seconds'][0]=60
    common.write(path,receipt,replace=True)
    encoder.write_bytes(b'changed init')
    with pytest.raises(common.InputError):
        schedule.validate_dual_receipt(path,project=ROOT,external_encoder=encoder,reference_head=head,cache_root=cache)


def test_recovery_cli_creates_verified_tar_from_explicit_files(tmp_path):
    root = tmp_path / 'runs'; root.mkdir()
    file = root / 'result.json'; file.write_bytes(b'{"ok": true}')
    paths = save(tmp_path / 'paths.json', [str(file)])
    target = tmp_path / 'out/recovery.tar'
    assert main(['recovery', '--paths-file', str(paths), '--root', str(root), '--out', str(target)]) == 0
    index = common.read(str(target) + '.index.json')
    assert recovery.verify_recovery_tar(target, index)['verified'] == 1
    file.write_bytes(b'changed')
    with pytest.raises(common.InputError):
        recovery.build_recovery_tar(index, tmp_path / 'other.tar', root=root)


def test_frozen_role_score_hash_and_best_f1_precision(tmp_path):
    path = save(tmp_path / 'wrong_roles.json', {'yn': {}, 'visual': {'adapted': {}}})
    with pytest.raises(common.InputError):
        evaluate.load_role_scores(path)
    assert not common.replacement_decision(788*2/(788*2+55+76), 788/864)['beats_v_official']
    assert common.replacement_decision(0.924, 0.90)['beats_v_official']
    assert not common.replacement_decision(0.922, 1.)['beats_v_official']


def test_two_threshold_algorithms_equal_small_bruteforce_pools():
    import random
    from fractions import Fraction
    rng = random.Random(20261009)
    for _ in range(30):
        scores = [rng.choice([0., .1, .3, .5, .9, 1.]) for i in range(16)]
        labels = [rng.randrange(2) for i in scores]
        unique = sorted(set(scores))
        candidates = [(unique[0]/2, unique[0])]
        for low, high in zip(unique,unique[1:]):
            middle=(low+high)/2
            candidates.append((middle if middle>low else high,high-low))
        last=unique[-1]; top=(last+1)/2
        candidates.append((top if top>last else math.nextafter(last,math.inf),1-last))
        best=None
        for threshold,width in candidates:
            tp=sum(int(scores[i]>=threshold and labels[i]==1) for i in range(16))
            fp=sum(int(scores[i]>=threshold and labels[i]==0) for i in range(16))
            fn=sum(int(scores[i]<threshold and labels[i]==1) for i in range(16))
            key=(Fraction(2*tp,max(1,2*tp+fp+fn)),Fraction(tp,max(1,tp+fn)),width,-threshold)
            if best is None or key>best[0]:
                best=(key,{'threshold':threshold,'confusion':{'tp':tp,'fp':fp,'fn':fn,'tn':16-tp-fp-fn}})
        assert evaluate.select_threshold(scores,labels)==best[1]
        assert accept._scan_independent(scores,labels)==best[1]
    with pytest.raises(common.InputError):
        evaluate.select_threshold([.5],[1,0])
    with pytest.raises(common.InputError):
        accept._scan_independent([float('nan')],[1])


def test_ledger_cli_records_actual_billing_and_history(tmp_path):
    file = tmp_path / 'ledger.json'
    assert main(['ledger','--action','init','--ledger',str(file)]) == 0
    assert main(['ledger','--action','start','--ledger',str(file),'--session-id','synthetic-session',
        '--at-utc','2026-10-09T00:00:00Z','--hourly-gpu-cny','1.88',
        '--billing-evidence','ENGINEERING_FIXTURE','--price-evidence','ENGINEERING_FIXTURE']) == 0
    assert main(['ledger','--action','stop','--ledger',str(file),'--session-id','synthetic-session',
        '--at-utc','2026-10-09T00:30:00Z','--shutdown-evidence','ENGINEERING_FIXTURE']) == 0
    from scripts.metric_advancement_execution_20261007 import budget
    ledger = common.read(file)
    assert str(budget.spent(ledger) + budget.money(ledger['historical_gpu_cny'])) == '33.940'


@pytest.mark.skipif(not (OLD/'cache/manifest.json').is_file(), reason='local frozen evidence absent')
def test_real_model_head_and_prefix_identity_match_frozen_assets():
    weights=Path('F:/AI/fire_project/dist/local_visual_adaptation_20261007/vision_weights')
    head=Path('F:/AI/fire_project/runs/external_visual_adaptation_v2_20261009/attempt1/reference_head/reference_head_20261009.pt')
    if not weights.is_dir() or not head.is_file():
        pytest.skip('local frozen reference head absent')
    from scripts.local_visual_adaptation_20261006.model import set_seed
    set_seed(common.CONTRACT['seed'])
    real=model.build_model(weights,reference_head=head)
    assert inputs.verify_reference_head_loaded(real,head) == '60ef16b5fcd65778d6f08f320df0e120d2c263760abbc722cea85c7a6a455c0e'
    identity=real.prefix_identity()
    assert model._prefix_identity_from_state(real.state_dict()) == identity
    assert common.read(OLD/'cache/manifest.json')['prefix_parameter_sha256'] == identity


def test_predict_cli_needs_only_frozen_package_images_output(tmp_path, monkeypatch):
    from scripts.external_visual_adaptation_v2_20261009 import predict
    directory = tmp_path / 'images'; directory.mkdir()
    (directory / 'a.jpg').write_bytes(b'fixture')
    calls = []
    monkeypatch.setattr(predict, 'run', lambda *a, **k: calls.append((a,k)))
    assert main(['predict', '--pack', 'pack', '--images', str(directory), '--out', 'out']) == 0
    assert [p.name for p in calls[0][0][1]] == ['a.jpg']


def test_cache_cli_builds_missing_payload_before_opening(tmp_path, monkeypatch):
    import scripts.external_visual_adaptation_v2_20261009.__main__ as cli
    from scripts.external_visual_adaptation_v2_20261009 import cache
    from scripts.metric_advancement_execution_20261007 import budget
    prepared = tmp_path / 'prepared'; prepared.mkdir()
    save(prepared / 'data_manifest.json', {'records': [{'file_name': 'a.jpg'}]})
    allowlist = save(tmp_path / 'allowlist.json', {'rows': [{'member_id': 'a.jpg'}]})
    monkeypatch.setattr(cli, 'require_sealed_execution', lambda p:{'range':{
        'gpu_cap_yuan':10,'hourly_gpu_cny':1.88,'range_start_spent_gpu_cny':33}})
    monkeypatch.setattr(lifecycle, 'validate_seal', lambda *a,**k:None)
    monkeypatch.setattr(common, 'budget_admission', lambda *a,**k:None)
    monkeypatch.setattr(common, 'disk_admission', lambda *a,**k:None)
    monkeypatch.setattr(budget, 'load_json', lambda p:{'historical_gpu_cny':'33',
        'sessions':[{'ended_at_utc':None,'hourly_gpu_cny':'1.88'}]})
    monkeypatch.setattr(budget, 'spent', lambda d:budget.money(0))
    calls = []
    def extract(records, images_root, weights, out, **kwargs):
        calls.append(('extract', images_root, kwargs))
        Path(out).mkdir()
        save(Path(out)/'manifest.json', {'complete': True})
    def opened(*a, **k):
        assert Path(a[0], 'manifest.json').is_file()
        calls.append(('open', k))
        return object(), {'pass': True}
    monkeypatch.setattr(cache, 'extract_prefix', extract)
    monkeypatch.setattr(cache, 'open_prefix_cache', opened)
    args = build_parser().parse_args(['cache', '--namespace','external2000','--cache',str(tmp_path/'cache'),
        '--prepared',str(prepared),'--allowlist',str(allowlist),'--images-root','actual/images',
        '--out',str(tmp_path/'receipts'),'--weights','weights','--seal','seal','--ledger','ledger',
        '--forecast-hours','1','--hourly-gpu-cny','1.88'])
    _gpu_stage(args)
    assert [r[0] for r in calls] == ['extract','open']
    args.out = str(tmp_path / 'receipts_retry')
    _gpu_stage(args)
    assert [r[0] for r in calls] == ['extract','open','open']


@pytest.mark.skipif(not (OLD/'engineering_attempt1/prepared/data_manifest.json').is_file(), reason='local official evidence absent')
def test_actual_train_loop_wires_cache_and_resumes_scoring_only(tmp_path, monkeypatch):
    from scripts.external_visual_adaptation_v2_20261009 import train, cache
    prepared = OLD/'engineering_attempt1/prepared'
    weights = tmp_path/'weights'; weights.mkdir()
    (weights/'model.safetensors').write_bytes(b'synthetic weight')
    (weights/'config.json').write_bytes(b'synthetic config')
    head = tmp_path/'head.pt'; head.write_bytes(b'synthetic head')
    encoder = tmp_path/'encoder.pt'; encoder.write_bytes(b'synthetic encoder')
    root = tmp_path/'cache'; root.mkdir()
    save(root/'manifest.json', {'engineering_fixture':True})
    seal = save(tmp_path/'seal.json', {'scope':common.SCOPE+'_execution','pass':True,'formal_training_started':False,
        'weights_sha256':common.sha(weights/'model.safetensors'),'config_sha256':common.sha(weights/'config.json'),
        'official_prepared_sha256':common.sha(prepared/'data_manifest.json'),
        'reference_head_sha256':common.sha(head),'external_encoder_sha256':common.sha(encoder),
        'official_cache_manifest_sha256':common.sha(root/'manifest.json'),
        'source_sha256':common.package_sources(ROOT), 'plan_sha256':common.sha(ROOT/common.PLAN_DOCUMENT)})
    monkeypatch.setattr(common, 'environment', lambda:{'recorded_at_utc':common.now_utc(), 'fixture': True})
    reader = object(); opened = []; trained=[]; scored=[]
    monkeypatch.setattr(cache,'open_prefix_cache', lambda *a,**k:(opened.append(k) or reader, {}))
    def training(weights, images, out, row, records, state, state_path, **kwargs):
        assert kwargs['cache'] is reader
        trained.append(row['task'])
        state['phase']='TRAINED'; common.write(state_path,state,replace=True)
    def scoring(weights, images, out, row, records, state, state_path, score_dir, **kwargs):
        assert kwargs['cache'] is reader
        scored.append(row['task'])
        if len(scored)==1:
            raise common.InputError('synthetic first scoring failure')
        state['phase']='SCORED'; common.write(state_path,state,replace=True)
    monkeypatch.setattr(train,'_train',training)
    monkeypatch.setattr(train,'_score',scoring)
    monkeypatch.setattr(accept,'accept_official_fit',lambda **k:{'pass':True})
    kwargs={'weights':weights,'prepared':prepared,'out':tmp_path/'fit','task_id':'D02','images_root':'images',
        'project':ROOT,'cache_root':root,'external_encoder':encoder,'reference_head':head,'seal':seal}
    with pytest.raises(common.InputError):
        train.run(**kwargs)
    assert common.read(tmp_path/'fit/state.json')['phase']=='TRAINED'
    assert train.run(**kwargs)['phase']=='VERIFIED'
    assert train.run(**kwargs)['phase']=='VERIFIED'
    assert len(trained)==1 and len(scored)==2 and len(opened)==3


@pytest.mark.skipif(not (OLD / 'eval_full/role_scores_20261007.json').is_file(), reason='local frozen evidence absent')
@pytest.mark.parametrize('pilot', [True, False])
def test_real_roles_synthetic_fit_artifacts_end_to_end(tmp_path, pilot):
    """Exercise nested evaluate/accept with historical scores, never new model results."""
    prepared = OLD / 'engineering_attempt1/prepared'
    role_path = OLD / 'eval_full/role_scores_20261007.json'
    authority = evaluate.load_role_scores(role_path)['old_visual']
    fits = tmp_path / 'fits'; fits.mkdir()
    tasks = common.PILOT_TASKS if pilot else sorted(common.TASK_TABLE)
    for task in tasks:
        directory = fits / task; directory.mkdir()
        values = {name:value for role,_ in common.role_map()[task] for name,value in authority[role].items()}
        rows = []
        for name,value in values.items():
            z = math.log(value/(1-value)) if 0 < value < 1 else (-100 if value == 0 else 100)
            rows.append({'file_name': name, 'view_logits': [z]*21, 'max_index': 0, 'image_score': value})
        for file in ('last.pt', 'train_manifest.json', 'training_receipt.json', 'optimizer_steps.csv'):
            (directory / file).write_bytes(b'ENGINEERING_FIXTURE_NOT_A_MODEL')
        save(directory / 'scores.json', {'source': 'original_RGB_reloaded_checkpoint',
            'last_sha256': common.sha(directory / 'last.pt'), 'rows': rows})
        save(directory / 'acceptance_attempt9.json', {'pass': False})
        save(directory / 'acceptance_attempt10.json', {'pass': True})
        artifacts = {p.name:common.sha(p) for p in directory.iterdir()}
        save(directory / 'state.json', {'phase': 'VERIFIED', 'task': task,
            'score_path': 'scores.json', 'artifacts': artifacts})
    external = fits / common.EXTERNAL_TASK; external.mkdir()
    save(external / 'state.json', {'phase': 'VERIFIED', 'task': common.EXTERNAL_TASK})
    output = tmp_path / 'eval'
    report = evaluate.evaluate(prepared=prepared, fits_root=fits, out=output,
        yn_role_scores=role_path, old_role_scores=role_path, pilot=pilot)
    result = accept.accept_eval(prepared=prepared, fits_root=fits, eval_dir=output,
        yn_role_scores=role_path, pilot=pilot)
    assert result['pass']
    assert report['covered_images'] == (486 if pilot else 1100)
    assert report['resampling_3125']['draws'] == (0 if pilot else 3125)
    if not pilot:
        assert report['overall']['V_external']['metrics']['f1'] == common.CONTRACT['replacement_best_v_official_f1']
        assert not report['replacement_check']['V_external']['beats_v_official']
        from scripts.external_visual_adaptation_v2_20261009 import production
        calibrated = production.source_oof_threshold(prepared, fits, role_path, 'V_external')
        assert calibrated['members'] == 1100
        with pytest.raises(common.AuthorizationFailure):
            production.validate_production_gate(output, 'V_external')
    first = fits / tasks[0]
    (first / 'scores.json').write_bytes(b'damaged')
    with pytest.raises(common.InputError):
        evaluate.fit_scores(first)
