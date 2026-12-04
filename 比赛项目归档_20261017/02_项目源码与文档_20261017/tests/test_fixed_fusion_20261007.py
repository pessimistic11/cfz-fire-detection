"""Meaningful mutation/selection regressions for fixed fusion, no GPU."""
import json
import math
import random
from pathlib import Path
import pytest
from scripts.fixed_fusion_20261007 import common, pipeline, threshold, acceptance
from scripts.s16_prior_correction_20261006 import dependencies

def test_duplicate_names_are_rejected_not_collapsed():
    with pytest.raises(common.IntegrityError,match='duplicate'):
        common.valid_scores([{'file_name':'a','score':.2},{'file_name':'a','score':.3}],['a','b'])

def test_extra_and_missing_members_are_rejected():
    with pytest.raises(common.IntegrityError,match='Member mismatch'):
        common.valid_scores([{'file_name':'a','score':.2},{'file_name':'outside','score':.3}],['a','b'])

@pytest.mark.parametrize('bad',[math.nan,math.inf,-.01,1.01])
def test_invalid_cache_score_stops(bad):
    with pytest.raises(common.IntegrityError):
        common.valid_scores([{'file_name':'a','score':bad}],['a'])

def test_boundary_duplicate_scores_and_zero_one():
    s=[0.,.5,.5,1.]; y=[0,1,1,1]
    t=threshold.select(s,y)['threshold']
    assert [int(v>=t) for v in s]==[0,1,1,1]
    assert threshold.select(s,y)['confusion']=={'tp':3,'fp':0,'fn':0,'tn':1}
    assert t==acceptance.scan(s,y)['threshold']

def test_adjacent_float_boundary_uses_upper_score():
    lo=.5;hi=math.nextafter(lo,math.inf)
    t=threshold.select([lo,hi],[0,1])['threshold']
    assert t==hi
    assert [int(s>=t) for s in [lo,hi]]==[0,1]

def test_all_positive_optimum_is_supported():
    sel=threshold.select([.1,.2,.8],[1,1,0])
    assert sel['kind']=='all_positive'
    assert sel['confusion']=={'tp':2,'fp':1,'fn':0,'tn':0}
    assert sel['threshold']==.05

def test_main_scan_matches_independent_exhaustive_decisions():
    rng=random.Random(20261007)
    for n in (7,31,71):
        scores=[rng.choice([0.,.05,.1,.2,.4,.8,1.]) for _ in range(n)]
        labels=[0,1]+[rng.randrange(2) for _ in range(n-2)]
        main=threshold.select(scores,labels); independent=acceptance.scan(scores,labels)
        assert main['threshold']==independent['threshold']
        assert main['confusion']==independent['confusion']

@pytest.mark.parametrize('labels',[[0,0],[1,1],[False,True]])
def test_single_class_or_bool_calibration_rejected(labels):
    with pytest.raises(common.IntegrityError):threshold.select([.1,.2],labels)

def test_no_recall_or_fp_veto_gate():
    c={'tp':800,'fp':123,'fn':64,'tn':113}
    assert common.gate(c)
    assert c['tp']/(c['tp']+c['fn'])<.94
    assert not common.gate({'tp':818,'fp':158,'fn':46,'tn':78})

def test_inner_dependency_binds_dij_not_eo():
    paths=set(dependencies.detector_paths('YN',2,'inner'))
    independent=set()
    for i in range(5):
        if i!=2:independent.update(acceptance.expected_dependency_paths(2,i))
    assert paths==independent
    assert any('YN_D02_seed' in p for p in paths)
    assert not any('YN_E2_seed' in p for p in paths)

def test_outer_members_never_enter_threshold_pool():
    roles={};labels={}
    for f in range(5):
        for j in range(4):labels[f'{f}:{j}']=j%2
    for o in range(5):
        for i in range(5):
            if i!=o:
                roles[f'inner_o{o}_i{i}']=[{'file_name':f'{i}:{j}','true_label':j%2,'score':.1+.2*j} for j in range(4)]
    for o in range(5):
        flip={n:(1-y if n.startswith(str(o)+':') else y) for n,y in labels.items()}
        assert pipeline.select_outer(roles,o,labels)==pipeline.select_outer(roles,o,flip)

def test_head_with_outer_training_member_is_rejected(tmp_path,monkeypatch):
    monkeypatch.setattr(pipeline,'SOURCE',tmp_path)
    hp=tmp_path/'heads/S16/S16_inner_o0_i1.json';hp.parent.mkdir(parents=True)
    hp.write_text(json.dumps({'train_members':['outer','train'],'score_members':['inner']}),encoding='utf-8')
    with pytest.raises(common.IntegrityError,match='head train'):
        pipeline.validate_head('inner_o0_i1',0,1,['outer','inner','train'],{'outer':0,'inner':1,'train':2},None)

def test_bad_cache_hash_is_rejected(tmp_path):
    p=tmp_path/'cache.npy';p.write_bytes(b'valid cache')
    digest=common.sha(p);p.write_bytes(b'corrupted cache')
    with pytest.raises(common.IntegrityError,match='SHA mismatch'):common.check_hash(p,digest)

def test_unfinished_attempt_is_never_overwritten(tmp_path):
    p=tmp_path/'failed';p.mkdir();marker=p/'failure.json';marker.write_text('preserve',encoding='utf-8')
    with pytest.raises(FileExistsError):pipeline.prepare(p)
    assert marker.read_text(encoding='utf-8')=='preserve'

def test_completed_evaluation_reuse_verifies_content(tmp_path,monkeypatch):
    monkeypatch.setattr(pipeline,'verify_prepared',lambda p: {})
    e=tmp_path/'evaluation';e.mkdir();p=e/'report.json';p.write_text('{}',encoding='utf-8')
    (e/'manifest.json').write_text(json.dumps({'evaluation/report.json':common.sha(p)}),encoding='utf-8')
    assert pipeline.evaluate(tmp_path)=={}
    p.write_text('{"changed":true}',encoding='utf-8')
    with pytest.raises(common.IntegrityError):pipeline.evaluate(tmp_path)

def test_duplicate_json_keys_rejected(tmp_path):
    p=tmp_path/'labels.json';p.write_text('{"a":0,"a":1}',encoding='utf-8')
    with pytest.raises(common.IntegrityError):common.read(p)

def test_family_resampling_all_negative_draw_is_na():
    data=[];n3={}
    for f in range(5):
        for j in range(2):
            y=int(f>0 and j==1);n=f'{f}:{j}'
            data.append({'file_name':n,'fold':f,'true_label':y,'pred':y});n3[n]=y
    summary,values=pipeline.source_resampling(data,n3)
    assert len(values)==3125 and summary['not_applicable_draws']==1 and summary['valid_draws']==3124
    assert all(x==0 for x in values if x is not None)
