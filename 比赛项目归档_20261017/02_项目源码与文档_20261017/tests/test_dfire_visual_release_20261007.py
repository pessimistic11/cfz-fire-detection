import copy
import json

import pytest

from scripts.dfire_visual_release_20261007 import closure, release
from scripts.dfire_visual_release_20261007 import independent
from scripts.dfire_visual_release_20261007.review import sha
from scripts.dfire_visual_release_20261007.schema import SCOPE, validate_document


def document():
    rows=[]
    for i in range(2000):
        category='fire' if i<1000 else ('smoke' if i<1500 else 'background')
        rows.append({'member_id':f'file_{i}.jpg','component_id':f'component_{i}',
                     'image_sha256':f'{i:064x}','label_sha256':f'{i+2000:064x}',
                     'review_record_sha256':'a'*64,'panel_sha256':'b'*64,
                     'namespace':'external2000','source':{'dataset':'d-fire','split':'author_train'},
                     'visual_category':category,'author_category':1 if category=='fire' else (0 if category=='smoke' else None),
                     'image_label':int(category=='fire'),'fire_boxes':int(category=='fire'),
                     'smoke_boxes':int(category!='background'),'decision':'accept',
                     'reviewer':'second_agent','evidence':'Visible original pixels and original boxes.',
                     'uncertainty':None,'training_allowed':1})
    return {'schema_version':2,'scope':SCOPE,'immutable':True,'dataset':'d-fire',
            'counts':{'fire':1000,'smoke':500,'background':500},'roi_positive_classes':[1],
            'dedup':{'closed':True,'unresolved':[]},'quarantine':[],'rows':rows}


def test_fire_smoke_original_boxes_preserved():
    value=document()
    result=validate_document(value)
    assert result['fire_images_also_with_smoke_boxes']==1000
    assert value['rows'][0]['smoke_boxes']==1


@pytest.mark.parametrize('mutation', [
    lambda d:d['rows'][0].update(training_allowed=True),
    lambda d:d['rows'][0].update(image_label=True),
    lambda d:d['rows'][0].update(uncertainty='unknown'),
    lambda d:d['rows'][0].update(decision='reject'),
    lambda d:d['rows'][0].update(source={'dataset':'d-fire','split':'test'}),
    lambda d:d['rows'][0].update(evidence=''),
    lambda d:d['rows'][1].update(component_id=d['rows'][0]['component_id']),
    lambda d:d['rows'][1].update(image_sha256=d['rows'][0]['image_sha256']),
    lambda d:d['rows'][1000].update(fire_boxes=1),
    lambda d:d.update(roi_positive_classes=[0,1]),
    lambda d:d.update(quarantine=[{'component_id':'component_0'}]),
    lambda d:d['dedup'].update(unresolved=['pending_case']),
])
def test_unsafe_publications_refused(mutation):
    value=document()
    mutation(value)
    with pytest.raises(ValueError):validate_document(value)


def near_fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(closure,'OUTPUT',tmp_path)
    near=tmp_path/'near'
    near.mkdir()
    left=tmp_path/'left.jpg';left.write_bytes(b'left original')
    right=tmp_path/'right.jpg';right.write_bytes(b'right original')
    panel=near/'pairs_001_20261007.jpg';panel.write_bytes(b'visible panel')
    (near/'pairs_001_20261007.json').write_text(json.dumps({'case_ids':['whole_001'],'panel_sha256':sha(panel)}),encoding='utf8')
    case={'case_id':'whole_001','query_path':str(left),'reference_path':str(right),
          'image_sha256':sha(left),'reference_sha256':sha(right),'decision':'pending','evidence':''}
    (near/'cases_20261007.json').write_text(json.dumps([case]),encoding='utf8')
    return near,panel,left


def test_visual_closure_replaces_pending_without_erasing_audit(tmp_path,monkeypatch):
    near,_,_=near_fixture(tmp_path,monkeypatch)
    closure.record_near(1,[{'case_id':'whole_001','decision':'distinct','evidence':'Different scene geometry.'}])
    row=json.loads((near/'closure_001_r2_20261007.json').read_text(encoding='utf8'))['observations'][0]
    assert row['decision']=='distinct' and row['original_audit_decision']=='pending'
    assert row['evidence']=='Different scene geometry.'
    assert row['action']=='retain_preexisting_component_hold'
    with pytest.raises(FileExistsError):
        closure.record_near(1,[{'case_id':'whole_001','decision':'near','evidence':'Another view.'}])


@pytest.mark.parametrize('damage',['panel','original'])
def test_corrupt_visual_evidence_refused(tmp_path,monkeypatch,damage):
    _,panel,left=near_fixture(tmp_path,monkeypatch)
    (panel if damage=='panel' else left).write_bytes(b'changed')
    with pytest.raises(ValueError):
        closure.record_near(1,[{'case_id':'whole_001','decision':'distinct','evidence':'Different scenes.'}])


def test_unseen_or_held_member_not_selected():
    common={'category':'fire','quarantine_reasons':'','exif_orientation':'1',
            'image_path':str(release.TRAIN_ROOT/'images/x.jpg'), 'label_path':str(release.TRAIN_ROOT/'labels/x.txt')}
    queue={str(i):dict(common,file_name=f'{i}.jpg',component_id=f'{i}',sha256=f'{i:064x}',selection_key=str(i),category_rank=i+1) for i in range(4)}
    observations={'0':{'decision':'accept'},'1':{'decision':'accept'},'2':{'decision':'uncertain'}}
    chosen,available=release.select(queue,observations,{'0':{'suspected_duplicate'}},targets={'fire':1})
    assert [r['component_id'] for r in chosen]==['1']
    assert available=={'fire':1}
    with pytest.raises(ValueError):release.select(queue,observations,{'0':{'hold'}},targets={'fire':2})
    with pytest.raises(ValueError):release.select(queue,{'1':{'decision':'accept'}},{},targets={'fire':1})


def test_both_duplicate_ledger_formats_require_real_member_bindings():
    members={'a.jpg':{'sha256':'a'*64,'component_id':'c'}}
    assert release.suspicion_names({'file_names':['a.jpg']},members)==['a.jpg']
    case={'images':[{'file_name':'a.jpg','image_sha256':'a'*64,'component_id':'c'}],'component_ids':['c']}
    assert release.suspicion_names(case,members)==['a.jpg']
    broken=copy.deepcopy(case);broken['images'][0]['image_sha256']='b'*64
    with pytest.raises(ValueError):release.suspicion_names(broken,members)
    with pytest.raises(ValueError):release.suspicion_names({'file_names':['a.jpg'],'component_ids':['wrong']},members)


def independent_fixture(tmp_path,monkeypatch):
    monkeypatch.setattr(independent,'OUTPUT',tmp_path)
    original={'review_id':'fire_0001','shard':'fire_a','file_name':'a.jpg',
              'sha256':'a'*64,'label_sha256':'b'*64,'category':'fire','component_id':'c'}
    primary_evidence={'original':'bound'}
    monkeypatch.setattr(independent,'collect',lambda:({'fire_0001':original},
        {'fire_0001':{'reviewer':'first'}},{},[],primary_evidence))
    preview=tmp_path/'selection_preview_20261007.json'
    preview.write_text(json.dumps({'rows_identity_sha256':'identity','evidence':primary_evidence}),encoding='utf8')
    protocol={'preview_sha256':sha(preview),'selected_identity_sha256':'identity',
              'first_evidence':primary_evidence,'sample_members':{'fire':['fire_0001']},'excluded_members':{}}
    (tmp_path/'independent_protocol_20261007.json').write_text(json.dumps(protocol),encoding='utf8')
    directory=tmp_path/'independent_sample_fire';directory.mkdir()
    row=dict(original,shard=directory.name,first_reviewer='first')
    queue=directory/'queue_20261007.json';queue.write_text(json.dumps([row]),encoding='utf8')
    panel=directory/'panel_001_20261007.jpg';panel.write_bytes(b'actual viewed panel')
    receipt={'panel_sha256':sha(panel),'queue_sha256':sha(queue),'rows':[{'review_id':'fire_0001'}]}
    (directory/'panel_001_20261007.json').write_text(json.dumps(receipt),encoding='utf8')
    observation={'review_id':'fire_0001','reviewer':'second','image_sha256':'a'*64,
                 'label_sha256':'b'*64,'panel_sha256':sha(panel),'decision':'accept',
                 'visual_category':'fire','evidence':'Visible flame on actual panel.'}
    review=directory/'review_001_20261007.json'
    review.write_text(json.dumps({'panel':1,'observations':[observation]}),encoding='utf8')
    return directory,queue,review


def test_independent_cross_review_bound_to_primary(tmp_path,monkeypatch):
    independent_fixture(tmp_path,monkeypatch)
    assert independent.verify()['pass'] is True


@pytest.mark.parametrize('damage',['member','first_reviewer','panel','same_reviewer','disagreement'])
def test_independent_substitution_and_disagreement_refused(tmp_path,monkeypatch,damage):
    directory,queue,review=independent_fixture(tmp_path,monkeypatch)
    if damage in ('member','first_reviewer'):
        rows=json.loads(queue.read_text(encoding='utf8'))
        rows[0]['file_name' if damage=='member' else 'first_reviewer']='substituted'
        queue.write_text(json.dumps(rows),encoding='utf8')
        receipt=directory/'panel_001_20261007.json'
        value=json.loads(receipt.read_text(encoding='utf8'));value['queue_sha256']=sha(queue)
        receipt.write_text(json.dumps(value),encoding='utf8')
    else:
        value=json.loads(review.read_text(encoding='utf8'));row=value['observations'][0]
        if damage=='panel':row['panel_sha256']='f'*64
        elif damage=='same_reviewer':row['reviewer']='first'
        else:row['decision']='uncertain'
        review.write_text(json.dumps(value),encoding='utf8')
    with pytest.raises(ValueError):independent.verify()


def test_released_license_copy_tamper_refused(tmp_path):
    sources=tmp_path/'sources';sources.mkdir()
    license_path=sources/'LICENSE_20261007.txt';license_path.write_bytes(b'original license')
    value={'artifacts':{'sources/LICENSE_20261007.txt':sha(license_path)}}
    (tmp_path/'release_receipt_20261007.json').write_text(json.dumps(value),encoding='utf8')
    license_path.write_bytes(b'tampered license')
    with pytest.raises(ValueError,match='Released artifact changed'):
        release.verify(release_root=tmp_path)
