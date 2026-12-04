import json
import pytest

from scripts.dfire_visual_release_20261007 import release,independent
from scripts.dfire_visual_release_revision_20261008 import rereview
from scripts.dfire_visual_release_20261007.review import sha


def fixture(tmp_path):
    source={'review_id':'fire_0001','shard':'fire_a','file_name':'a.jpg','category':'fire',
            'component_id':'component','sha256':'a'*64,'label_sha256':'b'*64}
    directory=tmp_path/'full_cross_fire_a';directory.mkdir()
    queue=directory/'queue_20261007.json'
    queue.write_text(json.dumps([dict(source,shard=directory.name,first_reviewer='first')]),encoding='utf8')
    panel=directory/'panel_001_20261007.jpg';panel.write_bytes(b'actual source panel')
    receipt={'panel_sha256':sha(panel),'queue_sha256':sha(queue),'rows':[{'review_id':'fire_0001'}]}
    (directory/'panel_001_20261007.json').write_text(json.dumps(receipt),encoding='utf8')
    review=directory/'review_001_20261007.json'
    review.write_text(json.dumps({'panel':1,'observations':[{'review_id':'fire_0001','reviewer':'second',
         'image_sha256':'a'*64,'label_sha256':'b'*64,'panel_sha256':sha(panel),
         'decision':'uncertain','visual_category':'uncertain','evidence':'Secondary ROI unresolved.'}]}),encoding='utf8')
    return directory,source,review


def test_original_publish_blocked_after_new_duplicate(tmp_path,monkeypatch):
    monkeypatch.setattr(release,'OUTPUT',tmp_path)
    (tmp_path/'post_freeze_duplicate_issue_20261008.json').write_text('{}',encoding='utf8')
    with pytest.raises(ValueError,match='Original preview blocked'):release.publish()
    assert not (tmp_path/'release2000').exists()


def test_class_rereview_retains_actual_nonaccept(tmp_path):
    directory,source,_=fixture(tmp_path)
    result=rereview.read_reviews(directory,{'fire_0001':source},{'fire_0001':{'reviewer':'first'}},{})
    assert result['fire_0001']['decision']=='uncertain'
    assert result['fire_0001']['review_record_sha256']==sha(directory/'review_001_20261007.json')


@pytest.mark.parametrize('damage',['reviewer','label','panel','category','zoom','missing'])
def test_false_or_incomplete_full_review_refused(tmp_path,damage):
    directory,source,path=fixture(tmp_path)
    document=json.loads(path.read_text(encoding='utf8'));row=document['observations'][0]
    if damage=='reviewer':row['reviewer']='first'
    if damage=='label':row['label_sha256']='c'*64
    if damage=='panel':row['panel_sha256']='f'*64
    if damage=='category':row.update(decision='accept',visual_category='pure_smoke')
    if damage=='zoom':
        zoom=tmp_path/'original.jpg';zoom.write_bytes(b'original')
        row.update(zoom_path=str(zoom),zoom_sha256='d'*64)
    if damage=='missing':document['observations']=[]
    path.write_text(json.dumps(document),encoding='utf8')
    with pytest.raises(ValueError):
        rereview.read_reviews(directory,{'fire_0001':source},{'fire_0001':{'reviewer':'first'}},{})


def test_root_alias_does_not_create_independent_reviewer(tmp_path):
    directory,source,path=fixture(tmp_path)
    queue=directory/'queue_20261007.json'
    rows=json.loads(queue.read_text(encoding='utf8'))
    rows[0]['first_reviewer']='codex_root_reserve_primary_20261008'
    queue.write_text(json.dumps(rows),encoding='utf8')
    receipt=directory/'panel_001_20261007.json'
    values=json.loads(receipt.read_text(encoding='utf8'));values['queue_sha256']=sha(queue)
    receipt.write_text(json.dumps(values),encoding='utf8')
    values=json.loads(path.read_text(encoding='utf8'))
    values['observations'][0]['reviewer']='codex_root_20261008'
    path.write_text(json.dumps(values),encoding='utf8')
    with pytest.raises(ValueError,match='same reviewer'):
        rereview.read_reviews(directory,{'fire_0001':source},
            {'fire_0001':{'reviewer':'codex_root_reserve_primary_20261008'}},{})


def subset_fixture(tmp_path):
    directory,source,path=fixture(tmp_path)
    second=dict(source,review_id='fire_0002',file_name='b.jpg',component_id='second_component')
    queue=directory/'queue_20261007.json'
    values=json.loads(queue.read_text(encoding='utf8'))
    values.append(dict(second,shard=directory.name,first_reviewer='old_unused_placeholder'))
    queue.write_text(json.dumps(values),encoding='utf8')
    receipt=directory/'panel_001_20261007.json'
    values=json.loads(receipt.read_text(encoding='utf8'));values['queue_sha256']=sha(queue)
    receipt.write_text(json.dumps(values),encoding='utf8')
    return directory,{'fire_0001':source,'fire_0002':second},path


def test_contracted_subset_preserves_unused_old_rows_without_claiming_review(tmp_path):
    directory,rows,_=subset_fixture(tmp_path)
    first={'fire_0001':{'reviewer':'first'},'fire_0002':{'reviewer':'new_actual_first'}}
    result=rereview.read_reviews(directory,rows,first,{},active_members=['fire_0001'])
    assert set(result)=={'fire_0001'}
    with pytest.raises(ValueError,match='first reviewer substitution'):
        rereview.read_reviews(directory,rows,first,{})


def test_unused_old_row_cannot_be_admitted_as_an_actual_review(tmp_path):
    directory,rows,path=subset_fixture(tmp_path)
    values=json.loads(path.read_text(encoding='utf8'))
    other=dict(values['observations'][0],review_id='fire_0002')
    values['observations'].append(other)
    path.write_text(json.dumps(values),encoding='utf8')
    receipt=directory/'panel_001_20261007.json'
    values=json.loads(receipt.read_text(encoding='utf8'));values['rows'].append({'review_id':'fire_0002'})
    receipt.write_text(json.dumps(values),encoding='utf8')
    with pytest.raises(ValueError,match='Repeated or same reviewer'):
        rereview.read_reviews(directory,rows,{'fire_0001':{'reviewer':'first'}},{},active_members=['fire_0001'])
