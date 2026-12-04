"""Mutation tests for the post-hoc dependency supplement; no real run writes."""
import pytest
from scripts.project_closeout_20261006.closeout import record, validate_dependencies

SCOPE='post-hoc archival supplement; does not replace original decision seals'

def fixture(root):
    paths=['tasks/YN_D24_seed20260721/train/weights/last.pt',
           'tasks/YN_D24_seed20260721/train_manifest.json',
           'tasks/YN_D24_seed20260721/scores/inner_o4_i2.csv',
           'tasks/scores/YN_inner_o4_i2.csv','selection/outer4/decision.json']
    files=[]
    for rel in paths:
        p=root/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b'original')
        r=record(p);r['path']=rel;files.append(r)
    return {'binding_scope':SCOPE,'files':files}

def test_valid_archive_is_accepted(tmp_path):
    manifest=fixture(tmp_path)
    assert validate_dependencies(tmp_path,manifest)==[]

@pytest.mark.parametrize('index',[0,1,2,3,4])
def test_same_size_mutation_of_dependency_is_rejected(tmp_path,index):
    manifest=fixture(tmp_path)
    p=tmp_path/manifest['files'][index]['path'];p.write_bytes(b'mutation')
    assert manifest['files'][index]['path'] in validate_dependencies(tmp_path,manifest)

def test_missing_inner_score_is_rejected(tmp_path):
    manifest=fixture(tmp_path);p=tmp_path/manifest['files'][2]['path'];p.unlink()
    assert manifest['files'][2]['path'] in validate_dependencies(tmp_path,manifest)

@pytest.mark.parametrize('rel',['../outside.csv','private/secret.json','blind/image.jpg'])
def test_unsafe_members_are_rejected_before_reading(tmp_path,rel):
    assert validate_dependencies(tmp_path,{'binding_scope':SCOPE,'files':[{'path':rel}]})==['unsafe member']

def test_relabeling_supplement_as_original_freeze_is_rejected(tmp_path):
    manifest=fixture(tmp_path);manifest['binding_scope']='original pre-results decision'
    assert 'invalid scope' in validate_dependencies(tmp_path,manifest)
