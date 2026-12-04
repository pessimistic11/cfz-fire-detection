import hashlib
from pathlib import Path

import pytest
from PIL import Image

from scripts.dfire_local_preparation_20261007 import prepare as m


def reference(name='a.jpg', kind='official', split=None):
    row = dict(file_name=name, sha256='a' * 64, phash64='0123456789abcdef')
    if split is not None:
        row['split'] = split
    return row


def test_required_references_cannot_be_empty_missing_duplicate_or_corrupt():
    with pytest.raises(ValueError):
        m.reference_rows([], 'official', 1100)
    with pytest.raises(ValueError):
        m.reference_rows([reference()], 'official', 1100)
    with pytest.raises(ValueError):
        m.reference_rows([reference(), reference('A.JPG')], 'official')
    bad = reference()
    bad['sha256'] = 'wrong'
    with pytest.raises(ValueError):
        m.reference_rows([bad], 'official')


@pytest.mark.parametrize('split', [None, '', 'test', 'valid', 'holdout'])
def test_only_explicit_existing_train_references_are_allowed(split):
    with pytest.raises(ValueError):
        m.reference_rows([reference(split=split)], 'dfs_prior_train')


def test_official_and_recorded_train_reference_roles_are_preserved():
    assert m.reference_rows([reference()], 'official')[0]['kind'] == 'official'
    assert m.reference_rows([reference(split='train')], 'indoor_v2_prior_train')[0]['kind'] == 'indoor_v2_prior_train'


def test_component_canonical_does_not_depend_on_review_order():
    rows = [dict(file_name='b.jpg', sha256='b' * 64, component_id='x'),
            dict(file_name='a.jpg', sha256='a' * 64, component_id='x')]
    assert m.canonical_members(rows) == m.canonical_members(rows[::-1]) == [rows[1]]


@pytest.mark.parametrize('label,category,expected_fire', [('', 'background', 0),
    ('0 .5 .5 .3 .3\n', 'pure_smoke', 0), ('1 .5 .5 .3 .3\n', 'fire', 1)])
def test_inspection_is_readonly_and_uses_fire_instead_of_any_box(tmp_path, label, category, expected_fire):
    image_path, label_path = tmp_path / 'a.png', tmp_path / 'a.txt'
    Image.new('RGB', (48, 32), (120, 30, 20)).save(image_path)
    label_path.write_text(label)
    before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in (image_path, label_path)}
    row, crops = m.inspect_pair((image_path, label_path))
    assert row['category'] == category and row['image_label'] == expected_fire
    assert row['training_allowed'] == 0 and len(crops) == 6
    assert row['quarantine_reasons'] == ''
    assert before == {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in before}


def test_invalid_geometry_is_quarantined_without_clipping_or_relabeling(tmp_path):
    image_path, label_path = tmp_path / 'a.png', tmp_path / 'a.txt'
    Image.new('RGB', (20, 20)).save(image_path)
    raw = '1 .9 .5 .8 .2\n'
    label_path.write_text(raw)
    row, _ = m.inspect_pair((image_path, label_path))
    assert row['category'] == 'invalid' and row['training_allowed'] == 0
    assert 'annotation_invalid' in row['quarantine_reasons']
    assert label_path.read_text() == raw


def test_nondecodable_training_image_is_recorded_but_never_allowed(tmp_path):
    image_path, label_path = tmp_path / 'a.jpg', tmp_path / 'a.txt'
    image_path.write_bytes(b'not an image')
    label_path.write_text('')
    row, crops = m.inspect_pair((image_path, label_path))
    assert row['phash64'] == '' and not crops
    assert row['training_allowed'] == 0 and 'decode_invalid' in row['quarantine_reasons']


def test_input_change_while_reading_stops_preparation(tmp_path, monkeypatch):
    image_path, label_path = tmp_path / 'a.png', tmp_path / 'a.txt'
    Image.new('RGB', (20, 20)).save(image_path)
    label_path.write_text('')
    old_parse = m.parse_labels
    def changing(path):
        result = old_parse(path)
        path.write_text('1 .5 .5 .2 .2\n')
        return result
    monkeypatch.setattr(m, 'parse_labels', changing)
    with pytest.raises(ValueError, match='changed while reading'):
        m.inspect_pair((image_path, label_path))
