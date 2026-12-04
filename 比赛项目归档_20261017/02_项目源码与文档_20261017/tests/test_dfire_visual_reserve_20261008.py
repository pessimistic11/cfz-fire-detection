import csv
import hashlib
import json

import pytest

from scripts.dfire_visual_release_revision_20261008 import reserve
from scripts.dfire_visual_release_20261007.review import sha


def setup_sources(tmp_path, monkeypatch):
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'attempt3').mkdir()
    output = tmp_path / 'review'
    output.mkdir()
    monkeypatch.setattr(reserve, 'SOURCE', source)
    monkeypatch.setattr(reserve, 'OUTPUT', output)
    fields = ['category', 'component_id', 'quarantine_reasons', 'exif_orientation', 'file_name']
    rows = [dict(zip(fields, ['fire', c, '', '1', c + '.jpg'])) for c in ['a', 'b', 'c', 'held']]
    rows += [dict(zip(fields, ['fire', 'broken', 'bad_geometry', '1', 'broken.jpg'])),
             dict(zip(fields, ['fire', 'rotated', '', '6', 'rotated.jpg']))]
    canonical = source / 'attempt3/canonical_visual_review_queue_20261007.csv'
    with canonical.open('w', newline='', encoding='utf8') as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)
    holds = source / 'additional_component_holds_20261007.csv'
    holds.write_text('component_id\nheld\n', encoding='utf8')
    (output / 'review_protocol_20261007.json').write_text(json.dumps({'inputs': {
        str(canonical): sha(canonical), holds.name: sha(holds)}}), encoding='utf8')
    (output / 'fire_d').mkdir()
    (output / 'fire_d/queue_20261007.json').write_text('[]', encoding='utf8')
    return source, output


def test_fixed_ranks_exclude_held_bad_geometry_and_orientation(tmp_path, monkeypatch):
    _, output = setup_sources(tmp_path, monkeypatch)
    reserve.prepare_primary('fire', 2, 3, 'reserve3_primary_fire', 'reserve3_cross_fire',
                            'reserve3_fire_protocol_20261008.json')
    rows = reserve.load(output / 'reserve3_primary_fire/queue_20261007.json')
    expected = sorted(['a', 'b', 'c'], key=lambda c: hashlib.sha256(('dfire-20261007\0' + c).encode()).hexdigest())[1:]
    assert [r['component_id'] for r in rows] == expected
    assert [r['review_id'] for r in rows] == ['fire_0002', 'fire_0003']
    with pytest.raises(FileExistsError):
        reserve.prepare_primary('fire', 2, 3, 'reserve3_primary_fire', 'reserve3_cross_fire',
                                'reserve3_fire_protocol_20261008.json')


def test_changed_canonical_or_out_of_pool_stops_before_creating_attempt(tmp_path, monkeypatch):
    source, output = setup_sources(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match='exhausted'):
        reserve.prepare_primary('fire', 1, 4, 'reserve3_primary_fire', 'reserve3_cross_fire',
                                'reserve3_fire_protocol_20261008.json')
    assert not (output / 'reserve3_primary_fire').exists()
    with (source / 'attempt3/canonical_visual_review_queue_20261007.csv').open('a', encoding='utf8') as handle:
        handle.write('changed')
    with pytest.raises(ValueError, match='source changed'):
        reserve.prepare_primary('fire', 1, 3, 'reserve3_primary_fire', 'reserve3_cross_fire',
                                'reserve3_fire_protocol_20261008.json')
    assert not (output / 'reserve3_primary_fire').exists()


def test_secondary_requires_complete_actual_primary_and_preserves_it(tmp_path, monkeypatch):
    monkeypatch.setattr(reserve, 'OUTPUT', tmp_path)
    first = tmp_path / 'reserve3_primary_fire'
    first.mkdir()
    source = {'review_id': 'fire_0001', 'shard': first.name, 'first_reviewer': 'UNREVIEWED',
              'sha256': 'a' * 64, 'label_sha256': 'b' * 64}
    queue = first / 'queue_20261007.json'
    queue.write_text(json.dumps([source]), encoding='utf8')
    with pytest.raises(ValueError, match='actually finish'):
        reserve.prepare_secondary(first.name, 'reserve3_cross_fire')
    obs = {'review_id': 'fire_0001', 'reviewer': 'actual_first_actor', 'decision': 'uncertain',
           'image_sha256': 'a' * 64, 'label_sha256': 'b' * 64}
    (first / 'review_001_20261007.json').write_text(json.dumps({'observations': [obs]}), encoding='utf8')
    before = sha(queue)
    reserve.prepare_secondary(first.name, 'reserve3_cross_fire')
    second = reserve.load(tmp_path / 'reserve3_cross_fire/queue_20261007.json')
    assert second[0]['first_reviewer'] == 'actual_first_actor'
    assert 'decision' not in second[0]
    assert sha(queue) == before
    contract = reserve.load(first / 'reserve_secondary_contract_20261008.json')
    assert contract['primary_evidence'][str(queue)] == before
    with pytest.raises(FileExistsError):
        reserve.prepare_secondary(first.name, 'reserve3_cross_fire')


def test_reserve_paths_cannot_escape_review_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(reserve, 'OUTPUT', tmp_path)
    with pytest.raises(ValueError, match='leaf names'):
        reserve.prepare_secondary('../private', 'reserve3_cross_fire')
