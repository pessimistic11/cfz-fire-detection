"""Freeze independent audit queues after primary selection is complete."""
import hashlib
import json
from collections import Counter

from .release import SHARDS, collect, digest_object, select
from .review import OUTPUT, sha, write_json


def create_excluded_queue(shard,queue,observations):
    members=[queue[k] for k,o in observations.items() if o['decision']!='accept' and queue[k]['shard']==shard]
    members.sort(key=lambda r:r['category_rank'])
    name=f'independent_excluded_{shard}'
    directory=OUTPUT/name
    values=[dict(r,first_reviewer=observations[r['review_id']]['reviewer'],shard=name) for r in members]
    path=directory/'queue_20261007.json'
    if directory.exists():
        if not path.is_file() or json.loads(path.read_text(encoding='utf8'))!=values:
            raise ValueError('Existing independent excluded queue changed')
    else:
        directory.mkdir(exist_ok=False)
        write_json(path,values)
    return [r['review_id'] for r in members]


def prepare_completed_exclusions(shard):
    queue,observations,_,_,_=collect()
    expected={k for k,r in queue.items() if r['shard']==shard}
    if not expected.issubset(observations):
        raise ValueError('Primary shard is not complete')
    return create_excluded_queue(shard,queue,observations)


def prepare():
    preview_path = OUTPUT / 'selection_preview_20261007.json'
    preview = json.loads(preview_path.read_text(encoding='utf8'))
    queue, observations, holds, manual, evidence = collect()
    rows, available = select(queue, observations, holds)
    if digest_object(rows) != preview['rows_identity_sha256'] or evidence != preview['evidence']:
        raise ValueError('Primary evidence changed after preview')
    samples = {}
    exclusions = {}
    for category in ('fire', 'pure_smoke', 'background'):
        chosen = [r for r in rows if r['category']==category]
        chosen.sort(key=lambda r: hashlib.sha256(('dfire-cross-review-20261007\0'+r['component_id']).encode()).hexdigest())
        samples[category] = chosen[:50]
        for kind, members in [('sample', samples[category])]:
            name = f'independent_{kind}_{category}'
            directory = OUTPUT / name
            directory.mkdir(exist_ok=False)
            values = [dict(r, first_reviewer=observations[r['review_id']]['reviewer'], shard=name) for r in members]
            write_json(directory / 'queue_20261007.json', values)
    for shard in SHARDS:
        exclusions[shard]=create_excluded_queue(shard,queue,observations)
    write_json(OUTPUT/'independent_protocol_20261007.json',
               {'preview_sha256':sha(preview_path), 'selected_identity_sha256':digest_object(rows),
                'sample_rule':'lowest SHA256 of fixed recheck salt and component ID, 50 per class',
                'sample_members':{c:[r['review_id'] for r in v] for c,v in samples.items()},
                'excluded_members':exclusions,
                'first_evidence':evidence})
    print(json.dumps({'sample_counts':{c:len(v) for c,v in samples.items()},
                      'excluded_counts':{s:len(v) for s,v in exclusions.items()}}))


def verify(allow_sample_disagreement=False):
    protocol_path = OUTPUT / 'independent_protocol_20261007.json'
    protocol = json.loads(protocol_path.read_text(encoding='utf8'))
    preview = OUTPUT / 'selection_preview_20261007.json'
    if sha(preview) != protocol['preview_sha256']:
        raise ValueError('Independent preview changed')
    preview_document = json.loads(preview.read_text(encoding='utf8'))
    primary_queue, primary_observations, _, _, primary_evidence = collect()
    if (protocol['selected_identity_sha256'] != preview_document['rows_identity_sha256']
            or protocol['first_evidence'] != primary_evidence
            or primary_evidence != preview_document['evidence']):
        raise ValueError('Independent primary evidence changed')
    reviewed, evidence = {}, {str(protocol_path):sha(protocol_path)}
    disagreements = []
    tasks=[('sample',c,ids) for c,ids in protocol['sample_members'].items()]
    tasks.extend(('excluded',s,ids) for s,ids in protocol['excluded_members'].items())
    for kind,category,identities in tasks:
            directory = OUTPUT / f'independent_{kind}_{category}'
            queue_path = directory / 'queue_20261007.json'
            queue = {r['review_id']:r for r in json.loads(queue_path.read_text(encoding='utf8'))}
            expected = set(identities)
            if set(queue) != expected:
                raise ValueError('Independent queue identity')
            for identity, row in queue.items():
                original = primary_queue[identity]
                required = dict(original, shard=directory.name)
                if any(row.get(k) != v for k,v in required.items()):
                    raise ValueError('Independent queue differs from frozen primary member')
                if row.get('first_reviewer') != primary_observations[identity]['reviewer']:
                    raise ValueError('Independent first reviewer changed')
            seen = {}
            evidence[str(queue_path)] = sha(queue_path)
            for p in sorted(directory.glob('review_*_20261007.json')):
                document = json.loads(p.read_text(encoding='utf8'))
                receipt_path = directory/f"panel_{document['panel']:03d}_20261007.json"
                panel_path = receipt_path.with_suffix('.jpg')
                receipt = json.loads(receipt_path.read_text(encoding='utf8'))
                if sha(panel_path)!=receipt['panel_sha256'] or sha(queue_path)!=receipt['queue_sha256']:
                    raise ValueError('Independent panel changed')
                if {o['review_id'] for o in document['observations']}!={o['review_id'] for o in receipt['rows']}:
                    raise ValueError('Incomplete independent page')
                for obs in document['observations']:
                    identity = obs['review_id']
                    row = queue[identity]
                    if identity in seen or obs['reviewer']==row['first_reviewer']:
                        raise ValueError('Repeated or non-independent reviewer')
                    if obs['panel_sha256'] != receipt['panel_sha256']:
                        raise ValueError('Independent observation panel changed')
                    if obs['decision'] not in ('accept','reject','uncertain'):
                        raise ValueError('Unknown independent decision')
                    if obs['image_sha256'] != row['sha256'] or obs['label_sha256'] != row['label_sha256']:
                        raise ValueError('Independent source mismatch')
                    if kind=='sample' and (obs['decision']!='accept' or obs['visual_category']!=category):
                        disagreements.append(identity)
                        if not allow_sample_disagreement:
                            raise ValueError('Sample disagreement: stop publication and review category')
                    if not obs['evidence'].strip():
                        raise ValueError('Independent evidence missing')
                    seen[identity]=obs
                for path in (p,receipt_path,panel_path): evidence[str(path)]=sha(path)
            if set(seen)!=expected:
                raise ValueError('Independent review incomplete: '+str(directory))
            reviewed[f'{kind}_{category}']=list(seen.values())
    return {'pass':not disagreements, 'sample_disagreements':disagreements,
            'protocol_sha256':sha(protocol_path),'reviewed':reviewed,'evidence':evidence}


if __name__=='__main__':
    prepare()
