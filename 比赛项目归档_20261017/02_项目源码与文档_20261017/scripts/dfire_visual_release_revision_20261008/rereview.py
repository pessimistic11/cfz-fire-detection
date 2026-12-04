"""Keep the failed sample intact; require full class review and conservative holds."""
import argparse
import hashlib
import json
from pathlib import Path

from scripts.dfire_visual_release_20261007 import independent
from scripts.dfire_visual_release_20261007.release import collect, digest_object, select
from scripts.dfire_visual_release_20261007.review import OUTPUT, SOURCE, read_csv, sha, write_json

ROOT=OUTPUT/'revision1_20261008'


def load(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def read_reviews(directory, rows, observations, evidence, complete=True, active_members=None):
    queue_path=directory/'queue_20261007.json'
    queue={r['review_id']:r for r in load(queue_path)}
    if len(queue)!=len(rows) or set(queue)!=set(rows):
        raise ValueError('Re-review queue membership mismatch')
    active=set(queue) if active_members is None else set(active_members)
    if not active or not active.issubset(queue):
        raise ValueError('Invalid explicitly contracted review subset')
    for key,row in queue.items():
        required=dict(rows[key],shard=directory.name)
        if any(row.get(k)!=v for k,v in required.items()):
            raise ValueError('Re-review queue source substitution')
        if key in active and row['first_reviewer']!=observations[key]['reviewer']:
            raise ValueError('Re-review first reviewer substitution')
    evidence[str(queue_path)]=sha(queue_path)
    seen={}
    for path in sorted(directory.glob('review_*_20261007.json')):
        document=load(path)
        receipt_path=directory/f"panel_{document['panel']:03d}_20261007.json"
        panel_path=receipt_path.with_suffix('.jpg');receipt=load(receipt_path)
        if sha(panel_path)!=receipt['panel_sha256'] or receipt['queue_sha256']!=sha(queue_path):
            raise ValueError('Re-review panel or queue changed')
        if {r['review_id'] for r in receipt['rows']}!={r['review_id'] for r in document['observations']}:
            raise ValueError('Incomplete re-review panel')
        for obs in document['observations']:
            identity=obs['review_id'];row=queue[identity]
            same_actor=(obs['reviewer']==row['first_reviewer'] or
                        (obs['reviewer'].startswith('codex_root') and row['first_reviewer'].startswith('codex_root')))
            if identity not in active or identity in seen or same_actor:
                raise ValueError('Repeated or same reviewer in class re-review')
            if (obs['image_sha256']!=row['sha256'] or obs['label_sha256']!=row['label_sha256']
                    or obs['panel_sha256']!=receipt['panel_sha256']):
                raise ValueError('Re-review image, label, or panel mismatch')
            if obs['decision'] not in ('accept','reject','uncertain') or not obs['evidence'].strip():
                raise ValueError('Re-review decision or evidence invalid')
            if obs['decision']=='accept' and obs['visual_category']!=row['category']:
                raise ValueError('Re-review author category remapping')
            if obs.get('zoom_path') and sha(obs['zoom_path'])!=obs['zoom_sha256']:
                raise ValueError('Re-review original zoom changed')
            seen[identity]=dict(obs,review_record_path=str(path),review_record_sha256=sha(path))
        for p in (path,receipt_path,panel_path):evidence[str(p)]=sha(p)
    if complete and set(seen)!=active:
        raise ValueError('Full category re-review incomplete: '+directory.name)
    # Additional numbered ROI panels are evidence, never substitutes for observations.
    for p in directory.iterdir():
        if p.is_file() and p.suffix.lower() in ('.json','.jpg','.png'):
            evidence[str(p)]=sha(p)
    return seen


def apply_reserves(queue, observations, holds, full, evidence):
    """Optional fixed next tranches have a real primary and different second reviewer."""
    for path in sorted(OUTPUT.glob('reserve*protocol_20261008.json')):
        protocol=load(path)
        original_shard='smoke_b' if protocol['primary_role'].endswith('pure_smoke') else 'fire_d'
        if sha(OUTPUT/original_shard/'queue_20261007.json')!=protocol['original_queue_sha256']:
            raise ValueError('Reserve parent queue changed')
        primary=OUTPUT/protocol['primary_role'];secondary=OUTPUT/protocol['secondary_role']
        if sha(primary/'queue_20261007.json')!=protocol['primary_queue_sha256']:
            raise ValueError('Reserve primary queue changed')
        if protocol.get('canonical_queue_sha256'):
            canonical=SOURCE/'attempt3/canonical_visual_review_queue_20261007.csv'
            frozen=load(OUTPUT/'review_protocol_20261007.json')['inputs'][str(canonical)]
            if sha(canonical)!=frozen or protocol['canonical_queue_sha256']!=frozen:
                raise ValueError('Reserve canonical source changed')
            excluded={r['component_id'] for r in read_csv(SOURCE/'additional_component_holds_20261007.csv')}
            pool=[dict(r) for r in read_csv(canonical) if r['category']==protocol['category']
                  and not r['quarantine_reasons'] and r['component_id'] not in excluded
                  and r['exif_orientation']=='1']
            for r in pool:
                r['selection_key']=hashlib.sha256(('dfire-20261007\0'+r['component_id']).encode()).hexdigest()
            pool.sort(key=lambda r:(r['selection_key'],r['component_id']))
            start,end=protocol['fixed_rank_start'],protocol['fixed_rank_end']
            expected=[dict(r,category_rank=rank,review_id=f"{r['category']}_{rank:04d}",shard=original_shard)
                      for rank,r in enumerate(pool,1) if start<=rank<=end]
            if len(expected)!=end-start+1 or [r['review_id'] for r in expected]!=protocol['rows_identity']:
                raise ValueError('Reserve fixed canonical ranks changed')
            for row in expected:
                key=row['review_id']
                if key in queue and queue[key]!=row:
                    raise ValueError('Reserve canonical member differs from existing source')
                queue[key]=row
            evidence[str(canonical)]=frozen
        elif protocol.get('fixed_rank_start'):
            parent=load(OUTPUT/original_shard/'queue_20261007.json')
            expected=[r['review_id'] for r in parent
                      if protocol['fixed_rank_start']<=int(r['category_rank'])<=protocol['fixed_rank_end']]
            if expected!=protocol['rows_identity']:
                raise ValueError('Reserve parent fixed ranks changed')
        rows={key:queue[key] for key in protocol['rows_identity']}
        if any(key in observations for key in rows):
            raise ValueError('Reserve primary overlaps original review')
        dummy={key:{'reviewer':'UNREVIEWED'} for key in rows}
        first=read_reviews(primary,rows,dummy,evidence)
        contract_path=primary/'reserve_secondary_simplified_contract_20261008.json'
        simplified=contract_path.exists()
        if not simplified:contract_path=primary/'reserve_secondary_contract_20261008.json'
        contract=load(contract_path)
        for item,digest in contract['primary_evidence'].items():
            if sha(item)!=digest:raise ValueError('Reserve primary changed after secondary freeze')
        required=set(rows)
        if simplified:
            from .simplify import required_members
            required,extra_holds=required_members(rows,first,contract,evidence)
            for component in extra_holds:
                holds.setdefault(component,set()).add('simplified_known_scene_hold')
            previous=contract.get('prior_contract')
            if previous:
                if sha(previous['path'])!=previous['sha256']:raise ValueError('Original reserve contract changed')
                evidence[previous['path']]=previous['sha256']
        roles=contract.get('secondary_roles')
        if roles is None:
            roles=[{'role':protocol['secondary_role'],'members':list(rows),
                    'queue_sha256':contract['secondary_queue_sha256']}]
        covered=set();second={}
        for role in roles:
            active=set(role['members'])
            if not active or covered.intersection(active) or not active.issubset(rows):
                raise ValueError('Reserve secondary contracted coverage changed')
            directory=OUTPUT/role['role'];role_queue=load(directory/'queue_20261007.json')
            if sha(directory/'queue_20261007.json')!=role['queue_sha256']:
                raise ValueError('Reserve secondary queue changed')
            keys={r['review_id'] for r in role_queue}
            if not active.issubset(keys) or not keys.issubset(rows):
                raise ValueError('Reserve secondary source membership changed')
            second.update(read_reviews(directory,{k:rows[k] for k in keys},first,evidence,active_members=active))
            covered.update(active)
        if not required.issubset(covered) or (not simplified and covered!=set(rows)):
            raise ValueError('Reserve secondary coverage incomplete')
        for key,row in first.items():
            if row['decision']!='accept':
                holds.setdefault(queue[key]['component_id'],set()).add('reserve_primary_'+row['decision'])
            if key in second and second[key]['decision']!='accept':
                holds.setdefault(queue[key]['component_id'],set()).add('reserve_cross_'+second[key]['decision'])
        observations.update(first);full.update(second)
        evidence[str(path)]=sha(path);evidence[str(contract_path)]=sha(contract_path)


def adjudicate():
    queue,obs,base_holds,manual,evidence=collect()
    holds={k:set(v) for k,v in base_holds.items()}
    old=independent.verify(allow_sample_disagreement=True)
    evidence.update(old['evidence'])
    protocol_path=OUTPUT/'full_category_rereview_protocol_20261008.json';protocol=load(protocol_path)
    base_evidence=collect()[4]
    if protocol['primary_evidence']!=base_evidence:
        raise ValueError('Initial primary evidence changed after full-review freeze')
    eligible={k:r for k,r in queue.items() if k in obs and obs[k]['decision']=='accept'
              and r['component_id'] not in base_holds and r['category'] in ('fire','pure_smoke')}
    expected={key for role in protocol['roles'].values() for key in role['members']}
    if expected!=set(eligible) or sum(len(r['members']) for r in protocol['roles'].values())!=len(expected):
        raise ValueError('Full review omitted originally eligible class members')
    full={}
    evidence[str(protocol_path)]=sha(protocol_path)
    for role,contract in protocol['roles'].items():
        directory=OUTPUT/role
        if sha(directory/'queue_20261007.json')!=contract['queue_sha256']:
            raise ValueError('Full review queue changed')
        rows={k:eligible[k] for k in contract['members']}
        full.update(read_reviews(directory,rows,obs,evidence))
    for group in old['reviewed'].values():
        for row in group:
            if row['review_id'] in old['sample_disagreements']:
                holds.setdefault(queue[row['review_id']]['component_id'],set()).add('failed_initial_semantic_sample')
    for key,row in full.items():
        if row['decision']!='accept':
            holds.setdefault(queue[key]['component_id'],set()).add('full_cross_'+row['decision'])
    apply_reserves(queue,obs,holds,full,evidence)
    issue_path=OUTPUT/'post_freeze_duplicate_issue_20261008.json'
    duplicate_path=OUTPUT/'post_freeze_duplicate_resolution_20261008.json'
    issue=load(issue_path);duplicates=load(duplicate_path)
    if duplicates['initial_issue_sha256']!=sha(issue_path) or duplicates['status']!='CLOSED_BY_COMPONENT_EXCLUSION':
        raise ValueError('New duplicate finding not closed')
    members={r['file_name']:r for r in read_csv(SOURCE/'attempt3/local_train_audit_members_20261007.csv')}
    for case in duplicates['cases']:
        if not case['evidence'] or not case['observed_members']:
            raise ValueError('Duplicate closure missing observations')
        for item in case['observed_members']:
            source=members[item['file_name']]
            if any(item[k]!=source[v] for k,v in [('image_sha256','sha256'),('component_id','component_id')]):
                raise ValueError('New duplicate source binding changed')
            holds.setdefault(source['component_id'],set()).add('post_freeze_visual_duplicate_hold')
        manual.append(dict(case,action='conservative_component_exclusion'))
    evidence[str(issue_path)]=sha(issue_path);evidence[str(duplicate_path)]=sha(duplicate_path)
    for path,digest in duplicates['evidence_files'].items():
        if sha(path)!=digest:raise ValueError('New duplicate visual evidence changed')
        evidence[path]=digest
    selected,available=select(queue,obs,holds)
    samples={}
    previous={o['review_id']:o for values in old['reviewed'].values() for o in values
              if o['decision']=='accept'}
    needed={}
    for category in ('fire','pure_smoke','background'):
        chosen=[r for r in selected if r['category']==category]
        chosen.sort(key=lambda r:hashlib.sha256(('dfire-cross-review-20261007\0'+r['component_id']).encode()).hexdigest())
        samples[category]=chosen[:50]
        needed[category]=[r for r in samples[category] if r['review_id'] not in full and r['review_id'] not in previous]
    return {'queue':queue,'observations':obs,'holds':holds,'manual':manual,'evidence':evidence,
            'selected':selected,'available':available,'samples':samples,'needed':needed,
            'old':old,'full':full}


def prepare():
    bundle=adjudicate()
    ROOT.mkdir(exist_ok=False)
    roles={}
    for category,rows in bundle['needed'].items():
        if not rows:continue
        name='revision_sample_'+category;directory=OUTPUT/name;directory.mkdir(exist_ok=False)
        values=[dict(r,shard=name,first_reviewer=bundle['observations'][r['review_id']]['reviewer']) for r in rows]
        write_json(directory/'queue_20261007.json',values)
        roles[name]={'members':[r['review_id'] for r in rows],'queue_sha256':sha(directory/'queue_20261007.json')}
    write_json(ROOT/'revision_protocol_20261008.json',{'status':'REVISION_RECHECK_PENDING',
        'initial_preview_retained':True,'initial_sample_pass':bundle['old']['pass'],
        'initial_sample_disagreements':bundle['old']['sample_disagreements'],
        'selected_identity_sha256':digest_object(bundle['selected']),'first_and_full_evidence':bundle['evidence'],
        'sample_members':{c:[r['review_id'] for r in rows] for c,rows in bundle['samples'].items()},'supplemental_roles':roles})
    print(json.dumps({'revision':str(ROOT),'available':bundle['available'],
                      'supplemental':{c:len(v) for c,v in bundle['needed'].items()}}))


def verify_revision():
    bundle=adjudicate();protocol_path=ROOT/'revision_protocol_20261008.json';protocol=load(protocol_path)
    if (protocol['selected_identity_sha256']!=digest_object(bundle['selected'])
            or protocol['first_and_full_evidence']!=bundle['evidence']
            or protocol['sample_members']!={c:[r['review_id'] for r in rows] for c,rows in bundle['samples'].items()}):
        raise ValueError('Revision evidence or fixed sample changed')
    additional={}
    for role,contract in protocol['supplemental_roles'].items():
        directory=OUTPUT/role
        if sha(directory/'queue_20261007.json')!=contract['queue_sha256']:
            raise ValueError('Supplemental queue changed')
        rows={k:bundle['queue'][k] for k in contract['members']}
        additional.update(read_reviews(directory,rows,bundle['observations'],bundle['evidence']))
    previous={o['review_id']:o for rows in bundle['old']['reviewed'].values() for o in rows}
    for category,rows in bundle['samples'].items():
        for row in rows:
            key=row['review_id'];observation=bundle['full'].get(key) or additional.get(key) or previous.get(key)
            if not observation or observation['decision']!='accept' or observation['visual_category']!=category:
                raise ValueError('Revised sample disagreement: keep unpublished')
    bundle['evidence'][str(protocol_path)]=sha(protocol_path)
    bundle['independent']={'pass':True,'initial_sample_audit':bundle['old'],
        'full_category_rereview':{'pass':True,'observations':list(bundle['full'].values())},
        'revised_sample_counts':{c:len(v) for c,v in bundle['samples'].items()},
        'supplemental_observations':list(additional.values()),'evidence':dict(bundle['evidence'])}
    return bundle


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['prepare','verify']);args=parser.parse_args()
    if args.phase=='prepare':prepare()
    else:
        bundle=verify_revision();print(json.dumps({'pass':True,'available':bundle['available']}))
