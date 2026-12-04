"""Publish only image-bound accepted author-train representatives.

Known duplicate suspicions are closed by conservative component exclusion, not
by claiming all suspected pairs are confirmed duplicates. Source labels stay
unchanged, including smoke boxes in a fire-positive image.
"""
import argparse
import csv
import hashlib
import json
import platform
import shutil
import sys
import tarfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from importlib.metadata import version

from .review import EXPECTED, OUTPUT, SOURCE, boxes, read_csv, sha, write_json

SHARDS = ('fire_a', 'fire_b', 'smoke', 'background', 'fire_c', 'fire_d', 'smoke_b')
TARGETS = {'fire': 1000, 'pure_smoke': 500, 'background': 500}
TRAIN_ROOT = Path('F:/AI/火灾/数据集/D-Fire/train')


def digest_object(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def valid_source(row, check_files=True):
    for field, leaf in [('image_path', 'images'), ('label_path', 'labels')]:
        path = Path(row[field]).resolve()
        if path.parent != (TRAIN_ROOT / leaf).resolve():
            raise ValueError('Only author train leaf paths allowed')
    if row['quarantine_reasons'] or row['exif_orientation'] != '1':
        raise ValueError('Quarantined source')
    if check_files and (sha(row['image_path']) != row['sha256'] or sha(row['label_path']) != row['label_sha256']):
        raise ValueError('Original source changed')


def suspicion_names(case,by_name):
    names=case.get('file_names')
    if names is None and isinstance(case.get('images'),list):
        names=[r['file_name'] for r in case['images']]
        for image in case['images']:
            row=by_name.get(image['file_name'])
            if not row or image['image_sha256']!=row['sha256'] or image['component_id']!=row['component_id']:
                raise ValueError('Duplicate image evidence changed')
    if not names or any(n not in by_name for n in names):
        raise ValueError('Unknown or absent duplicate candidate names')
    if 'component_ids' in case and set(case['component_ids'])!={by_name[n]['component_id'] for n in names}:
        raise ValueError('Duplicate component evidence mismatch')
    return names


def collect():
    evidence = {}
    for path, digest in EXPECTED.items():
        if sha(SOURCE / path) != digest:
            raise ValueError('Audit input changed: ' + path)
        evidence[str(SOURCE / path)] = digest
    members = read_csv(SOURCE / 'attempt3/local_train_audit_members_20261007.csv')
    by_name = {r['file_name']: r for r in members}
    holds = {}
    for row in members:
        if row['quarantine_reasons']:
            holds.setdefault(row['component_id'], set()).add('preexisting_mechanical_hold')
    for row in read_csv(SOURCE / 'additional_component_holds_20261007.csv'):
        holds.setdefault(row['component_id'], set()).add('additional_environment_or_semantic_hold')
    official_manifest = Path(__file__).resolve().parents[2] / 'data/n3_20260820/official1100_grouped_folds.csv'
    if sha(official_manifest) != '30b9510b4b0f81cf6a1bcdbf41cdc71374090a78d6965c4cbc24c0c7e6b3a55d':
        raise ValueError('Official reference changed')
    official_names = {r['file_name'].casefold() for r in read_csv(official_manifest)}
    for row in members:
        if row['file_name'].casefold() in official_names:
            holds.setdefault(row['component_id'], set()).add('official_filename_collision')
    observations, queue_rows, manual = {}, {}, []
    protocol_path = OUTPUT / 'review_protocol_20261007.json'
    protocol = json.loads(protocol_path.read_text(encoding='utf8'))
    for path, expected in protocol['inputs'].items():
        source = Path(path) if Path(path).is_absolute() else SOURCE / path
        if sha(source) != expected:
            raise ValueError('Frozen protocol input changed')
    evidence[str(protocol_path)] = sha(protocol_path)
    extension_path = OUTPUT / 'review_extension_20261007.json'
    extension = json.loads(extension_path.read_text(encoding='utf8'))
    if extension['original_protocol_sha256'] != sha(protocol_path):
        raise ValueError('Extension protocol binding')
    expected_queues = {r['shard']:r['queue_sha256'] for r in extension['tranches']}
    evidence[str(extension_path)] = sha(extension_path)
    for shard in SHARDS:
        directory = OUTPUT / shard
        queue_path = directory / 'queue_20261007.json'
        if shard in expected_queues and sha(queue_path) != expected_queues[shard]:
            raise ValueError('Extension queue changed')
        evidence[str(queue_path)] = sha(queue_path)
        queue = json.loads(queue_path.read_text(encoding='utf8'))
        local = {r['review_id']:r for r in queue}
        for row in queue:
            original = by_name.get(row['file_name'])
            if not original or any(row[k] != original[k] for k in original):
                raise ValueError('Queue source mapping changed')
            expected_key = hashlib.sha256(('dfire-20261007\0' + row['component_id']).encode()).hexdigest()
            if row['selection_key'] != expected_key:
                raise ValueError('Fixed component selection key changed')
            if row['review_id'] in queue_rows:
                raise ValueError('Overlapping review tranches')
            queue_rows[row['review_id']] = row
        for review_path in sorted(directory.glob('review_*_20261007.json')):
            review = json.loads(review_path.read_text(encoding='utf8'))
            page = review['panel']
            receipt_path = directory / f'panel_{page:03d}_20261007.json'
            panel_path = directory / f'panel_{page:03d}_20261007.jpg'
            receipt = json.loads(receipt_path.read_text(encoding='utf8'))
            if sha(panel_path) != receipt['panel_sha256'] or receipt['queue_sha256'] != sha(queue_path):
                raise ValueError('Panel or queue changed')
            seen = review['observations']
            if len(seen) != len(receipt['rows']) or {o['review_id'] for o in seen} != {o['review_id'] for o in receipt['rows']}:
                raise ValueError('Incomplete visual page')
            evidence[str(review_path)] = sha(review_path)
            evidence[str(receipt_path)] = sha(receipt_path)
            evidence[str(panel_path)] = sha(panel_path)
            for obs in seen:
                row = local[obs['review_id']]
                if obs['review_id'] in observations or not obs.get('evidence') or not obs.get('reviewer'):
                    raise ValueError('Duplicate or unbound observation')
                if any(obs[k] != row[rk] for k,rk in [('file_name','file_name'), ('component_id','component_id'),
                     ('image_sha256','sha256'), ('label_sha256','label_sha256')]):
                    raise ValueError('Observation source mismatch')
                if obs['panel_sha256'] != receipt['panel_sha256']:
                    raise ValueError('Observation panel mismatch')
                if obs['decision'] not in ('accept', 'reject', 'uncertain'):
                    raise ValueError('Unknown semantic decision')
                if obs['decision'] == 'accept' and obs['visual_category'] != row['category']:
                    raise ValueError('Category remapping prohibited')
                if obs['decision'] != 'accept':
                    holds.setdefault(row['component_id'], set()).add('semantic_' + obs['decision'])
                observations[obs['review_id']] = obs
                obs['review_record_path'] = str(review_path)
                obs['review_record_sha256'] = sha(review_path)
        suspicion_path = directory / 'suspected_duplicates_20261007.jsonl'
        if suspicion_path.exists():
            evidence[str(suspicion_path)] = sha(suspicion_path)
            for line in suspicion_path.read_text(encoding='utf8').splitlines():
                case = json.loads(line)
                names = suspicion_names(case,by_name)
                components = sorted({by_name[n]['component_id'] for n in names})
                manual.append(dict(case, component_ids=components, action='conservative_component_exclusion',
                                   confirmation='suspected_not_proven_duplicate'))
                for component in components:
                    holds.setdefault(component, set()).add('visual_duplicate_suspicion_conservative_hold')
    near = OUTPUT / 'near'
    cases = json.loads((near / 'cases_20261007.json').read_text(encoding='utf8'))
    closures = [o for p in sorted(near.glob('closure_*_r2_20261007.json'))
                for o in json.loads(p.read_text(encoding='utf8'))['observations']]
    if len(closures) != len(cases) or {o['case_id'] for o in closures} != {o['case_id'] for o in cases}:
        raise ValueError('Cross-dataset duplicate closure incomplete')
    for p in near.glob('*.json'):
        evidence[str(p)] = sha(p)
    for obs in closures:
        if obs['action'] != 'retain_preexisting_component_hold' or obs['decision'] not in ('near', 'distinct', 'uncertain') or not obs['evidence']:
            raise ValueError('Preexisting holds cannot be lifted')
    environment = OUTPUT / 'environment_visual_closure_20261007.json'
    if json.loads(environment.read_text(encoding='utf8'))['status'] != 'CLOSED_WITH_HOLD':
        raise ValueError('Environment visual closure incomplete')
    evidence[str(environment)] = sha(environment)
    source_preservation=OUTPUT/'all_source_preservation_before_release_20261007.json'
    preservation=json.loads(source_preservation.read_text(encoding='utf8'))
    if preservation.get('pass') is not True or preservation.get('images')!=17221 or preservation.get('labels')!=17221:
        raise ValueError('Full original source preservation missing')
    if preservation['input_members_sha256']!=EXPECTED['attempt3/local_train_audit_members_20261007.csv']:
        raise ValueError('Original preservation input changed')
    evidence[str(source_preservation)] = sha(source_preservation)
    return queue_rows, observations, holds, manual, evidence


def select(queue_rows, observations, holds, targets=TARGETS):
    eligible = []
    for identity, obs in observations.items():
        row = queue_rows[identity]
        if obs['decision'] == 'accept' and row['component_id'] not in holds:
            valid_source(row, check_files=False)
            eligible.append(row)
    eligible.sort(key=lambda r: (r['selection_key'], r['component_id']))
    selected = []
    available = Counter(r['category'] for r in eligible)
    for category, count in targets.items():
        chosen = [r for r in eligible if r['category'] == category][:count]
        if len(chosen) != count:
            raise ValueError('Insufficient reviewed unheld category: ' + str(dict(available)))
        last_rank=max(r['category_rank'] for r in chosen)
        reviewed_ranks={queue_rows[k]['category_rank'] for k in observations if queue_rows[k]['category']==category}
        if not set(range(1,last_rank+1)).issubset(reviewed_ranks):
            raise ValueError('Earlier fixed-order representatives have not been reviewed')
        selected.extend(chosen)
    for key in ('file_name', 'component_id', 'sha256'):
        if len({r[key].casefold() for r in selected}) != len(selected):
            raise ValueError('Duplicate selected member: ' + key)
    return selected, dict(available)


def preview():
    queue, obs, holds, manual, evidence = collect()
    selected, available = select(queue, obs, holds)
    destination = OUTPUT / 'selection_preview_20261007.json'
    write_json(destination, {'status':'REVIEW_SAMPLE_PENDING_NOT_RELEASED', 'available':available,
                            'rows':selected, 'rows_identity_sha256':digest_object(selected),
                            'evidence':evidence, 'quarantine':{k:sorted(v) for k,v in holds.items()},
                            'manual_duplicate_closure':manual})
    print(json.dumps({'preview':str(destination),'available':available}))


def publish(revision=False):
    from .independent import verify as verify_independent
    from .schema import SCOPE, validate_document
    if revision:
        from scripts.dfire_visual_release_revision_20261008.rereview import verify_revision
        bundle=verify_revision()
        queue,observations,holds,manual,evidence=(bundle[k] for k in ('queue','observations','holds','manual','evidence'))
        selected,available,independent=(bundle[k] for k in ('selected','available','independent'))
        destination=OUTPUT/'revision1_20261008/release2000'
    else:
        if (OUTPUT/'post_freeze_duplicate_issue_20261008.json').exists():
            raise ValueError('Original preview blocked by post-freeze review findings; use a verified immutable revision')
        queue, observations, holds, manual, evidence = collect()
        selected, available = select(queue, observations, holds)
        preview_path = OUTPUT/'selection_preview_20261007.json'
        preview_document = json.loads(preview_path.read_text(encoding='utf8'))
        if digest_object(selected)!=preview_document['rows_identity_sha256'] or evidence!=preview_document['evidence']:
            raise ValueError('Primary reviews changed after selection: freeze a new attempt, do not overwrite')
        independent = verify_independent()
        destination = OUTPUT/'release2000'
    destination.mkdir(exist_ok=False)
    rows=[]
    for row in selected:
        valid_source(row)
        obs=observations[row['review_id']]
        original_boxes=boxes(row)
        fire_count=sum(box[0]==1 for box in original_boxes)
        smoke_count=sum(box[0]==0 for box in original_boxes)
        if fire_count!=int(row['n_fire_boxes']) or smoke_count!=int(row['n_smoke_boxes']):
            raise ValueError('Original box count differs from audit')
        category='smoke' if row['category']=='pure_smoke' else row['category']
        rows.append({'member_id':row['file_name'],'component_id':row['component_id'],
                     'original_component_id':row['component_id'],'namespace':'external2000',
                     'source':{'dataset':'d-fire','split':'author_train'},
                     'image_path':row['image_path'],'label_path':row['label_path'],
                     'relative_image_path':'images/'+row['file_name'],
                     'relative_label_path':'labels/'+Path(row['label_path']).name,
                     'image_sha256':row['sha256'],'label_sha256':row['label_sha256'],
                     'image_bytes':int(row['image_bytes']),'label_bytes':int(row['label_bytes']),
                     'width':int(row['width']),'height':int(row['height']),
                     'author_category':1 if category=='fire' else (0 if category=='smoke' else None),
                     'visual_category':category,'image_label':int(category=='fire'),
                     'fire_boxes':fire_count,'smoke_boxes':smoke_count,'original_boxes':original_boxes,
                     'positive_roi_classes':[1],'selection_key':row['selection_key'],
                     'review_id':row['review_id'],'reviewer':obs['reviewer'],'evidence':obs['evidence'],
                     'decision':'accept','uncertainty':None,'training_allowed':1,
                     'review_record_path':obs['review_record_path'],'review_record_sha256':obs['review_record_sha256'],
                     'panel_sha256':obs['panel_sha256'],'reviewed_at_utc':obs['reviewed_at_utc']})
    document={'schema_version':2,'scope':SCOPE,'dataset':'d-fire','immutable':True,
              'status':'RELEASED_FOR_CONTROLLED_EXTERNAL_TRAINING','counts':{'fire':1000,'smoke':500,'background':500},
              'roi_positive_classes':[1],'rows':rows,
              'dedup':{'closed':True,'unresolved':[],
                       'scope':'All known cross-reference cases and manual suspicions are resolved by exclusion; not exhaustive duplicate detection.',
                       'preexisting_components_not_readmitted':True,
                       'new_manual_suspicions':'Conservatively exclude all involved components, without claiming proven identity.'},
              'quarantine':[{'component_id':k,'reasons':sorted(v)} for k,v in sorted(holds.items())],
              'source_provenance':{'user_confirmed_author_original':True,'author_archive_bytes_verified':False,
                                   'author_test_read':False,'author_class_map':{'0':'smoke','1':'fire'}},
              'selection_rule':'First visually accepted, unheld canonical representatives in frozen component hash order',
              'compatibility':'Use independent v2 validator. Earlier external v1 incorrectly forbids smoke boxes in a fire image.',
              'created_at_utc':datetime.now(timezone.utc).isoformat()}
    validation=validate_document(document)
    allowlist=destination/'training_allowlist_20261007.json'
    write_json(allowlist,document)
    fields=['member_id','component_id','namespace','image_path','label_path','image_sha256','label_sha256',
            'image_label','author_category','visual_category','fire_boxes','smoke_boxes','reviewer',
            'evidence','review_id','review_record_sha256','panel_sha256','training_allowed']
    csv_path=destination/'training_allowlist_20261007.csv'
    with csv_path.open('x',encoding='utf-8-sig',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields,extrasaction='ignore')
        writer.writeheader();writer.writerows(rows)
    write_json(destination/'semantic_master_20261007.json',{'observations':list(observations.values())})
    write_json(destination/'duplicate_closure_20261007.json',{'manual_cases':manual,
               'conservative_hold_components':{k:sorted(v) for k,v in holds.items()},
               'cross_reference_closure_revision':'r2','confirmation_policy':'Suspected is not proven duplicate'})
    write_json(destination/'independent_review_acceptance_20261007.json',independent)
    write_json(destination/'evidence_manifest_20261007.json',{'primary':evidence,'independent':independent['evidence']})
    source_root=Path('F:/AI/fire_project/datasets/dfire_audit_20261007/sources')
    receipt_path=source_root/'author_source_receipt_20261007.json'
    if sha(receipt_path)!='030771d88bab1c436e7f49d6aec7cea2ca7f12fbf8b7379e5462a101e1d56451':
        raise ValueError('Author receipt changed')
    author=json.loads(receipt_path.read_text(encoding='utf8'))
    source_files=[receipt_path]
    for record in author['files']:
        path=source_root/record['path']
        if path.parent!=source_root or sha(path)!=record['sha256']:
            raise ValueError('Author metadata hash changed')
        source_files.append(path)
    sources=destination/'sources';sources.mkdir()
    for path in source_files:
        with (sources/path.name).open('xb') as target:target.write(path.read_bytes())
    environment={'python':sys.version,'platform':platform.platform(),'Pillow':version('Pillow'),
                 'review_method':'Codex actual visual panels and original-image zooms; same-model independent cross-review',
                 'no_gpu_or_cloud_connection':True}
    write_json(destination/'release_environment_20261007.json',environment)
    source_sha={str(p):sha(p) for p in Path(__file__).parent.glob('*.py')}
    if revision:
        revision_code=Path(__file__).parents[1]/'dfire_visual_release_revision_20261008'
        source_sha.update({str(p):sha(p) for p in revision_code.glob('*.py')})
    write_json(destination/'source_binding_20261007.json',{'source_sha256':source_sha})
    package=destination/'external2000_data_20261007.tar'
    with tarfile.open(package,'x') as archive:
        for row in rows:
            archive.add(row['image_path'],arcname=row['relative_image_path'],recursive=False)
            archive.add(row['label_path'],arcname=row['relative_label_path'],recursive=False)
        archive.add(allowlist,arcname=allowlist.name,recursive=False)
        for path in source_files:archive.add(sources/path.name,arcname='sources/'+path.name,recursive=False)
    expected={row['relative_image_path']:row['image_sha256'] for row in rows}
    expected.update({row['relative_label_path']:row['label_sha256'] for row in rows})
    with tarfile.open(package,'r') as archive:
        names=[m.name for m in archive.getmembers()]
        if len(names)!=len(set(names)):
            raise ValueError('Duplicate package members')
        for name,digest in expected.items():
            member=archive.getmember(name)
            if not member.isfile() or hashlib.sha256(archive.extractfile(member).read()).hexdigest()!=digest:
                raise ValueError('Package roundtrip mismatch')
    artifacts={p.relative_to(destination).as_posix():sha(p) for p in destination.iterdir() if p.is_file()}
    artifacts.update({(sources/p.name).relative_to(destination).as_posix():sha(sources/p.name) for p in source_files})
    write_json(destination/'release_receipt_20261007.json',{'pass':True,'status':'RELEASED',
               'validation':validation,'available_after_all_holds':available,
               'reviewed':len(observations),'primary_decisions':dict(Counter(o['decision'] for o in observations.values())),
               'selected_image_bytes':sum(r['image_bytes'] for r in rows),
               'selected_label_bytes':sum(r['label_bytes'] for r in rows),
               'package_bytes':package.stat().st_size,'package_sha256':sha(package),'artifacts':artifacts,
               'allowlist_sha256':sha(allowlist),'selection_identity_sha256':digest_object(selected),
               'known_manual_cases':len(manual),'all_original_files_retained':True,'training_started':False})
    print(json.dumps({'released':str(destination),'allowlist_sha256':sha(allowlist),'validation':validation}))


def verify(data_root=None,release_root=None):
    from .schema import validate_document
    destination=OUTPUT/'release2000' if release_root is None else Path(release_root)
    receipt=json.loads((destination/'release_receipt_20261007.json').read_text(encoding='utf8'))
    for name,digest in receipt['artifacts'].items():
        path=destination/name
        if not path.resolve().is_relative_to(destination.resolve()) or sha(path)!=digest:
            raise ValueError('Released artifact changed')
    allowlist=destination/'training_allowlist_20261007.json'
    if sha(allowlist)!=receipt['allowlist_sha256']:
        raise ValueError('Allowlist SHA changed')
    document=json.loads(allowlist.read_text(encoding='utf8'))
    report=validate_document(document)
    for row in document['rows']:
        image_path=Path(row['image_path']) if data_root is None else Path(data_root)/row['relative_image_path']
        label_path=Path(row['label_path']) if data_root is None else Path(data_root)/row['relative_label_path']
        if data_root is not None:
            for path,leaf in ((image_path,'images'),(label_path,'labels')):
                if path.resolve().parent!=(Path(data_root)/leaf).resolve():
                    raise ValueError('Runtime member escapes explicit data leaf')
        if sha(image_path)!=row['image_sha256'] or sha(label_path)!=row['label_sha256']:
            raise ValueError('Released original source changed')
        annotations=boxes({'label_path':str(label_path)})
        if [list(b) for b in annotations]!=row['original_boxes']:
            raise ValueError('Original annotations changed')
    print(json.dumps(dict(report,allowlist_sha256=receipt['allowlist_sha256'],original_sources_verified=True)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['preview','publish','verify'])
    parser.add_argument('--data-root')
    parser.add_argument('--release-root')
    parser.add_argument('--revision',action='store_true')
    args = parser.parse_args()
    if args.phase == 'preview':
        preview()
    elif args.phase=='publish':
        publish(args.revision)
    else:
        verify(args.data_root,args.release_root)


if __name__ == '__main__':
    main()
