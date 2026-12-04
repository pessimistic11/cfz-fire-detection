"""Independent CPU audit of C's staged assets; no GPU, network or C mutations."""
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath
import pickletools
import re
import zipfile

PROJECT = Path(__file__).resolve().parents[2]
C = Path('F:/AI/fire_project/runs/competition_day_20261014/C_delivery/attempt1_20261014')
SOURCE = Path('F:/AI/fire_project/dist/c1_combined_delivery_20261011/package_attempt3/c1_combined_20261011')
OUT = Path('F:/AI/fire_project/runs/competition_day_20261014/R_review/C_preparation_attempt1_20261014')


def read(p):
    return json.loads(Path(p).read_text(encoding='utf8'))


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(4*1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def main():
    checks = []
    def check(name, ok):
        checks.append({'name': name, 'pass': bool(ok)})
        if not ok: raise AssertionError(name)
    manifest = read(C/'C_delivery_manifest_20261014.json')
    check('88 inventory entries', len(manifest['entries']) == 88)
    for row in manifest['entries']:
        rel = PurePosixPath(row['rel'])
        check('safe inventory '+str(rel), not rel.is_absolute() and '..' not in rel.parts)
        p = C/rel
        check('inventory bytes '+str(rel), p.stat().st_size == row['bytes'] and sha(p) == row['sha256'])
    check('inventory excludes its own bytes', not any(r['rel'] == 'C_delivery_manifest_20261014.json' for r in manifest['entries']))
    source_manifest = read(SOURCE/'combined_manifest_20261011.json')
    check('frozen manifest', sha(SOURCE/'combined_manifest_20261011.json') == 'fc069fa73162cfc9bb85d63a2dbed92f05c51136f1b20acd4a48ddff8d1d9ddf')
    check('tar SHA', sha(SOURCE.parent/'c1_combined_20261011.tar') == '049e9ae6e758a649754f319d0055755433ddeed41c1a00f640491dc3fda53b6f')
    stage = C/'release/c1_combined_20261011'
    members = {k: v['sha256'] for k,v in source_manifest['members'].items()}
    members['combined_manifest_20261011.json'] = sha(SOURCE/'combined_manifest_20261011.json')
    actual = {p.relative_to(stage).as_posix() for p in stage.rglob('*') if p.is_file()}
    check('76 staged members exact', actual == set(members) and len(actual) == 76)
    for rel, expected in members.items():
        check('staged byte triple '+rel, sha(SOURCE/rel) == sha(stage/rel) == expected)
    check('fixed C1 threshold', source_manifest['config']['threshold'] == .013605316169559956)
    check('no media staged', not any(p.suffix.lower() in {'.jpg','.jpeg','.png','.webp','.pdf','.zip','.mp4'} for p in (C/'release').rglob('*') if p.is_file()))
    audit = read(C/'anonymity_audit_20261014.json')
    counts = dict(Counter(x['category'] for x in audit['findings']))
    check('anonymity exact classifications', counts == {'raw_ip_address': 11, 'cloud_host_autodl': 1, 'unix_root_dir': 1, 'drive_f_ai': 8})
    check('all raw IP hits are library version', all(x['value'] == '4.13.0.92' for x in audit['findings'] if x['category']=='raw_ip_address'))
    for row in audit['members_scanned']:
        p = C/'release'/row['rel']
        check('anonymity size '+row['rel'], p.stat().st_size == row['bytes'])
    # Inspect textual checkpoint metadata, never unpickle/torch.load or read tensor payloads.
    metadata = []
    person = re.compile(r'(?:C:[/\\]Users[/\\]|/home/|34756|seetacloud|password=|BEGIN.*PRIVATE KEY|大学|学院|姓名|导师)', re.I)
    for p in stage.rglob('*'):
        if p.suffix == '.pt':
            with zipfile.ZipFile(p) as z:
                data = [i for i in z.infolist() if i.filename.endswith('/data.pkl')]
                check('checkpoint metadata member '+str(p.relative_to(stage)), len(data)==1 and data[0].file_size < 8*1024*1024)
                strings = [arg for op,arg,pos in pickletools.genops(z.read(data[0])) if isinstance(arg,str)]
            matches = sum(bool(person.search(v)) for v in strings)
            check('checkpoint identity metadata '+str(p.relative_to(stage)), matches == 0)
            metadata.append({'member':p.relative_to(stage).as_posix(),'strings_checked':len(strings),'identity_hits':matches})
        elif p.suffix == '.safetensors':
            with p.open('rb') as f:
                size = int.from_bytes(f.read(8),'little')
                check('bounded safetensors header', 0 < size < 8*1024*1024)
                header = json.loads(f.read(size))
            text = json.dumps(header.get('__metadata__',{}),ensure_ascii=False)
            check('safetensors identity metadata '+str(p.relative_to(stage)), person.search(text) is None)
            metadata.append({'member':p.relative_to(stage).as_posix(),'metadata_keys':sorted(header.get('__metadata__',{})),'identity_hits':0})
    check('four weight metadata files', len(metadata)==4)
    selftest = read(OUT/'selftest/selftest_result_20261014.json')
    check('independent rerun of submitted selftest', selftest['pass'] is True and len(selftest['tests']) == 27)
    probe = read(OUT/'manifest_refresh_probe_20261014.json')
    check('manifest refresh defect reproduced', probe['self_included_after_refresh'] is True and probe['self_hash_matches'] is False)
    record = {'scope':'C_preparation_independent_review_20261014','decision':'PREPARATION_VERIFIED_RELEASE_CHANGES_REQUIRED',
              'asset_integrity_pass':True,'existing_76_file_model_stage_accepted':True,
              'generic_infrastructure_paths_accepted':True,'false_positive_version_hits':11,
              'generic_path_hits':10,'check_count':len(checks),'checks':checks,'weight_metadata':metadata,
              'c_manifest_sha256':sha(C/'C_delivery_manifest_20261014.json'),
              'source_report_sha256':sha(PROJECT/'docs/coordination/reports/metric_advancement/C阶段交付准备报告_20261014.md'),
              'audit_source_sha256':sha(__file__),
              'requires_changes':['manifest refresh/no-overwrite/failure preservation','offline/install/error claims',
                                  'D-Fire and SigLIP2 citations','private organizer-only sharing',
                                  'finding count and report link'],
              'blocks_A_or_D_work':False,'authorizes_B_gpu_or_formal_inference':False,
              'cloud_connected':False,'gpu_used':False,'C_assets_modified':False,'allow_external_publication':False}
    with (OUT/'C_preparation_review_20261014.json').open('x',encoding='utf8') as f:
        json.dump(record,f,ensure_ascii=False,indent=2)
    print(json.dumps({k:v for k,v in record.items() if k not in ('checks','weight_metadata')},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
