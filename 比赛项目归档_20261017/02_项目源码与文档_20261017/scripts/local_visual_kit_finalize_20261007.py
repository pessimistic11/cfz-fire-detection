"""Finalize code rev2; preserve data/vision archives and code rev1."""
from pathlib import Path
import json,tarfile
from scripts.local_visual_adaptation_20261006.data import sha,write
from scripts.local_visual_adaptation_20261006.verify_unpack import unpack
ROOT=Path(__file__).resolve().parents[1];OUT=Path('F:/AI/fire_project/dist/local_visual_adaptation_20261007')
def main():
    original=json.loads((OUT/'package_manifest_20261007.json').read_text(encoding='utf-8'))
    files=list((ROOT/'scripts/local_visual_adaptation_20261006').glob('*.py'))+list((ROOT/'configs/local_visual_adaptation_20261006').glob('*'))+list((ROOT/'docs/coordination').glob('官方框监督局部视觉微调协议*.md'))+list((ROOT/'tests').glob('test_local_visual*_20261007.py'))
    archive=OUT/'code_修订2_20261007.tar';members=[]
    with tarfile.open(archive,'x') as tar:
        for p in sorted(files):
            rel=p.relative_to(ROOT).as_posix();members.append({'path':rel,'size_bytes':p.stat().st_size,'sha256':sha(p)});tar.add(p,arcname=rel,recursive=False)
    memberpath=OUT/'code_members_修订2_20261007.json';write(memberpath,{'members':members})
    revision={'archive':archive.name,'sha256':sha(archive),'size_bytes':archive.stat().st_size,'members':len(members)}
    summary={'parts':{'code':revision,**{k:v for k,v in original['parts'].items() if k!='code'}},'formal_training_started':False,'new_formal_authorization_created':False,'stage':'ready for cloud engineering and prefix extraction; 30-fit cost requires measured verification'}
    verification=[]
    # Full roundtrip into a NEW explicit test directory, using the same safe unpacker.
    dest=Path('F:/AI/fire_project/audits/local_visual_upload_roundtrip_20261007')
    if dest.exists():raise FileExistsError('Preserve previous roundtrip')
    for k,r in summary['parts'].items():
        mp=memberpath if k=='code' else OUT/f'{k}_members_20261007.json'
        n=unpack(OUT/r['archive'],mp,r['sha256'],dest);verification.append({'part':k,'members':n,'pass':True})
    write(OUT/'package_manifest_修订2_20261007.json',summary);write(OUT/'roundtrip_verification_20261007.json',{'pass':True,'parts':verification,'root':str(dest)})
    print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':main()
