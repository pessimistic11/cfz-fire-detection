import json,tarfile,io
import pytest
from scripts.local_visual_adaptation_20261006.verify_unpack import unpack
from scripts.local_visual_adaptation_20261006.data import sha

def test_archive_corruption_and_no_overwrite(tmp_path):
    p=tmp_path/'x';p.write_bytes(b'abc');arc=tmp_path/'a.tar'
    with tarfile.open(arc,'w') as f:f.add(p,arcname='data/x')
    manifest=tmp_path/'members.json';manifest.write_text(json.dumps({'members':[{'path':'data/x','size_bytes':3,'sha256':sha(p)}]}))
    target=tmp_path/'out';assert unpack(arc,manifest,sha(arc),target)==1
    with pytest.raises(FileExistsError):unpack(arc,manifest,sha(arc),target)
    with pytest.raises(ValueError):unpack(arc,manifest,'bad',tmp_path/'other')
def test_parent_traversal_rejected(tmp_path):
    arc=tmp_path/'bad.tar';member=tarfile.TarInfo('../escape');member.size=1
    with tarfile.open(arc,'w') as f:f.addfile(member,io.BytesIO(b'x'))
    manifest=tmp_path/'m.json';manifest.write_text(json.dumps({'members':[{'path':'../escape','size_bytes':1,'sha256':'unused'}]}))
    with pytest.raises(ValueError):unpack(arc,manifest,sha(arc),tmp_path/'out')
