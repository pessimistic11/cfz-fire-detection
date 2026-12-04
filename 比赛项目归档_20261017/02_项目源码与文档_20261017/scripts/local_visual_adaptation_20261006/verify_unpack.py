"""Verify archive SHA before extraction and every explicit member afterward."""
import argparse,json,tarfile
from pathlib import Path,PurePosixPath
from .data import sha

def unpack(archive,members,expected_sha,out):
    archive=Path(archive);out=Path(out)
    if sha(archive)!=expected_sha:raise ValueError('Archive SHA mismatch')
    manifest=json.loads(Path(members).read_text(encoding='utf-8'))['members'];expected={r['path']:r for r in manifest}
    if len(expected)!=len(manifest):raise ValueError('Duplicate manifest name')
    with tarfile.open(archive) as tar:
        files=tar.getmembers()
        if len(files)!=len(expected) or {m.name for m in files}!=set(expected):raise ValueError('Archive membership')
        for m in files:
            rel=PurePosixPath(m.name)
            if rel.is_absolute() or '..' in rel.parts or '\\' in m.name or ':' in m.name or not m.isfile():raise ValueError('Unsafe tar member')
            target=out/Path(*rel.parts)
            if target.exists():raise FileExistsError('Extraction target exists: '+str(target))
        out.mkdir(parents=True,exist_ok=True)
        for m in files:
            target=out/Path(*PurePosixPath(m.name).parts);target.parent.mkdir(parents=True,exist_ok=True)
            with tar.extractfile(m) as src,target.open('xb') as dst:
                while True:
                    data=src.read(1048576)
                    if not data:break
                    dst.write(data)
            r=expected[m.name]
            if target.stat().st_size!=r['size_bytes'] or sha(target)!=r['sha256']:raise ValueError('Extracted SHA mismatch '+m.name)
    return len(expected)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('archive','members','sha256','out'):p.add_argument('--'+k,required=True)
    a=p.parse_args();print('VERIFIED_EXTRACTED',unpack(a.archive,a.members,a.sha256,a.out))
