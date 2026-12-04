from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import json
import os
import shutil
import sys

work=Path(__file__).resolve().parent
sys.path.insert(0,str(work.parent/'stage-visual-first'))
from package_layout import B,P,A,E,pages,xml,content

output=B/'output'
decks=[
    output/'CFZ监控火情识别_决赛答辩主线稿_20261125.pptx',
    output/'预览分册_20261126/CFZ答辩预览_上篇_01-06.pptx',
]
module_box_ids={6,10,11,13,15,20,21,23,25,30,31,33,35,40,41,43,45}
old_flow_ids=set(range(49,78))

def prop(element):
    return element.find('.//'+P+'cNvPr')

def digest(file):
    return sha256(file.read_bytes()).hexdigest()

def set_pos(el,x,y):
    offset=el.find('.//'+A+'xfrm/'+A+'off')
    offset.set('x',str(round(x*9525)))
    offset.set('y',str(round(y*9525)))

with ZipFile(work/'additions.pptx') as patch:
    additions=xml(patch,pages(patch)[0]).find('.//'+P+'spTree')

def changed_slide(archive):
    part=pages(archive)[1]
    page=xml(archive,part)
    tree=page.find('.//'+P+'spTree')
    by_id={int(prop(q).get('id')):q for q in tree if prop(q) is not None}
    assert content(by_id[5])=='单帧火情告警流程'
    assert [content(by_id[i]) for i in [12,22,32,42]]==['多视图初判','高光复判','光源复判','火焰框复核']
    for i in module_box_ids|old_flow_ids:
        tree.remove(by_id[i])
    colors={12:'112F3D',22:'176570',32:'112F3D',42:'176570'}
    for i,tone in colors.items():
        shades=by_id[i].findall('.//'+A+'rPr/'+A+'solidFill/'+A+'srgbClr')
        assert shades
        for shade in shades:
            shade.set('val',tone)
    set_pos(by_id[7],79,152)
    set_pos(by_id[8],172,152)
    next_id=max(by_id)+1
    for item in additions:
        if item.tag!=P+'sp':
            continue
        copied=deepcopy(item)
        prop(copied).set('id',str(next_id))
        next_id+=1
        tree.append(copied)
    return part,E.tostring(page,encoding='UTF-8',xml_declaration=True,standalone=True)

def stage():
    hashes={}
    for i,source in enumerate(decks,1):
        hashes[source.name]=digest(source)
        with ZipFile(source) as old, ZipFile(work/f'candidate-{i}.pptx','w') as out:
            part,data=changed_slide(old)
            for item in old.infolist():
                out.writestr(item,data if item.filename==part else old.read(item.filename))
        assert digest(source)==hashes[source.name]
    (work/'source-sha.json').write_text(json.dumps(hashes,ensure_ascii=False),encoding='utf-8')

def publish():
    known=json.loads((work/'source-sha.json').read_text(encoding='utf-8'))
    final=[work/'validated'/f.name for f in decks]
    for before,after in zip(decks,final):
        assert known[before.name]==digest(before)
        with ZipFile(before) as old, ZipFile(after) as new:
            part,data=changed_slide(old)
            assert new.testzip() is None
            assert old.namelist()==new.namelist()
            assert all(new.read(x)==(data if x==part else old.read(x)) for x in old.namelist())
    with ZipFile(final[0]) as master, ZipFile(final[1]) as preview:
        assert all(master.read(a)==preview.read(b) for a,b in zip(pages(master)[:6],pages(preview)))
    backup=work/'previous'
    backup.mkdir(exist_ok=False)
    for f in decks:
        shutil.copy2(f,backup/f.name)
    updated=[]
    try:
        for original,new in zip(decks,final):
            pending=original.with_name(original.name+'.checked-tmp')
            shutil.copy2(new,pending)
            os.replace(pending,original)
            updated.append(original)
            assert digest(original)==digest(new)
    except Exception:
        for f in updated:
            shutil.copy2(backup/f.name,f)
        raise
    print('Validated and updated 2 decks')

if sys.argv[1:]==['publish']:
    publish()
else:
    stage()
