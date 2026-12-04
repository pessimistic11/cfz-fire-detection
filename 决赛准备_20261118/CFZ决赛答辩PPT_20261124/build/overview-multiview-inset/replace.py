from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json
import os
import shutil
import sys

work = Path(__file__).resolve().parent
sys.path.insert(0, str(work.parent/'stage-visual-first'))
from package_layout import P,A,R,E,pages,xml,rels,target,content,name

output = work.parent.parent/'output'
decks = [
    output/'CFZ监控火情识别_决赛答辩主线稿_20261125.pptx',
    output/'预览分册_20261126/CFZ答辩预览_上篇_01-06.pptx',
]
picture_part='ppt/media/cfz-multiview-same-frame-20261127.jpeg'
alt_texts=['整张监控示意图','宽高各 60% 的右下局部','宽高各 30% 的右下局部']

def emit(root):
    return E.tostring(root,encoding='UTF-8',xml_declaration=True,standalone=True)

def by_id(el,i):
    return next(child for child in el.find('.//'+P+'spTree')
        if child.find('.//'+P+'cNvPr') is not None and child.find('.//'+P+'cNvPr').get('id')==str(i))

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def read_donor():
    with ZipFile(work/'overview-inset.pptx') as donor:
        page=pages(donor)[0]
        tree=xml(donor,page).find('.//'+P+'spTree')
        parts={rel.get('Id'):target(page,rel) for rel in xml(donor,rels(page))}
        pictures=tree.findall(P+'pic')
        assert len(pictures)==3
        payloads=[donor.read(parts[pic.find('.//'+A+'blip').get(R+'embed')]) for pic in pictures]
        assert all(p==payloads[0] for p in payloads)
        assert payloads[0].startswith(bytes.fromhex('FFD8'))
        crops=[pic.find('.//'+A+'srcRect') for pic in pictures]
        assert crops[0] is None
        assert [int(c.get('l')) for c in crops[1:]]==[40000,70000]
        assert all(abs(int(c.get('t'))-t)<100 for c,t in zip(crops[1:],[40000,70000]))
        return [q for q in tree if q.tag in (P+'pic',P+'sp')],payloads[0]

def expected(before,donor_shapes):
    cover,overview=pages(before)[:2]
    cover_xml=xml(before,cover)
    label=by_id(cover_xml,25)
    backplate=by_id(cover_xml,24)
    assert name(label)=='封面更新 · 火情区域示意' and content(label)=='火情示意'
    assert name(backplate)=='封面更新 · 示意标签底'
    label.getparent().remove(label)
    backplate.getparent().remove(backplate)
    overview_xml=xml(before,overview)
    assert content(by_id(overview_xml,5))=='单帧火情告警流程'
    old=by_id(overview_xml,14)
    assert old.tag==P+'pic'
    rid=old.find('.//'+A+'blip').get(R+'embed')
    links=xml(before,rels(overview))
    link=next(q for q in links if q.get('Id')==rid)
    assert link.get('Type').endswith('/image')
    link.set('Target','/'+picture_part)
    tree=old.getparent()
    insert_at=tree.index(old)
    next_id=max(int(q.get('id')) for q in tree.iter(P+'cNvPr'))+1
    tree.remove(old)
    picture_index=0
    for source in donor_shapes:
        ob=deepcopy(source)
        prop=ob.find('.//'+P+'cNvPr')
        if ob.tag==P+'pic':
            if picture_index==0:
                prop.set('id','14')
            else:
                prop.set('id',str(next_id))
                next_id+=1
            prop.set('descr',alt_texts[picture_index])
            prop.set('name',alt_texts[picture_index])
            ob.find('.//'+A+'blip').set(R+'embed',rid)
            picture_index+=1
        else:
            prop.set('id',str(next_id))
            next_id+=1
        tree.insert(insert_at,ob)
        insert_at+=1
    assert picture_index==3
    return {cover:emit(cover_xml),overview:emit(overview_xml),rels(overview):emit(links)}

def make_candidate(source,destination,donor,image):
    with ZipFile(source) as old:
        assert picture_part not in old.namelist()
        types=xml(old,'[Content_Types].xml')
        assert any(q.get('Extension')=='jpeg' and q.get('ContentType')=='image/jpeg' for q in types)
        changes=expected(old,donor)
        with ZipFile(destination,'w',compression=ZIP_DEFLATED,compresslevel=7) as out:
            for entry in old.infolist():
                out.writestr(entry,changes[entry.filename] if entry.filename in changes else old.read(entry))
            out.writestr(picture_part,image)

def check(before,after,donor,image):
    with ZipFile(before) as a, ZipFile(after) as b:
        replacements=expected(a,donor)
        assert b.testzip() is None
        assert set(b.namelist()) == set(a.namelist())|{picture_part}
        for part in a.namelist():
            assert b.read(part) == (replacements[part] if part in replacements else a.read(part)), part
        assert b.read(picture_part)==image

donor,image=read_donor()
if sys.argv[1:] == ['publish']:
    hashes=json.loads((work/'hashes.json').read_text(encoding='utf-8'))
    candidates=[work/'validated'/p.name for p in decks]
    for deck,approved in zip(decks,candidates):
        assert digest(deck)==hashes[deck.name]
        check(deck,approved,donor,image)
    with ZipFile(candidates[0]) as master, ZipFile(candidates[1]) as preview:
        for a,b in zip(pages(master)[:6],pages(preview)):
            assert master.read(a)==preview.read(b)
    backup=work/'previous'
    backup.mkdir(exist_ok=False)
    for deck in decks:
        shutil.copy2(deck,backup/deck.name)
    changed=[]
    try:
        for deck,approved in zip(decks,candidates):
            pending=deck.with_name(deck.name+'.checked-tmp')
            shutil.copy2(approved,pending)
            os.replace(pending,deck)
            changed.append(deck)
            assert digest(deck)==digest(approved)
    except Exception:
        for deck in changed:
            shutil.copy2(backup/deck.name,deck)
        raise
    print('Published 2 verified decks')
else:
    hashes={}
    for index,deck in enumerate(decks,1):
        hashes[deck.name]=digest(deck)
        make_candidate(deck,work/f'candidate-{index}.pptx',donor,image)
        assert digest(deck)==hashes[deck.name]
    (work/'hashes.json').write_text(json.dumps(hashes,ensure_ascii=False),encoding='utf-8')
