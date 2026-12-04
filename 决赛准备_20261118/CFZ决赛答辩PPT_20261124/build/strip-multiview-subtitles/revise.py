from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import json
import os
import shutil
import sys

work = Path(__file__).resolve().parent
root = work.parent.parent
sys.path.insert(0, str(work.parent / 'stage-visual-first'))
from package_layout import P, E, pages, xml, content, name

output = root / 'output'
originals = [
    output / 'CFZ监控火情识别_决赛答辩主线稿_20261125.pptx',
    output / '预览分册_20261126/CFZ答辩预览_上篇_01-06.pptx',
    output / '预览分册_20261126/CFZ答辩预览_下篇_07-11.pptx',
]
subtitle_pages = {
    5: ('同一张小火图，21 视图补回了漏报', '预赛实测 · 人工复核为小火'),
    6: ('局部视图突出小火，也会放大干扰', '1,200 张历史样本 · 初判阈值 0.55'),
}
old_flow_ids = list(range(55,62)) + list(range(72,79))

def shape_by_id(root, shape_id):
    match = root.xpath('.//p:sp[p:nvSpPr/p:cNvPr[@id=$id]]',
        namespaces={'p': P[1:-1]}, id=str(shape_id))
    assert len(match) == 1, shape_id
    return match[0]

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def edits(number, before, flow):
    slide_paths = pages(before)
    altered = {}
    if number in (1,2):
        for i, (title, subtitle) in subtitle_pages.items():
            slide = slide_paths[i-1]
            document = xml(before, slide)
            assert content(shape_by_id(document, 5)) == title
            item = shape_by_id(document, 6)
            assert name(item) == '副标题' and content(item) == subtitle
            item.getparent().remove(item)
            altered[slide] = document
    if number in (1,3):
        slide = slide_paths[7 if number==1 else 1]
        document = xml(before, slide)
        assert content(shape_by_id(document, 5)) == '光源撤回后，用火焰框复核'
        assert name(shape_by_id(document, 44)) == '场景局部过渡·文字'
        assert content(shape_by_id(document, 61)) == '误恢复路灯告警'
        assert content(shape_by_id(document, 78)) == '恢复小火告警'
        tree = document.find('.//'+P+'spTree')
        next_id = max(int(p.get('id')) for p in tree.iter(P+'cNvPr'))+1
        for oid in old_flow_ids:
            tree.remove(shape_by_id(document, oid))
        new_tree = flow.find('.//'+P+'spTree')
        for item in new_tree:
            if item.tag != P+'sp':
                continue
            node = deepcopy(item)
            node.find(P+'nvSpPr/'+P+'cNvPr').set('id', str(next_id))
            tree.append(node)
            next_id += 1
        altered[slide] = document
    return altered

def patch(number, source, flow):
    before_hash = digest(source)
    candidate = work / f'subtitles-{number}.pptx'
    with ZipFile(source) as before:
        parts = {part:E.tostring(doc,encoding='UTF-8',xml_declaration=True,standalone=True)
                 for part,doc in edits(number,before,flow).items()}
        with ZipFile(candidate, 'w') as after:
            for part in before.infolist():
                after.writestr(part, parts[part.filename] if part.filename in parts else before.read(part))
    assert digest(source) == before_hash
    return before_hash

def validate(number, source, revised, flow):
    with ZipFile(source) as before, ZipFile(revised) as after:
        assert before.namelist() == after.namelist()
        assert after.testzip() is None
        expected = edits(number,before,flow)
        for part in before.namelist():
            if part in expected:
                assert E.tostring(expected[part]) == E.tostring(xml(after, part)), part
            else:
                assert before.read(part) == after.read(part), part

def publish(flow):
    hashes = json.loads((work/'source-hashes.json').read_text(encoding='utf-8'))
    revised = [work / 'validated' / p.name for p in originals]
    for number, (p,q) in enumerate(zip(originals,revised),1):
        assert digest(p) == hashes[p.name], p
        validate(number,p,q,flow)
    with ZipFile(revised[0]) as master, ZipFile(revised[1]) as upper, ZipFile(revised[2]) as lower:
        for preview,offset in [(upper,0),(lower,6)]:
            for index,part in enumerate(pages(preview)):
                assert preview.read(part)==master.read(pages(master)[index+offset])
    backup = work / 'previous'
    backup.mkdir(exist_ok=False)
    for source in originals:
        shutil.copy2(source, backup/source.name)
    applied = []
    try:
        for source, new in zip(originals,revised):
            pending = source.with_name(source.name+'.checked-tmp')
            shutil.copy2(new,pending)
            os.replace(pending,source)
            applied.append(source)
            assert digest(new) == digest(source)
    except Exception:
        for source in applied:
            shutil.copy2(backup/source.name,source)
        raise
    print('Published 3 verified decks')

with ZipFile(work/'light-review-flow.pptx') as patch_source:
    flow = xml(patch_source,pages(patch_source)[0])
if sys.argv[1:] == ['publish']:
    publish(flow)
else:
    hashes = {p.name:patch(i,p,flow) for i,p in enumerate(originals,1)}
    (work/'source-hashes.json').write_text(json.dumps(hashes,ensure_ascii=False),encoding='utf-8')
