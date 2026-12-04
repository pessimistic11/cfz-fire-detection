from pathlib import Path
from zipfile import ZipFile
import hashlib, json
from posixpath import basename,dirname,join,normpath
from lxml import etree as E
work=Path('build/unified-warehouse')
cfg=json.loads((work/'variants.json').read_text(encoding='utf-8-sig'))
out=next((work/'validated').glob('*.pptx'))
reject=Path('C:/Users/34756/.codex/generated_images/01a20e35-4c51-7bd3-a0b2-c55d6c6dd9b3/exec-ad975a79-1785-405a-968e-fa273124c826.png')
forbidden=hashlib.sha256(reject.read_bytes()).digest()
p='{http://schemas.openxmlformats.org/presentationml/2006/main}'
a='{http://schemas.openxmlformats.org/drawingml/2006/main}'
r='{http://schemas.openxmlformats.org/officeDocument/2006/relationships}'
c='{http://schemas.openxmlformats.org/drawingml/2006/chart}'
chapter_names=["总览","训练与验证","多视图","告警复核","回放结果","备答"]
def doc(z,k):return E.fromstring(z.read(k))
def relationships(z,k):
    rp=join(dirname(k),'_rels',basename(k)+'.rels')
    return {q.get('Id'):normpath(join(dirname(k),q.get('Target'))).lstrip('/') for q in doc(z,rp)}
def slide_paths(z):
    f='ppt/presentation.xml'
    refs=relationships(z,f)
    return [refs[q.get(r+'id')] for q in doc(z,f).find(p+'sldIdLst')]
def pictures(z,k):
    refs=relationships(z,k)
    return [refs[q.find('.//'+a+'blip').get(r+'embed')] for q in doc(z,k).iter(p+'pic')]
def bold_colors(node):
    return {q.get('val') for q in node.iter(a+'srgbClr')}
with ZipFile(work/'调整前.pptx') as old, ZipFile(out) as new:
    order=slide_paths(new)
    assert len(order)==11 and order==slide_paths(old)
    assert not any(k.startswith('ppt/media/cfz-background-') for k in new.namelist())
    assert all(hashlib.sha256(new.read(k)).digest()!=forbidden for k in new.namelist() if k.startswith('ppt/media/'))
    assert len([k for k in new.namelist() if k.startswith('ppt/media/cfz-scene-')])==8
    for item in cfg['sections']:
        slide_num=item['slide']
        path=order[slide_num-1]
        authored=doc(new,path)
        shapes={q.find('.//'+p+'cNvPr').get('name'):q for q in authored.iter(p+'sp')}
        expected='当前章节 '+chapter_names[item['chapter']]
        assert expected in shapes and '0F4F60' in bold_colors(shapes[expected])
        assert 'E4F1F5' in bold_colors(shapes['栏目条浅色底'])
        assert '112F3D' in bold_colors(shapes['标题'])
        old_pics,new_pics=pictures(old,path),pictures(new,path)
        assert len(old_pics)==len(new_pics) and old_pics[1:]==new_pics[1:]
        assert new_pics[0]=='ppt/media/cfz-scene-'+item['art']+'.png'
        fname=Path('output/答辩素材包_20261125/背景')/cfg['assets'][item['art']]
        assert new.read(new_pics[0])==fname.read_bytes()
        assert all(new.read(k)==old.read(k) for k in new_pics[1:])
    for page in (1,10):
        assert old.read(order[page-1])==new.read(order[page-1])
    for part in new.namelist():
        if part.startswith(('ppt/notesSlides/','ppt/embeddings/')):
            assert old.read(part)==new.read(part)
    for i, expected_values in ((1,[11,21,34]),(2,[16,67,152])):
        line=doc(new,f'ppt/slides/charts/chart{i}.xml').find('.//'+c+'lineChart/'+c+'ser/'+c+'val')
        assert [int(q.text) for q in line.iter(c+'v')]==expected_values
print('All nine headers, eight scenes and palette roles verified. Test images, data and notes match the previous deck.')

