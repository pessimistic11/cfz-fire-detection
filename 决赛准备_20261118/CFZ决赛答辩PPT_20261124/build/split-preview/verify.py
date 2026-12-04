from lxml import etree as E
from pathlib import Path
from zipfile import ZipFile
from posixpath import basename,dirname,join,normpath
root=Path('output')
source=root/'CFZ监控火情识别_决赛答辩主线稿_20261125.pptx'
preview=root/'预览分册_20261126'
p='{http://schemas.openxmlformats.org/presentationml/2006/main}'
r='{http://schemas.openxmlformats.org/officeDocument/2006/relationships}'
def rels(z,k):
    return {q.get('Id'):normpath(join(dirname(k),q.get('Target'))).lstrip('/')
            for q in E.fromstring(z.read(join(dirname(k),'_rels',basename(k)+'.rels')))}
def slide_order(z):
    src='ppt/presentation.xml'
    rs=rels(z,src)
    return [rs[spec.get(r+'id')] for spec in E.fromstring(z.read(src)).find(p+'sldIdLst')]
with ZipFile(source) as a:
    indices=slide_order(a)
    expected=[('CFZ答辩预览_上篇_01-06.pptx',indices[:6]),('CFZ答辩预览_下篇_07-11.pptx',indices[6:])]
    for name, part in expected:
        with ZipFile(preview/name) as b:
            assert slide_order(b)==part
            media=sum(k.startswith('ppt/media/') for k in b.namelist())
            for item in b.namelist():
                if item in part or item.startswith(('ppt/notesSlides/notesSlide','ppt/embeddings/','ppt/slides/charts/')):
                    assert b.read(item)==a.read(item),item
            assert len([q for q in b.namelist() if q.startswith('ppt/notesSlides/notesSlide') and q.endswith('.xml')])==len(part)
            assert (preview/name).stat().st_size < 4_000_000
            print(len(part),media,(preview/name).stat().st_size)

