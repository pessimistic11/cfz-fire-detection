import json
from pathlib import Path
from zipfile import ZipFile
from lxml import etree as E
from posixpath import basename,dirname,join,normpath
root=Path('build/defense-navigation')
cfg=json.loads((root/'variants.json').read_text(encoding='utf-8-sig'))
source=next(Path('build/views-1200/validated').glob('*.pptx'))
output=next((root/'validated').glob('*.pptx'))
p='{http://schemas.openxmlformats.org/presentationml/2006/main}'
a='{http://schemas.openxmlformats.org/drawingml/2006/main}'
r='{http://schemas.openxmlformats.org/officeDocument/2006/relationships}'
c='{http://schemas.openxmlformats.org/drawingml/2006/chart}'
labels=["总览","训练与验证","多视图","告警复核","回放结果","备答"]
def render_text(node):return ''.join(t.text for t in node.iter(a+'t') if t.text)
def xml(zip,path):return E.fromstring(zip.read(path))
def links(zip,path):
    rels=join(dirname(path),'_rels',basename(path)+'.rels')
    return {q.get('Id'):normpath(join(dirname(path),q.get('Target'))).lstrip('/') for q in xml(zip,rels)}
with ZipFile(source) as old,ZipFile(output) as z:
    location='ppt/presentation.xml'
    sequence=xml(z,location).find(p+'sldIdLst')
    assert len(sequence)==11
    presentation_links=links(z,location)
    actual=[presentation_links[q.get(r+'id')] for q in sequence]
    assert z.read(actual[0])==old.read(actual[0])
    for s in cfg['sections']:
        page = actual[s['slide']-1]
        tree=xml(z,page).find('.//'+p+'spTree')
        shapes={q.find('.//'+p+'cNvPr').get('name'):render_text(q) for q in tree.findall(p+'sp')}
        active=[text for name,text in shapes.items() if name.startswith('当前章节 ')]
        assert active==[labels[s['chapter']]], (s,active)
        assert shapes['当前小节']
        embed=tree.find('.//'+a+'blip').get(r+'embed')
        bg=links(z,page)[embed]
        f=Path('output/答辩素材包_20261125/背景')/cfg['assets'][s['art']]
        assert z.read(bg)==f.read_bytes()
    assert '引入多帧图像，做动态火焰检测' in render_text(xml(z,actual[9]))
    notes=xml(z,'ppt/notesSlides/notesSlide11.xml')
    assert '按独立机位和火事件验证' in render_text(notes)
    assert all(z.read(n)==old.read(n) for n in z.namelist() if n.startswith(('ppt/slides/charts/','ppt/embeddings/')))
    assert len(xml(z,actual[5]).findall('.//'+p+'pic'))==5
print('Matched all nine navigation states, all background assets, the four cases, both edit-ready charts and the closing outlook.')

