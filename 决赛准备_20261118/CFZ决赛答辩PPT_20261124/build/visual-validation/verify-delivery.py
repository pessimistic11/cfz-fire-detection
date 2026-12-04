import json
from pathlib import Path
from zipfile import ZipFile
from lxml import etree as E
from posixpath import dirname,basename,normpath,join
w=Path('build/visual-validation')
d=json.loads((w/'evidence.json').read_text(encoding='utf-8-sig'))
files=list((w/'validated').glob('*.pptx'))
assert len(files)==1
p='{http://schemas.openxmlformats.org/presentationml/2006/main}'
a='{http://schemas.openxmlformats.org/drawingml/2006/main}'
c='{http://schemas.openxmlformats.org/drawingml/2006/chart}'
r='{http://schemas.openxmlformats.org/officeDocument/2006/relationships}'
def xml(zip,k):return E.fromstring(zip.read(k))
def refs(zip,page):
    return {link.get('Id'):normpath(join(dirname(page),link.get('Target'))).lstrip('/')
            for link in xml(zip,join(dirname(page),'_rels',basename(page)+'.rels'))}
def text(shape):return ''.join(q.text for q in shape.iter(a+'t') if q.text)
with ZipFile(w/'调整前.pptx') as src,ZipFile(files[0]) as dst:
    changed={part for part in src.namelist() if src.read(part)!=dst.read(part)}
    should_change={'[Content_Types].xml','ppt/slides/slide5.xml','ppt/slides/_rels/slide5.xml.rels',
                   'ppt/notesSlides/notesSlide5.xml','ppt/slides/slide8.xml','ppt/slides/_rels/slide8.xml.rels',
                   'ppt/slides/slide9.xml','ppt/slides/slide10.xml','ppt/slides/slide12.xml'}
    assert changed==should_change,changed
    chart=xml(dst,'ppt/slides/charts/chart3.xml')
    series=chart.findall('.//'+c+'barChart/'+c+'ser')
    value_rows=[[int(node.text) for node in s.find(c+'val').iter(c+'v')] for s in series]
    assert value_rows==[[d['tn'],d['tp']],[d['fp'],d['fn']]]
    assert chart.find(c+'externalData') is not None
    paths=[paths for paths in dst.namelist() if paths.startswith('ppt/media/cfz-verified-a1-')]
    assert len(paths)==3
    for i,filename in enumerate(('原图','整图变暗','仅压高光'),1):
        assert dst.read(f'ppt/media/cfz-verified-a1-{i}.png')==(w/f'D424_{filename}.png').read_bytes()
    for case in ('0.994','0.995','0.138','平均灰度均约 79.16'):
        assert case in text(xml(dst,'ppt/slides/slide8.xml')),case
    table9=xml(dst,'ppt/slides/slide10.xml').find('.//'+a+'tbl')
    table_old=xml(src,'ppt/slides/slide10.xml').find('.//'+a+'tbl')
    assert [text(td) for td in table9.iter(a+'tc')]==[text(td) for td in table_old.iter(a+'tc')]
print('Checked source-isolated chart values, provenance of the three A1 input images, and readable replay table contents.')

