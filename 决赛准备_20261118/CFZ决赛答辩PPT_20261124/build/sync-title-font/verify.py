from zipfile import ZipFile
from lxml import etree as E
from pathlib import Path
work=Path('build/sync-title-font')
output=Path('output')
files=[output/'CFZ监控火情识别_决赛答辩主线稿_20261125.pptx',
       output/'预览分册_20261126/CFZ答辩预览_上篇_01-06.pptx',
       output/'预览分册_20261126/CFZ答辩预览_下篇_07-11.pptx']
p='{http://schemas.openxmlformats.org/presentationml/2006/main}'
a='{http://schemas.openxmlformats.org/drawingml/2006/main}'
def item(data,checking=False):
    doc=E.fromstring(data)
    count=0
    for sp in doc.iter(p+'sp'):
        if sp.find('.//'+p+'cNvPr').get('name') not in ('标题','收束标题'):continue
        count+=1
        for run in sp.iter(a+'r'):
            if run.find(a+'t') is None: continue
            style=run.find(a+'rPr')
            if checking:
                assert style.get('sz')=='3675' and style.get('b')=='0'
            for att in ('b','i','sz'):style.attrib.pop(att,None)
            for tag in ('latin','ea','cs'):
                font=style.find(a+tag)
                assert not checking or font.get('typeface')=='STZhongsong'
                font.attrib.pop('typeface')
    return E.tostring(doc),count

main_result={}
for i,path in enumerate(files):
    with ZipFile(path) as before, ZipFile(work/'validated'/path.name) as after:
        assert set(before.namelist())==set(after.namelist())
        headings=0
        for part in after.namelist():
            prior,updated=before.read(part),after.read(part)
            if part.startswith('ppt/slides/slide') and part.endswith('.xml'):
                after_xml,c=item(updated,True)
                assert after_xml==item(prior)[0],part
                headings+=c
                if i==0: main_result[part]=updated
                else: assert updated==main_result[part],part
            else:
                assert updated==prior,part
        assert headings==(10,5,5)[i]
print('All 10 editable main headings match the reference and the preview pages match the master.')

