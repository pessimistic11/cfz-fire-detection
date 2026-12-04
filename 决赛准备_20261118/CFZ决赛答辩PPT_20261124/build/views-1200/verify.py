from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
from lxml import etree as E
import json
root = Path('build/views-1200')
target = next((root/'validated').glob('*.pptx'))
stats=json.loads((root/'视图数量对照_1200.json').read_text(encoding='utf-8-sig'))
c='{http://schemas.openxmlformats.org/drawingml/2006/chart}'
a='{http://schemas.openxmlformats.org/drawingml/2006/main}'
m='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
with ZipFile(root/'调整前.pptx') as old, ZipFile(target) as new:
    old_names=set(old.namelist())
    new_names=set(new.namelist())
    assert not (old_names - new_names)
    assert len(new_names-old_names)==4 and all(x.startswith('ppt/media/views1200-case-') for x in new_names-old_names)
    allowable={'ppt/slides/slide7.xml','ppt/slides/_rels/slide7.xml.rels','ppt/notesSlides/notesSlide7.xml','[Content_Types].xml'}
    changed={part for part in old_names if old.read(part) != new.read(part)}
    assert all(x in allowable or x.startswith(('ppt/embeddings/','ppt/slides/charts/')) for x in changed), changed
    for i, metric in ((1,'small_hits'),(2,'fp')):
        chart=E.fromstring(new.read(f'ppt/slides/charts/chart{i}.xml'))
        series=chart.find('.//'+c+'lineChart/'+c+'ser')
        assert series is not None
        expected = [stats['metrics'][str(n)][metric] for n in (1,5,21)]
        values = series.find(c+'val')
        assert [int(node.text) for node in values.iter(c+'v')]==expected
        assert chart.find(c+'externalData') is not None
        with ZipFile(BytesIO(new.read(f'ppt/embeddings/chart-data-snapshot-{i:03}.xlsx'))) as workbook:
            sheet=E.fromstring(workbook.read('xl/worksheets/sheet1.xml'))
            found=[int(node.find(m+'v').text) for node in sheet.iter(m+'c') if node.get('r') in ('B2','B3','B4')]
            assert found==expected, found
    notes=E.fromstring(new.read('ppt/notesSlides/notesSlide7.xml'))
    words=' '.join(node.text for node in notes.iter(a+'t') if node.text)
    assert '主讲 02:14–02:48' in words and '1,190' in words
print('Two editable chart workbooks and four real images match; other slides are preserved.')

