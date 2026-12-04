from pathlib import Path
from zipfile import ZipFile
from lxml import etree as E
root = Path('build/d296-zoom')
target = next((root/'validated').glob('*.pptx'))
with ZipFile(root/'调整前.pptx') as old, ZipFile(target) as new:
    assert set(old.namelist()) == set(new.namelist())
    assert [part for part in old.namelist() if old.read(part) != new.read(part)] == ['ppt/slides/slide6.xml']
    d = E.fromstring(new.read('ppt/slides/slide6.xml'))
    ns = '{http://schemas.openxmlformats.org/drawingml/2006/main}'
    strings = {t.text for t in d.iter(ns+'t') if t.text}
    assert {'整图取窗','同一窗口放大','盆中火苗','0.004','0.999','未告警（漏报）','告警（命中）'} <= strings
print('Only the D296 slide changed; both source images and scores match.')
