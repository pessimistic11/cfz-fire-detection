from pathlib import Path
from zipfile import ZipFile
from PIL import Image, ImageChops
from lxml import etree as E
p = Path('build/cover-and-overview')
with ZipFile(p/'调整前_原主线稿.pptx') as old, ZipFile(next((p/'validated').glob('*.pptx'))) as new:
    removed = sorted(set(old.namelist())-set(new.namelist()))
    retained = [n for n in new.namelist() if n in old.namelist()]
    modified = [n for n in retained if old.read(n) != new.read(n)]
    assert len(removed) == 4 and all('slide2' in name.lower() for name in removed), removed
    assert [n for n in modified if n.startswith('ppt/slides/')] == ['ppt/slides/slide1.xml'], modified
    assert not any(n for n in modified if 'chart' in n or 'embedding' in n)
    ns = '{http://schemas.openxmlformats.org/drawingml/2006/main}'
    times = []
    for page in (1,3,4,5,6,7,8,9,10,11):
        root = E.fromstring(new.read(f'ppt/notesSlides/notesSlide{page}.xml'))
        timing = [t.text[len('主讲 '):].split('–') for t in root.iter(ns+'t') if t.text and t.text.startswith('主讲 ')]
        assert len(timing) == 1, page
        times.append(timing[0])
    assert times[0][0] == '00:00' and times[-1][1] == '06:30'
    assert all(prev[1] == nxt[0] for prev, nxt in zip(times,times[1:]))
for i in range(2,12):
    with Image.open(p/'qa'/f'slide-{i:02}.png') as current, Image.open(Path('build/defense-mainline/qa')/f'slide-{i+1:02}.png') as before:
        assert ImageChops.difference(current.convert('RGB'),before.convert('RGB')).getbbox() is None, i
print('11 slides, preserved charts and interior visuals, speaker notes run continuously to 06:30.')
