from pathlib import Path
from zipfile import ZipFile
from lxml import etree as E
work=Path('build/cover-and-overview')
for name in ['调整前_原主线稿.pptx','cover-draft.pptx']:
    with ZipFile(work/name) as z:
        print(name)
        for part in ['ppt/slides/slide1.xml','ppt/notesSlides/notesSlide1.xml','ppt/notesSlides/notesSlide3.xml','ppt/slides/_rels/slide2.xml.rels']:
            doc=E.fromstring(z.read(part))
            if 'slide1.xml' in part:
                print([(n.get('id'), n.get('name')) for n in doc.xpath('//*[local-name()="cNvPr"]')])
            if '/notesSlide' in part:
                print([t.text[:160] for t in doc.xpath('//*[local-name()="t"]') if t.text][:4])
            if part.endswith('.rels'):
                print([rel.get('Target') for rel in doc])
