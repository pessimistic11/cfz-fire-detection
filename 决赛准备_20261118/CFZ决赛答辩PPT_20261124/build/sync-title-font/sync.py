from pathlib import Path
from posixpath import join,normpath
from zipfile import ZipFile
import hashlib,json
from lxml import etree as E

work=Path(__file__).resolve().parent
project=work.parent.parent
a='{http://schemas.openxmlformats.org/drawingml/2006/main}'
p='{http://schemas.openxmlformats.org/presentationml/2006/main}'
r='{http://schemas.openxmlformats.org/officeDocument/2006/relationships}'
presentation_xml='ppt/presentation.xml'
destinations=[
    project/'output/CFZ监控火情识别_决赛答辩主线稿_20261125.pptx',
    project/'output/预览分册_20261126/CFZ答辩预览_上篇_01-06.pptx',
    project/'output/预览分册_20261126/CFZ答辩预览_下篇_07-11.pptx',
]
def xml(archive,path): return E.fromstring(archive.read(path))
def slides(archive):
    mapping={rel.get('Id'):normpath(join('ppt',rel.get('Target'))).lstrip('/')
             for rel in xml(archive,'ppt/_rels/presentation.xml.rels')}
    return [mapping[slot.get(r+'id')] for slot in xml(archive,presentation_xml).find(p+'sldIdLst')]

def title(slide):
    for shape in slide.iter(p+'sp'):
        if shape.find('.//'+p+'cNvPr').get('name') in ('标题','收束标题'):
            yield shape

def definition(style):
    return {key:style.get(key) for key in ('sz','b','i')}, {
        marker:style.find(a+marker).get('typeface') for marker in ('latin','ea','cs')}

def runs(shape):
    return [run.find(a+'rPr') for run in shape.iter(a+'r') if run.find(a+'t') is not None]

with ZipFile(destinations[1]) as source:
    content=xml(source,slides(source)[2])
    (reference_title,)=title(content)
    title_text=''.join(t.text for t in reference_title.iter(a+'t') if t.text)
    assert title_text=='整图和局部共同训练视觉模型'
    ref_styles={json.dumps(definition(style),sort_keys=True) for style in runs(reference_title)}
    assert len(ref_styles)==1
    attrs,fonts=map(dict,json.loads(next(iter(ref_styles))))
    assert set(fonts.values())=={'STZhongsong'} and attrs['sz']=='3675' and attrs['b']=='0'

def revise(source,candidate,expected_titles):
    with ZipFile(source) as before:
        patch={}
        observed=0
        for page in slides(before):
            original=xml(before,page)
            for shape in title(original):
                observed+=1
                styles=runs(shape)
                assert styles and all(style is not None for style in styles)
                for style in styles:
                    for key,value in attrs.items():
                        if value is None:
                            style.attrib.pop(key,None)
                        else:
                            style.set(key,value)
                    for key,font in fonts.items():
                        element=style.find(a+key)
                        assert element is not None
                        element.set('typeface',font)
                patch[page]=E.tostring(original,encoding='UTF-8',xml_declaration=True,standalone=True)
        assert observed==expected_titles
        with ZipFile(candidate,'w') as new:
            for item in before.infolist():
                new.writestr(item,patch.get(item.filename,before.read(item.filename)))
    print(f'{source.name}: {expected_titles} main titles in {fonts["ea"]}.')

hashes={}
for i, source in enumerate(destinations,1):
    hashes[source.name]=hashlib.sha256(source.read_bytes()).hexdigest()
    revise(source,work/f'font-{i}.pptx',(10,5,5)[i-1])
(work/'source-sha256.json').write_text(json.dumps(hashes,ensure_ascii=False),encoding='utf-8')

