from pathlib import Path
from posixpath import dirname, basename, join, normpath
from zipfile import ZipFile
from lxml import etree as E
from PIL import Image, ImageDraw

W=Path(__file__).resolve().parent
B=W.parent.parent
P='{http://schemas.openxmlformats.org/presentationml/2006/main}'
A='{http://schemas.openxmlformats.org/drawingml/2006/main}'
R='{http://schemas.openxmlformats.org/officeDocument/2006/relationships}'
C='{http://schemas.openxmlformats.org/drawingml/2006/chart}'
def rels(path):
    return join(dirname(path),'_rels',basename(path)+'.rels')
def xml(z,path):
    return E.fromstring(z.read(path))
def target(owner,link):
    return normpath(join(dirname(owner),link.get('Target'))).lstrip('/')
def pages(z):
    owner='ppt/presentation.xml'
    index={r.get('Id'):target(owner,r) for r in xml(z,rels(owner))}
    return [index[s.get(R+'id')] for s in xml(z,owner).find(P+'sldIdLst')]
def name(el):
    pr=el.find('.//'+P+'cNvPr')
    return pr.get('name','') if pr is not None else ''
def content(el):
    return ' '.join(t.text for t in el.iter(A+'t') if t.text)
def box(el):
    t=next((q for q in el.iter() if q.tag in (A+'xfrm',P+'xfrm')),None)
    if t is None or len(t)<2:
        return ''
    f,s=list(t)[:2]
    return ','.join(str(round(int(v)/9525,1)) for v in [f.get('x'),f.get('y'),s.get('cx'),s.get('cy')])

if __name__=='__main__':
    with ZipFile(B/'output/CFZ监控火情识别_决赛答辩主线稿_20261125.pptx') as z:
        for i,path in enumerate(pages(z),1):
            print(f'===== {i} {path}')
            links={r.get('Id'):target(path,r) for r in xml(z,rels(path))}
            note=next(r for r in xml(z,rels(path)) if r.get('Type').endswith('/notesSlide'))
            print('NOTE',content(xml(z,target(path,note)))[:2000])
            for el in xml(z,path).find('.//'+P+'spTree'):
                n=name(el)
                if not n or n.startswith(('栏目条','当前小节','当前章节','章节分隔 ','章节栏目 ','场景上方','场景局部')):
                    continue
                f=el.find('.//'+A+'blip')
                ch=el.find('.//'+C+'chart')
                rid=(f.get(R+'embed') if f is not None else ch.get(R+'id') if ch is not None else None)
                print(el.find('.//'+P+'cNvPr').get('id'), n,box(el),content(el), links.get(rid,''))
    src=B.parent/'光源定位复判实施_20261124/C/work/sources/firesense'
    pics=list(sorted(src.glob('posVideo*.avi')))
    canvas=Image.new('RGB',(900,((len(pics)+3)//4)*142),'white')
    draw=ImageDraw.Draw(canvas)
    for i,movie in enumerate(pics):
        x,y=(i%4)*225,(i//4)*142
        frame=sorted(src.glob(movie.stem+'_*.png'))[1]
        with Image.open(frame) as photo:
            photo.thumbnail((219,115))
            canvas.paste(photo,(x+(225-photo.width)//2,y))
        draw.text((x+10,y+116),frame.stem,fill='black')
    canvas.save(W/'qa/fire-frames.jpeg',quality=90)
