from copy import deepcopy
from pathlib import Path
from zipfile import ZipFile
import sys

work=Path(__file__).resolve().parent
sys.path.insert(0,str(work.parent/'stage-visual-first'))
from package_layout import B,P,A,E,pages,xml,content

source=B/'output/预览分册_20261126/CFZ答辩预览_上篇_01-06.pptx'
module_box_ids={6,10,11,13,15,20,21,23,25,30,31,33,35,40,41,43,45}
old_flow_ids=set(range(49,78))
names={12,22,32,42}
def prop(element):
    return element.find('.//'+P+'cNvPr')

def set_pos(el,x,y):
    offset=el.find('.//'+A+'xfrm/'+A+'off')
    offset.set('x',str(round(x*9525)))
    offset.set('y',str(round(y*9525)))

with ZipFile(source) as old, ZipFile(work/'additions.pptx') as new:
    part=pages(old)[1]
    page=xml(old,part)
    tree=page.find('.//'+P+'spTree')
    by_id={int(prop(q).get('id')):q for q in tree if prop(q) is not None}
    assert content(by_id[5])=='单帧火情告警流程'
    for i in module_box_ids|old_flow_ids:
        tree.remove(by_id[i])
    palette=['112F3D','176570','112F3D','176570']
    for i,tone in zip(sorted(names),palette):
        shades=by_id[i].findall('.//'+A+'rPr/'+A+'solidFill/'+A+'srgbClr')
        assert shades
        for shade in shades:
            shade.set('val',tone)
    set_pos(by_id[7],79,152)
    set_pos(by_id[8],172,152)
    additions=xml(new,pages(new)[0]).find('.//'+P+'spTree')
    next_id=max(by_id)+1
    for item in additions:
        if item.tag!=P+'sp':
            continue
        copied=deepcopy(item)
        prop(copied).set('id',str(next_id))
        next_id+=1
        tree.append(copied)
    picture=E.tostring(page,encoding='UTF-8',xml_declaration=True,standalone=True)
    with ZipFile(work/'comparison.pptx','w') as out:
        for item in old.infolist():
            out.writestr(item,picture if item.filename==part else old.read(item.filename))
