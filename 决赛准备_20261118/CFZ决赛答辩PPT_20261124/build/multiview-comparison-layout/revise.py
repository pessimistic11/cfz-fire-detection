from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import json
import os
import shutil
import sys

work=Path(__file__).resolve().parent
sys.path.insert(0,str(work.parent/'stage-visual-first'))
from package_layout import B,P,A,R,C,E,pages,xml,rels,target,content,name

output=B/'output'
decks=[
    output/'CFZ监控火情识别_决赛答辩主线稿_20261125.pptx',
    output/'预览分册_20261126/CFZ答辩预览_上篇_01-06.pptx',
]
remove={8,9,10,13,14,15,16}
EMU=9525
case_pictures=(17,21,25,29)
hero_w=306
detail_w=226
photo_y=446
photo_h=hero_w*9/16
pic_boxes=[(64,photo_y,hero_w,photo_h),(390,photo_y,detail_w,photo_h),
           (664,photo_y,hero_w,photo_h),(990,photo_y,detail_w,photo_h)]
retained_width=detail_w/(photo_h*16/9)
crop_side=(1-retained_width)/2

def prop(element):
    return element.find('.//'+P+'cNvPr')

def digest(file):
    return sha256(file.read_bytes()).hexdigest()

def emit(doc):
    return E.tostring(doc,encoding='UTF-8',xml_declaration=True,standalone=True)

def pos(obj,coords):
    t=next(e for e in obj.iter() if e.tag in (A+'xfrm',P+'xfrm'))
    for child,attrs,values in zip(t, (('x','y'),('cx','cy')), (coords[:2],coords[2:])):
        for attr,value in zip(attrs,values):
            child.set(attr,str(round(value*EMU)))

def edit_text(obj,text):
    runs=list(obj.iter(A+'t'))
    assert len(runs)==1
    runs[0].text=text

def chart_look(archive,part,left):
    doc=xml(archive,part)
    chart=doc.find(C+'chart')
    old_title=chart.find(C+'title')
    assert old_title is not None
    chart.remove(old_title)
    # Widen the vertical spacing between grid lines while keeping the axis at zero.
    value_axis=chart.find('.//'+C+'valAx')
    if left:
        value_axis.find(C+'majorUnit').set('val','20')
    shade=value_axis.find('.//'+C+'majorGridlines//'+A+'srgbClr')
    shade.set('val','DAE7EA')
    labels=chart.find('.//'+C+'dLbls')
    style=labels.find('.//'+A+'defRPr')
    style.set('sz','1635')
    color=style.find('.//'+A+'srgbClr').get('val')
    marker=chart.find('.//'+C+'ser/'+C+'marker')
    marker.find(C+'size').set('val','7')
    marker_props=marker.find(C+'spPr')
    line=E.SubElement(marker_props,A+'ln',w='6670')
    E.SubElement(E.SubElement(line,A+'solidFill'),A+'srgbClr',val=color)
    after=[x.text for x in chart.findall('.//'+C+'numCache/'+C+'pt/'+C+'v')]
    assert after==(['11','21','34'] if left else ['16','67','152'])
    return emit(doc)

with ZipFile(work/'elements.pptx') as donor:
    additions=xml(donor,pages(donor)[0]).find('.//'+P+'spTree')

def revised(archive):
    part=pages(archive)[5]
    page=xml(archive,part)
    tree=page.find('.//'+P+'spTree')
    by_id={int(prop(q).get('id')):q for q in tree if prop(q) is not None}
    assert content(by_id[5])=='局部视图突出小火，也会放大干扰'
    assert name(by_id[52])=='场景上方青蓝柔化层'
    by_id[52].find('.//'+A+'alpha').set('val','56500')
    for i in remove:
        tree.remove(by_id[i])
    pos(by_id[11],(64,223,552,186))
    pos(by_id[12],(664,223,552,186))
    for index,(i,box) in enumerate(zip(case_pictures,pic_boxes)):
        element=by_id[i]
        pos(element,box)
        # Native Picture crop preserves the subjects and the original embedded frame.
        if index%2:
            crop=round(crop_side*100000)
            fill=element.find(P+'blipFill')
            fill.insert(1,E.Element(A+'srcRect',l=str(crop),t='0',r=str(crop),b='0'))
        g=element.find('.//'+A+'prstGeom')
        g.set('prst','roundRect')
        av=g.find(A+'avLst')
        if av is None:
            av=E.SubElement(g,A+'avLst')
        E.SubElement(av,A+'gd',name='adj',fmla='val 2300')
    # Keep the marks attached to the same image coordinates after the panel resize.
    s=hero_w/267
    for i,k,dx,dy,bw,bh in [(18,0,102.3,100.1,25,25),(26,2,186.8,35,80.2,45.1)]:
        x,y,_,_=pic_boxes[k]
        pos(by_id[i],(x+dx*s,y+dy*s,bw*s,bh*s))
    x,y,_,_=pic_boxes[1]
    circle_scale=photo_h/(267*9/16)
    pos(by_id[22],(x+((78.3/267-crop_side)/retained_width)*detail_w,y+92.6*circle_scale,
                   25*circle_scale,25*circle_scale))
    for ix,(a,b) in enumerate([(19,20),(23,24),(27,28),(30,31)]):
        x,_,width,_=pic_boxes[ix]
        pos(by_id[a],(x,625,108,27))
        pos(by_id[b],(x+96,625,width-96,27))
    edit_text(by_id[33],'历史回放 1,200 张，明确标签计分 1,190 张。图下为整图得分与 21 视图最高分。')
    next_id=max(by_id)+1
    for item in additions:
        if item.tag!=P+'sp':
            continue
        new=deepcopy(item)
        prop(new).set('id',str(next_id))
        next_id+=1
        tree.append(new)
    patch={part:emit(page)}
    links={r.get('Id'):target(part,r) for r in xml(archive,rels(part))}
    for i in (11,12):
        rid=by_id[i].find('.//'+C+'chart').get(R+'id')
        addr=links[rid]
        patch[addr]=chart_look(archive,addr,i==11)
    return patch

def stage_candidates():
    original_hashes={}
    for i,source in enumerate(decks,1):
        original_hashes[source.name]=digest(source)
        with ZipFile(source) as before, ZipFile(work/f'candidate-{i}.pptx','w') as after:
            draft=revised(before)
            for entry in before.infolist():
                after.writestr(entry,draft[entry.filename] if entry.filename in draft else before.read(entry.filename))
        assert digest(source)==original_hashes[source.name]
    (work/'source-sha.json').write_text(json.dumps(original_hashes,ensure_ascii=False),encoding='utf-8')

def publish():
    hashes=json.loads((work/'source-sha.json').read_text(encoding='utf-8'))
    approved=[work/'validated'/d.name for d in decks]
    for before,after in zip(decks,approved):
        assert hashes[before.name]==digest(before)
        with ZipFile(before) as old, ZipFile(after) as new:
            expect=revised(old)
            assert new.testzip() is None and new.namelist()==old.namelist()
            assert all(new.read(p)==(expect[p] if p in expect else old.read(p)) for p in old.namelist())
    with ZipFile(approved[0]) as master, ZipFile(approved[1]) as preview:
        a,b=pages(master)[5],pages(preview)[5]
        assert master.read(a)==preview.read(b)
        for part in ('ppt/slides/charts/chart1.xml','ppt/slides/charts/chart2.xml'):
            assert master.read(part)==preview.read(part)
    backup=work/'previous'
    backup.mkdir(exist_ok=False)
    applied=[]
    for f in decks:
        shutil.copy2(f,backup/f.name)
    try:
        for f,validated in zip(decks,approved):
            staged=f.with_name(f.name+'.checked-tmp')
            shutil.copy2(validated,staged)
            os.replace(staged,f)
            applied.append(f)
            assert digest(f)==digest(validated)
    except Exception:
        for f in applied:
            shutil.copy2(backup/f.name,f)
        raise
    print('Updated master and upper preview')

if sys.argv[1:]==['publish']:
    publish()
else:
    stage_candidates()
