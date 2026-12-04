from copy import deepcopy
from pathlib import Path
from posixpath import basename,dirname,join,normpath
from zipfile import ZIP_DEFLATED, ZipFile
from lxml import etree as E

work = Path(__file__).resolve().parent
p = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
a = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
r = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
c = "{http://schemas.openxmlformats.org/drawingml/2006/chart}"
types_part="[Content_Types].xml"

def xml(archive,part):
    return E.fromstring(archive.read(part))

def emit(root):
    return E.tostring(root,encoding="UTF-8",xml_declaration=True,standalone=True)

def rel_path(owner):
    return join(dirname(owner),"_rels",basename(owner)+".rels")

def location(owner,rel):
    return normpath(join(dirname(owner),rel.get("Target"))).lstrip("/")

def refs(archive,owner):
    return xml(archive,rel_path(owner))

def of_type(rels,suffix):
    return [q for q in rels if q.get("Type").endswith("/"+suffix)]

def slide(archive,index):
    owner="ppt/presentation.xml"
    ids=xml(archive,owner).find(p+"sldIdLst")
    rid=ids[index-1].get(r+"id")
    return location(owner,next(q for q in refs(archive,owner) if q.get("Id")==rid))

def tree(doc):
    return doc.find(".//"+p+"spTree")

def props(shape):
    return shape.find(".//"+p+"cNvPr")

def shape_name(shape):
    node=props(shape)
    return "" if node is None else node.get("name","")

def retain(name):
    return name.startswith(("栏目条","当前小节","当前章节","章节分隔 ","章节栏目 ","场景上方","场景局部"))

def notes_body(root):
    for shape in root.iter(p+"sp"):
        ph=shape.find(".//"+p+"ph")
        if ph is not None and ph.get("type")=="body":
            return shape.find(p+"txBody")
    raise ValueError("Notes body missing")

def add_items(dst,patch_tree,reassign=None):
    label=max(int(q.get("id")) for q in dst.iter(p+"cNvPr"))+1
    for item in patch_tree:
        if item.tag not in (p+"sp",p+"pic",p+"graphicFrame"): continue
        q=deepcopy(item)
        props(q).set("id",str(label))
        label+=1
        for inner in q.iter():
            for key,value in list(inner.attrib.items()):
                if key.startswith(r):
                    assert reassign is not None
                    inner.set(key,reassign[value])
        dst.append(q)

def revise_words(root,changes):
    for prior,text in changes.items():
        matches=[t for t in root.iter(a+"t") if t.text==prior]
        assert len(matches)==1,(prior,len(matches))
        matches[0].text=text

with ZipFile(work/"中间_仅重做验证页.pptx") as old, ZipFile(work/"followup-parts.pptx") as patch:
    result={}
    media={}
    path7=slide(old,7)
    doc7=xml(old,path7)
    src_slide=slide(patch,1)
    src=xml(patch,src_slide)
    target_tree=tree(doc7)
    shape_prefixes=("对照标题","D424 图注","原图 评分","原图 处理","整图等比例变暗","只压高光 · 撤回","高光分数间隔 ")
    for shape in list(target_tree):
        if shape.tag==p+"sp" and shape_name(shape).startswith(shape_prefixes):
            target_tree.remove(shape)
    images=target_tree.findall(p+"pic")
    assert len(images)==3
    comparison=images[-1]
    dest_rels=refs(old,path7)
    old_pic_rid=comparison.find(".//"+a+"blip").get(r+"embed")
    old_comparison=next(item for item in dest_rels if item.get("Id")==old_pic_rid)
    assert old_comparison.get("Type").endswith("/image")
    target_tree.remove(comparison)
    dest_rels.remove(old_comparison)
    new_refs=of_type(refs(patch,src_slide),"image")
    assert len(new_refs)==3
    remap={}
    for i, ref in enumerate(new_refs,1):
        source=location(src_slide,ref)
        store_at=f"ppt/media/cfz-verified-a1-{i}.png"
        assert source.endswith(".png") and store_at not in old.namelist()
        media[store_at]=patch.read(source)
        rel_id=f"rIdVerifiedA1Image{i}"
        assert not any(q.get("Id")==rel_id for q in dest_rels)
        E.SubElement(dest_rels,ref.tag,Id=rel_id,Target="/"+store_at,Type=ref.get("Type"))
        remap[ref.get("Id")]=rel_id
    add_items(target_tree,tree(src),remap)
    result[path7]=emit(doc7)
    result[rel_path(path7)]=emit(dest_rels)

    path8=slide(old,8)
    doc8=xml(old,path8)
    revise_words(doc8,{
        "D724 · 过曝路灯":"过曝路灯",
        "人工标签为无火":"人工复核无火",
        "C0017 · 灰度小火":"灰度小火",
        "人工标签为有火":"人工复核有火",
        "0.983 → 0.745，压光后仍告警":"0.983 → 0.745，压光后仍误报",
        "回原图定位路灯，光源规则撤回":"查原图，定位路灯后撤回告警",
        "重合框 IoU 0.938，误恢复告警":"两框 IoU 0.938，路灯告警被误恢复",
        "光源规则误撤真小火":"光源规则撤回了真小火告警",
        "在原图上复核重合的火焰框":"查原图，检测模型给出重合火焰框",
        "火焰框 IoU 0.953，恢复真火告警":"两框 IoU 0.953，恢复小火告警"
    })
    result[path8]=emit(doc8)

    path9=slide(old,9)
    page9=xml(old,path9)
    output=tree(page9)
    for item in list(output):
        name=shape_name(item)
        if item.tag==p+"graphicFrame":
            output.remove(item)
        if item.tag==p+"sp" and not retain(name) and name not in ("标题","副标题","页脚边线","数据口径"):
            output.remove(item)
    add_items(output,tree(xml(patch,slide(patch,2))))
    result[path9]=emit(page9)

    path11=slide(old,11)
    doc11=xml(old,path11)
    revise_words(doc11,{"两图的视觉初判均报警，光源规则均撤回，火焰框复核均未找到合格检测框。":
                        "历史回放中新增的两张小火漏报，均经人工复核。"})
    result[path11]=emit(doc11)

    with ZipFile(work/"updated-candidate.pptx","w") as out:
        for entry in old.infolist():
            out.writestr(entry,result.get(entry.filename,old.read(entry.filename)))
        for path,data in media.items():
            out.writestr(path,data,compress_type=ZIP_DEFLATED)

