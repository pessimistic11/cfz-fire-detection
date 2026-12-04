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

with ZipFile(work/"调整前.pptx") as old, ZipFile(work/"validation-slide.pptx") as patch:
    head=slide(old,4)
    fresh=slide(patch,1)
    old_page=xml(old,head)
    new_page=xml(patch,fresh)
    assert "视觉模型验证" in [q.text for q in old_page.iter(a+"t")]
    a_tree,b_tree=tree(old_page),tree(new_page)
    for item in list(a_tree):
        if item.tag==p+"sp" and not retain(shape_name(item)):
            a_tree.remove(item)

    page_rels=refs(old,head)
    patch_rels=refs(patch,fresh)
    assert not of_type(page_rels,"chart")
    (chart_link,)=of_type(patch_rels,"chart")
    chart_origin=location(fresh,chart_link)
    chart_target="ppt/slides/charts/chart3.xml"
    assert chart_target not in old.namelist()
    chart_rid="rIdValidationConfusion"
    E.SubElement(page_rels,chart_link.tag,Id=chart_rid,Type=chart_link.get("Type"),Target="/"+chart_target)
    assigned=max(int(q.get("id")) for q in a_tree.iter(p+"cNvPr"))+1
    for shape in b_tree:
        if shape.tag not in (p+"sp",p+"graphicFrame"):
            continue
        q=deepcopy(shape)
        props(q).set("id",str(assigned))
        assigned+=1
        chart=q.find(".//"+c+"chart")
        if chart is not None:
            assert chart.get(r+"id")==chart_link.get("Id")
            chart.set(r+"id",chart_rid)
        a_tree.append(q)

    content=xml(old,types_part)
    chart_type=next(q for q in xml(patch,types_part) if q.get("PartName","").lstrip("/")==chart_origin)
    E.SubElement(content,chart_type.tag,PartName="/"+chart_target,ContentType=chart_type.get("ContentType"))

    (publisher_notes,)=of_type(page_rels,"notesSlide")
    (patch_notes,)=of_type(patch_rels,"notesSlide")
    note_part=location(head,publisher_notes)
    save_notes=xml(old,note_part)
    a_notes,b_notes=notes_body(save_notes),notes_body(xml(patch,location(fresh,patch_notes)))
    assert "主讲 01:25–01:38" in [q.text for q in a_notes.iter(a+"t")]
    for item in a_notes.findall(a+"p"):
        a_notes.remove(item)
    for item in b_notes.findall(a+"p"):
        a_notes.append(deepcopy(item))
    parts={head:emit(old_page),rel_path(head):emit(page_rels),types_part:emit(content),note_part:emit(save_notes)}
    with ZipFile(work/"updated-candidate.pptx","w") as out:
        for entry in old.infolist():
            out.writestr(entry,parts.get(entry.filename,old.read(entry.filename)))
        out.writestr(chart_target,patch.read(chart_origin),compress_type=ZIP_DEFLATED)

