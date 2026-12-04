from copy import deepcopy
from pathlib import Path
from posixpath import basename, dirname, join, normpath
from zipfile import ZIP_DEFLATED, ZipFile
from lxml import etree as E

work = Path(__file__).resolve().parent
p = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
a = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
r = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
c = "{http://schemas.openxmlformats.org/drawingml/2006/chart}"

def xml(archive, member):
    return E.fromstring(archive.read(member))

def rel_path(owner):
    return join(dirname(owner), "_rels", basename(owner) + ".rels")

def location(owner, rel):
    return normpath(join(dirname(owner), rel.get("Target"))).lstrip("/")

def related(root, kind):
    return [item for item in root if item.get("Type").endswith("/" + kind)]

def slide(archive, index):
    page = "ppt/presentation.xml"
    ids = xml(archive, page).find(p + "sldIdLst")
    rid = ids[index].get(r + "id")
    return location(page, next(q for q in xml(archive, rel_path(page)) if q.get("Id") == rid))

def notes_body(archive, page):
    root = xml(archive, page)
    for shape in root.iter(p + "sp"):
        ph = shape.find(".//" + p + "ph")
        if ph is not None and ph.get("type") == "body":
            return root, shape.find(p + "txBody")
    raise ValueError("No notes body")

def serialize(root):
    return E.tostring(root, encoding="UTF-8", xml_declaration=True, standalone=True)

with ZipFile(work/"调整前.pptx") as before, ZipFile(work/"ablation-slide.pptx") as draft:
    dst_page, src_page = slide(before,5), slide(draft,0)
    dst, src = xml(before,dst_page), xml(draft,src_page)
    assert "多视图消融" in [node.text for node in dst.iter(a+"t")]
    dst_rels, src_rels = xml(before,rel_path(dst_page)), xml(draft,rel_path(src_page))
    src_tree = src.find(".//"+p+"spTree")
    dst_tree = dst.find(".//"+p+"spTree")
    add = {}
    replace = {}
    drop = set()
    rid_map = {}
    prior_charts = related(dst_rels,"chart")
    next_charts = related(src_rels,"chart")
    assert len(prior_charts)==len(next_charts)==2
    for older, newer in zip(prior_charts,next_charts):
        older_part = location(dst_page,older)
        newer_part = location(src_page,newer)
        assert xml(draft,newer_part).find(".//"+c+"lineChart") is not None
        assert rel_path(newer_part) not in draft.namelist()
        replace[older_part] = draft.read(newer_part)
        rid_map[newer.get("Id")] = older.get("Id")
        rels_name = rel_path(older_part)
        (old_xlsx,) = related(xml(before,rels_name),"package")
        drop.update([rels_name,location(older_part,old_xlsx)])

    (bg,) = related(dst_rels,"image")
    old_bg_locus = location(dst_page,bg)
    images = related(src_rels,"image")
    assert len(images) == 5
    assert before.read(old_bg_locus)==draft.read(location(src_page,images[0]))
    rid_map[images[0].get("Id")] = bg.get("Id")
    for n, rel in enumerate(images[1:],1):
        part = location(src_page,rel)
        extension = Path(part).suffix
        name = "ppt/media/views1200-case-" + str(n) + extension
        rid = "rIdViews1200Case" + str(n)
        assert name not in before.namelist()
        assert not any(row.get("Id") == rid for row in dst_rels)
        new_rel = E.SubElement(dst_rels, rel.tag, Id=rid, Type=rel.get("Type"), Target="/"+name)
        add[name] = draft.read(part)
        rid_map[rel.get("Id")] = rid
    for item in src_tree.iter():
        for key, value in list(item.attrib.items()):
            if key.startswith(r):
                item.set(key,rid_map[value])

    source_notes = location(src_page,related(src_rels,"notesSlide")[0])
    target_notes = location(dst_page,related(dst_rels,"notesSlide")[0])
    _, src_notes_body = notes_body(draft,source_notes)
    dst_notes, dst_notes_body = notes_body(before,target_notes)
    assert "主讲 02:14–02:48" in [node.text for node in dst_notes_body.iter(a+"t")]
    for node in dst_notes_body.findall(a+"p"):
        dst_notes_body.remove(node)
    for node in src_notes_body.findall(a+"p"):
        dst_notes_body.append(deepcopy(node))

    dst_tree.getparent().replace(dst_tree,deepcopy(src_tree))
    replace[dst_page] = serialize(dst)
    replace[rel_path(dst_page)] = serialize(dst_rels)
    replace[target_notes] = serialize(dst_notes)
    with ZipFile(work/"updated-candidate.pptx","w") as output:
        for entry in before.infolist():
            part = entry.filename
            if part not in drop:
                output.writestr(entry, replace[part] if part in replace else before.read(part))
        for name, content in add.items():
            output.writestr(name,content,compress_type=ZIP_DEFLATED)
print("Replaced the ablation slide only, including two charts and four verified cases.")

