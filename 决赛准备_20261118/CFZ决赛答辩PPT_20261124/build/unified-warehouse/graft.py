from copy import deepcopy
from pathlib import Path
from posixpath import basename, dirname, join, normpath
from zipfile import ZIP_DEFLATED, ZipFile
import json
from lxml import etree as E

work = Path(__file__).resolve().parent
project = work.parent.parent
cfg = json.loads((work/"variants.json").read_text(encoding="utf-8-sig"))
background_dir = project/"output/答辩素材包_20261125/背景"
p = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
a = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
r = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
text_colors = {
    "102B38":"112F3D", "102D3D":"112F3D", "34525D":"305260", "526C75":"3D5E6B", "176E73":"17646D",
    "135B55":"17646D", "FAFDFD":"F6FBFD", "E4F1F0":"E1F0F4"
}

def xml(archive,part):
    return E.fromstring(archive.read(part))

def serialize(root):
    return E.tostring(root,encoding="UTF-8",xml_declaration=True,standalone=True)

def rel_path(owner):
    return join(dirname(owner), "_rels", basename(owner) + ".rels")

def location(owner,rel):
    return normpath(join(dirname(owner),rel.get("Target"))).lstrip("/")

def relationship(root,rid):
    return next(q for q in root if q.get("Id")==rid)

def slide(archive,index):
    owner = "ppt/presentation.xml"
    ids = xml(archive,owner).find(p+"sldIdLst")
    return location(owner,relationship(xml(archive,rel_path(owner)),ids[index-1].get(r+"id")))

def shape_tree(node):
    return node.find(".//"+p+"spTree")

def properties(shape):
    return shape.find(".//"+p+"cNvPr")

def is_navigation(name):
    return name.startswith(("栏目条","当前小节","当前章节","章节分隔 ","章节栏目 "))

def color_text(root):
    count = 0
    for style in (a+"rPr", a+"defRPr", a+"endParaRPr"):
        for item in root.iter(style):
            color = item.find(a+"solidFill/"+a+"srgbClr")
            if color is not None and color.get("val","").upper() in text_colors:
                new = text_colors[color.get("val").upper()]
                color.set("val",new)
                count += 1
    return count

def update_slide(dst, dst_rels, src, target_part, asset_file, wash):
    dst_tree, src_tree = shape_tree(dst),shape_tree(src)
    old_photo = dst_tree.find(p+"pic")
    new_photo = deepcopy(src_tree.find(p+"pic"))
    embed = old_photo.find(".//"+a+"blip").get(r+"embed")
    bg = relationship(dst_rels,embed)
    old_path = bg.get("Target").lstrip("/")
    assert bg.get("Type").endswith("/image") and old_path.startswith("ppt/media/cfz-background-")
    bg.set("Target","/"+target_part)
    new_photo.find(".//"+a+"blip").set(r+"embed",embed)
    properties(new_photo).attrib.update(dict(properties(old_photo).attrib))
    properties(new_photo).set("descr",asset_file.stem.split("_",2)[-1]+"（场景示意背景）")
    dst_tree.replace(old_photo,new_photo)
    old_nav = {properties(q).get("name"):q for q in dst_tree.findall(p+"sp")
               if is_navigation(properties(q).get("name",""))}
    new_items = src_tree.findall(p+"sp")
    assert set(old_nav) == {properties(q).get("name") for q in new_items
                            if is_navigation(properties(q).get("name",""))}
    open_id = max(int(q.get("id")) for q in dst_tree.iter(p+"cNvPr"))+1
    for item in old_nav.values():
        dst_tree.remove(item)
    for i, node in enumerate(new_items,1):
        name = properties(node).get("name")
        added = deepcopy(node)
        id_value = properties(old_nav[name]).get("id") if name in old_nav else str(open_id)
        assert name in old_nav or name.startswith(("场景上方青蓝柔化层","场景局部过渡"))
        if name not in old_nav:
            open_id += 1
        properties(added).set("id",id_value)
        dst_tree.insert(dst_tree.index(new_photo)+i,added)

    colors = color_text(dst)
    assert colors>0
    return old_path,colors

changes, append, old_backgrounds = {}, {}, set()
with ZipFile(work/"调整前.pptx") as source, ZipFile(work/"navigation-parts.pptx") as fragments:
    originals = {slide(source,index):index for index in range(1,12)}
    for i, item in enumerate(cfg["sections"],1):
        source_page, patch_page = slide(source,item["slide"]),slide(fragments,i)
        src, patch = xml(source,source_page),xml(fragments,patch_page)
        src_rels = xml(source,rel_path(source_page))
        embed = shape_tree(patch).find(".//"+a+"blip").get(r+"embed")
        image_target = location(patch_page,relationship(xml(fragments,rel_path(patch_page)),embed))
        raw_art = fragments.read(image_target)
        original_file = background_dir/cfg["assets"][item["art"]]
        assert raw_art==original_file.read_bytes()
        new_part = "ppt/media/cfz-scene-"+item["art"]+".png"
        append[new_part] = raw_art
        old_path, changed_fg = update_slide(src,src_rels,patch,new_part,original_file,item["wash"])
        old_backgrounds.add(old_path)
        changes[source_page] = serialize(src)
        changes[rel_path(source_page)] = serialize(src_rels)
        print(item["slide"], item["art"], changed_fg)

    assert len(append)==len(cfg["assets"]) and len(old_backgrounds)==3
    for part in source.namelist():
        if part.endswith(".rels"):
            rels = E.fromstring(changes[part]) if part in changes else xml(source,part)
            assert not any(rel.get("Target","").lstrip("/") in old_backgrounds for rel in rels)
        if part.startswith("ppt/slides/charts/") and part.endswith(".xml"):
            chart = xml(source,part)
            if color_text(chart):
                changes[part] = serialize(chart)

    with ZipFile(work/"updated-candidate.pptx","w") as package:
        for entry in source.infolist():
            if entry.filename not in old_backgrounds:
                package.writestr(entry,changes.get(entry.filename,source.read(entry.filename)))
        for part, payload in append.items():
            package.writestr(part,payload,compress_type=ZIP_DEFLATED)


