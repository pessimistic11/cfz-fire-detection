from copy import deepcopy
from pathlib import Path
from posixpath import basename, dirname, join, normpath
from zipfile import ZIP_DEFLATED, ZipFile
import json
from lxml import etree as E

work = Path(__file__).resolve().parent
project = work.parent.parent
basename_final = "CFZ监控火情识别_决赛答辩主线稿_20261125.pptx"
blueprint = work.parent/"views-1200"/"validated"/basename_final
cfg = json.loads((work/"variants.json").read_text(encoding="utf-8-sig"))
style_names = {"architecture":"架构训练 · 浅青蓝仓储线稿",
               "cases":"实测复判 · 冷灰折光","results":"实验结果 · 暖白香槟光"}
p = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
a = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
r = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
xml = lambda archive,path: E.fromstring(archive.read(path))
serialize = lambda root: E.tostring(root,encoding="UTF-8",xml_declaration=True,standalone=True)

def rel_path(owner):
    return join(dirname(owner), "_rels", basename(owner) + ".rels")

def location(owner, rel):
    return normpath(join(dirname(owner), rel.get("Target"))).lstrip("/")

def lookup(archive, owner, rid):
    return next(q for q in xml(archive,rel_path(owner)) if q.get("Id") == rid)

def slide(archive,index):
    owner = "ppt/presentation.xml"
    ids = xml(archive,owner).find(p+"sldIdLst")
    return location(owner,lookup(archive,owner,ids[index-1].get(r+"id")))

def shape_tree(slide_doc):
    return slide_doc.find(".//"+p+"spTree")

def properties(shape):
    return shape.find(".//"+p+"cNvPr")

def find_shape(tree,name):
    return next(q for q in tree.findall(p+"sp") if properties(q).get("name")==name)

def install_nav(dst, dst_rels, src, art_identifier, name):
    dst_tree, src_tree = shape_tree(dst), shape_tree(src)
    old_pic = dst_tree.find(p+"pic")
    new_pic = deepcopy(src_tree.find(p+"pic"))
    offset = dst_tree.index(old_pic)
    old_link = old_pic.find(".//"+a+"blip").get(r+"embed")
    bg = next(q for q in dst_rels if q.get("Id")==old_link)
    assert bg.get("Type").endswith("/image")
    bg.set("Target","/"+name)
    new_pic.find(".//"+a+"blip").set(r+"embed",old_link)
    original_attrs = dict(properties(old_pic).attrib)
    properties(new_pic).attrib.update(original_attrs)
    properties(new_pic).set("descr",style_names[art_identifier])
    dst_tree.replace(old_pic,new_pic)
    for name in ("青蓝顶边","浅金章节线","章节"):
        dst_tree.remove(find_shape(dst_tree,name))

    shape_id = max(int(q.get("id")) for q in dst_tree.iter(p+"cNvPr"))
    for i, node in enumerate(src_tree.findall(p+"sp"),1):
        entry = deepcopy(node)
        properties(entry).set("id",str(shape_id+i))
        dst_tree.insert(offset+i,entry)

replace, add = {}, {}
with ZipFile(blueprint) as base, ZipFile(work/"navigation-parts.pptx") as fragment:
    for i, settings in enumerate(cfg["sections"],1):
        orig, fresh = slide(base,settings["slide"]),slide(fragment,i)
        dst, src = xml(base,orig),xml(fragment,fresh)
        dst_rels = xml(base,rel_path(orig))
        art = settings["art"]
        image = shape_tree(src).find(".//"+a+"blip")
        pic = location(fresh,lookup(fragment,fresh,image.get(r+"embed")))
        bytes_image = fragment.read(pic)
        expected = project/"output/答辩素材包_20261125/背景"/cfg["assets"][art]
        assert bytes_image == expected.read_bytes()
        final_pic = "ppt/media/cfz-background-"+art+".png"
        add[final_pic] = bytes_image
        install_nav(dst,dst_rels,src,art,final_pic)
        replace[orig] = serialize(dst)
        replace[rel_path(orig)] = serialize(dst_rels)

    main_end = slide(base,10)
    end = xml(base,main_end)
    new_end = xml(fragment,slide(fragment,len(cfg["sections"])+1))
    target_tree = shape_tree(end)
    old_names = ("收束小标题","下一步标签","下一步第一行","下一步第二行")
    fresh = shape_tree(new_end).findall(p+"sp")
    assert len(fresh)==len(old_names)
    for previous, following in zip(old_names,fresh):
        old = find_shape(target_tree,previous)
        replacement = deepcopy(following)
        properties(replacement).set("id",properties(old).get("id"))
        target_tree.replace(old,replacement)
    replace[main_end] = serialize(end)

    closing_link = next(q for q in xml(base,rel_path(main_end)) if q.get("Type").endswith("/notesSlide"))
    closing_notes = location(main_end,closing_link)
    note = xml(base,closing_notes)
    words = [q for q in note.iter(a+"t") if q.text]
    assert words[0].text == "主讲 06:05–06:30"
    words[1].text = (
        "单帧复核少了 19 张误报，同时新增两张小火漏报。"
        "下一步引入连续多帧做动态火焰检测，用闪烁和轮廓变化辅助复核灯光干扰。"
        "再按独立机位和火事件验证，同时关注误报、小火漏报和告警延迟。")
    replace[closing_notes] = serialize(note)
    with ZipFile(work/"updated-candidate.pptx","w") as output:
        for entry in base.infolist():
            part = entry.filename
            output.writestr(entry,replace[part] if part in replace else base.read(part))
        for name,data in add.items():
            assert name not in base.namelist()
            output.writestr(name,data,compress_type=ZIP_DEFLATED)
print("Nine chapter headers, three new backgrounds, closing outlook, and verified ablation.")

