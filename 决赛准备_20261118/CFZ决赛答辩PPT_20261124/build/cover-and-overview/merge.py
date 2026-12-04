from copy import deepcopy
from pathlib import Path
from zipfile import ZipFile
from lxml import etree as E

work = Path(__file__).resolve().parent
p = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
a = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
r = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
slide_dir = "ppt/slides/"
note_dir = "ppt/notesSlides/"
presentation_name = "ppt/presentation.xml"
presentation_rels_name = "ppt/_rels/presentation.xml.rels"
cover_name = slide_dir + "slide1.xml"

notes = {
    1: ("00:00–00:08", "各位评委好，我们是杭州电子科技大学 CFZ 队。今天汇报监控火情识别。"),
    3: ("00:08–00:43", "这套方案从一张监控图判断是否需要告警。训练时同时看整图和火焰框周围的局部，共用一套分类器。推断时，先用多视图找小火，再按条件检查过曝高光和光源。只有被光源规则撤回的原图，才进入火焰框复核。最后输出告警结果，供值守人员核查。"),
    4: ("00:43–01:25", None),
    5: ("01:25–01:38", None),
    6: ("01:38–02:14", "这是真实预赛测试图 D296。整图里，门边火盆只占很小一块，单看整图得 0.004，低于告警阈值 0.55。右边放大的是 21 视图中分数最高的同图局部，可以看到盆里有火苗。相同分类器和阈值下，取 21 个视图的最高分 0.999，成功告警。"),
    7: ("02:14–02:48", None),
    8: ("02:48–03:55", None),
    9: ("03:55–04:59", None),
    10: ("04:59–06:05", None),
    11: ("06:05–06:30", None),
}

def xml(archive, member):
    return E.fromstring(archive.read(member))

with ZipFile(work / "调整前_原主线稿.pptx") as old, ZipFile(work / "cover-draft.pptx") as draft:
    cover = xml(old, cover_name)
    dst = cover.find(".//" + p + "spTree")
    cover_shapes = xml(draft, cover_name).find(".//" + p + "spTree").findall(p + "sp")
    added = [shape for shape in cover_shapes
             if shape.find(".//" + p + "cNvPr").get("name").startswith("封面更新 · ")]
    assert len(added) == 15
    ids = {q.get("id") for q in cover.iter(p + "cNvPr")}
    for shape in added:
        node = shape.find(".//" + p + "cNvPr")
        assert node.get("id") not in ids
        ids.add(node.get("id"))
        dst.append(deepcopy(shape))

    presentation = xml(old, presentation_name)
    slide_ids = presentation.find(p + "sldIdLst")
    assert len(slide_ids) == 12
    rels = xml(old, presentation_rels_name)
    dropped_slide = slide_ids[1]
    dropped_rid = dropped_slide.get(r + "id")
    dropped_ref = next(rel for rel in rels if rel.get("Id") == dropped_rid)
    assert dropped_ref.get("Target").lstrip("/") == slide_dir + "slide2.xml"
    rels.remove(dropped_ref)
    slide_ids.remove(dropped_slide)

    dropped = {
        slide_dir + "slide2.xml", slide_dir + "_rels/slide2.xml.rels",
        note_dir + "notesSlide2.xml", note_dir + "_rels/notesSlide2.xml.rels",
    }
    types = xml(old, "[Content_Types].xml")
    for item in list(types):
        if item.get("PartName", "").lstrip("/") in dropped:
            types.remove(item)
    replacement = {
        "[Content_Types].xml": types,
        presentation_name: presentation,
        presentation_rels_name: rels,
        cover_name: cover
    }

    for number, (range_text, opening) in notes.items():
        name = note_dir + f"notesSlide{number}.xml"
        note = xml(old, name)
        text_nodes = [t for t in note.iter(a + "t") if t.text]
        timed = [i for i, node in enumerate(text_nodes) if node.text.startswith("主讲 ")]
        assert timed == [0], (number, timed)
        text_nodes[0].text = "主讲 " + range_text
        if opening:
            text_nodes[1].text = opening
        replacement[name] = note

    with ZipFile(work / "updated-candidate.pptx", "w") as new:
        for file in old.infolist():
            if file.filename in dropped:
                continue
            root = replacement.get(file.filename)
            contents = old.read(file.filename) if root is None else E.tostring(
                root, encoding="UTF-8", xml_declaration=True, standalone=True
            )
            new.writestr(file, contents)

