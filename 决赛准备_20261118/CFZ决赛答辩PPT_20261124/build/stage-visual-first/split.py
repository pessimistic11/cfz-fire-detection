from copy import deepcopy
from io import BytesIO
from pathlib import Path
from posixpath import basename, dirname, join, normpath, relpath
from zipfile import ZIP_DEFLATED, ZipFile
from lxml import etree as E
from PIL import Image

WORK = Path(__file__).resolve().parent
BASE = WORK.parent.parent
SOURCE = WORK / "validated-rev2/CFZ监控火情识别_决赛答辩主线稿_20261125.pptx"
SLIDES = "ppt/presentation.xml"
CONTENT_TYPES = "[Content_Types].xml"
DOCUMENT_RELS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
PPML = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
EMU = 9525

def serialize(root):
    return E.tostring(root, encoding="UTF-8", xml_declaration=True, standalone=True)

def rels_part(name):
    return join(dirname(name), "_rels", basename(name) + ".rels")

def target(name, relationship):
    return normpath(join(dirname(name),relationship.get("Target"))).lstrip("/")

def smaller_media(part, data, px_limit):
    if not part.startswith("ppt/media/") or not part.lower().endswith(".png"):
        return part, data
    with Image.open(BytesIO(data)) as pic:
        pic.load()
        rgba = pic.convert("RGBA")
        alpha = rgba.getchannel("A")
        transparent = alpha.getextrema()[0] < 255
        result = rgba if transparent else rgba.convert("RGB")
        default_limit = (1280, 760) if transparent else (1536, 864)
        if transparent and px_limit:
            fit_w,fit_h = px_limit
            default_limit = (max(480, min(1280, round(fit_w*1.85))),
                             max(320, min(800, round(fit_h*1.85))))
        result.thumbnail(default_limit, Image.Resampling.LANCZOS)
        encoded = BytesIO()
        if transparent:
            result.save(encoded,"PNG",optimize=True)
            name = part
        else:
            result.save(encoded,"JPEG",quality=90,optimize=True,subsampling=0)
            name = part[:-4]+".jpeg"
        shrunk = encoded.getvalue()
        if len(shrunk) < len(data):
            return name, shrunk
    return part, data

def make_excerpt(archive, begin, end, destination):
    names=set(archive.namelist())
    presentation=E.fromstring(archive.read(SLIDES))
    rels=E.fromstring(archive.read(rels_part(SLIDES)))
    slide_list=presentation.find(PPML+"sldIdLst")
    assert len(slide_list)==11
    sid=DOCUMENT_RELS+"id"
    cut=list(slide_list)
    excluded={s.get(sid) for i,s in enumerate(cut,1) if not begin<=i<=end}
    for slide in cut:
        if slide.get(sid) in excluded:
            slide_list.remove(slide)
    for rel in list(rels):
        if rel.get("Id") in excluded:
            assert rel.get("Type").endswith("/slide")
            rels.remove(rel)

    relationships={rels_part(SLIDES):rels}
    visited=set()
    stack=[""]
    while stack:
        path=stack.pop()
        if path in visited:
            continue
        if path:
            assert path in names, path
        visited.add(path)
        rel_xml=rels_part(path)
        if rel_xml not in names:
            continue
        graph=relationships.get(rel_xml)
        if graph is None:
            graph=E.fromstring(archive.read(rel_xml))
            relationships[rel_xml]=graph
        for rel in graph:
            if rel.get("TargetMode")=="External":
                continue
            stack.append(target(path,rel))
    visited.remove("")
    wanted={target(SLIDES,rel) for rel in rels if rel.get("Type").endswith("/slide")}
    assert {q for q in visited if q.startswith("ppt/slides/slide") and q.endswith(".xml")}==wanted
    assert len(wanted)==end-begin+1

    usage={}
    for slide in wanted:
        owners={rel.get("Id"):target(slide,rel) for rel in relationships[rels_part(slide)]}
        source=E.fromstring(archive.read(slide))
        for pic in source.iter(PPML+"pic"):
            embed=pic.find(".//"+A+"blip").get(DOCUMENT_RELS+"embed")
            box=pic.find(".//"+A+"xfrm/"+A+"ext")
            if not embed or box is None:
                continue
            name=owners[embed]
            old_w,old_h=usage.get(name,(0,0))
            usage[name]=(max(old_w,int(box.get("cx"))/EMU),
                         max(old_h,int(box.get("cy"))/EMU))
    renamed={}
    payload={SLIDES:serialize(presentation)}
    for part in sorted(visited):
        if not part.startswith("ppt/media/"):
            continue
        new, data=smaller_media(part,archive.read(part),usage.get(part))
        if new!=part and (new in visited or new in payload):
            new=part[:-4]+".preview.jpeg"
        assert new not in renamed.values(),new
        if new!=part:
            renamed[part]=new
        payload[new]=data

    for path in visited|{""}:
        rel_xml=rels_part(path)
        if rel_xml not in relationships:
            continue
        graph=relationships[rel_xml]
        update=path==SLIDES
        for rel in graph:
            if rel.get("TargetMode")=="External":
                continue
            new=renamed.get(target(path,rel))
            if new:
                rel.set("Target","/"+new if rel.get("Target").startswith("/") else relpath(new,dirname(path) or "."))
                update=True
        payload[rel_xml]=serialize(graph) if update else archive.read(rel_xml)

    types=E.fromstring(archive.read(CONTENT_TYPES))
    for ov in list(types):
        part=ov.get("PartName","").lstrip("/")
        if part and (part not in visited or part in renamed):
            types.remove(ov)
    if "docProps/app.xml" in visited:
        app=E.fromstring(archive.read("docProps/app.xml"))
        num=app.find("{http://schemas.openxmlformats.org/officeDocument/2006/extended-properties}Slides")
        if num is not None:
            num.text=str(end-begin+1)
            payload["docProps/app.xml"]=serialize(app)
    payload[CONTENT_TYPES]=serialize(types)

    kept={renamed.get(part,part) for part in visited} | set(relationships) | {CONTENT_TYPES}
    with ZipFile(destination,"w",compression=ZIP_DEFLATED,compresslevel=7) as result:
        for part in sorted(kept):
            result.writestr(part,payload[part] if part in payload else archive.read(part))
    print(f"{begin:02d}-{end:02d}: {destination.stat().st_size/1_000_000:.2f} MB, "
          f"{sum(x.startswith('ppt/media/') for x in kept)} image parts")

with ZipFile(SOURCE) as source:
    make_excerpt(source,1,6,WORK/"part1.pptx")
    make_excerpt(source,7,11,WORK/"part2.pptx")


