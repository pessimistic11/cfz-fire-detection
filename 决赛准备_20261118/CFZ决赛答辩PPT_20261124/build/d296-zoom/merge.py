from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from posixpath import basename, dirname, join, normpath
from zipfile import ZipFile
from lxml import etree as E

work = Path(__file__).resolve().parent
p = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
a = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
r = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"

def xml(archive, member):
    return E.fromstring(archive.read(member))

def targets(archive, owner):
    folder = dirname(owner)
    rels = xml(archive, join(folder, "_rels", basename(owner) + ".rels"))
    return {item.get("Id"): normpath(join(folder, item.get("Target"))).lstrip("/") for item in rels}

def fifth(archive):
    owner = "ppt/presentation.xml"
    slides = xml(archive, owner).find(p + "sldIdLst")
    assert len(slides) == 11
    return targets(archive, owner)[slides[4].get(r + "id")]

def sp_tree(slide):
    return slide.find(".//" + p + "spTree")

def picture_records(archive, owner, root):
    rels = targets(archive, owner)
    records = []
    for picture in sp_tree(root).findall(p + "pic"):
        embed = picture.find(".//" + a + "blip")
        rel_id = embed.get(r + "embed")
        digest = sha256(archive.read(rels[rel_id])).hexdigest()
        records.append((picture, embed, rel_id, digest))
    return records

with ZipFile(work / "调整前.pptx") as old, ZipFile(work / "imported-draft.pptx") as draft:
    source_slide = fifth(old)
    updated_slide = fifth(draft)
    source = xml(old, source_slide)
    update = xml(draft, updated_slide)
    original_pics = picture_records(old, source_slide, source)
    revised_pics = picture_records(draft, updated_slide, update)
    assert len(original_pics) == len(revised_pics) == 3
    assert [record[3] for record in original_pics] == [record[3] for record in revised_pics]
    for before, after in zip(original_pics, revised_pics):
        after[1].set(r + "embed", before[2])
        old_descr = before[0].find(".//" + p + "cNvPr").get("descr")
        if old_descr:
            after[0].find(".//" + p + "cNvPr").set("descr", old_descr)

    before = sp_tree(source)
    after = sp_tree(update)
    before.getparent().replace(before, deepcopy(after))
    payload = E.tostring(source, encoding="UTF-8", xml_declaration=True, standalone=True)
    with ZipFile(work / "updated-candidate.pptx", "w") as new:
        for file in old.infolist():
            new.writestr(file, payload if file.filename == source_slide else old.read(file.filename))
    print("Updated the logical fifth slide:", source_slide)

