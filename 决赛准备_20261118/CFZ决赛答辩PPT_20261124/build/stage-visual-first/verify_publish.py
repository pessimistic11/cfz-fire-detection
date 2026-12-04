from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256
from io import BytesIO
import json, os, shutil
from package_layout import W, P, A, R, C, E, xml, rels, target, pages, name, content
from revise_package import destinations

folder=W/'validated-rev2'
sources=[folder/f.name for f in destinations]
original_hashes=json.loads((W/'source-sha256.json').read_text(encoding='utf-8'))
def hash_file(file):
    return sha256(file.read_bytes()).hexdigest()
def chart_values(doc):
    result=[]
    for series in doc.iter(C+'ser'):
        val=series.find(C+'val')
        result.append([int(i.text) for i in val.findall('.//'+C+'pt/'+C+'v')])
    return result

with ZipFile(destinations[0]) as old, ZipFile(sources[0]) as full, ZipFile(sources[1]) as p1, ZipFile(sources[2]) as p2:
    for z,n in [(full,11),(p1,6),(p2,5)]:
        assert z.testzip() is None
        assert len(pages(z))==n
    allpages=pages(full)
    for preview,offset in [(p1,0),(p2,6)]:
        for index,part in enumerate(pages(preview)):
            master=allpages[index+offset]
            assert full.read(master)==preview.read(part), (master,part)
            note=lambda archive,slide: target(slide,next(r for r in xml(archive,rels(slide)) if r.get('Type').endswith('/notesSlide')))
            assert full.read(note(full,master))==preview.read(note(preview,part))
    before_parts=set(old.namelist())
    existing=[p for p in before_parts if p.endswith('.xlsx')]
    assert len(existing)==3 and all(old.read(p)==full.read(p) for p in existing)
    for part in ['ppt/slides/charts/chart1.xml','ppt/slides/charts/chart2.xml']:
        assert full.read(part)==old.read(part)
    addr='ppt/slides/charts/cfz-replay-comparison.xml'
    assert chart_values(xml(full,addr))==[[152,142,134,141,133],[78,78,58,76,76]]
    chart_rel=next(x for x in xml(full,rels(addr)) if x.get('Type').endswith('/package'))
    with ZipFile(BytesIO(full.read(target(addr,chart_rel)))) as book:
        assert book.testzip() is None and 'xl/worksheets/sheet1.xml' in book.namelist()
    s9=xml(full,allpages[8])
    table=s9.find('.//'+A+'tbl')
    rows=[[content(cell) for cell in row.findall(A+'tc')] for row in table.findall(A+'tr')]
    assert rows[1:]==[['小火命中','34/40','34/40','25/40','32/40','32/40'],
        ['未加权 F1','0.4937','0.5098','0.4173','0.5017','0.5153']]
    for i,part in enumerate(allpages,1):
        if i==1: continue
        page=xml(full,part)
        main=next(ob for ob in page.iter(P+'sp') if name(ob) in ('标题','收束标题'))
        for run in main.iter(A+'r'):
            if not content(run): continue
            rp=run.find(A+'rPr')
            assert all(rp.find(A+script).get('typeface')=='STZhongsong' for script in ('ea','latin','cs'))
    assert all(f.stat().st_size<5_000_000 for f in sources[1:])

backups=W/'before-update'
backups.mkdir(exist_ok=False)
for source,dest in zip(sources,destinations):
    assert hash_file(dest)==original_hashes[dest.name], f'Source file changed since edit began: {dest.name}'
    assert (W/('rev2-part-'+str(destinations.index(dest)+1)+'.validation.json')).is_file()
for dest in destinations:
    shutil.copy2(dest,backups/dest.name)
replaced=[]
try:
    for source,dest in zip(sources,destinations):
        temp=dest.with_name(dest.name+'.stage-tmp')
        shutil.copy2(source,temp)
        os.replace(temp,dest)
        replaced.append(dest)
    for source,dest in zip(sources,destinations):
        assert hash_file(source)==hash_file(dest)
except Exception:
    for dest in replaced:
        shutil.copy2(backups/dest.name,dest)
    raise
for dest in destinations:
    print(dest, dest.stat().st_size)
