from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import json, sys
from package_layout import W, B, P, A, R, C, pages, xml, rels, target, name, content, E

base=B/'output'
destinations=[
    base/'CFZ监控火情识别_决赛答辩主线稿_20261125.pptx',
    base/'预览分册_20261126/CFZ答辩预览_上篇_01-06.pptx',
    base/'预览分册_20261126/CFZ答辩预览_下篇_07-11.pptx',
]
TYPE_PATH='[Content_Types].xml'
EMU=9525
stage_slots={3:0,7:1,8:2,9:3,10:4,11:5}

def emit(root):
    return E.tostring(root,encoding='UTF-8',xml_declaration=True,standalone=True)

def identifier(el):
    pr=el.find('.//'+P+'cNvPr')
    return int(pr.get('id')) if pr is not None else 0

def position(el, values):
    p=next(q for q in el.iter() if q.tag in (A+'xfrm',P+'xfrm'))
    for elem,keys,pair in zip(p,('xy',('cx','cy')),(values[:2],values[2:])):
        for k,value in zip(keys,pair):
            elem.set(k,str(round(value*EMU)))

def edit_text(shape,value):
    runs=list(shape.iter(A+'t'))
    assert runs
    runs[0].text=value
    for run in runs[1:]:
        run.text=''

def remove(items,ids):
    for i in ids:
        shape=items[i]
        shape.getparent().remove(shape)

def note_body(root):
    for sp in root.iter(P+'sp'):
        ph=sp.find('.//'+P+'ph')
        if ph is not None and ph.get('type')=='body':
            return sp.find(P+'txBody')
    raise ValueError("Missing notes body")

def add_note(body,text):
    para=E.SubElement(body,A+'p')
    E.SubElement(E.SubElement(para,A+'r'),A+'t').text=text

def graft(target_tree, target_link, patch, page, types, payload):
    chart_dest='ppt/slides/charts/cfz-replay-comparison.xml'
    patch_doc=xml(patch,page)
    patch_links={rel.get('Id'):rel for rel in xml(patch,rels(page))} if rels(page) in patch.namelist() else {}
    image_rids={}
    next_id=max(identifier(x) for x in target_tree)
    for node in patch_doc.find('.//'+P+'spTree'):
        if node.tag not in (P+'sp',P+'pic',P+'graphicFrame'):
            continue
        ob=deepcopy(node)
        next_id+=1
        pr=ob.find('.//'+P+'cNvPr')
        pr.set('id',str(next_id))
        img=ob.find('.//'+A+'blip')
        chart=ob.find('.//'+C+'chart')
        if img is not None:
            origin=img.get(R+'embed')
            if origin not in image_rids:
                rel=patch_links[origin]
                source=target(page,rel)
                path='ppt/media/cfz-visual-'+str(len(payload)+1)+Path(source).suffix
                assert path not in payload
                payload[path]=patch.read(source)
                new_rid='rIdCfzVisual'+str(next_id)
                E.SubElement(target_link,rel.tag,Id=new_rid,Type=rel.get('Type'),Target='/'+path)
                image_rids[origin]=new_rid
            img.set(R+'embed',image_rids[origin])
        if chart is not None:
            rel=patch_links[chart.get(R+'id')]
            source=target(page,rel)
            assert rels(source) not in patch.namelist(), "Expected a literal chart before workbook materialization"
            new_rid='rIdCfzReplayChart'
            chart.set(R+'id',new_rid)
            E.SubElement(target_link,rel.tag,Id=new_rid,Type=rel.get('Type'),Target='/'+chart_dest)
            chart_type=next(q for q in xml(patch,TYPE_PATH) if q.get('PartName','')=='/'+source)
            E.SubElement(types,chart_type.tag,PartName='/'+chart_dest,ContentType=chart_type.get('ContentType'))
            payload[chart_dest]=patch.read(source)
        target_tree.append(ob)

def stage(index,items):
    text_edits={}
    coordinates={}
    drop=[]
    if index==1:
        # The viewfinder needs only its disclosure, and the team names already read as a group.
        drop=[14]
        text_edits={7:'多视图识别与告警复核',25:'火情示意'}
        coordinates={15:(80,534,455,41),24:(982,294,101,29),25:(992,294,91,29)}
    if index==2:
        text_edits={5:'单帧火情告警流程',8:'整图与火框联合训练 SigLIP 2，固定权重用于推断',
            12:'多视图初判',16:'1 整图＋4 大窗＋16 小窗',17:'取最高分并保留窗口',
            26:'压低过曝高光',27:'用同一模型重评分',
            36:'定位灯光等光源',37:'检查独立火情证据',
            42:'火焰框复核',46:'回原图检查火焰框',47:'重合框符合条件才恢复',
            51:'通过',52:'或跳过',59:'无告警',63:'撤回告警',65:'未命中光源规则',
            67:'保留告警',73:'恢复告警',77:'无告警',79:'插图为流程示意'}
        drop=[9,18,19,28,29,38,39,48]
        coordinates={item:(x,207,w,271) for item,x,w in [(10,64,242),(20,376,225),(30,674,223),(40,968,248)]}
        for i in [56,60,64]:
            x=[180,484,781][[56,60,64].index(i)]
            coordinates[i]=(x,478,10,76)
        coordinates.update({68:(1091,478,2,43),65:(716,557,140,29)})
    if index==3:
        text_edits={5:'整图与火框联合训练',20:'火框监督',35:'图像级 BCE',
            37:'最高分视图',41:'火框 ROI BCE',43:'局部有火标签',
            50:'联合损失 = 图像级 BCE ＋ 0.25 × 火框 ROI BCE',57:'训练 ROI'}
        drop=[10,17,26,31,32,33,38,39,44,54,58]
        coordinates={14:(76,274,110,82.5),21:(76,458,110,82.5),27:(383,242,216,52),28:(397,301,187,140.25),
            29:(387,454,207,1),30:(383,480,216,36),55:(1016,429,200,159),
            56:(1020,432,192,152.47),57:(920,488,89,36)}
    if index==4:
        text_edits={40:'按来源留出验证',41:'官方训练集 · 1,100 张图',
            45:'5 个来源组轮流留出',46:'合并后的留出结果',
            89:'参与训练',91:'留出评分',97:'内部折外验证 · 阈值在同批折外分数上选定'}
        drop=[47,55,63,71,79,87,92]
        coordinates={44:(624,209,1,391),93:(644,269,572,296),94:(651,276,555,278),
            88:(64,551,17,14),89:(91,542,165,32),90:(243,551,17,14),91:(270,542,219,32)}
    if index==5:
        text_edits={6:'预赛实测 · 人工复核为小火',36:'整图',37:'最高分窗口放大',
            48:'未告警（漏报）',50:'21 视图',54:'同模型 · 同一初判阈值 0.55',
            57:'整图得分',61:'局部得分'}
        drop=[38,39]
        coordinates={50:(579,612,119,34),52:(702,619,1,21),53:(718,612,472,34)}
    if index==6:
        text_edits={6:'1,200 张历史样本 · 初判阈值 0.55',13:'检出的小火',15:'误报的无火画面',
            33:'明确标签计分 1,190 张。图下为整图得分与 21 视图最高分。'}
        drop=[7]
        coordinates={8:(64,190,552,1),9:(664,190,552,1),10:(640,190,1,452),
            11:(64,197,552,239),12:(664,197,552,239)}
    if index==7:
        text_edits={5:'只压高光，降低白斑误报'}
        keep={5,11,12,51,56,61}
        drop=[i for i in items if (5<=i<=29 or 49<=i<=69) and i not in keep]
        coordinates={11:(64,561,214,120.375),12:(193.57,561.53,20.92,10.36),
            51:(64,224,368,207),56:(456,224,368,207),61:(848,224,368,207)}
    if index==8:
        text_edits={5:'光源撤回后，用火焰框复核',
            6:'Grounding DINO Tiny 查光源，YOLO11n 复核撤回的原图'}
        drop=list(range(7,25))
    if index==9:
        text_edits={6:'1,200 张历史样本 · 同一初判阈值 0.55',
            20:'历史样本回放，明确标签计分 1,190 张。'}
        drop=list(range(40,47))
    if index==10:
        text_edits={4:'方案展望',5:'多帧动态火焰检测'}
        drop=list(range(6,12))
    if index==11:
        drop=[6,7,8,9,11,12,13,14,16,17,18,19,20]
        coordinates={10:(64,254,389,218.8125),15:(656,254,389,218.8125)}
    for i,value in text_edits.items():
        edit_text(items[i],value)
    for i,values in coordinates.items():
        position(items[i],values)
    remove(items,drop)

def main():
    current={p.name:sha256(p.read_bytes()).hexdigest() for p in destinations}
    (W/'source-sha256.json').write_text(json.dumps(current,ensure_ascii=False),encoding='utf-8')
    with ZipFile(destinations[0]) as old, ZipFile(W/'objects.pptx') as patch:
        payload={}
        types=xml(old,TYPE_PATH)
        patch_pages=pages(patch)
        for i,page in enumerate(pages(old),1):
            source_doc=xml(old,page)
            tree=source_doc.find('.//'+P+'spTree')
            items={identifier(x):x for x in tree if identifier(x)}
            stage(i,items)
            page_rels=xml(old,rels(page))
            if i in stage_slots:
                graft(tree,page_rels,patch,patch_pages[stage_slots[i]],types,payload)
            if i in [8,9]:
                in_use=set(tree.xpath('//@r:embed | //@r:id',namespaces={'r':R[1:-1]}))
                for rel in list(page_rels):
                    kind=rel.get('Type').rsplit('/',1)[-1]
                    if kind in {'image','chart'} and rel.get('Id') not in in_use:
                        page_rels.remove(rel)
            if i==4:
                loc='ppt/slides/charts/chart3.xml'
                chart=xml(old,loc)
                c=chart.find(C+'chart')
                title=c.find(C+'title')
                assert title is not None
                c.remove(title)
                payload[loc]=emit(chart)
            if i in [9,10,11]:
                note=target(page,next(q for q in page_rels if q.get('Type').endswith('/notesSlide')))
                doc=xml(old,note)
                body=note_body(doc)
                if i==9:
                    for t in body.iter(A+'t'):
                        if t.text:
                            t.text=t.text.replace('表中的 F1','F1')
                if i==10:
                    add_note(body,'视频画面来源：FireSense，posVideo6.875.avi，原视频第 114、118、123 帧（从 0 起计，10 fps），取同一固定局部。这组画面仅用于说明可用的时间线索。')
                if i==11:
                    add_note(body,'两处放大均裁自各自的回放叠图。金框和圈为展示定位标记。')
                payload[note]=emit(doc)
            if i in stage_slots:
                payload[rels(page)]=emit(page_rels)
            payload[page]=emit(source_doc)
            print(i, sum(1 for item in tree if content(item)))
        payload[TYPE_PATH]=emit(types)
        with ZipFile(W/'candidate.pptx','w',compression=ZIP_DEFLATED,compresslevel=6) as out:
            for item in old.infolist():
                part=item.filename
                out.writestr(item,payload.pop(part) if part in payload else old.read(part))
            for part,data in payload.items():
                out.writestr(part,data)
if __name__=='__main__':
    main()
