"""Record direct full-frame AI observations. Never change official labels."""
from pathlib import Path
import json,csv,collections,hashlib
BASE=Path('F:/AI/fire_project/reviews/P3_remaining_visual_review_20261006')
# Number refers to the already sealed full-frame contact-sheet manifest.
OBS=[
('yes','medium','灰度小火','左下人旁地面纸堆有多个尖状亮焰；灰度、小尺度。'),
('uncertain','low','夜景过曝','地面大面积白色饱和光斑和薄烟，单帧无法可靠分清火焰轮廓与过曝。'),
('yes','medium','容器小火','人右侧地面浅盘内有细小橙色直立亮焰；逆光、烟薄。'),
('yes','medium','容器小火','地面浅盘内可见小橙焰与暗燃物；全图占比很小。'),
('yes','medium','容器小火','人物右侧地面盘内可见橙色小火；强太阳眩光。'),
('yes','high','过曝大火','锅上有白黄火柱及外围橙焰，伴白烟；局部饱和。'),
('yes','high','车辆大火','道路远端车辆处有橙色火舌，伴浓黑烟。'),
('no','high','灰烬容器','盆内灰色纸灰和手持纸片；未见明焰，不能从烧过痕迹推断当前火焰。'),
('yes','medium','烟中火线','林冠上缘有断续橙红火线；大量烟、图像较小。'),
('yes','high','蓝焰','饮料杯口可见蓝紫色分叉火舌；暗背景。'),
('yes','high','森林烟火','森林边缘多个橙色火点和火线；烟遮挡。'),
('yes','high','蓝焰','打火器喷嘴向左喷出明确蓝色火柱，烟草端发亮。'),
('yes','high','工业大火','多油罐周围有大面积白黄/橙色火焰及黑烟。'),
('yes','high','建筑大火','建筑左侧外墙有橙色垂直火带；黑烟明显。'),
('uncertain','low','紫光低质','夜景右侧紫白亮条和散点，噪声/模糊严重；不能单帧区分焰、弧光或其他强光。'),
('yes','medium','远景小火','远端左下耕地有两小橙黄色火点并向上出烟；分辨率低。'),
('yes','high','夜景多点火','地面多个白黄尖状火舌；图内带AI生成水印，观察不改变官方数据身份。'),
('yes','high','道路大火','远端道路上有橙色分叉火舌及黑烟；竖幅。'),
('yes','high','城市夜火','楼前/路边可见竖向橙黄火柱及黑烟；消防车闪灯另外可见。'),
('yes','high','野外火线','田地边缘大片清晰橙色火线伴烟。'),
('yes','high','远景火线','暗地面上有多点橙黄尖焰与浓烟；图像较小。'),
('yes','high','车辆烟火','车辆上方和侧下方可见橙色明焰，伴浓烟。'),
('yes','medium','过曝近火','画面主体白黄高亮并有橙色火舌边缘；文字遮挡、严重低质。'),
('yes','medium','植被烟火','左下及中下树丛间可见小橙火，烟大面积遮挡。'),
('yes','medium','夜景大火','夜间建筑上方大块白黄/橙色亮焰；饱和与字幕遮挡。'),
('yes','high','建筑烟火','小分辨率图中建筑檐口和门窗有橙黄火焰及黑烟。'),
('uncertain','low','烟中疑似火点','树冠中部淡粉橙色痕迹很小且烟遮挡；火舌轮廓不足以确认。'),
('yes','high','建筑烟火','楼中部烟里黄橙色亮焰与下方多个火点。'),
('yes','high','打火机小火','手持打火机顶端明确细长黄色火舌。'),
('uncertain','low','严重过曝','画面中央大面积白黄光，字幕和模糊占比大，火舌结构无法可靠辨认。'),
('yes','high','森林火线','树林前缘清晰橙色火线，烟在上方；低分辨率。'),
('yes','high','建筑大火','消防车后方屋檐和建筑侧面有成片橙火与浓烟。'),
]
manifest=json.loads((BASE/'manifest.json').read_text(encoding='utf-8')); assert len(OBS)==len(manifest['images'])==32
out=[]
for m,o in zip(manifest['images'],OBS):
    if hashlib.sha256(Path(m['image_path']).read_bytes()).hexdigest()!=m['sha256']:raise ValueError('Image changed')
    out.append({**m,'visual_fire':o[0],'confidence':o[1],'category':o[2],'visual_evidence':o[3],'individual_full_frame_rechecked':m['review_id'] in [1,2,3,4,5,8,15,16,27,30]})
with (BASE/'observations_20261006.csv').open('x',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
summary={'n':32,'visual_fire_counts':dict(collections.Counter(r['visual_fire'] for r in out)),'category_counts':dict(collections.Counter(r['category'] for r in out)),'label_changes':0,'scope':'non-blind AI visible evidence, all full frames inspected, 10 originals individually rechecked'}
with (BASE/'summary_20261006.json').open('x',encoding='utf-8') as f:json.dump(summary,f,ensure_ascii=False,indent=2)
print(json.dumps(summary,ensure_ascii=False))
