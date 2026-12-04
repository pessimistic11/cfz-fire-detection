import fs from "node:fs/promises";
import path from "node:path";
import { Presentation, PresentationFile } from "@oai/artifact-tool";

const project = process.cwd();
const build = path.join(project, "build", "reference-redesign");
await fs.mkdir(build,{recursive:true});
const deck = Presentation.create({ slideSize: { width: 1280, height: 720 } });
const font = "Microsoft YaHei";
const c = {
  ink:"#142B39", mid:"#395969", muted:"#4D6572", teal:"#176F79",
  pale:"#F2F7F9", cloud:"#E0EDF0", line:"#B7CBD3", dark:"#0B2634",
  white:"#FAFDFD", soft:"#CEE6E9", gold:"#F2D69D", orange:"#AA471E"
};
const noLine = {style:"solid",fill:"none",width:0};

function rect(s,name,x,y,w,h,fill,line="none",stroke=0,geometry="rect") {
  return s.shapes.add({name,geometry,position:{left:x,top:y,width:w,height:h},
    fill,line:stroke ? {style:"solid",fill:line,width:stroke} : noLine});
}
function tx(s,name,value,x,y,w,h,o={}) {
  const sh=rect(s,name,x,y,w,h,"none","none",0,"textbox");
  sh.text=value;
  sh.text.style={typeface:o.font ?? font,fontSize:o.size ?? 25,color:o.color ?? c.ink,bold:o.bold ?? false,
    insets:0,alignment:o.align ?? "left",verticalAlignment:"middle",autoFit:"none",wrap:o.wrap ?? "none"};
  return sh;
}
async function asset(name) {
  const b=await fs.readFile(path.join(project,"assets",name));
  return b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength);
}
async function picture(s,file,alt,x,y,w,h,fit="cover") {
  return s.images.add({blob:await asset(file),contentType:"image/png",alt,fit,
    position:{left:x,top:y,width:w,height:h}});
}

function shade(s,name,opacity) {
  rect(s,name,0,0,925,720,{
    type:"gradient",gradientKind:"linear",angleDeg:0,
    stops:[{offset:0,color:"#0B2534/"+opacity},{offset:53500,color:"#0B2534/"+opacity},
           {offset:100000,color:"#0B2534/0"}]
  });
}

const theme={
  navy:"#0B2C3A", deep:"#0B2634", blue:"#164253", teal:"#1D6972",
  ink:"#163340", mid:"#3C5863", muted:"#4B6470", soft:"#DBEBEB",
  paper:"#F2F7F7", edge:"#ADCCCC", gold:"#E7CC95", bronze:"#805828",
  white:"#FAFDFD", orange:"#A04B26", bright:"#9DDBDB"
};
function graduate(left,right,angleDeg=0) {
  return {type:"gradient",gradientKind:"linear",angleDeg,
    stops:[{offset:0,color:left},{offset:100000,color:right}]};
}
function polygon(s,name,x,y,w,h,points,fill) {
  const [first,...rest]=points;
  return s.shapes.add({name,geometry:"custom",position:{left:x,top:y,width:w,height:h},fill,line:noLine,
    customPaths:[{width:w,height:h,commands:[
      {moveTo:{x:first[0],y:first[1]}},
      ...rest.map(([px,py])=>({lineTo:{x:px,y:py}})),
      {close:{}}
    ]}]});
}
function notched(s,name,x,y,w,h,fill) {
  return polygon(s,name,x,y,w,h,[[0,0],[w-17,0],[w,h],[0,h]],fill);
}
function corners(s,name,x,y,w,h,color,length=16,weight=2) {
  for(const [i,[dx,dy]] of [[0,0],[w-length,0],[0,h-weight],[w-length,h-weight]].entries()){
    rect(s,name+" 水平边 "+(i+1),x+dx,y+dy,length,weight,color);
  }
  for(const [i,[dx,dy]] of [[0,0],[w-weight,0],[0,h-length],[w-weight,h-length]].entries()){
    rect(s,name+" 垂直边 "+(i+1),x+dx,y+dy,weight,length,color);
  }
}
async function chapter(s,active,headline,dek) {
  s.background.fill=theme.paper;
  rect(s,"正文蓝灰渐变纸底",0,0,1280,720,graduate("#F9FBFA","#E8F1F3",90));
  await picture(s,"section-steel.png","内页导航中的仓库钢架纹理",0,0,1280,64,"cover");
  rect(s,"导航蓝灰罩层",0,0,1280,64,graduate("#0B293B/98","#103E50/90"));
  notched(s,"左侧章节斜切金边",0,0,289,64,"#C5AA74");
  notched(s,"左侧章节斜切青蓝章",0,0,283,64,graduate("#214F60","#0A2B3A"));
  rect(s,"章节识别标",45,16,3,32,theme.gold);
  tx(s,"当前页章节",active,61,8,204,48,{size:32,bold:true,color:theme.white});
  const sections=["方案设计","案例验证","回放结果"];
  const xs=[810,953,1096];
  for(const [i,label] of sections.entries()){
    const selected=label===active;
    tx(s,"导航 "+label,label,xs[i],12,121,39,
       {size:20,bold:selected,color:selected?theme.gold:"#D0E2E7",align:"center"});
    if(selected) rect(s,"当前章节导航金线",xs[i]+25,53,71,2,theme.gold);
    if(i<sections.length-1) rect(s,"导航细分隔 "+i,xs[i]+131,21,1,24,"#718E9A/64");
  }
  rect(s,"通栏下双边 金线",0,63,1280,1,theme.gold);
  rect(s,"通栏下双边 青影",0,65,1280,3,"#A9C3C5");
  rect(s,"页眉左侧细线",52,114,118,1,graduate("#476A76/0","#9F8860"));
  rect(s,"页眉右侧细线",1110,114,118,1,graduate("#9F8860","#476A76/0"));
  rect(s,"页眉左侧金点",169,111,5,5,"#AD8D52","none",0,"diamond");
  rect(s,"页眉右侧金点",1106,111,5,5,"#AD8D52","none",0,"diamond");
  tx(s,"本页主结论",headline,184,82,912,60,{size:42,bold:true,align:"center"});
  tx(s,"本页说明",dek,116,146,1048,31,{size:21,color:theme.mid,align:"center"});
}
function footer(s,tag,summary) {
  rect(s,"内页深蓝底栏",0,662,1280,58,graduate("#11323F","#20505D"));
  rect(s,"内页底栏金线",0,662,1280,1,theme.gold);
  tx(s,"底栏标签",tag,52,669,144,42,{size:20,bold:true,color:theme.gold});
  rect(s,"底栏分隔线",195,680,1,21,"#76979B");
  tx(s,"底栏说明",summary,213,669,1010,42,{size:21,color:theme.white});
}

// Editable cover typography over the approved warehouse artwork.
{
  const s=deck.slides.add();
  s.background.fill=c.dark;
  await picture(s,"cover-arc.png","仓库监控俯视与右侧局部火情的封面示意",0,0,1280,720);
  rect(s,"赛事条渐变衬底",77,121,332,49,graduate("#224B58/94","#224B58/10"));
  rect(s,"赛事条左侧金线",77,121,3,49,"#E8C889");
  rect(s,"赛事条下沿金线",77,169,332,1,graduate("#E8C889","#E8C889/0"));
  tx(s,"赛事名称","算法挑战赛决赛",94,121,300,48,{size:29,bold:true,color:"#F0E5CD"});
  await picture(s,"title-gold.png","浅金书写主标题 监控火情识别",56,175,707,236,"contain");
  tx(s,"封面副标题","高光复判与火焰空间保护",80,377,705,70,
     {font:"STSong",size:52,bold:true,color:"#F7F6EF"});
  rect(s,"副标题下方渐隐金线",80,462,495,1.5,graduate("#E6C888","#E6C888/0"));
  rect(s,"副标题下方亮金线",80,461,75,3,"#EBCD8F");
  s.speakerNotes.text="仓库监控画面为场景示意。金色书写主标题和背景分别是独立图片层。赛事名称和副标题是可编辑文字。";
}

// Section opener: the cooler chamfered glass scene is the companion reference.
{
  const s=deck.slides.add();
  s.background.fill=c.dark;
  await picture(s,"section-steel.png","蓝灰仓库取景框章节场景示意",0,0,1280,720);
  shade(s,"蓝灰章节渐隐罩层",78);
  tx(s,"章节小标题","研究方案",78,191,440,35,{size:24,bold:true,color:c.soft});
  tx(s,"章节标题","告警撤回与恢复",74,246,574,88,{size:57,bold:true,color:c.white});
  rect(s,"章节分隔线",78,356,92,2,"#73C1CA");
  tx(s,"章节说明","A1 高光复判与 C 火焰空间保护",78,384,560,46,{size:27,color:c.white});
  s.speakerNotes.text="章节页。蓝灰取景框背景来自选定的第二个设计方向，内容全部是可编辑文本。右侧为生成的场景示意。";
}


// Method page: four-stage decision route with two editable mechanism diagrams.
{
  const s=deck.slides.add();
  await chapter(s,"方案设计","火情告警如何撤回与恢复","21 视图初筛后，依次复判高光、核查光源，再检查火焰框");
  const stages=[
    {name:"视觉初筛",marker:"初判",line1:"固定 21 视图推理",line2:"原分 ≥ 0.55 进入复判"},
    {name:"高光复判",marker:"A1",line1:"高分近灰图压低高光",line2:"重跑 21 视图，低分撤回"},
    {name:"光源复判",marker:"光源",line1:"在原图定位灯光等亮区",line2:"按固定光源规则判断"},
    {name:"火焰空间保护",marker:"C",line1:"检查光源规则撤回图",line2:"两份权重的框一致则恢复"},
  ];
  for(const [i,q] of stages.entries()) {
    const x=52+300*i;
    const accent=i===1||i===3;
    rect(s,"流程框 "+q.name,x,196,276,160,"#FFFFFF",theme.edge,1);
    corners(s,"流程框切角 "+q.name,x,196,276,160,accent?"#477B7D":"#91AEB7",11);
    notched(s,"流程框标题色块 "+q.name,x,196,276,55,
      accent?graduate("#145460","#236E75"):graduate("#244D5D","#356372"));
    tx(s,"流程标识 "+q.name,q.marker,x+15,202,49,42,
      {size:q.marker.length===1?19:15,bold:true,color:theme.gold,align:"center"});
    rect(s,"流程标识分隔 "+q.name,x+69,211,1,24,"#8FB3BA");
    tx(s,"流程节点 "+q.name,q.name,x+81,200,181,48,
      {size:25,bold:true,color:theme.white});
    tx(s,"流程说明 "+q.name,q.line1,x+16,264,245,31,{size:20,bold:true});
    tx(s,"流程条件 "+q.name,q.line2,x+16,303,247,32,{size:18,color:theme.mid});
    if(i<stages.length-1) rect(s,"流程方向 "+q.name,x+282,264,13,11,"#8B744B","none",0,"rightArrow");
  }
  rect(s,"A1 机制深蓝底",52,384,568,252,graduate("#102E3C","#174A59"));
  corners(s,"A1 机制金色边",52,384,568,252,"#9C916B",16,2);
  tx(s,"A1 机制标题","高光压制前后｜无火样本 D424",73,400,520,36,
     {size:23,bold:true,color:theme.gold});
  rect(s,"A1 机制标题分隔",73,447,525,1,"#70979B/66");
  tx(s,"A1 压光前得分","0.994",74,460,169,67,{size:54,bold:true,color:theme.white});
  rect(s,"A1 得分变化箭头",259,486,52,18,theme.gold,"none",0,"rightArrow");
  tx(s,"A1 压光后得分","0.138",330,460,194,67,{size:54,bold:true,color:"#B4E8E1"});
  tx(s,"A1 压光前指标","原图得分",77,531,180,29,{size:19,color:"#D4E6E9"});
  tx(s,"A1 压光后指标","复评分低于 0.55，撤回",334,531,258,29,{size:18,color:"#D4E6E9"});
  rect(s,"A1 机制门槛衬底",68,577,536,43,"#071C27/54");
  tx(s,"A1 触发条件","触发条件  原分 ≥ 0.90，低色度像素 ≥ 98%",80,582,511,33,
    {size:18,color:"#F3F8F8"});
  rect(s,"C 机制白底",640,384,588,252,"#FFFFFF",theme.edge,1);
  corners(s,"C 机制青色边",640,384,588,252,"#51848A",16,2);
  tx(s,"C 机制标题","火焰框通过三项检查才恢复",662,400,546,36,
    {size:24,bold:true,color:theme.teal});
  rect(s,"C 机制标题分隔",662,447,544,1,"#B6D0D4");
  rect(s,"原最高分视图示意",663,467,220,114,"#E7F1F2","#85ABB3",1);
  corners(s,"最高分视图四角",663,467,220,114,"#528792",12);
  rect(s,"图示 第一份权重的火焰框",716,490,88,53,"#66A6AA/22","#28737B",2);
  rect(s,"图示 第二份权重的火焰框",739,504,91,53,"#DBB773/27","#9B783F",2);
  rect(s,"第一框中心",758,514,5,5,"#28737B","none",0,"ellipse");
  rect(s,"第二框中心",782,528,5,5,"#9B783F","none",0,"ellipse");
  tx(s,"最高分视图示意说明","原最高分视图 · 示意",665,586,218,27,{size:16,color:theme.muted,align:"center"});
  const checks=["至少两框置信度 ≥ 0.25","两框 IoU ≥ 0.30","两框中心均在原最高分视图内"];
  for(const [i,t] of checks.entries()){
    const y=468+i*44;
    rect(s,"C 检查条目 "+i,905,y+12,7,7,"#997B47","none",0,"diamond");
    tx(s,"C 恢复条件 "+i,t,922,y,283,32,{size:18,bold:i===0,color:theme.ink});
    if(i<checks.length-1) rect(s,"C 检查条目分隔 "+i,906,y+36,295,1,"#E0EAEB");
  }
  footer(s,"执行范围","A1 复评分低于 0.55 即结束。只有光源规则撤回的告警才进入 C。");
  s.speakerNotes.text="研究方案以纯 0.55 为初筛。A1 的低色度条件为 RGB 最大与最小通道差 ≤ 8。亮度 Y > 200 时施加 Y′ = 200 + 0.4 × (Y − 200)。D424 的原分 0.994089、A1 复评分 0.138462。光源定位使用 Grounding DINO。C 三份 N3 权重中至少两份给出满足条件的火焰框。数据源为 A_R1机制与方案筛选_20261124.md 和 CFZ决赛选版与答辩讲稿_20261124.md。";
}

// Evidence page: two comparable exhibits and a separate route to interpret them.
{
  const s=deck.slides.add();
  await chapter(s,"案例验证","同样的框一致性，两种告警结果","两张历史锚点均被光源规则撤回，C 对两张都恢复了告警");
  rect(s,"规则解读深蓝栏",52,195,245,429,graduate("#103440","#112C37",90));
  corners(s,"规则解读细金框",52,195,245,429,"#AC9871");
  tx(s,"规则解读标题","空间一致性",71,217,207,45,{size:29,bold:true,color:theme.white});
  rect(s,"规则解读金线",72,277,204,1,"#D8B974/78");
  const meaning=[
    ["光源规则撤回","两张图先判为无火"],
    ["两个种子框重合","两组配对均超过门槛"],
    ["C 恢复告警","再与人工标签比对"],
  ];
  for(const [i,[title,caption]] of meaning.entries()){
    const y=302+i*100;
    rect(s,"解读步骤定位 "+title,72,y+12,8,8,theme.gold,"none",0,"diamond");
    tx(s,"解读步骤 "+title,title,91,y,178,34,{size:20,bold:true,color:theme.white});
    tx(s,"解读步骤说明 "+title,caption,91,y+41,185,26,{size:17,color:"#CCE0E5"});
    if(i<2) rect(s,"解读步骤分隔 "+title,72,y+79,204,1,"#547781");
  }
  const cases=[
    {x:319,file:"case-C0017.png",alt:"C0017 灰度热像小火与模型框",title:"C0017  灰度小火",
      label:"人工标注 · 有火",result:"恢复真火告警",box:"0.953",line:"两个种子的检测框与小火位置一致。",accent:"#1F6267",tint:"#E0EFF0",cap:theme.gold},
    {x:784,file:"case-D724.png",alt:"D724 过曝路灯与模型框",title:"D724  过曝路灯",
      label:"人工标注 · 无火",result:"放回一条误报",box:"0.938",line:"两个种子的检测框都把路灯当成火焰。",accent:"#914929",tint:"#F2E8DE",cap:"#F2D2A7"},
  ];
  for(const q of cases){
    const x=q.x;
    rect(s,"案例图文底 "+q.title,x,195,444,429,"#FFFFFF","#B2C9CC",1);
    notched(s,"案例名深色框 "+q.title,x,195,444,54,graduate("#173E4D",q.accent));
    tx(s,"案例名 "+q.title,q.title,x+15,198,243,47,
       {size:24,bold:true,color:theme.white});
    tx(s,"案例标注 "+q.title,q.label,x+259,201,164,43,
       {size:16,bold:true,color:q.cap,align:"right"});
    rect(s,"监控窗口衬底 "+q.title,x+12,258,420,218,"#132B36");
    await picture(s,q.file,q.alt,x+13,259,418,216,"contain");
    corners(s,"监控窗口四角 "+q.title,x+12,258,420,218,"#88AFB0",15,2);
    rect(s,"定性与指标衬底 "+q.title,x+12,491,420,70,q.tint);
    rect(s,"结果标色 "+q.title,x+12,491,4,70,q.accent);
    tx(s,"定性结果 "+q.title,q.result,x+23,496,231,58,{size:27,bold:true,color:q.accent});
    rect(s,"配对数据分隔 "+q.title,x+270,505,1,42,"#A4BABD");
    tx(s,"配对 IoU 标签 "+q.title,"配对 IoU",x+284,497,132,22,{size:15,color:theme.mid,align:"center"});
    tx(s,"配对 IoU 数据 "+q.title,q.box,x+284,520,132,33,{size:26,bold:true,color:theme.ink,align:"center"});
    tx(s,"案例原因 "+q.title,q.line,x+20,573,409,34,{size:19,color:theme.ink});
  }
  tx(s,"证据图图例","原始回放叠图 · 彩色边框表示模型输出",319,628,909,25,
    {size:16,color:theme.muted});
  footer(s,"案例结论","多个种子会对同一处眩光产生一致响应，空间保护仍依赖检测器识别光源和火焰的能力。");
  s.speakerNotes.text="图源为 A_C跨场景验证_20261124/C/R0_anchors_02/both/n3/overlays/001.png 与 002.png。C0017 为灰度热像真火，配对 IoU 0.953026。D724 为无火路灯，配对 IoU 0.938402。标签与配对 IoU 来自 C_接手与复跑_20261124.md 的工程锚点表。这两张图展示 C 的独立工程锚点。";
}

// Results page: emphasis on the paired experiment with a native data table.
{
  const s=deck.slides.add();
  await chapter(s,"回放结果","历史组误报少 8 张，真火命中仍为 52 张",
    "A1 + C 相对纯 0.55 的逐图缓存回放");
  rect(s,"指标总览深蓝横带",52,195,1176,139,graduate("#0D2C3A","#205360"));
  corners(s,"指标总览边角",52,195,1176,139,"#A9986E",16,2);
  const kpis=[
    {label:"历史 284 图 · 误报张数",value:"43 → 35",color:theme.gold},
    {label:"历史 284 图 · 真火命中",value:"52 → 52",color:"#EAF6F6"},
    {label:"外部回顾 49 图",value:"逐图同判",color:"#BFE9E5"},
  ];
  for(const [i,q] of kpis.entries()){
    const x=74+385*i;
    if(i) rect(s,"指标列分隔 "+i,x-15,216,1,100,"#6D929A");
    tx(s,"指标名称 "+i,q.label,x,217,352,30,{size:19,color:"#E1F0F0",align:"center"});
    tx(s,"指标大字 "+i,q.value,x,252,352,58,{size:i<2?51:43,bold:true,color:q.color,align:"center"});
  }
  rect(s,"对照表小标题色标",52,352,7,23,"#A68B56");
  tx(s,"对照表小标题","分组指标与方案对照",69,346,631,36,{size:23,bold:true,color:theme.ink});
  const rows=[
    ["样本与指标","纯 0.55","A1","C","A1 + C","历史 0.55 + HSV"],
    ["历史 284 图加权 F1","0.5935","0.6074","0.6109","0.6219","0.6787"],
    ["外部回顾 49 图 F1","0.8571","0.8571","0.8571","0.8571","0.7600"],
    ["35 图诊断小火命中","24/26","24/26","23/26","23/26","0/26"],
  ];
  const table=s.tables.add({rows:4,columns:6,left:52,top:388,width:1176,height:216,
    values:rows,columnWidths:[270,158,136,136,181,295]});
  table.borders.assign({style:"solid",fill:"#C4D8DA",width:1});
  for(let r=0;r<rows.length;r++){
    table.rows[r].height=54;
    for(let ci=0;ci<rows[r].length;ci++){
      const cell=table.getCell(r,ci);
      cell.fill=r===0?(ci===4?"#266A72":"#244855"):
        (ci===4?"#CBE7E6":(ci===0?"#E9F2F3":(r%2?"#FFFFFF":"#F0F6F6")));
      cell.text.style={typeface:font,fontSize:ci===0?20:(r===0?21:24),
        color:r===0?theme.white:theme.ink,bold:r===0||ci===4,
        alignment:ci===0?"left":"center",verticalAlignment:"middle",
        insets:{left:ci===0?14:6,right:6,top:3,bottom:3},wrap:"none"};
    }
  }
  tx(s,"小火诊断口径","35 图诊断中的灰度小火来自同一场火。",53,616,1175,32,{size:18,color:theme.muted});
  footer(s,"评估范围","仍需按固定机位与火事件划分独立留出集，验证组合方案的表现。");
  s.speakerNotes.text="数据来自 CFZ答辩AC组合回放_20261124.json 与 CFZ决赛选版与答辩讲稿_20261124.md。历史版指标为历史 0.55 加整图 HSV。决赛提交包使用 0.963 加整图 HSV。历史组 A1+C 相对纯 0.55 减少 8 张误报，两者都命中 52 张真火。外部回顾 49 图上组合与纯 0.55 逐图同判。";
}

// Closing layout: high contrast, usable for conclusions or questions.
{
  const s=deck.slides.add();
  s.background.fill=c.dark;
  await picture(s,"cover-teal.png","仓库火情场景作为收尾页的右侧设计图",0,0,1280,720);
  shade(s,"青蓝收尾渐隐罩层",96);
  tx(s,"收尾标题","结论与后续验证",72,100,550,86,{size:53,bold:true,color:c.white});
  rect(s,"收尾强调线",74,211,114,2,"#72BCC4");
  tx(s,"第一组要点标题","当前证据",74,267,535,45,{size:28,bold:true,color:c.gold});
  tx(s,"第一组要点","组合可解释告警的撤回与恢复",74,324,535,44,{size:25,color:c.white});
  tx(s,"第二组要点标题","场景验证",74,434,535,45,{size:28,bold:true,color:c.gold});
  tx(s,"第二组要点","按监控机位和火事件隔离评估",74,491,535,44,{size:25,color:c.white});
  s.speakerNotes.text="收尾页或问答页模板。右侧为可更换的生成示意图，左侧全部为可编辑文本。";
}

const draftPath=path.join(build,"candidate.pptx");
await (await PresentationFile.exportPptx(deck)).save(draftPath);
for(const [i,s] of deck.slides.items.entries()){
  const blob=await deck.export({slide:s,format:"png",scale:1});
  await fs.writeFile(path.join(build,"preview-"+(i+1)+".png"),new Uint8Array(await blob.arrayBuffer()));
}
console.log("Exported", deck.slides.items.length, draftPath);



