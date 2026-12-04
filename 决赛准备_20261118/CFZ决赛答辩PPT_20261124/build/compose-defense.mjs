import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { FileBlob, Presentation, PresentationFile } from "@oai/artifact-tool";
import sharp from "sharp";

const project = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const build = path.join(project, "build", "defense");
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


function stage(s, label, detail, x, y, width, accent = false) {
  rect(s, label + " 节点", x, y, width, 69, accent ? "#DCEEEE" : "#FFFFFF", theme.edge, 1);
  rect(s, label + " 顶边", x, y, width, 3, accent ? "#317D81" : "#72929C");
  tx(s, label + " 名称", label, x + 10, y + 7, width - 20, 29,
    {size:22,bold:true,align:"center"});
  tx(s, label + " 说明", detail, x + 8, y + 37, width - 16, 24,
    {size:16,color:theme.mid,align:"center"});
}
function arrow(s, name, x, y) {
  rect(s,name,x,y,16,11,"#A08652","none",0,"rightArrow");
}

function evidenceTable(s, values, x, y, widths, heights, options = {}) {
  const table = s.tables.add({
    rows: values.length, columns: widths.length, left: x, top: y,
    width: widths.reduce((a,b) => a+b, 0), height: heights.reduce((a,b) => a+b, 0),
    values, columnWidths: widths
  });
  table.borders.assign({style:"solid",fill:"#C4D8DA",width:1});
  for (let row = 0; row < values.length; row++) {
    table.rows[row].height = heights[row];
    for (let col = 0; col < widths.length; col++) {
      const cell = table.getCell(row,col);
      const featured = col === options.featured;
      cell.fill = row === 0
        ? (featured ? "#266A72" : "#244855")
        : (featured ? "#D0E9E8" : col === 0 ? "#E7F1F2" : row % 2 ? "#FFFFFF" : "#F1F6F6");
      cell.text.style = {
        typeface:font,fontSize:row === 0 ? (options.headerSize ?? 18) : col === 0 ? 19 : 22,
        color:row === 0 ? theme.white : theme.ink,
        bold:row === 0 || featured,alignment:col === 0 ? "left" : "center",
        verticalAlignment:"middle",insets:{left:col === 0 ? 12 : 4,right:4,top:2,bottom:2},
        wrap:"none"
      };
    }
  }
  return table;
}

const research = path.join(project,"..","答辩算法证据_20261124");
async function readJson(file) {
  return JSON.parse((await fs.readFile(file,"utf8")).replace(/^\uFEFF/,""));
}
const views = await readJson(path.join(research,"视觉视图数量对照_20261124.json"));
const replay = await readJson(path.join(project,"..","CFZ答辩AC组合回放_20261124.json"));
const draftScript = await fs.readFile(path.join(project,"..","CFZ决赛选版与答辩讲稿_20261124.md"),"utf8");
const scriptSections = draftScript.split(/^## /m).slice(1,8).map(section => {
  const paragraphs = section.split(/\r?\n/).slice(1).map(line => line.trim());
  return paragraphs.filter(line => line && !line.startsWith("|")).map(line => line
    .replace(/ \[[^\]]+\]\([^)]*\)(?: · \[[^\]]+\]\([^)]*\))*/g,"")
    .replaceAll("**","")).filter(Boolean);
});
function speaker(slide, timing, paragraphs, evidence = []) {
  slide.speakerNotes.text = [
    timing, ...paragraphs, ...evidence.map(entry => "来源  " + entry)
  ].join("\n\n");
}
const sourceFile = path.join(project,"output","CFZ监控火情识别_答辩模板优化版_20261124.pptx");
const sourceDeck = await PresentationFile.importPptx(await FileBlob.load(sourceFile));
if (sourceDeck.slides.items.length !== 6) throw new Error("Unexpected template slide count.");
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
  speaker(s,"00:00–00:08  开场",["各位评委好。今天汇报监控火情识别和告警复核。","封面仓库火情为场景示意。"]);
}


// Use the approved chapter scene to introduce the task and its two error modes.
{
  const s=deck.slides.add();
  s.background.fill=c.dark;
  await picture(s,"section-steel.png","生成的仓库监控场景示意",0,0,1280,720);
  shade(s,"蓝灰章节渐隐罩层",88);
  tx(s,"应用问题","应用问题",78,147,470,38,{size:24,bold:true,color:c.soft});
  tx(s,"任务定义","单帧监控火情识别",74,199,608,82,{size:53,bold:true,color:c.white});
  rect(s,"章节分隔线",78,303,92,2,"#73C1CA");
  tx(s,"小火难点","远处小火只占很少像素",78,331,502,47,{size:29,color:c.white});
  tx(s,"灯光难点","路灯、车灯和反光容易触发误报",78,385,584,47,{size:29,color:c.white});
  tx(s,"场景说明","仓储监控场景示意",78,628,410,30,{size:17,color:"#C1DDE3"});
  speaker(s,"00:08–00:30  应用问题",[
    "我们要判断单张监控图里有没有火。远处小火只占很少的像素，路灯、车灯和反光却常形成显眼亮区。我们先用视觉模型发现小火，再用高光复判和火焰框保护修正告警。"
  ]);
}

// Visual training, with an editable architecture and supervision diagram.
{
  const s=deck.slides.add();
  await chapter(s,"方案设计","图像标签和火框共同监督训练",
    "V_official 将预训练 SigLIP 2 ViT-B/16 视觉塔适配到火情二分类");
  rect(s,"训练集深蓝框",52,196,351,333,graduate("#102E3C","#19525E",90));
  corners(s,"训练集金边",52,196,351,333,"#A9956D",16,2);
  tx(s,"训练集标题","官方训练数据",75,210,304,42,{size:25,bold:true,color:theme.gold});
  rect(s,"训练集横隔-1",75,263,305,1,"#68939B");
  tx(s,"训练图数量","1,100",75,275,165,64,{size:50,bold:true,color:theme.white});
  tx(s,"训练图数量单位","张图",239,289,136,42,{size:23,color:"#D7EDEF"});
  tx(s,"训练图标签分布","864 张有火，236 张无火",76,342,299,34,{size:19,color:"#D7EDEF"});
  rect(s,"训练集横隔-2",75,390,305,1,"#68939B");
  tx(s,"标注框数量","1,445",75,398,165,63,{size:50,bold:true,color:theme.white});
  tx(s,"标注框数量单位","个火焰框",239,413,138,42,{size:23,color:"#D7EDEF"});
  tx(s,"训练区域含义","火框裁剪保留周围上下文",76,470,299,34,{size:19,color:"#D7EDEF"});

  rect(s,"架构和训练白底",424,196,804,333,"#FFFFFF",theme.edge,1);
  notched(s,"架构标题色块",424,196,804,48,graduate("#193E50","#24646C"));
  tx(s,"架构标题","视觉编码与损失",443,200,338,40,{size:23,bold:true,color:theme.white});
  tx(s,"微调范围","微调最后 2 个视觉块与分类头，共 20 轮",762,201,444,38,
    {size:17,color:"#E6F2F2",align:"right"});
  stage(s,"SigLIP 2 视觉塔","ViT-B/16 编码视图",444,260,228);
  stage(s,"池化与归一化","池化特征做 L2 归一化",710,260,230);
  stage(s,"线性分类头","输出 1 个有火 logit",978,260,228,true);
  arrow(s,"视觉编码到池化",681,289);
  arrow(s,"池化到分类头",949,289);
  const supervision = [
    ["图像级 BCE","用图像标签监督最高分候选视图"],
    ["正 ROI 辅助 BCE","有火图按标注框裁剪正样本区域，损失权重 0.25"]
  ];
  for (const [index,[label,detail]] of supervision.entries()) {
    const y = 346 + index * 75;
    rect(s,label + " 分隔线",444,y,761,1,"#BDD1D3");
    tx(s,label + " 标题",label,450,y+13,208,44,{size:21,bold:true,color:theme.teal});
    tx(s,label + " 内容",detail,665,y+13,538,44,{size:20});
  }

  rect(s,"内部验证横栏",52,552,1176,90,"#DCEBED","#B5CDCE",1);
  tx(s,"内部验证口径","官方 1,100 图 · 来源隔离内部折外",74,560,445,33,
    {size:22,bold:true,color:theme.ink});
  tx(s,"内部验证门槛","使用当时选定的内部评估阈值",74,600,443,26,{size:18,color:theme.mid});
  for (const [index,[label,value]] of [["F1","0.9233"],["召回","0.9120"]].entries()) {
    const x=556+322*index;
    rect(s,label + " 验证分隔线",x,569,1,51,"#99B9BE");
    tx(s,label + " 验证标签",label,x+28,572,80,49,{size:22,color:theme.teal});
    tx(s,label + " 验证数值",value,x+111,564,175,64,{size:42,bold:true});
  }
  footer(s,"训练产物","折外验证完成后，用全部官方训练图拟合生产权重。");
  speaker(s,"00:30–01:40  视觉模型训练",scriptSections[1],[
    "比赛项目归档_20261017/01_最终模型与复现_20261017/docs/训练日志与算法说明_20261017.md",
    "达标候选B阶段生产交付与V_official后验登记_20261008.md",
    "SigLIP 2 原论文 https://arxiv.org/abs/2502.14786"
  ]);
}

// Inference and the measured cost of adding views, at the same fixed cutoff.
{
  const s=deck.slides.add();
  await chapter(s,"方案设计","21 视图多命中 14 张小火，也增加误报",
    "历史 284 图比较固定视图数量，使用相同权重与 0.55 初判门槛");
  stage(s,"1 张整图","EXIF 方向校正",52,196,200);
  stage(s,"4 个局部","60% 尺度",281,196,200);
  stage(s,"16 个局部","30% 尺度",510,196,200,true);
  const plus = [252,481];
  for (const x of plus) tx(s,"累加视图","＋",x,207,29,46,{size:22,bold:true,color:"#846D48",align:"center"});
  arrow(s,"各视图到同模型聚合",719,223);
  rect(s,"聚合深蓝框",744,196,484,69,graduate("#133C4C","#21636B"));
  tx(s,"聚合计算","最大 logit 经 sigmoid 得到初判分数",756,199,458,32,
    {size:21,bold:true,color:theme.white,align:"center"});
  tx(s,"空间输出","同时保存最高分窗口的位置",756,234,458,26,
    {size:17,color:"#DCF0EE",align:"center"});
  tx(s,"视图输入规格","每个视图等比缩放、补边至 384 × 384，再由同一模型打分。",
     53,274,1174,35,{size:19,color:theme.mid});

  tx(s,"视图对照说明","历史 284 图回放",52,321,611,40,{size:25,bold:true});
  const counts=views.groups.historical_D.metrics;
  const variants=["1","5","21"].map(key => counts[key]);
  const rows=[
    ["同图指标","1 视图","5 视图","21 视图"],
    ["小火命中",...variants.map(q => q.small_hits + "/" + q.small_total)],
    ["误报张数",...variants.map(q => String(q.fp))],
    ["真火命中",...variants.map(q => q.tp + "/" + (q.tp+q.fn))],
    ["不加权 F1",...variants.map(q => q.f1.toFixed(4))]
  ];
  evidenceTable(s,rows,52,368,[217,133,133,135],[48,49,49,49,49],{featured:3});

  rect(s,"单图得分深蓝底",698,327,530,285,graduate("#0E3544","#1C505D",90));
  corners(s,"单图得分金边",698,327,530,285,"#AC9567");
  tx(s,"单图得分标题","同一张图的分数变化",722,339,480,42,
    {size:24,bold:true,color:theme.gold});
  const examples=[
    ["T004 真小火（单事件诊断）",views.groups.diagnostic_35.rows.find(q => q.image_id === "T004"),"#B7E8E1"],
    ["D724 过曝路灯（历史组）",views.groups.historical_D.rows.find(q => q.image_id === "D724"),"#F3CE9F"]
  ];
  for (const [i,[label,example,accent]] of examples.entries()) {
    const y=386+98*i;
    rect(s,"单图分数分隔 " + label,723,y,480,1,"#60868F");
    tx(s,"样本名称 " + label,label,725,y+7,474,29,{size:18,color:"#D6E9EC"});
    tx(s,"仅整图 " + label,example.scores["1"].toFixed(3),725,y+38,150,45,
      {size:36,bold:true,color:theme.white});
    rect(s,"单图分数变化 " + label,888,y+53,41,16,theme.gold,"none",0,"rightArrow");
    tx(s,"21 视图 " + label,example.scores["21"].toFixed(3),947,y+38,149,45,
      {size:36,bold:true,color:accent});
  }
  tx(s,"对照数据口径","1、5、21 视图均按同一图的归档 logit 计算，不加权 F1 单独列示。",
    53,621,1175,28,{size:17,color:theme.muted});
  footer(s,"方法取舍","局部覆盖帮助找到小火，也会放大灯光响应，因此对初始告警增加复核。");
  speaker(s,"01:40–02:40  固定多视图推理",scriptSections[2],[
    "答辩算法证据_20261124/视觉视图数量对照_20261124.json",
    "答辩算法证据_20261124/视觉模型多视图召回与误报_20261124.png"
  ]);
}
// Method page: four-stage decision route with two editable mechanism diagrams.
{
  const s=deck.slides.add();
  await chapter(s,"方案设计","火情告警如何撤回与恢复","21 视图初筛后，依次复判高光、核查光源，再检查火焰框");
  const stages=[
    {name:"视觉初筛",marker:"初判",line1:"固定 21 视图推理",line2:"原分 ≥ 0.55 进入复判"},
    {name:"高光复判",marker:"A1",line1:"高分近灰图压低高光",line2:"重跑 21 视图，低分撤回"},
    {name:"光源复判",marker:"光源",line1:"Grounding DINO 定位光源",line2:"按固定几何规则复核亮区"},
    {name:"火焰空间保护",marker:"C",line1:"检查光源规则撤回图",line2:"两份权重的框满足条件才恢复"},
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
    tx(s,"流程说明 "+q.name,q.line1,x+16,264,245,31,{size:i===2?18:20,bold:true});
    tx(s,"流程条件 "+q.name,q.line2,x+16,303,247,32,{size:18,color:theme.mid});
    if(i<stages.length-1) rect(s,"流程方向 "+q.name,x+282,264,13,11,"#8B744B","none",0,"rightArrow");
  }
  rect(s,"A1 机制深蓝底",52,384,568,252,graduate("#102E3C","#174A59"));
  corners(s,"A1 机制金色边",52,384,568,252,"#9C916B",16,2);
  tx(s,"A1 机制标题","无火样本 D424 的压光对照",73,400,520,36,
     {size:23,bold:true,color:theme.gold});
  rect(s,"A1 机制标题分隔",73,447,525,1,"#70979B/66");
  const highScores=[
    ["原图","0.994","触发 A1",theme.white],
    ["整图压光","0.138","撤回告警","#B4E8E1"],
    ["只压最高分窗口","0.937","仍有告警","#F3D19E"]
  ];
  for(const [i,[label,score,status,color]] of highScores.entries()) {
    const x=74+177*i;
    if(i) rect(s,"压光比较分隔 "+i,x-7,467,1,92,"#60868F");
    tx(s,label+" 条件",label,x,455,163,30,{size:17,color:"#D9EAED",align:"center"});
    tx(s,label+" 分数",score,x,482,163,57,{size:40,bold:true,color,align:"center"});
    tx(s,label+" 判定",status,x,539,163,25,{size:17,color:"#D9EAED",align:"center"});
  }
  rect(s,"A1 机制门槛衬底",68,577,536,43,"#071C27/54");
  tx(s,"A1 触发条件","原分 ≥ 0.90，低色度像素 ≥ 98%，只压 Y > 200 的高光",80,582,511,33,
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
  const checks=["两个种子各出框，置信度 ≥ 0.25","两框 IoU ≥ 0.30","两框中心均在原最高分视图内"];
  for(const [i,t] of checks.entries()){
    const y=468+i*44;
    rect(s,"C 检查条目 "+i,905,y+12,7,7,"#997B47","none",0,"diamond");
    tx(s,"C 恢复条件 "+i,t,922,y,283,32,{size:18,bold:i===0,color:theme.ink});
    if(i<checks.length-1) rect(s,"C 检查条目分隔 "+i,906,y+36,295,1,"#E0EAEB");
  }
  footer(s,"执行范围","A1 复评分低于 0.55 即结束。只有光源规则撤回的告警才进入 C。");
  speaker(s,"02:40–03:35  A1 高光复判",[
    ...scriptSections[3],
    "补充规则。低色度定义为 RGB 通道极差 ≤ 8。Y 大于 200 时使用 Y′ = 200 + 0.4 × (Y − 200)。"
  ],["A长程探索_20261124/报告/A_R1机制与方案筛选_20261124.md"]);
}

// Evidence page: two comparable exhibits and a separate route to interpret them.
{
  const s=deck.slides.add();
  await chapter(s,"案例验证","C 恢复了灰度小火，也放回了路灯误报","光源复判先撤回两张工程锚点，C 用两份权重的火焰框配对复核");
  rect(s,"规则解读深蓝栏",52,195,245,429,graduate("#103440","#112C37",90));
  corners(s,"规则解读细金框",52,195,245,429,"#AC9871");
  tx(s,"规则解读标题","空间一致性",71,217,207,45,{size:29,bold:true,color:theme.white});
  rect(s,"规则解读金线",72,277,204,1,"#D8B974/78");
  const meaning=[
    ["光源规则撤回","两张初判告警均被撤回"],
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
  tx(s,"证据图图例","回放叠图：绿框为最高分视图，紫框为光源，火焰框按种子着色。",319,628,909,25,
    {size:16,color:theme.muted});
  footer(s,"另一类失败","P201 小火在三份 N3 权重下均无置信度达到 0.25 的框，告警未恢复。");
  speaker(s,"03:35–04:30  光源复判与 C 空间保护",scriptSections[4],[
    "A_C跨场景验证_20261124/C/C_接手与复跑_20261124.md",
    "同目录 R0_anchors_02/both/n3/overlays/001.png、002.png。C0017 配对 IoU 0.953026，D724 配对 IoU 0.938402。",
    "C_P201单图复核_20261124.md"
  ]);
}


// Five-way study on aligned cached predictions.
{
  const s=deck.slides.add();
  const historical=replay.groups.historical_D;
  const external=replay.groups.independent_49;
  const diagnostic=replay.groups.diagnostic_35;
  const variants=["pure_055","A","light","C","A_then_C"];
  const before=historical.unweighted.pure_055;
  const after=historical.unweighted.A_then_C;
  await chapter(s,"回放结果","历史组误报少 8 张，真火命中仍为 52 张",
    "研究消融使用同图缓存，初始告警门槛固定为 0.55");
  rect(s,"指标总览深蓝横带",52,194,1176,105,graduate("#0D2C3A","#205360"));
  corners(s,"指标总览边角",52,194,1176,105,"#A9986E",16,2);
  const kpis=[
    {label:"历史 284 图 · 误报张数",value:before.fp+" 降至 "+after.fp,color:theme.gold},
    {label:"历史 284 图 · 真火命中",value:after.tp+" / "+(after.tp+after.fn),color:"#EAF6F6"},
    {label:"外部回顾 49 图",value:"逐图同判",color:"#BFE9E5"}
  ];
  for(const [i,q] of kpis.entries()){
    const x=74+385*i;
    if(i) rect(s,"指标列分隔 "+i,x-15,211,1,72,"#6D929A");
    tx(s,"指标名称 "+i,q.label,x,203,352,29,{size:18,color:"#E1F0F0",align:"center"});
    tx(s,"指标大字 "+i,q.value,x,234,352,53,{size:i<2?39:33,bold:true,color:q.color,align:"center"});
  }
  const rows=[
    ["数据与指标","21 视图视觉初判","初判＋A1","初判＋只查光源","初判＋C","A1＋C 组合"],
    ["历史 284 图加权 F1",...variants.map(k=>historical.weighted[k].f1.toFixed(4))],
    ["历史 284 图误报",...variants.map(k=>String(historical.unweighted[k].fp))],
    ["历史 284 图真火命中",...variants.map(k=>String(historical.unweighted[k].tp))],
    ["外部回顾 49 图 F1",...variants.map(k=>external.unweighted[k].f1.toFixed(4))],
    ["35 图诊断小火命中",...variants.map(k=>diagnostic.unweighted[k].small_hits+"/"+diagnostic.small_fire)]
  ];
  evidenceTable(s,rows,52,318,[252,201,158,206,159,200],[48,45,45,45,45,45],{featured:5,headerSize:19});
  tx(s,"外部和诊断口径","外部回顾组的组合与视觉初判逐图同判。诊断小火来自同一火事件。",
    53,599,1174,38,{size:18,color:theme.mid});
  footer(s,"提交口径","正式提交采用 V_official 权重，判火需分数 ≥ 0.963 且整图有像素满足 HSV 条件。");
  speaker(s,"04:30–05:25  研究消融",[scriptSections[5][0],
    "历史组真火分母 57 张。仅查光源命中 38 张，加入 C 后命中 52 张。表中“初判＋C”包含固定光源复判和 N3 火焰框保护。外部回顾组为不加权 F1。35 图诊断有 26 张小火，来自同一事件，其中恢复的两张为近重复帧。",
    "正式决赛包采用 V_official、0.963 和整图 HSV。HSV 条件为整图任一像素满足（H ≤ 10 或 H ≥ 170）且 S ≥ 80、V ≥ 80。单图与目录自测 200/200 一致，29 张判火、171 张判无火。"
  ],["CFZ答辩AC组合回放_20261124.json","CFZ决赛提交基线锁定_20261124.json"]);
}

// Use image crops from the actual N3 replay figure, with editable captions and aggregate counts.
{
  const s=deck.slides.add();
  const replayPath=path.join(research,"N3全触发集窗口对照实跑_20261124.json");
  const runs=(await readJson(replayPath)).cases;
  const runCount=Object.keys(runs).length;
  const pairedCounts=(id,input) => {
    const arm=runs[id][input];
    const eligible=arm.eligible_per_seed.filter(count => count > 0).length;
    const iou=arm.detail.chosen?.iou;
    return "合格出框种子 " + eligible + "/" + arm.eligible_per_seed.length
      + (iou === undefined ? "" : "，IoU " + iou.toFixed(3));
  };
  const outcomeCounts=(group,fire,caption,accent) => {
    const cases=Object.values(runs).filter(q => q.source_group === group && q.fire_label === fire);
    const count=input => cases.filter(q => q[input].restore).length + "/" + cases.length;
    return {label:caption,full:count("full"),crop:count("crop"),accent};
  };
  await chapter(s,"回放结果",runCount+" 张触发图的对照支持保留整图 C",
    "同图、同权重、同门槛，只改变 N3 的输入范围");
  const figure=path.join(research,"N3窗口对照_路灯与小火_20261124.png");
  const cases=[
    {x:52, y:236, crop:[274,302,749,421], title:"D724 路灯 · 误恢复",
      detail:pairedCounts("D724","full"),accent:theme.orange},
    {x:428,y:236, crop:[1425,302,749,421], title:"D724 路灯 · 保持撤回",
      detail:pairedCounts("D724","crop"),accent:theme.teal},
    {x:52, y:439, crop:[372,875,553,421], title:"C0034 小火 · 恢复告警",
      detail:pairedCounts("C0034","full"),accent:theme.teal},
    {x:428,y:439, crop:[1523,875,553,421], title:"C0034 小火 · 未能恢复",
      detail:pairedCounts("C0034","crop"),accent:theme.orange}
  ];
  for(const [index,title] of ["N3 看整图","N3 看最高分窗口"].entries()){
    const x=52+376*index;
    notched(s,title + " 标题底",x,194,355,37,graduate("#153E4D","#24646C"));
    tx(s,title+" 标题",title,x+12,195,322,34,{size:21,bold:true,color:theme.white});
  }
  for(const q of cases){
    const [left,top,width,height]=q.crop;
    const shot=await sharp(figure).extract({left,top,width,height}).png().toBuffer();
    rect(s,q.title+" 监控衬底",q.x,q.y,355,126,"#112B36");
    s.images.add({blob:shot.buffer.slice(shot.byteOffset,shot.byteOffset+shot.byteLength),
      contentType:"image/png",alt:q.title+"，原始窗口实验回放叠图",fit:"contain",
      position:{left:q.x+4,top:q.y,width:347,height:126}});
    tx(s,q.title+" 样本",q.title,q.x,q.y+130,355,30,{size:20,bold:true,color:q.accent});
    tx(s,q.title+" 结果",q.detail,q.x,q.y+161,355,25,{size:17,color:theme.mid});
  }
  rect(s,"触发集汇总底色",807,194,421,430,graduate("#103440","#174954",90));
  corners(s,"触发集汇总金框",807,194,421,430,"#A89468");
  tx(s,"触发集汇总标题","两组共 "+runCount+" 张光源撤回图",830,208,369,40,
    {size:23,bold:true,color:theme.gold});
  const summary=[
    outcomeCounts("historical_D",1,"历史 21 图 · 真火恢复","#E3F1F1"),
    outcomeCounts("historical_D",0,"历史 21 图 · 放回误报","#F2D39D"),
    outcomeCounts("independent_49",1,"外部回顾 4 图 · 小火恢复","#F2D39D")
  ];
  tx(s,"统计整图列","整图",838,256,157,27,{size:16,color:"#C3E2E5",align:"center"});
  tx(s,"统计窗口列","最高分窗口",1020,256,178,27,{size:16,color:"#C3E2E5",align:"center"});
  for(const [index,q] of summary.entries()){
    const y=288+104*index;
    rect(s,q.label+" 分隔线",829,y,373,1,"#69939B");
    tx(s,q.label+" 标签",q.label,831,y+6,366,30,{size:18,color:"#D7EAEB",align:"center"});
    tx(s,q.label+" 整图",q.full,838,y+38,157,50,{size:33,bold:true,color:theme.white,align:"center"});
    tx(s,q.label+" 窗口",q.crop,1020,y+38,178,50,{size:33,bold:true,color:q.accent,align:"center"});
    rect(s,q.label+" 方向",1001,y+59,13,8,"#D9BA7B","none",0,"rightArrow");
  }
  tx(s,"窗口叠图图例","绿虚框为主模型最高分窗口，其他彩色框为置信度 ≥ 0.25 的 N3 输出。",
    53,628,1175,24,{size:16,color:theme.muted});
  footer(s,"方案选择","窗口避免了 D724 的误恢复。历史组多放回 1 张误报，外部回顾少恢复 1 张小火。");
  speaker(s,"05:25–06:05  窗口实跑",[
    ...scriptSections[5].slice(1),
    "备答。同图复跑 25 张，2 种输入 × 3 份权重，共 150 次前向。两个新增历史误报为 D411、D448，外部回顾未恢复样本为 C0034。"
  ],[
    "答辩算法证据_20261124/N3窗口对照_路灯与小火_20261124.png",
    "答辩算法证据_20261124/N3全触发集窗口对照实跑_20261124.json"
  ]);
}
// Closing layout: high contrast, usable for conclusions or questions.
{
  const s=deck.slides.add();
  s.background.fill=c.dark;
  await picture(s,"cover-teal.png","仓库火情场景作为收尾页的右侧设计图",0,0,1280,720);
  shade(s,"青蓝收尾渐隐罩层",96);
  tx(s,"收尾标题","结论与后续验证",72,100,550,86,{size:53,bold:true,color:c.white});
  rect(s,"收尾强调线",74,211,114,2,"#72BCC4");
  tx(s,"第一组要点标题","历史回放",74,267,535,45,{size:28,bold:true,color:c.gold});
  tx(s,"第一组要点","组合少报 8 张，真火仍命中 52 张",74,324,535,44,{size:25,color:c.white});
  tx(s,"第二组要点标题","下一步验证",74,434,535,45,{size:28,bold:true,color:c.gold});
  tx(s,"第二组要点","按独立机位和独立火事件评估",74,491,535,44,{size:25,color:c.white});
  tx(s,"下一步统计","记录触发数、灯光误报和小火漏报",74,535,555,38,{size:22,color:"#D7ECEF"});
  speaker(s,"06:05–06:30  总结与验证边界",scriptSections[6],[
    "CFZ决赛选版与答辩讲稿_20261124.md。讲稿末尾附评委问答。"
  ]);
}

const draftPath=path.join(build,"candidate.pptx");
await (await PresentationFile.exportPptx(deck)).save(draftPath);
for(const [i,s] of deck.slides.items.entries()){
  const blob=await deck.export({slide:s,format:"png",scale:1});
  await fs.writeFile(path.join(build,"preview-"+(i+1)+".png"),new Uint8Array(await blob.arrayBuffer()));
}
console.log("Exported", deck.slides.items.length, draftPath);
