import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import sharp from "sharp";
import { Presentation, PresentationFile } from "@oai/artifact-tool";

const project = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const prep = path.dirname(project);
const out = path.join(project,"output","答辩素材包_20261125");
const temp = path.join(project,"build","asset-kit");
const evidence = path.join(prep,"答辩算法证据_20261124");
const bg = (name) => path.join(out,"背景",name);
const sample = (name) => path.join(out,"真实样本",name);
const read = async (file) => JSON.parse((await fs.readFile(file,"utf8")).replace(/^\uFEFF/,""));
const views = await read(path.join(evidence,"视觉视图数量对照_20261124.json"));
const windowRun = await read(path.join(evidence,"N3全触发集窗口对照实跑_20261124.json"));
const replay = await read(path.join(prep,"CFZ答辩AC组合回放_20261124.json"));
const index = await read(sample("样本索引.json"));

const deck = Presentation.create({slideSize:{width:1280,height:720}});
const font = "Microsoft YaHei";
const c = {
  ink:"#102B38", mid:"#34525D", muted:"#526C75", paper:"#F2F7F7", white:"#FAFDFD",
  dark:"#0B2633", navy:"#113949", teal:"#176E73", tealLight:"#AFE2DE", slate:"#748E98",
  fold:"#CFDEDE", edge:"#A8C1C4", warm:"#A34D30", warmSoft:"#E7AB89",
  gold:"#E9CF96", bronze:"#886A39"
};
const noLine = {style:"solid",fill:"none",width:0};
const grad = (left,right,angleDeg=0) =>
  ({type:"gradient",gradientKind:"linear",angleDeg,stops:[{offset:0,color:left},{offset:100000,color:right}]});

function shape(slide,name,x,y,w,h,fill="none",stroke="none",sw=0,geometry="rect") {
  return slide.shapes.add({name,geometry,position:{left:x,top:y,width:w,height:h},fill,
    line:sw?{style:"solid",fill:stroke,width:sw}:noLine});
}
function text(slide,name,value,x,y,w,h,opts={}) {
  const item=shape(slide,name,x,y,w,h,"none","none",0,"textbox");
  item.text=String(value);
  item.text.style={
    typeface:opts.typeface??font,fontSize:opts.size??24,bold:opts.bold??false,color:opts.color??c.ink,
    alignment:opts.align??"left",verticalAlignment:"middle",insets:0,wrap:"none",autoFit:"none"
  };
  return item;
}
function rule(slide,name,x,y,w,color=c.edge) {
  shape(slide,name,x,y,w,1,color);
}
function arrow(slide,name,x,y,w=25,h=11,color=c.slate) {
  shape(slide,name,x,y,w,h,color,"none",0,"rightArrow");
}
function mark(slide,name,x,y,w,h,color) {
  shape(slide,name,x,y,w,h,"none",color,2.5);
}
async function image(slide,source,alt,x,y,w,h,fit="contain") {
  const bytes = typeof source==="string" ? await fs.readFile(source) : source;
  return slide.images.add({
    blob:bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength),
    contentType:typeof source==="string" && /\.jpe?g$/i.test(source)?"image/jpeg":"image/png",
    alt,fit,position:{left:x,top:y,width:w,height:h}
  });
}
async function crop(file,box) {
  const [left,top,right,bottom]=box;
  return sharp(await sharp(file).autoOrient().toBuffer())
    .extract({left,top,width:right-left,height:bottom-top}).png().toBuffer();
}
async function light(section,title,subtitle,titleStyle={}) {
  const slide=deck.slides.add();
  slide.background.fill=c.paper;
  await image(slide,bg("03_技术与数据_浅蓝灰货架.png"),"浅蓝灰仓储背景",0,0,1280,720,"cover");
  shape(slide,"青蓝顶边",0,0,1280,6,grad(c.dark,c.teal));
  shape(slide,"浅金章节线",64,55,32,2,c.bronze);
  text(slide,"章节",section,110,37,750,35,{size:18,bold:true,color:c.teal});
  text(slide,"标题",title,64,77,1150,65,{size:47,bold:true,...titleStyle});
  if (subtitle) text(slide,"副标题",subtitle,66,145,1145,34,{size:22,color:c.mid});
  return slide;
}
function foot(slide,value) {
  rule(slide,"页脚边线",64,654,1152);
  text(slide,"数据口径",value,65,664,1145,30,{size:17,color:c.muted});
}
function notes(slide,...lines) {
  slide.speakerNotes.text=lines.join("\n\n");
}
function table(slide,values,x,y,widths,heights,options={}) {
  const t=slide.tables.add({rows:values.length,columns:widths.length,left:x,top:y,
    width:widths.reduce((a,b)=>a+b,0),height:heights.reduce((a,b)=>a+b,0),values,columnWidths:widths});
  t.borders.assign({style:"solid",fill:"#C5D7D8",width:1});
  values.forEach((row,i)=>{
    t.rows[i].height=heights[i];
    row.forEach((_,j)=>{
      const cell=t.getCell(i,j);
      const emphasized=j===options.emphasized;
      cell.fill=i===0 ? (emphasized?c.teal:c.navy) : emphasized ? "#D3EBE9" : j===0 ? "#E7F0F0" : "#FFFFFF";
      cell.text.style={typeface:font,fontSize:i===0?options.headSize??18:options.valueSize??20,
        bold:i===0||emphasized,color:i===0?c.white:c.ink,alignment:j===0?"left":"center",
        verticalAlignment:"middle",insets:{left:j===0?11:4,right:4,top:2,bottom:2},wrap:"none"};
    });
  });
  return t;
}
function column(slide,{x,y,w,h,title,categories,series,max,step,format="0",legend=false,labelSize=18}) {
  return slide.charts.add("bar",{
    position:{left:x,top:y,width:w,height:h},
    title,titlePlacement:"aboveChart",
    titleTextStyle:{typeface:font,fontSize:23,bold:true,fill:c.ink},
    categories,series:series.map(q=>({...q,valuesFormatCode:format})),hasLegend:legend,
    legend:{position:"top",overlay:false,textStyle:{typeface:font,fontSize:16,fill:c.mid}},
    barOptions:{direction:"column",grouping:"clustered",gapWidth:82,varyColors:false},
    chartFill:"none",chartLine:noLine,plotAreaFill:"none",plotAreaLine:noLine,
    xAxis:{textStyle:{typeface:font,fontSize:17,fill:c.mid},line:{style:"solid",fill:c.edge,width:1}},
    yAxis:{min:0,max,majorUnit:step,numberFormatCode:format==="0.000"?"0.0":"0",
      textStyle:{typeface:font,fontSize:15,fill:c.muted},majorGridlines:{style:"solid",fill:"#D3E2E3",width:1},line:noLine},
    dataLabels:{showValue:true,position:"outEnd",numberFormatCode:format,numberFormatSourceLinked:false,
      textStyle:{typeface:font,fontSize:labelSize,bold:true,fill:c.ink}}
  });
}
function samplePath(id) {
  return sample(index.research_images.find(q=>q.id===id).file);
}


const smallFireRecord=index.research_images.find(q=>q.id==="D296");
const smallFireScores=views.groups.historical_D.rows.find(q=>q.image_id===smallFireRecord.id);
const smallFireFile=sample(smallFireRecord.file);
const smallFireCrop=await crop(smallFireFile,smallFireRecord.highest_view_box);

async function smallFireOriginal(slide,frame) {
  const [iw,ih]=smallFireRecord.pixel_size;
  const [l,t,r,b]=smallFireRecord.highest_view_box;
  await image(slide,smallFireFile,"预赛测试图 D296 原图，人工复核为室内小火",frame.x,frame.y,frame.w,frame.h);
  mark(slide,"原图上的最高分窗口",frame.x+l*frame.w/iw,frame.y+t*frame.h/ih,
    (r-l)*frame.w/iw,(b-t)*frame.h/ih,"#F7C56C");
}

{
  const s=await light("模型训练","整图和局部共同训练视觉模型",null,
    {typeface:"STZhongsong",size:49,bold:false,color:"#102D3D"});
  const artDir=path.join(out,"架构图","训练插图");
  const source=index.official_images.find(q=>q.id==="20260116_fs_sjt_00089.jpg");
  const file=sample(source.file);
  const [iw,ih]=source.pixel_size;
  const [left,top,bw,bh]=source.official_coco_boxes_xywh[0];
  const cx=left+bw/2,cy=top+bh/2;
  const roi=[Math.max(0,Math.floor(cx-.75*bw)),Math.max(0,Math.floor(cy-.75*bh)),
    Math.min(iw,Math.ceil(cx+.75*bw)),Math.min(ih,Math.ceil(cy+.75*bh))];

  rule(s,"标题下分隔",64,157,1152,"#BCCFD3");
  text(s,"训练输入分区","监督输入",64,176,264,34,{size:18,bold:true,color:c.teal});
  text(s,"损失分区","损失计算",650,176,225,34,{size:18,bold:true,color:c.teal});
  text(s,"右栏组名","真实训练样本",920,176,296,34,{size:18,bold:true,color:c.teal});

  async function inputLane({title,art,y,lines}) {
    shape(s,title+" 浅影",66,y+4,264,144,"#D9E8EA/76");
    shape(s,title+" 底",64,y,264,144,"#FFFFFF/93",c.edge,1);
    shape(s,title+" 左边线",64,y,3,144,c.teal);
    text(s,title+" 名称",title,79,y+10,232,37,{size:23,bold:true,color:c.teal});
    await image(s,path.join(artDir,art),title+" 的示意插图",74,y+52,112,81);
    lines.forEach((line,i)=>text(s,title+" 说明 "+i,line,192,y+57+i*28,130,24,
      {size:16,color:c.mid,bold:i===0}));
  }

  function lossLane({title,y,lines}) {
    shape(s,title+" 浅影",652,y+4,225,144,"#D9E8EA/70");
    shape(s,title+" 底",650,y,225,144,"#FFFFFF/90",c.edge,1);
    text(s,title+" 名称",title,667,y+18,193,38,{size:24,bold:true,color:c.teal});
    rule(s,title+" 分隔线",668,y+64,185,"#CCDCDD");
    lines.forEach((line,i)=>text(s,title+" 说明 "+i,line,668,y+77+i*27,191,26,
      {size:17,color:c.mid}));
  }

  await inputLane({title:"图像级监督",art:"01_图像级监督.png",y:219,
    lines:["整图与局部窗","图像级标签"]});
  await inputLane({title:"火框辅助监督",art:"02_火框辅助监督.png",y:403,
    lines:["围绕官方火框","裁取正 ROI"]});

  shape(s,"共享分类器底",365,219,252,328,grad(c.navy,c.teal,90));
  shape(s,"共享分类器顶线",365,219,252,3,"#9ABFC5");
  text(s,"共享模型小标题","两路共用",383,232,216,31,
    {size:18,bold:true,color:"#B8D9DF",align:"center"});
  text(s,"共享模型名称","火情分类器",383,267,216,48,
    {size:32,bold:true,color:c.white,align:"center"});
  await image(s,path.join(artDir,"03_共享分类器.png"),"共享火情分类器的特征和单输出示意",
    382,317,216,117);
  rule(s,"共享模型细节分隔",387,441,207,"#61929B");
  text(s,"视觉塔","SigLIP 2 ViT-B/16",383,453,216,32,
    {size:21,bold:true,color:c.white,align:"center"});
  text(s,"特征处理","池化、L2 归一化",383,487,216,23,
    {size:16,color:"#DDEFF0",align:"center"});
  text(s,"分类头","单输出线性分类头",383,514,216,22,
    {size:16,color:"#DDEFF0",align:"center"});

  lossLane({title:"图像级 BCE",y:219,
    lines:["取最高分视图","按图像级标签计算损失"]});
  lossLane({title:"正 ROI BCE",y:403,
    lines:["用裁剪图的有火标签","计算局部辅助损失"]});

  for(const [index,y] of [285,469].entries()) {
    arrow(s,"第 "+(index+1)+" 路输入进入共享模型",335,y,23,10,c.teal);
    arrow(s,"第 "+(index+1)+" 路模型输出进入损失",622,y,22,10,c.teal);
  }

  shape(s,"加权损失浅底",64,578,811,59,"#E5F0F0",c.edge,1);
  text(s,"总训练损失","训练损失 = 图像级 BCE ＋ 0.25 × 正 ROI BCE",
    80,586,775,43,{size:23,bold:true,color:c.ink});

  shape(s,"真实样本区分栏线",895,180,1,457,"#AFC8CB");
  const frame={x:920,y:219,w:296,h:166.5};
  await image(s,file,"官方训练样本原图 20260116_fs_sjt_00089.jpg",frame.x,frame.y,frame.w,frame.h);
  mark(s,"原图的官方火框",frame.x+left*frame.w/iw,frame.y+top*frame.h/ih,
    bw*frame.w/iw,bh*frame.h/ih,"#F7C16A");
  text(s,"原图火框图例","原图 · 金框为官方标注",920,393,296,29,
    {size:16,color:c.mid});
  shape(s,"真实 ROI 暗底",920,433,151,116,c.dark);
  await image(s,await crop(file,roi),"真实训练时使用的火框上下文裁剪",
    924,437,143,108);
  text(s,"实际训练 ROI","训练 ROI",1084,456,130,27,
    {size:20,bold:true,color:c.teal});
  text(s,"实际训练 ROI 上下文","保留周围背景",1084,492,130,26,
    {size:16,color:c.mid});

  notes(s,
    "讲解先顺着两路监督走，必要时指右侧的真实样本。21 个候选视图由整图及固定局部窗口构成，图像级 BCE 由最高 logit 视图承接。正 ROI 来自有火图的官方框，裁剪时保留上下文，用有火标签计算辅助 BCE，其权重为 0.25。",
    "共享主模型为 SigLIP 2 ViT-B/16，池化并 L2 归一化后由单输出线性头给出有火 logit。生产拟合只更新末 2 个视觉块和分类头，共 20 轮、2,760 次优化更新。训练完成后固定权重，用于单帧推断。",
    "备答数据。官方训练图 1,100 张（864 张有火、236 张无火），共 1,445 个官方火焰框。右图 20260116_fs_sjt_00089.jpg 在训练清单内，金框约占原图 0.17%。",
    "三张模块小图为 ImageGen 示意。右侧原图、金框和裁剪来自训练资料。",
    "来源  答辩架构定稿_20261125/README.md、official1100/train_coco.json、logs/training/train_manifest.json、local_visual_adaptation_20261006/data.py");
}

{
  const s=await light("单帧推断","从监控画面到最终火情判定",
    "同一张监控原图依次经过多视图初判、高光复判与光源复判。光源撤回后再检查火焰框。");
  const artDir=path.join(out,"架构图","流程插图");
  const stages=[
    {x:64,w:242,title:"多视图视觉初判",art:"01_多视图视觉初判.png",accent:c.navy,lines:[
      "原图与两种尺度的局部窗","共 21 视图，取最高分 p","同时保留最高分窗口"]},
    {x:376,w:225,title:"高光复判",art:"02_高光复判.png",accent:c.teal,lines:[
      "高分、近灰图才触发","只降低高光区域的亮度","用同一分类器重新打分"]},
    {x:674,w:223,title:"光源复判",art:"03_光源复判.png",accent:c.navy,lines:[
      "Grounding DINO Tiny","定位光源并匹配显著亮区","检查与光源分离的高分窗"]},
    {x:968,w:248,title:"火焰空间保护",art:"04_火焰空间保护.png",accent:c.teal,lines:[
      "YOLO11n 在原图上提框","至少两份权重给出重合框","两框中心都在原最高分窗内"]}
  ];

  for(const q of stages) {
    shape(s,q.title+" 淡影",q.x+2,212,q.w,294,"#D8E7E9/72");
    shape(s,q.title+" 说明底",q.x,207,q.w,294,"#FFFFFF/96",c.edge,1);
    shape(s,q.title+" 标题底",q.x,207,q.w,45,q.accent);
    text(s,q.title+" 模块名",q.title,q.x+12,210,q.w-24,39,
      {size:23,bold:true,color:c.white,align:"center"});
    shape(s,q.title+" 插图区衬底",q.x+1,252,q.w-2,146,"#EAF3F4");
    await image(s,path.join(artDir,q.art),q.title+" 的流程示意插图",
      q.x+9,257,q.w-18,136);
    rule(s,q.title+" 图文分隔",q.x+14,401,q.w-28,"#C7DADB");
    q.lines.forEach((line,i)=>text(s,q.title+" 要点 "+i,line,q.x+10,410+i*26,q.w-20,25,
      {size:17,bold:i===0,color:i===0?c.ink:c.mid,align:"center"}));
  }

  const transitions=[
    {name:"初判达标进入高光复判",from:306,to:376,lines:["p ≥ 0.55"]},
    {name:"通过或跳过高光复判",from:601,to:674,lines:["通过","或未触发"]},
    {name:"光源撤回进入火焰空间保护",from:897,to:968,lines:["光源撤回"]}
  ];
  for(const t of transitions) {
    const mx=(t.from+t.to)/2;
    t.lines.forEach((line,i)=>text(s,t.name+" 条件 "+i,line,mx-33,
      (t.lines.length===1?326:306)+i*20,66,22,
      {size:15,bold:true,color:c.teal,align:"center"}));
    arrow(s,t.name,mx-21,354,42,12,c.teal);
  }

  function down(name,cx,y,h,color=c.slate) {
    shape(s,name,cx-5,y,10,h,color,"none",0,"downArrow");
  }
  function exit(name,condition,label,x,positive=false,split=false) {
    down(name+" 出口箭头",x,split?520:501,split?34:53,positive?c.teal:c.slate);
    text(s,name+" 判定条件",condition,x-58,557,116,29,
      {size:17,color:c.mid,align:"center"});
    shape(s,name+" 标签底",x-53,592,106,37,positive?"#D7EEE8":"#E3ECED");
    text(s,name+" 标签",label,x-51,593,102,34,
      {size:21,bold:true,color:positive?"#135B55":c.ink,align:"center"});
  }
  exit("初判结束","p < 0.55","无火 0",185);
  exit("高光复判撤回","复评分 < 0.55","撤回 0",489);
  exit("光源复判保留","光源规则保留","有火 1",786,true);
  shape(s,"保护模块分支主干",1091,501,2,20,c.slate);
  shape(s,"保护模块分叉横线",1028,519,126,2,c.slate);
  exit("火焰框配对通过","配对合格","恢复 1",1028,true,true);
  exit("火焰框配对未通过","无合格配对","无火 0",1154,false,true);

  foot(s,"最终输出是图像级判定。1 表示发出告警，0 表示无告警。插图为流程示意。");
  notes(s,
    "沿四个模块依次讲解。视觉初判使用固定后的火情分类器（内部登记名 V_official）。单帧经 EXIF 转正，各视图等比补边至 384×384。视图组成是整图 1 个、60% 局部 4 个、30% 局部 16 个。取最大 logit 做 sigmoid 得原分 p，并保留原最高分窗口。",
    "高光复判（A1）触发需 p ≥ 0.90 且近灰像素 ≥ 98%。低色度指 RGB 最大通道与最小通道之差 ≤ 8。只处理 Y > 200 的像素，复评分 ≥ 0.55 或未触发高光复判，均继续检查光源。",
    "光源复判用 Grounding DINO Tiny 定位灯、车灯、窗等光源，匹配显著亮区并检查分离的高分视图。有独立火情证据时可保留。",
    "火焰空间保护（C）只看被光源撤回的原图。三份冻结的 YOLO11n 权重中至少两份各出一个置信度 ≥ 0.25 的框，两框 IoU ≥ 0.30，且中心均在初判原最高分窗口内，才恢复。其余输出 0。",
    "四张小插图由 ImageGen 生成，用于解释操作。实验数值见后面的复判效果页。",
    "来源  答辩架构定稿_20261125/README.md");
}

{
  const s=await light("多视图实测","同一张小火图，21 视图补回了漏报",
    "预赛测试图 D296 · 人工复核为有火（小火）");

  const panels=[
    {x:64,heading:"单视图 · 只看整图",key:"1",fill:"#E7EEF0",tone:c.ink},
    {x:672,heading:"21 视图 · 展示最高分局部",key:"21",fill:"#D9EDE8",tone:"#135B55"}
  ];
  for(const panel of panels) {
    const x=panel.x;
    rule(s,panel.heading+" 顶线",x,200,544,panel.tone);
    text(s,panel.heading+" 栏目",panel.heading,x,207,544,34,{size:24,bold:true,color:panel.tone});
    const frame={x,y:250,w:544,h:306};
    if(panel.key==="1") {
      await smallFireOriginal(s,frame);
    } else {
      await image(s,smallFireCrop,"放大预赛测试图 D296 的最高分视图，火苗在地面盆内",
        frame.x,frame.y,frame.w,frame.h);
    }

    shape(s,panel.heading+" 结果底色",x,568,544,67,panel.fill);
    const value=smallFireScores.scores[panel.key];
    const prediction=smallFireScores.predictions[panel.key];
    text(s,panel.heading+" 分数名称","视觉评分",x+14,589,93,25,
      {size:17,color:c.mid});
    text(s,panel.heading+" 分数",value.toFixed(3),x+105,578,153,49,
      {size:36,bold:true,color:panel.tone});
    shape(s,panel.heading+" 结果分界",x+255,583,1,36,"#ADC5C7");
    text(s,panel.heading+" 告警判定",prediction?"判为有火 · 命中":"判为无火 · 漏报",
      x+273,581,251,42,{size:23,bold:true,color:panel.tone});
  }
  arrow(s,"整图到最高分局部",621,395,36,13,c.bronze);
  foot(s,"同一模型，视觉初判阈值 0.55。右图为整图金框对应的最高分窗口。");
  const m=views.groups.historical_D.metrics;
  notes(s,"同一张预赛测试图 D296，人工复核为小火。分数来自同一套模型的已归档逐视图 logit。单视图仅使用整图，0.003945 < 0.55，判为无火（漏报）。21 视图取最大 logit 后做 sigmoid，0.998590 ≥ 0.55，判为有火（命中）。",
    "右图是原图的真实最高分局部裁剪 [448,252,1024,576]，裁剪为 576×324，无超分处理。左侧金框仅用于定位展示。这里的判定口径为视觉初判，后续告警复判另行说明。",
    "备答汇总。历史 284 图的 1、5、21 视图分别命中 "+["1","5","21"].map(k=>m[k].small_hits).join("、")+" 张小火，同组标注小火共 "+m["21"].small_total+" 张。",
    "来源  视觉视图数量对照_20261124.json，光源定位复判实施_20261124/A/R1_b_handoff_01/A_D284_recheck.jsonl");
}

{
  const historical=replay.groups.historical_D;
  const external=replay.groups.independent_49;
  const diag=replay.groups.diagnostic_35;
  const keys=["pure_055","A","light","C","A_then_C"];
  const s=await light("研究消融","历史 284 图误报 43 降至 35",
    "A1＋C 组合与视觉初判都命中 52 张真火。");
  column(s,{x:64,y:195,w:852,h:219,title:"各方案逐图判定结果",
    categories:["视觉初判","＋A1","＋只查光源","＋C","A1＋C"],
    series:[
      {name:"真火命中",values:keys.map(k=>historical.unweighted[k].tp),fill:c.teal},
      {name:"误报",values:keys.map(k=>historical.unweighted[k].fp),fill:c.warm}
    ],max:65,step:20,legend:true,labelSize:16});
  rule(s,"局部结论分隔",946,227,269);
  text(s,"仅光源代价","38 张",946,235,268,53,{size:39,bold:true,color:c.warm});
  text(s,"仅光源命中说明","只查光源时真火命中",947,291,265,28,{size:18,color:c.mid});
  rule(s,"C 贡献分隔",946,331,269);
  text(s,"加入 C 后命中","52 张",946,335,268,53,{size:39,bold:true,color:c.teal});
  text(s,"C 恢复说明","加入 C 后的真火命中",947,386,265,27,{size:18,color:c.mid});
  const rows=[
    ["指标","21 视图视觉初判","初判＋A1","初判＋只查光源","初判＋C","A1＋C 组合"],
    ["历史 284 图加权 F1",...keys.map(k=>historical.weighted[k].f1.toFixed(4))],
    ["历史 284 图误报",...keys.map(k=>String(historical.unweighted[k].fp))],
    ["历史 284 图真火命中",...keys.map(k=>String(historical.unweighted[k].tp))],
    ["外部回顾 49 图 F1",...keys.map(k=>external.unweighted[k].f1.toFixed(4))],
    ["35 图诊断小火命中",...keys.map(k=>diag.unweighted[k].small_hits+"/"+diag.small_fire)]
  ];
  table(s,rows,64,423,[257,194,160,199,158,184],[34,35,35,35,35,35],
    {emphasized:5,headSize:17,valueSize:18});
  foot(s,"研究初判阈值 0.55。35 图诊断的小火来自同一火事件。");
  notes(s,"五组使用逐图缓存。外部回顾 F1 为不加权，组合与视觉初判逐图同判。历史 284 图真火共 57 张。",
    "建议主讲可只用上方柱图或只用下方表，按最终汇报节奏择一。来源  CFZ答辩AC组合回放_20261124.json");
}

{
  const s=deck.slides.add();
  s.background.fill=c.dark;
  await image(s,bg("02_开场与章节_蓝灰取景框.png"),"仓储监控设计背景",0,0,1280,720,"cover");
  shape(s,"可读性遮罩",0,0,1280,720,grad("#0A2534/98","#102D3A/76"));
  shape(s,"章节金线",64,57,35,2,c.gold);
  text(s,"应用动机","开场证据",111,40,430,33,{size:18,bold:true,color:c.gold});
  text(s,"样张主标题","为什么优先解决小火漏报",64,78,1150,67,
    {size:49,bold:true,color:c.white});
  text(s,"漏报统计","21 / 46",60,198,506,143,{size:109,bold:true,color:c.gold});
  text(s,"统计注释第一行","早期 N3 的 46 张漏报里",64,349,518,40,{size:25,bold:true,color:c.white});
  text(s,"统计注释第二行","21 张归为小火、远处或遮挡",64,392,518,40,{size:25,bold:true,color:c.white});
  rule(s,"动机段分隔",64,471,471,"#6B8E96");
  text(s,"开场承接","尽早发现小火，给值守核查留出时间",64,488,490,49,
    {size:22,color:"#DDEFF1"});
  const frame={x:610,y:177,w:606,h:340.875};
  await smallFireOriginal(s,frame);
  mark(s,"整图边框",frame.x,frame.y,frame.w,frame.h,"#7BA2AB");
  const inset={x:906,y:468,w:292,h:164.25};
  shape(s,"局部图暗衬",inset.x-4,inset.y-4,inset.w+8,inset.h+8,"#0B2633");
  await image(s,smallFireCrop,"D296 金框局部放大，盆内可见火苗",inset.x,inset.y,inset.w,inset.h);
  mark(s,"金框局部边缘",inset.x,inset.y,inset.w,inset.h,c.gold);
  text(s,"样本来源","预赛测试图 D296",610,533,278,35,{size:20,bold:true,color:c.white});
  text(s,"火情标签","人工复核为有火（小火）",610,571,278,32,{size:18,color:"#D3E7EA"});
  text(s,"局部提示","右图放大原图金框区域",610,606,278,28,{size:17,color:c.gold});
  text(s,"开场资料脚注","左侧来自早期来源隔离评估。右侧为预赛测试图单例回放。",
    64,663,1153,29,{size:17,color:"#C3DFE3"});
  notes(s,"建议口播：小火持续漏报，值守就可能错过尽早核查的机会。早期 N3 漏报 46 张，AI 视查把其中 21 张归为小火、远处或遮挡。我们因此在训练里保留整图，也增加局部视图。",
    "D296 是组委会预赛测试图中的小火回放，人工复核为有火（小火）。原图 1920×1080，右下角是金框对应的真实最高分局部裁剪。后续多视图实测页展示这张图的评分和初判。",
    "来源  AI视觉复审清单与结论_20261001.md、视觉视图数量对照_20261124.json、A_D284_recheck.jsonl");}

{
  const s=await light("案例对照","两框高度重合，仍可能认错路灯",
    "光源规则先撤回这两张告警，C 检查空间一致性后都恢复了告警。");
  const frames=[
    {x:64,id:"C0017",title:"C0017  灰度小火",label:"人工标签  有火",decision:"恢复真火告警",score:"0.953",color:c.teal},
    {x:652,id:"D724",title:"D724  过曝路灯",label:"人工标签  无火",decision:"放回一张误报",score:"0.938",color:c.warm}
  ];
  for(const q of frames) {
    const w=562;
    rule(s,q.title+" 小标题线",q.x,202,w,q.color);
    text(s,q.title+" 小标题",q.title,q.x,209,341,43,{size:28,bold:true,color:q.color});
    text(s,q.title+" 人工标签",q.label,q.x+352,211,210,40,{size:18,color:c.mid,align:"right"});
    shape(s,q.title+" 取景暗底",q.x,258,w,293,c.dark);
    await image(s,samplePath(q.id),q.title+" 原始回放叠图",q.x+2,260,w-4,289);
    text(s,q.title+" 判定结果",q.decision,q.x,555,340,62,{size:32,bold:true,color:q.color});
    text(s,q.title+" IoU 名称","配对 IoU",q.x+343,565,97,44,{size:18,color:c.mid,align:"right"});
    text(s,q.title+" IoU 值",q.score,q.x+448,556,113,60,{size:31,bold:true,align:"right"});
  }
  foot(s,"绿框是主模型最高分窗口，紫框是光源。火焰框按 N3 种子着色。");
  notes(s,"对照图来自工程锚点。两样本均是光源规则先撤回，C 又恢复。C0017 人工标签有火，D724 人工标签无火。",
    "来源  A_C跨场景验证_20261124/C/C_接手与复跑_20261124.md，以及同目录 R0_anchors_02/both/n3/overlays/001.png、002.png");
}

{
  const s=await light("复判实验证据","压光幅度与窗口范围对照",
    "D424 用于解释 A1 的输入干预。窗口回放用于解释 C 的输入取舍。");
  const q={x:64,w:544};
  column(s,{x:q.x,y:194,w:q.w,h:252,title:"D424 压光前后的图像分数",
    categories:["原图","整图压光","仅压最高分窗"],max:1.18,step:.25,format:"0.000",
    series:[{name:"图像分数",values:[.994089,.138462,.937211],fill:c.slate,
      points:[{idx:1,fill:c.teal},{idx:2,fill:c.warm}]}]});
  await image(s,samplePath("D424"),"D424 原图和整图压光实跑对照",q.x,454,q.w,161);
  shape(s,"试验间界线",627,195,1,422,c.edge);
  text(s,"窗口表标题","N3 改看最高分窗口的影响",654,205,560,38,{size:23,bold:true});
  const count=(group,label,input)=>{
    const matches=Object.values(windowRun.cases).filter(v=>v.source_group===group && v.fire_label===label);
    return matches.filter(v=>v[input].restore).length+"/"+matches.length;
  };
  const stats=[
    ["被光源撤回的 25 图","原图 C","最高分窗口"],
    ["历史组真火恢复",count("historical_D",1,"full"),count("historical_D",1,"crop")],
    ["历史组误报放回",count("historical_D",0,"full"),count("historical_D",0,"crop")],
    ["外部回顾小火恢复",count("independent_49",1,"full"),count("independent_49",1,"crop")]
  ];
  table(s,stats,654,253,[240,150,170],[42,43,43,43],{headSize:17});
  text(s,"窗口试验翻转案例","D724 路灯保持撤回，C0034 小火未能恢复。",654,451,558,40,
    {size:20,bold:true,color:c.ink});
  text(s,"窗口结论","全组多放回 1 张历史误报，少恢复 1 张外部小火。",654,501,558,39,
    {size:20,color:c.mid});
  text(s,"输入选择","因此研究方案保留整图 C。",654,552,558,41,{size:22,bold:true,color:c.teal});
  foot(s,"A1 撤回门槛为 0.55。C 窗口回放固定权重、置信度和 IoU 门槛。");
  notes(s,"D424 是无火图。使用同一模型重算，整图干预得 0.138462，窗口干预得 0.937211。",
    "窗口对照使用 21 张历史触发图和 4 张外部回顾触发图，分别跑原图和最高分窗口。套件附 D724 与 C0034 的对照叠图。",
    "来源  A_R1机制与方案筛选_20261124.md、N3全触发集窗口对照实跑_20261124.json");
}

{
  const s=await light("复判效果","高光和光源复判改变了哪些告警",
    "单图干预解释高光为何影响分数，历史组消融量化光源复判的得失。");
  const equalLuma=await read(path.join(prep,"答辩算法证据_20261125","A_同平均亮度对照_20261125.json"));
  const d424=equalLuma.cases.find(q=>q.id==="D424");
  const history=replay.groups.historical_D.unweighted;

  rule(s,"高光复判栏线",64,206,553,c.teal);
  rule(s,"光源复判栏线",663,206,553,c.teal);
  shape(s,"两类证据分界",637,215,1,409,"#B9CED0");
  text(s,"高光标题","高光复判（A1）",64,214,545,40,{size:28,bold:true});
  text(s,"高光作用","定向压光，检查模型高分是否依赖亮斑。",64,257,545,27,
    {size:18,color:c.mid});
  await image(s,samplePath("D424"),"D424 无火亮斑，左为原图，右为整图上定向压光后的结果",
    64,294,553,166);
  text(s,"高光图片说明","D424 无火样本 · 左为原图，右为定向压光",65,466,548,23,
    {size:16,color:c.muted});

  const scores=[
    {label:"原图",p:d424.raw.score},
    {label:"整图变暗",p:d424.equal_mean_control.score},
    {label:"只压高光 · 撤回",p:d424.a1_transform.score,emphasized:true}
  ];
  for(const [i,q] of scores.entries()) {
    const x=64+i*182;
    if(i) shape(s,"高光分数分隔 "+i,x-2,504,1,63,"#C1D5D7");
    text(s,q.label+" 分数",q.p.toFixed(3),x+3,493,174,47,
      {size:33,bold:true,color:q.emphasized?c.teal:c.ink,align:"center"});
    text(s,q.label+" 方式",q.label,x+3,543,174,27,
      {size:17,color:q.emphasized?c.teal:c.mid,align:"center",bold:q.emphasized});
  }
  text(s,"平均亮度对应","两种处理后平均亮度均约 79.16。",64,588,553,30,
    {size:18,color:c.mid});

  text(s,"光源标题","光源复判",663,214,545,40,{size:28,bold:true});
  text(s,"光源作用","若亮区能由光源解释，且缺少独立火情证据，可撤回告警。",
    663,258,554,28,{size:18,color:c.mid});
  text(s,"光源消融口径","历史 284 图 · 视觉初判与只查光源对照",
    663,306,553,28,{size:18,bold:true,color:c.teal});
  const results=[
    {label:"误报",before:history.pure_055.fp,after:history.light.fp,color:c.teal},
    {label:"真火命中",before:history.pure_055.tp,after:history.light.tp,color:c.warm}
  ];
  for(const [i,q] of results.entries()) {
    const y=346+i*77;
    rule(s,q.label+" 横线",663,y,553,"#C4D8D8");
    text(s,q.label+" 名称",q.label,665,y+9,184,57,{size:23,bold:true});
    text(s,q.label+" 初判值",String(q.before),863,y+8,98,57,
      {size:34,bold:true,align:"center"});
    arrow(s,q.label+" 变化方向",967,y+29,39,12,q.color);
    text(s,q.label+" 光源值",String(q.after),1024,y+8,118,57,
      {size:35,bold:true,color:q.color,align:"center"});
  }
  shape(s,"火焰空间保护结果底",663,527,553,83,grad(c.navy,c.teal));
  text(s,"火焰空间保护结果名称","加入火焰空间保护（C）",680,537,520,28,
    {size:19,bold:true,color:"#C8E6E5"});
  text(s,"火焰空间保护结果数值","真火命中回到 "+history.C.tp+" 张",680,568,520,33,
    {size:25,bold:true,color:c.white});

  foot(s,"D424 为单图机制对照。历史 284 图为同一批图的研究消融，统一从 0.55 视觉初判起算。");
  notes(s,
    "D424 的整图等比例变暗与定向压高光处理，两幅图平均灰度分别约 79.158 和 79.163。复评分分别为 0.995 和 0.138。图上展示的是原图与定向压光处理，整图变暗的控制组分数列在中间。",
    "历史 284 图只查光源的消融与 21 视图初判相比，误报从 43 到 36，真火命中从 52 到 38。加入原图 C 后真火命中为 52、误报为 38。该对照不含 A1，组合结果另见五组消融页。",
    "来源  答辩算法证据_20261125/A_同平均亮度对照_20261125.json、CFZ答辩AC组合回放_20261124.json、三路免训练实验_20261124/A_高光压缩/pairs/D424_pair.png");
}

await (await PresentationFile.exportPptx(deck)).save(path.join(temp,"素材组件_候选.pptx"));
console.log("Asset components exported:",deck.slides.items.length);









