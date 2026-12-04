import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import sharp from "sharp";
import { Presentation, PresentationFile } from "@oai/artifact-tool";

const project = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const prep = path.dirname(project);
const out = path.join(project,"output","答辩素材包_20261125");
const temp = path.join(project,"build","defense-mainline");
const projectAsset = (name) => path.join(project,"assets",name);
const evidence = path.join(prep,"答辩算法证据_20261124");
const bg = (name) => path.join(out,"背景",name);
const sample = (name) => path.join(out,"真实样本",name);
const read = async (file) => JSON.parse((await fs.readFile(file,"utf8")).replace(/^\uFEFF/,""));
const views = await read(path.join(evidence,"视觉视图数量对照_20261124.json"));
const fullReplayDir = path.join(prep,"答辩研究_1200图组合回放_20261125");
const fullReplay = await read(path.join(fullReplayDir,"result_1200.json"));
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
  const s=deck.slides.add();
  s.background.fill=c.dark;
  await image(s,projectAsset("cover-arc.png"),"仓储监控俯视场景与右侧局部火情",0,0,1280,720,"cover");
  shape(s,"赛事条渐变衬底",77,121,332,49,grad("#224B58/94","#224B58/10"));
  shape(s,"赛事条左侧金线",77,121,3,49,"#E8C889");
  shape(s,"赛事条下沿金线",77,169,332,1,grad("#E8C889","#E8C889/0"));
  text(s,"赛事名称","算法挑战赛决赛",94,121,300,48,{size:29,bold:true,color:"#F0E5CD"});
  await image(s,projectAsset("title-gold.png"),"浅金书写主标题 监控火情识别",56,175,707,236);
  text(s,"封面副标题","多视图视觉初判与分级告警复核",80,374,721,71,
    {typeface:"STSong",size:45,bold:true,color:"#F7F6EF"});
  shape(s,"副标题下方渐隐金线",80,462,495,1.5,grad("#E6C888","#E6C888/0"));
  shape(s,"副标题下方亮金线",80,461,75,3,"#EBCD8F");
  notes(s,"主讲 00:00–00:08",
    "今天汇报的是监控火情识别。模型从一张监控图中判断是否发出火情告警。",
    "封面仓库画面为场景示意。");
}


{
  const s=deck.slides.add();
  s.background.fill=c.dark;
  await image(s,bg("02_开场与章节_蓝灰取景框.png"),"仓储监控设计背景",0,0,1280,720,"cover");
  shape(s,"可读性遮罩",0,0,1280,720,grad("#0A2534/98","#102D3A/76"));
  shape(s,"章节金线",64,57,35,2,c.gold);
  text(s,"应用动机","赛题引入",111,40,430,33,{size:18,bold:true,color:c.gold});
  text(s,"样张主标题","为什么优先解决小火漏报",64,78,1150,67,
    {size:49,bold:true,color:c.white});
  text(s,"漏报统计","21 / 46",60,198,506,143,{size:109,bold:true,color:c.gold});
  text(s,"统计注释第一行","早期检测基线的 46 张漏报里",64,349,518,40,{size:25,bold:true,color:c.white});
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
  notes(s,"主讲 00:08–00:48","输入是一张监控图，输出火情告警供值守人员核查。要争取早一点发现距离远、面积小或者被货物遮挡的火点。","建议口播：小火持续漏报，值守就可能错过尽早核查的机会。早期 N3 漏报 46 张，AI 视查把其中 21 张归为小火、远处或遮挡。我们因此在训练里保留整图，也增加局部视图。",
    "D296 是组委会预赛测试图中的小火回放，人工复核为有火（小火）。原图 1920×1080，右下角是金框对应的真实最高分局部裁剪。后续多视图实测页展示这张图的评分和初判。",
    "来源  AI视觉复审清单与结论_20261001.md、视觉视图数量对照_20261124.json、A_D284_recheck.jsonl");}


{
  const s=await light("方案总览","训练与单帧告警流程",null);
  shape(s,"训练概览浅底",64,153,1152,38,"#E3EFF0",c.edge,1);
  text(s,"训练概览标签","模型训练",78,157,111,30,{size:18,bold:true,color:c.teal});
  text(s,"训练概览","整图与火框监督训练 SigLIP 2 火情分类器，固定权重后用于单帧推断。",192,157,1000,30,{size:18,color:c.mid});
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
  notes(s,"主讲 00:48–01:08","先训练一个整图和局部共用的火情分类器。推断时先找出画面内的高分视图，再按条件检查过曝高光和光源。只有被光源规则撤回的原图，才进入火焰框复核。",
    "沿四个模块依次讲解。视觉初判使用固定后的火情分类器（内部登记名 V_official）。单帧经 EXIF 转正，各视图等比补边至 384×384。视图组成是整图 1 个、60% 局部 4 个、30% 局部 16 个。取最大 logit 做 sigmoid 得原分 p，并保留原最高分窗口。",
    "高光复判（A1）触发需 p ≥ 0.90 且近灰像素 ≥ 98%。低色度指 RGB 最大通道与最小通道之差 ≤ 8。只处理 Y > 200 的像素，复评分 ≥ 0.55 或未触发高光复判，均继续检查光源。",
    "光源复判用 Grounding DINO Tiny 定位灯、车灯、窗等光源，匹配显著亮区并检查分离的高分视图。有独立火情证据时可保留。",
    "火焰空间保护（C）只看被光源撤回的原图。三份冻结的 YOLO11n 权重中至少两份各出一个置信度 ≥ 0.25 的框，两框 IoU ≥ 0.30，且中心均在初判原最高分窗口内，才恢复。其余输出 0。",
    "四张小插图由 ImageGen 生成，用于解释操作。实验数值见后面的复判效果页。",
    "来源  答辩架构定稿_20261125/README.md");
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

  notes(s,"主讲 01:08–01:50","监控画面里的一小簇火容易被背景吞没。整图分支学完整画面里的火情标签，局部分支用官方火框裁出带上下文的火焰区，两路共同训练一套 SigLIP 2 火情分类模型。",
    "讲解先顺着两路监督走，必要时指右侧的真实样本。21 个候选视图由整图及固定局部窗口构成，图像级 BCE 由最高 logit 视图承接。正 ROI 来自有火图的官方框，裁剪时保留上下文，用有火标签计算辅助 BCE，其权重为 0.25。",
    "共享主模型为 SigLIP 2 ViT-B/16，池化并 L2 归一化后由单输出线性头给出有火 logit。生产拟合只更新末 2 个视觉块和分类头，共 20 轮、2,760 次优化更新。训练完成后固定权重，用于单帧推断。",
    "备答数据。官方训练图 1,100 张（864 张有火、236 张无火），共 1,445 个官方火焰框。右图 20260116_fs_sjt_00089.jpg 在训练清单内，金框约占原图 0.17%。",
    "三张模块小图为 ImageGen 示意。右侧原图、金框和裁剪来自训练资料。",
    "来源  答辩架构定稿_20261125/README.md、official1100/train_coco.json、logs/training/train_manifest.json、local_visual_adaptation_20261006/data.py");
}


{
  const s=await light("视觉模型验证","来源隔离验证单独评估视觉模型",
    "以来源分组，逐折用留出来源打分，再合并计算图像级指标。");
  const stats=[
    {x:64,w:347,value:"1,100",label:"张官方训练图",meta:"来源隔离内部折外验证"},
    {x:448,w:340,value:"0.9233",label:"F1",meta:"图像级有火／无火"},
    {x:825,w:391,value:"0.9120",label:"召回率",meta:"检出的有火图占标注有火图的比例"}
  ];
  for(const [i,q] of stats.entries()){
    rule(s,q.label+" 顶线",q.x,234,q.w,i===0?c.bronze:c.teal);
    text(s,q.label+" 数值",q.value,q.x,274,q.w,104,
      {size:i===0?77:70,bold:true,color:i===0?c.ink:c.teal});
    text(s,q.label+" 名称",q.label,q.x+3,387,q.w-6,44,{size:30,bold:true});
    text(s,q.label+" 说明",q.meta,q.x+4,449,q.w-8,32,{size:17,color:c.mid});
  }
  shape(s,"验证口径底",64,536,1152,82,"#E8F2F1",c.edge,1);
  text(s,"验证口径","来源隔离的折外评分覆盖 1,100 图，使用训练记录中登记的视觉阈值。",
    84,552,1112,48,{size:23,bold:true});
  notes(s,"主讲 01:50–02:03",
    "先说明视觉模型曾在官方 1,100 张训练图上按来源做内部折外验证。F1 约 0.9233，召回率约 0.9120。随后会切到同一历史组中固定阈值的多视图对照。",
    "备答。该数字来自来源隔离内部折外预测，视觉阈值为 0.014730332884937525，生产权重随后用全量训练图拟合。",
    "来源  达标候选B阶段生产交付与V_official后验登记_20261008.md");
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
  notes(s,"主讲 02:03–02:26","预赛真实监控图 D296。对照同一模型和同一阈值，看整图与 21 个视图给它的分数和判定。","同一张预赛测试图 D296，人工复核为小火。分数来自同一套模型的已归档逐视图 logit。单视图仅使用整图，0.003945 < 0.55，判为无火（漏报）。21 视图取最大 logit 后做 sigmoid，0.998590 ≥ 0.55，判为有火（命中）。",
    "右图是原图的真实最高分局部裁剪 [448,252,1024,576]，裁剪为 576×324，无超分处理。左侧金框仅用于定位展示。这里的判定口径为视觉初判，后续告警复判另行说明。",
    "备答汇总。历史 284 图的 1、5、21 视图分别命中 "+["1","5","21"].map(k=>m[k].small_hits).join("、")+" 张小火，同组标注小火共 "+m["21"].small_total+" 张。",
    "来源  视觉视图数量对照_20261124.json，光源定位复判实施_20261124/A/R1_b_handoff_01/A_D284_recheck.jsonl");
}



{
  const s=await light("多视图消融","局部视图突出小火，也会放大亮斑",
    "同一模型、同一批历史 284 图、固定视觉初判阈值 0.55。");
  const m=views.groups.historical_D.metrics;
  const key=["1","5","21"];
  const categories=["1 视图","5 视图","21 视图"];
  text(s,"窗口配置","1 张整图 ＋ 4 个 60% 局部 ＋ 16 个 30% 局部",
    64,184,803,40,{size:23,bold:true,color:c.teal});
  column(s,{x:64,y:234,w:388,h:337,title:"小火命中（共 27 张）",categories,max:32,step:8,
    series:[{name:"小火命中",values:key.map(q=>m[q].small_hits),fill:c.teal}]});
  column(s,{x:467,y:234,w:383,h:337,title:"误报张数",categories,max:50,step:10,
    series:[{name:"误报",values:key.map(q=>m[q].fp),fill:c.warm}]});

  shape(s,"路灯案例深色底",879,207,337,364,grad(c.dark,c.navy,90));
  text(s,"路灯案例标题","D724 过曝路灯",900,230,294,49,{size:26,bold:true,color:c.gold});
  text(s,"路灯真实标签","人工标签为无火",900,285,294,32,{size:19,color:"#DAEDEF"});
  const d=views.groups.historical_D.rows.find(q=>q.image_id==="D724");
  for(const [i,q] of [{label:"仅整图",key:"1"},{label:"21 视图",key:"21"}].entries()){
    const y=334+i*107;
    rule(s,q.label+" 案例分隔",900,y,294,"#678B94");
    text(s,q.label+" 案例名称",q.label,900,y+12,137,53,
      {size:19,color:"#DAEDEF"});
    text(s,q.label+" 案例评分",d.scores[q.key].toFixed(3),1033,y+4,155,66,
      {size:39,bold:true,color:i?c.warmSoft:c.white,align:"right"});
  }

  const hits=m["21"].small_hits-m["1"].small_hits;
  const fp=m["21"].fp-m["1"].fp;
  text(s,"视图效果摘要","多命中 "+hits+" 张小火，也增加 "+fp+" 张误报。",
    64,589,1150,42,{size:26,bold:true});
  foot(s,"每个版本都使用同一组视图分数，取对应视图的最大值。");
  notes(s,"主讲 02:26–03:00",
    "同一张图只改变视图范围。1、5、21 个视图分别找到 10、17、24 张小火，分母都是 27。误报也从 7 增到 24 再到 43。最大分聚合同时让小火和强光有更大机会出现高分。",
    "D724 是已核验的过曝路灯。仅整图约 0.003，21 个视图约 0.983。下一页用一张近红外成像示例解释暗背景中的强灯如何变成白斑。",
    "来源  答辩算法证据_20261124/视觉视图数量对照_20261124.json");
}


{
  const s=await light("高光复判（A1）","白斑会抬高分数，压高光再复判",
    "暗背景里的强灯会过曝成白斑。对高分近灰图，只压高光，再用原模型重算。");
  const luma=await read(path.join(prep,"答辩算法证据_20261125","A_同平均亮度对照_20261125.json"));
  const d=luma.cases.find(q=>q.id==="D424");
  const pool=await read(path.join(prep,"A长程探索_20261124","运行","A_方案汇总_historical_1200_20261124.json"));
  const a1=pool.schemes.A1;

  rule(s,"成像示例顶线",64,197,405,c.bronze);
  rule(s,"对照证据顶线",504,197,712,c.teal);
  text(s,"成像标题","近红外夜视的局部过曝",64,204,401,35,{size:23,bold:true});
  text(s,"对照标题","D424 无火图 · 控制整体亮度",504,204,706,35,{size:23,bold:true});
  const camera={x:64,y:248,w:405,h:227.8125};
  await image(s,path.join(prep,"A_C跨场景验证_20261124","数据","images","T027.png"),
    "NIRPed 近红外夜视图，顶部灯光变成几乎无内部纹理的白斑",
    camera.x,camera.y,camera.w,camera.h);
  mark(s,"夜视白斑提示",camera.x+775/1280*camera.w,camera.y+1,125/1280*camera.w,62/720*camera.h,c.gold);
  text(s,"成像说明","金框内是过曝灯光，内部纹理难辨。",64,481,405,37,{size:18,bold:true,color:c.mid});
  text(s,"NIRPed 署名","NIRPed · Dai 等 · CC BY 4.0",64,519,405,28,{size:16,color:c.muted});

  await image(s,samplePath("D424"),"D424 无火图的原图和只压高光后的实测对照",
    504,246,712,181);
  text(s,"D424 图注","画面对照为原图与只压高光。两种处理后平均亮度均约 79.16。",
    505,431,710,28,{size:16,color:c.mid});
  const scores=[
    {label:"原图",value:d.raw.score,tone:c.ink},
    {label:"整图等比例变暗",value:d.equal_mean_control.score,tone:c.ink},
    {label:"只压高光 · 撤回",value:d.a1_transform.score,tone:c.teal}
  ];
  for(const [i,q] of scores.entries()){
    const x=504+i*238;
    if(i) shape(s,"高光分数间隔 "+i,x,470,1,76,"#B5CDCF");
    text(s,q.label+" 评分",q.value.toFixed(3),x+7,462,219,55,
      {size:39,bold:true,color:q.tone,align:"center"});
    text(s,q.label+" 处理",q.label,x+7,520,219,30,
      {size:18,color:q.tone,align:"center"});
  }

  shape(s,"历史样本池浅底",64,578,1152,58,"#E2F0EF",c.edge,1);
  text(s,"历史样本池","历史回放样本池 "+pool.members.toLocaleString("en-US")+" 张",
    84,586,414,40,{size:21,bold:true});
  text(s,"触发与撤回数量",a1.entered+" 张进入压光复判  →  撤回 "+a1.dropped_below_055+" 条告警",
    538,586,655,40,{size:23,bold:true,color:c.teal});
  foot(s,"高分近灰图触发条件为原分 ≥ 0.90、低色度像素 ≥ 98%。复评分低于 0.55 时撤回。");
  notes(s,"主讲 03:00–04:00",
    "夜里暗背景与强灯共存，灯的细节容易饱和成一个白斑。左侧是近红外成像示例 T027。视觉模型可能对这种亮区给出很高分，因此只对高分且近灰的图，只压亮度 Y 大于 200 的高光，用同一模型再看一遍。",
    "D424 经确认无火。原分 0.994。两个处理后的平均亮度约 79.16，整图变暗仍为 0.995，只压高光降至 0.138，跨过了撤回线。",
    "历史回放样本池是统一的 1,200 张。A1 已筛完，43 张触发压光，10 条告警撤回。备答记录显示这 10 张中 4 张由人工判无火、6 张仅 AI 判无火。整池组合回放在结果页统一呈现。",
    "成像示例：Dai 等，NIRPed，CC BY 4.0，Data20210120185719_447431N850F12.png，https://github.com/XiaobiaoDai/NIRPed，金框为展示标记。",
    "来源  A_同平均亮度对照_20261125.json、A_方案汇总_historical_1200_20261124.json、CFZ 项目交接 03 A 路记录");
}

{
  const s=await light("光源复判与火焰空间保护","光源规则撤回后，再用火焰框复核",
    "Grounding DINO Tiny 定位光源。光源撤回的原图才进入三份冻结 YOLO11n 复核。");
  const luma=await read(path.join(prep,"答辩算法证据_20261125","A_同平均亮度对照_20261125.json"));
  const d=luma.cases.find(q=>q.id==="D724");
  const panels=[
    {x:64,heading:"D724 · 过曝路灯",actual:"人工标签为无火",asset:"case-D724.png",accent:c.warm,
      line:d.raw.score.toFixed(3)+" → "+d.a1_transform.score.toFixed(3)+"，压光后仍告警",
      middle:"回原图定位路灯，光源规则撤回",outcome:"重合框 IoU 0.938，误恢复告警"},
    {x:662,heading:"C0017 · 灰度小火",actual:"人工标签为有火",asset:"case-C0017.png",accent:c.teal,
      line:"光源规则误撤真小火",middle:"在原图上复核重合的火焰框",
      outcome:"火焰框 IoU 0.953，恢复真火告警"}
  ];
  for(const q of panels){
    rule(s,q.heading+" 顶线",q.x,196,554,q.accent);
    text(s,q.heading+" 名称",q.heading,q.x,203,343,43,{size:26,bold:true,color:q.accent});
    text(s,q.heading+" 真值",q.actual,q.x+357,204,196,39,{size:18,color:c.mid,align:"right"});
    shape(s,q.heading+" 图框深底",q.x,253,554,232,c.dark);
    await image(s,projectAsset(q.asset),q.heading+" 的实跑预测叠图",q.x+1,254,552,230);
    text(s,q.heading+" 前序状态",q.line,q.x,494,552,32,{size:19,bold:true,color:c.ink});
    text(s,q.heading+" 原图复核",q.middle,q.x,531,552,30,{size:18,color:c.mid});
    text(s,q.heading+" 恢复结论",q.outcome,q.x,574,552,48,{size:22,bold:true,color:q.accent});
  }
  foot(s,"恢复需至少两份权重各有置信度 ≥ 0.25 的框，配对 IoU ≥ 0.30，两框中心均在原最高分窗口内。");
  notes(s,"主讲 04:00–05:04",
    "压光不是每次都能去掉误报。D724 是过曝路灯，0.983 降到约 0.745，仍然超过 0.55，只能回到原图查光源。Grounding DINO Tiny 定位灯光，匹配显著亮区并检查有无分离高分视图。",
    "光源规则能撤回 D724，也会误撤部分真小火，所以下一步只看光源撤回的原图，由三份冻结 YOLO11n 提取火焰框，用置信度、重合度和原最高分窗口一起决定是否恢复。",
    "C0017 的真小火因符合配对规则被恢复。D724 的路灯也骗过了两个检测模型，错误地得到高度重合的框，所以这一张误恢复。P201 在配对之前就失败，三个种子都没有达到置信度 0.25 的框。",
    "来源  答辩架构定稿_20261125/README.md、A_同平均亮度对照_20261125.json、C_接手与复跑_20261124.md、P201 单图复核记录");
}


{
  const s=await light("组合回放","误报少 19 张，新增 2 张小火漏报",
    "同一批 1,200 张历史图比较五组方案，视觉初判阈值均为 0.55。");
  const { images, uncertain, metrics }=fullReplay.full;
  const keys=["visual","A1","light","C","A1_plus_C"];
  const first=metrics.visual;
  const final=metrics.A1_plus_C;
  const fx=(metric)=>keys.map(k=>String(metrics[k][metric]));
  const small=(q)=>q.small_hits+"/"+q.small_total;
  if(keys.some(k=>metrics[k].scored!==images-uncertain)) throw new Error("Replay scoring denominators differ.");

  shape(s,"回放结果横带",64,194,1152,123,grad(c.dark,c.navy));
  const kpis=[
    {label:"误报",value:first.fp+" → "+final.fp,tone:c.gold},
    {label:"真火命中",value:first.tp+" → "+final.tp,tone:c.white},
    {label:"小火命中",value:small(first)+" → "+small(final),tone:c.warmSoft}
  ];
  for(const [i,q] of kpis.entries()){
    const x=64+i*384;
    if(i) shape(s,q.label+"左侧分隔",x,211,1,84,"#668893");
    text(s,q.label+"名称",q.label,x+13,205,357,30,
      {size:19,color:"#DCECF0",align:"center"});
    text(s,q.label+"数值",q.value,x+16,239,352,64,
      {size:i===2?40:46,bold:true,color:q.tone,align:"center"});
  }

  const rows=[
    ["回放指标","21 视图初判","初判＋A1","初判＋光源","初判＋光源＋C","完整组合"],
    ["真火命中",...fx("tp")],
    ["误报",...fx("fp")],
    ["小火命中",...keys.map(k=>small(metrics[k]))],
    ["未加权 F1",...keys.map(k=>metrics[k].f1.toFixed(4))]
  ];
  table(s,rows,64,344,[233,194,176,182,170,197],[43,43,43,43,43],
    {emphasized:5,headSize:18,valueSize:20});
  shape(s,"A1结果底",64,580,1152,52,"#E5F0F0",c.edge,1);
  text(s,"A1单独复盘","A1 单独少报 10 张，原先命中的 78 张真火全部保留。",82,586,1115,40,
    {size:23,bold:true,color:c.ink});
  foot(s,"历史样本回放，明确标签计分 1,190 张。");
  notes(s,"主讲 05:04–06:05",
    "1,200 张都跑了完整组合。有明确参考标签的 1,190 张参与计分。回到值守人员最关心的两个结果：误报从 152 降到 133，少 19 张。与此同时，新增两张小火漏报，小火命中从 34/40 降到 32/40。",
    "分开看，高光复判单独少 10 张误报，真火命中仍为 78。查光源后真火命中降到 58，加火焰框复核回到 76。新增漏报 R149 和 R322 都被光源规则撤回，后续也没有合格的火焰框可供恢复。两图见备答页。",
    "备答。原 284 图是同池子集，哈希对齐后误报 43→35、真火命中 52→52。独立回顾 49 图与 21 视图初判逐图同判。1,200 张含人工复核 400 张（含 10 张不确定），以及仅有 AI 参考标签的 800 张。标注来源的拆分统计见逐图回执。表中的 F1 为未加权历史回放结果。",
    "来源  答辩研究_1200图组合回放_20261125/README.md、result_1200.json、CFZ答辩AC组合回放_20261124.json");
}

{
  const s=deck.slides.add();
  s.background.fill=c.dark;
  await image(s,projectAsset("cover-teal.png"),"青蓝仓储收束背景，火情为场景示意",0,0,1280,720,"cover");
  shape(s,"收束左侧深青遮罩",0,0,897,720,grad("#0B2634/97","#102E3B/15"));
  shape(s,"收束金线",64,65,33,2,c.gold);
  text(s,"收束小标题","结论与下一步",110,46,550,35,{size:18,bold:true,color:c.gold});
  text(s,"收束标题","减少灯光误报，也要保住小火",64,95,804,80,
    {size:44,bold:true,color:c.white});
  text(s,"历史回放标签","1,200 张历史样本回放",64,257,670,44,{size:24,bold:true,color:c.gold});
  text(s,"历史回放结果","少 19 张误报，新增 2 张小火漏报",64,307,800,53,
    {size:32,bold:true,color:c.white});
  rule(s,"后续验证分隔",65,399,577,"#7497A0");
  text(s,"下一步标签","下一步验证",64,430,690,36,{size:22,bold:true,color:c.gold});
  text(s,"下一步第一行","重点复查光源附近的小火，",64,477,721,42,
    {size:25,color:"#E9F5F6"});
  text(s,"下一步第二行","按独立机位和火事件验证。",64,524,724,41,
    {size:25,color:"#E9F5F6"});
  notes(s,"主讲 06:05–06:30",
    "多视图先尽量找出小火，复核再处理强灯误报。1,200 张历史回放让两者的取舍更具体：误报少了 19 张，同时新增两张小火漏报。下一步重点处理光源附近的小火，用独立机位和独立火事件核验能否改善。",
    "来源  答辩研究_1200图组合回放_20261125/README.md、result_1200.json");
}

{
  const s=await light("备答 · 新增漏报","两张小火都在光源复判时被撤回",
    "两图的视觉初判均报警，光源规则均撤回，火焰框复核均未找到合格检测框。");
  const ids=["R149","R322"];
  const overlayNumbers=["032","037"];
  for(const [i,id] of ids.entries()){
    const record=fullReplay.changes.find(r=>r.id===id);
    if(!record||!record.small_fire||record.A1_eligible||!record.visual||record.light||record.C||record.A1_plus_C)
      throw new Error("Unexpected missed fire evidence: "+id);
    const x=64+i*592;
    rule(s,id+"标题上边线",x,200,560,c.edge);
    text(s,id+"案例名称",id+" · 人工复核为小火",x,207,370,32,
      {size:22,bold:true,color:c.ink});
    text(s,id+"初判数值","初判 "+record.p.toFixed(3),x+371,208,188,30,
      {size:19,bold:true,color:c.teal,align:"right"});
    await image(s,path.join(fullReplayDir,"n3_055","overlays",overlayNumbers[i]+".png"),
      id+"的实跑回执叠图",x,251,560,315);
    mark(s,id+"叠图边框",x,251,560,315,c.edge);
  }
  shape(s,"共同过程底",64,590,1152,50,"#E5F0F0",c.edge,1);
  text(s,"两图共同过程","21 视图初判有火  →  光源规则撤回  →  无合格火焰框  →  最终漏报",
    76,594,1128,41,{size:23,bold:true,color:c.ink,align:"center"});
  foot(s,"监控画面来自历史回放，框线保留逐图回执标记。");
  notes(s,"备答页，按提问调用。",
    "光源复判命中 all_bright_components_match_light，两个样本均被撤回。C 三份冻结权重都未检出达到门槛的框，故没有恢复。两张图的 A1 均未触发。",
    "源文件  答辩研究_1200图组合回放_20261125/result_1200.json、n3_055/overlays/032.png、n3_055/overlays/037.png。");
}

await fs.mkdir(temp,{recursive:true});
await (await PresentationFile.exportPptx(deck)).save(path.join(temp,"答辩主线_候选.pptx"));
console.log("Main defense slides exported:",deck.slides.items.length);

