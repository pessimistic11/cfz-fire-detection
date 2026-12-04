import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import sharp from "sharp";
import { Presentation, PresentationFile } from "@oai/artifact-tool";

const project = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const prep = path.dirname(project);
const out = path.join(project,"output","答辩素材包_20261125");
const temp = path.join(project,"build","views-1200");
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
const data=await read(path.join(temp,"视图数量对照_1200.json"));
const m=data.metrics;
const s=await light("多视图消融","局部视图突出小火，也会放大干扰",
  "同一批 1,200 张历史监控图，同一模型，视觉初判阈值 0.55。");
text(s,"窗口配置","1 张整图 ＋ 4 个 60% 局部 ＋ 16 个 30% 局部",65,181,1144,35,
  {size:20,bold:true,color:c.teal});

const key=["1","5","21"];
const categories=key.map(v=>v+" 视图");
const delta=m["21"].small_hits-m["1"].small_hits;
const added=m["21"].fp-m["1"].fp;
function trend(x,title,values,color,max,step){
  return s.charts.add("line",{
    position:{left:x,top:233,width:552,height:203},
    title,titlePlacement:"aboveChart",titleTextStyle:{typeface:font,fontSize:23,bold:true,fill:c.ink},
    categories,hasLegend:false,
    series:[{name:title,values,valuesFormatCode:"0",fill:color,
      line:{style:"solid",fill:color,width:3.5},marker:{symbol:"circle",size:8,fill:color}}],
    lineOptions:{grouping:"standard",smooth:false},
    chartFill:"none",chartLine:noLine,plotAreaFill:"none",plotAreaLine:noLine,
    xAxis:{textStyle:{typeface:font,fontSize:17,fill:c.mid},line:{style:"solid",fill:c.edge,width:1}},
    yAxis:{min:0,max,majorUnit:step,numberFormatCode:"0",textStyle:{typeface:font,fontSize:14,fill:c.muted},
      majorGridlines:{style:"solid",fill:"#D2E0E1",width:1},line:noLine},
    dataLabels:{showValue:true,position:"top",numberFormatCode:"0",numberFormatSourceLinked:false,
      textStyle:{typeface:font,fontSize:20,bold:true,fill:color}}
  });
}
rule(s,"小火栏顶线",64,224,552,"#73A29E");
rule(s,"误报栏顶线",664,224,552,"#C18C70");
shape(s,"两栏分隔",640,224,1,419,"#B9CED0");
trend(64,"小火命中（共 "+m["21"].small_total+" 张）",key.map(q=>m[q].small_hits),c.teal,40,10);
trend(664,"误报张数",key.map(q=>m[q].fp),c.warm,180,60);
text(s,"小火例子分组","新增命中的小火",64,441,375,35,{size:21,bold:true,color:c.teal});
text(s,"小火增量","+"+delta+" 张",466,441,149,35,{size:20,bold:true,color:c.teal,align:"right"});
text(s,"误报例子分组","人工确认无火，加入局部后误报",664,441,416,35,{size:21,bold:true,color:c.warm});
text(s,"误报增量","+"+added+" 张",1073,441,143,35,{size:20,bold:true,color:c.warm,align:"right"});

const cases=[
  {id:"D189",caption:"墙边小火",x:64,tone:c.teal,point:[.43,.75]},
  {id:"R170",caption:"门边小火",x:349,tone:c.teal,point:[.34,.70]},
  {id:"D724",caption:"过曝路灯",x:664,tone:c.warm,showFull:true},
  {id:"D424",caption:"无火亮斑",x:949,tone:c.warm}
];
for (const q of cases){
  const entry=data.cases[q.id];
  const [l,t,r,b]=entry.highest_view_box;
  const [iw,ih]=entry.pixel_size;
  const bytes=q.showFull?entry.original:await crop(entry.original,[l,t,r,b]);
  const w=267,h=150.1875,y=479;
  await image(s,bytes,q.caption+(q.showFull?"的真实监控原图":"的最高分窗口"),q.x,y,w,h);
  if(q.showFull){
    mark(s,q.caption+"最高分窗口",q.x+l*w/iw,y+t*h/ih,(r-l)*w/iw,(b-t)*h/ih,"#F8CA76");
  }
  if(q.point){
    const dia=25;
    shape(s,q.caption+"火点标记",q.x+q.point[0]*w-dia/2,y+q.point[1]*h-dia/2,
      dia,dia,"none","#F7D292",1.8,"ellipse");
  }
  const score=entry.scores["1"].toFixed(3)+" → "+entry.scores["21"].toFixed(3);
  text(s,q.caption+"名称",q.caption,q.x,630,111,22,{size:17,bold:true,color:c.ink});
  text(s,q.caption+"评分",score,q.x+100,630,w-100,22,{size:17,bold:true,color:q.tone,align:"right"});
}
foot(s,"明确标签计分 1,190 张。图例数字为整图得分 → 21 视图最高分。");
notes(s,"主讲 02:14–02:48",
  "同一批 1,200 张历史图，固定模型和阈值 0.55。每张图只改变参与打分的视图数，取最高分。1、5、21 视图分别命中 11、21、34 张小火，分母是 40；误报分别是 16、67、152。与整图相比，21 视图多命中 "+delta+" 张小火，也新增 "+added+" 张误报。",
  "左边两个例子看整图都没有触发，局部窗口取高分后发现了火点。右边两张人工复核无火。过曝路灯整图只有 0.003，但金框窗口升到 0.983，超过阈值而误报。下一页讲我们怎样复核过曝干扰。",
  "1,190 张有明确参考标签，10 张不确定均有输出但不计分。逐图按 ID 和原图 SHA-256 连接已运行的视图 logit 与组合回放标签，21 视图逐图判定和全池指标与主结果一致。284 张旧数据是同池人工标注子集，复算一致。",
  "来源  多尺度视图复核_20261124/A_视图分数/out/A_21视图分数_20261124.jsonl，答辩研究_1200图组合回放_20261125/result_1200.json。图片 D189、R170、D424 为真实最高分窗口，D724 为真原图，金框是最高分窗口。");
await (await PresentationFile.exportPptx(deck)).save(path.join(temp,"ablation-slide.pptx"));


