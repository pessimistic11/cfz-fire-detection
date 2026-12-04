import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import sharp from "sharp";
import { Presentation, PresentationFile } from "@oai/artifact-tool";

const project = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const prep = path.dirname(project);
const out = path.join(project,"output","答辩素材包_20261125");
const temp = path.join(project,"build","visual-validation");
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
const p={ink:"#112F3D",sub:"#305260",teal:"#17646D",tealDark:"#0F4F60",warn:"#A24C32",edge:"#B3CFD6"};
{
  const compare=await read(path.join(prep,"答辩算法证据_20261125","A_同平均亮度对照_20261125.json"));
  const d=compare.cases.find(q=>q.id==="D424");
  if(d.fire_label!==0 || !d.a1_entry || d.a1_transform.score>=.55 ||
      d.equal_mean_control.score<.55 || d.raw.score<.55) throw new Error("Unexpected A1 receipt");
  const s=deck.slides.add();
  text(s,"对照标题","同一张无火图，三种输入",504,204,708,34,
    {size:23,bold:true,color:p.ink});
  const variants=[
    {name:"原图",key:"raw",file:"原图",message:"误报",tone:p.warn},
    {name:"整图等比例变暗",key:"equal_mean_control",file:"整图变暗",message:"仍误报",tone:p.warn},
    {name:"只压高光",key:"a1_transform",file:"仅压高光",message:"撤回告警",tone:p.teal}
  ];
  for(const [i,q] of variants.entries()){
    const x=504+i*240;
    text(s,q.name+"方法",q.name,x,245,232,28,{size:18,bold:true,color:p.ink});
    await image(s,path.join(temp,"D424_"+q.file+".png"),q.name+"的 D424 回放输入",
      x,276,232,130.5);
    shape(s,q.name+" 结果底",x,416,232,60,i===2?"#D7EEE9":"#E5F0F2",p.edge,1);
    text(s,q.name+" 复评分",d[q.key].score.toFixed(3),x+12,420,101,48,
      {size:32,bold:true,color:q.tone});
    text(s,q.name+" 告警结果",q.message,x+115,425,104,39,
      {size:19,bold:true,color:q.tone,align:"right"});
  }
  rule(s,"两个处理组的同亮度连线",744,496,472,"#B78C4C");
  shape(s,"同亮度连线左端",744,491,1,6,"#B78C4C");
  shape(s,"同亮度连线右端",1215,491,1,6,"#B78C4C");
  shape(s,"平均亮度字块底",744,507,472,34,"#EAF4F5/94");
  text(s,"D424 图注","两种处理后的整图平均灰度均约 79.16。",756,507,449,34,
    {size:17,bold:true,color:p.sub,align:"center"});
}
{
  const s=deck.slides.add();
  const {images,uncertain,metrics}=fullReplay.full;
  const keys=["visual","A1","light","C","A1_plus_C"];
  if(keys.some(k=>metrics[k].scored!==images-uncertain)) throw new Error("Unexpected replay metrics");
  const fx=(metric)=>keys.map(k=>String(metrics[k][metric]));
  const rows=[
    ["回放指标","21 视图初判","初判＋A1","初判＋光源","初判＋光源＋C","完整组合"],
    ["真火命中",...fx("tp")],
    ["误报",...fx("fp")],
    ["小火命中",...keys.map(k=>metrics[k].small_hits+"/"+metrics[k].small_total)],
    ["未加权 F1",...keys.map(k=>metrics[k].f1.toFixed(4))]
  ];
  table(s,rows,64,210,[233,194,176,182,170,197],[54,57,57,57,57],
    {emphasized:5,headSize:19,valueSize:23});
  const saved=metrics.visual.fp-metrics.A1.fp;
  const first=metrics.light.tp;
  const after=metrics.C.tp;
  shape(s,"回放解读浅底",64,521,1152,111,"#E4F0F2/96",p.edge,1);
  shape(s,"回放解读分隔",640,535,1,82,p.edge);
  text(s,"A1 小结题","单独加入高光复判",83,529,526,35,{size:19,bold:true,color:p.teal});
  text(s,"A1 小结","少 "+saved+" 张误报，真火命中仍为 "+metrics.A1.tp+" 张。",83,569,532,43,
    {size:22,bold:true,color:p.ink});
  text(s,"火焰框小结题","光源撤回后加入火焰框复核",659,529,534,35,{size:19,bold:true,color:p.teal});
  text(s,"火焰框小结","真火命中从 "+first+" 张回到 "+after+" 张。",659,569,534,43,
    {size:22,bold:true,color:p.ink});
}
await (await PresentationFile.exportPptx(deck)).save(path.join(temp,"followup-parts.pptx"));

