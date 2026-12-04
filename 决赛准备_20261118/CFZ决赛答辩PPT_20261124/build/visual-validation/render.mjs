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
const d=await read(path.join(temp,"evidence.json"));
const s=deck.slides.add();
const palette={
  ink:"#112F3D", sub:"#305260", muted:"#3D5E6B", teal:"#17646D",
  tealDark:"#0F4F60", correct:"#176B74", wrong:"#A24C32", blue:"#DDEDF2", amber:"#BC9250"
};
text(s,"标题","按来源留出，检验视觉模型的火情识别",64,76,1152,66,
  {size:47,bold:true,color:palette.ink});
text(s,"副标题","官方 1,100 张训练图分为 5 个来源组。每轮用 4 组训练，为留出的 1 组打分。",65,145,1150,35,
  {size:22,color:palette.sub});

rule(s,"轮流留出 · 顶线",64,210,540,"#74A7AF");
rule(s,"结果解读 · 顶线",644,210,572,"#74A7AF");
shape(s,"方法与结果分隔",624,209,1,414,"#B4CDD3");
text(s,"来源组验证标题","每轮留出一个完整来源",64,217,542,42,
  {size:25,bold:true,color:palette.tealDark});
text(s,"留出结果标题","合并五轮的留出预测",644,217,564,42,
  {size:25,bold:true,color:palette.tealDark});

const letters=["A","B","C","D","E"];
const grid={left:146,top:305,cell:83,step:92,height:34,row:44};
text(s,"轮次列标题","轮次",65,266,73,29,{size:17,color:palette.muted});
for (const [col,name] of letters.entries()) {
  text(s,"来源组 "+name,"来源 "+name,grid.left+col*grid.step,266,grid.cell,29,
    {size:17,bold:true,color:palette.sub,align:"center"});
}
for(const [row,name] of letters.entries()){
  const y=grid.top+row*grid.row;
  text(s,"第 "+(row+1)+" 轮","第 "+(row+1)+" 轮",65,y,75,grid.height,
    {size:18,bold:true,color:palette.ink});
  for(const [col,group] of letters.entries()){
    const held=col===row;
    const x=grid.left+col*grid.step;
    shape(s,"第 "+(row+1)+" 轮 · 来源 "+group+(held?" · 留出评分":" · 参与训练"),
      x,y,grid.cell,grid.height,held?palette.correct:"#DFEDF1",held?"#176B74":"#BBD3DB",1);
    if(held) text(s,"留出组 "+name,"留出评分",x,y,grid.cell,grid.height,
      {size:16,bold:true,color:"#F6FBFD",align:"center"});
  }
}
shape(s,"训练图例",65,547,17,14,"#DFEDF1","#BBD3DB",1);
text(s,"训练图例说明","参与本轮训练",94,538,157,32,{size:17,color:palette.sub});
shape(s,"留出图例",267,547,17,14,palette.correct);
text(s,"留出图例说明","整组留出评分",295,538,230,32,{size:17,color:palette.sub});
text(s,"每图评分一次","每张图只进入一次留出评分",65,580,520,34,
  {size:20,bold:true,color:palette.ink});

const results=[ {label:"实际无火 · "+(d.tn+d.fp)+" 张",correct:d.tn,wrong:d.fp},
                {label:"实际有火 · "+(d.tp+d.fn)+" 张",correct:d.tp,wrong:d.fn} ];
shape(s,"结果图浅底",644,269,572,296,"#F7FBFC/86","#BCD4DC",1);
s.charts.add("bar",{
  position:{left:651,top:270,width:555,height:286},
  title:"按真实标签统计判对与判错的图数",titlePlacement:"aboveChart",
  titleTextStyle:{typeface:font,fontSize:21,bold:true,fill:palette.ink},
  categories:results.map(q=>q.label),
  series:[
    {name:"判对",values:results.map(q=>q.correct),valuesFormatCode:"0",fill:palette.correct},
    {name:"判错",values:results.map(q=>q.wrong),valuesFormatCode:"0",fill:palette.wrong}
  ],
  barOptions:{direction:"bar",grouping:"percentStacked",gapWidth:77,overlap:100,varyColors:false},
  hasLegend:true,
  legend:{position:"bottom",overlay:false,textStyle:{typeface:font,fontSize:17,fill:palette.sub}},
  chartFill:"none",chartLine:noLine,plotAreaFill:"none",plotAreaLine:noLine,
  xAxis:{textStyle:{typeface:font,fontSize:17,fill:palette.sub},line:noLine},
  yAxis:{min:0,max:1,majorUnit:.25,numberFormatCode:"0%",line:noLine,
    textStyle:{typeface:font,fontSize:14,fill:palette.muted},
    majorGridlines:{style:"solid",fill:"#D3E4E9",width:1}},
  dataLabels:{showValue:true,position:"center",numberFormatCode:"0",numberFormatSourceLinked:false,
    textStyle:{typeface:font,fontSize:20,bold:true,fill:"#FFFFFF"}}
});
text(s,"折外判断结论","有火召回率 "+(d.recall*100).toFixed(1)+"%     F1 "+d.f1.toFixed(4),644,581,570,36,
  {size:23,bold:true,color:palette.tealDark});
rule(s,"页脚边线",64,653,1152,"#A5C3CE");
text(s,"验证口径","官方训练集内部折外验证。分类阈值由这批折外分数选定。",65,662,1151,34,
  {size:17,color:palette.muted});
notes(s,"主讲 01:25–01:38",
  "五个来源轮流留一组，用其他四组训练。合并留出结果后，864 张有火图里识别出 788 张，仍有 76 张漏报。",
  "备答。五个来源组样本数分别为 "+d.fold_sizes.join("、")+"。内部折外预测混淆统计为 TP "+d.tp+"、FP "+d.fp+"、FN "+d.fn+"、TN "+d.tn+"；F1 "+d.f1.toFixed(6)+"，Recall "+d.recall.toFixed(6)+"，同批折外分数上选择的阈值 "+d.threshold+"。候选在结果可见后登记。生产权重随后用全量训练图拟合。",
  "来源  "+d.source,
  "来源分组  "+d.fold_csv);
await (await PresentationFile.exportPptx(deck)).save(path.join(temp,"validation-slide.pptx"));

