import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { Presentation, PresentationFile } from "@oai/artifact-tool";
import sharp from "sharp";

const work = path.dirname(fileURLToPath(import.meta.url));
const project = path.resolve(work,"../..");
const prep = path.dirname(project);
const replay = path.join(prep,"答辩研究_1200图组合回放_20261125");
const deck = Presentation.create({slideSize:{width:1280,height:720}});
const pages = new Map([3,7,8,9,10,11].map(i=>[i,deck.slides.add()]));
const font = "Microsoft YaHei";
const ink = "#112F3D";
const mid = "#345764";
const teal = "#176775";
const warm = "#A3472D";
const edge = "#A7C6CB";
const light = "#E5F1F2";
const paper = "#F6FBFC";
const gold = "#CE9E52";
const lightGold = "#FDE4A7";
const noLine = {style:"solid", fill:"none", width:0};

function shape(s,name,x,y,w,h,fill="none",stroke="none",sw=0,geometry="rect") {
  return s.shapes.add({name,geometry,position:{left:x,top:y,width:w,height:h},fill,
    line:sw?{style:"solid",fill:stroke,width:sw}:noLine});
}

function label(s,name,text,x,y,w,h,{size=22,color=ink,bold=false,align="left"}={}) {
  const item=shape(s,name,x,y,w,h,"none","none",0,"textbox");
  item.text=String(text);
  item.text.style={typeface:font,fontSize:size,bold,color,alignment:align,
    verticalAlignment:"middle",insets:0,wrap:"none",autoFit:"none"};
  return item;
}

function line(s,name,x,y,w,fill=edge,h=1) {
  return shape(s,name,x,y,w,h,fill);
}

function arrow(s,name,x,y,w=26,h=10,fill=teal) {
  return shape(s,name,x,y,w,h,fill,"none",0,"rightArrow");
}

function route(s,name,points,color=gold,width=1.8) {
  const left=Math.min(...points.map(q=>q[0]));
  const top=Math.min(...points.map(q=>q[1]));
  const w=Math.max(1,Math.max(...points.map(q=>q[0]))-left);
  const h=Math.max(1,Math.max(...points.map(q=>q[1]))-top);
  const commands=points.map(([x,y],i)=>({[i?"lineTo":"moveTo"]:{x:x-left,y:y-top}}));
  return s.shapes.add({name,geometry:"custom",position:{left,top,width:w,height:h},fill:"none",
    line:{style:"solid",fill:color,width},customPaths:[{width:w,height:h,commands}]});
}

async function pic(s,name,file,x,y,w,h,crop=null) {
  const input=sharp(file).autoOrient();
  const pixels=await (crop?input.extract(crop):input).png().toBuffer();
  return s.images.add({name,alt:name,blob:pixels.buffer.slice(pixels.byteOffset,pixels.byteOffset+pixels.byteLength),
    contentType:"image/png",fit:"cover",position:{left:x,top:y,width:w,height:h}});
}
function frame(s,name,x,y,w,h,stroke=edge,sw=1.4) {
  return shape(s,name,x,y,w,h,"none",stroke,sw);
}

{
  const s=pages.get(3);
  route(s,"官方火框到训练 ROI 的引线",[[1132,320],[1142,331],[1142,408],[1114,431]],gold,1.8);
  label(s,"原图标注","官方火框",1040,390,92,26,{size:17,color:mid,align:"right"});
}

{
  const s=pages.get(7);
  label(s,"对照试验标题","同一张无火图",64,150,440,35,{size:23,bold:true,color:teal});
  label(s,"对照阈值","告警阈值 0.55",955,151,261,33,{size:18,color:mid,align:"right"});
  const imgW=368;
  const names=["原图","整图变暗","只压高光"];
  const xs=[64,456,848];
  const values=[0.994,0.995,0.138];
  for(const [i,x] of xs.entries()){
    const accept=i===2;
    const tint=accept?teal:warm;
    line(s,names[i]+"页签分隔",x,193,imgW,accept?teal:edge,accept?2:1);
    label(s,names[i]+"图名",names[i],x,194,imgW,28,{size:20,bold:true,color:accept?teal:ink});
    frame(s,names[i]+"亮斑标记",x+217,225,48,81,lightGold,1.6);
    shape(s,names[i]+"分数条底",x,431,imgW,57,accept?"#D5ECE8":paper);
    label(s,names[i]+"模型分数",values[i].toFixed(3),x+15,435,144,49,{size:35,bold:true,color:tint});
    label(s,names[i]+"告警结果",["误报","仍误报","撤回告警"][i],x+159,438,imgW-174,43,
      {size:22,bold:true,color:tint,align:"right"});
  }
  line(s,"平均灰度比较线",456,501,760,gold);
  shape(s,"平均灰度左脚",456,496,1,6,gold);
  shape(s,"平均灰度右脚",1215,496,1,6,gold);
  label(s,"实验控制条件","平均灰度均约 79.16",456,503,760,31,
    {size:17,color:mid,align:"center"});

  label(s,"近红外夜视名称","夜视中的过曝灯光",64,529,214,29,{size:19,bold:true});
  frame(s,"夜视画面细边",64,561,214,120,edge,1);
  route(s,"过曝灯局部引线",[[214,568],[288,568],[288,620],[304,620]],gold,1.3);
  await pic(s,"过曝灯光白斑局部",path.join(prep,"A_C跨场景验证_20261124","数据","images","T027.png"),
    304,575,174,91.35,{left:737,top:0,width:200,height:105});
  frame(s,"过曝灯局部细边",304,575,174,91.35,gold,1.4);
  label(s,"夜视署名","NIRPed · Dai 等 · CC BY 4.0",304,669,219,24,{size:13,color:mid});
  line(s,"回放筛查横线",548,561,668,edge);
  label(s,"历史回放样本数","历史回放 · 1,200 张",548,568,668,29,{size:18,color:mid});
  label(s,"触发压光复判","43 张触发",548,602,218,55,{size:27,bold:true,color:ink});
  arrow(s,"压光复判到撤回",772,623,48,12);
  label(s,"撤回告警数量","10 条告警撤回",848,602,360,55,{size:29,bold:true,color:teal});
}

{
  const s=pages.get(8);
  const src=path.join(project,"assets");
  const examples=[
    {x:64,label:"过曝路灯",file:"case-D724.png",summary:"压光后 0.745，仍告警",iou:"0.938",final:"误恢复路灯告警",tone:warm,
      main:{left:0,top:0,width:2304,height:1296},focus:{left:1579,top:246,width:510,height:510}},
    {x:664,label:"灰度小火",file:"case-C0017.png",summary:"人工复核有火",iou:"0.953",final:"恢复小火告警",tone:teal,
      main:{left:0,top:34,width:336,height:189},focus:{left:115,top:93,width:52,height:52}}
  ];
  for(const q of examples){
    const {x,label:subject,main,focus}=q;
    const photo=path.join(src,q.file);
    line(s,subject+"栏顶线",x,192,552,q.tone,2);
    label(s,subject+"案例名",subject,x,199,238,37,{size:27,bold:true,color:q.tone});
    label(s,subject+"前序状态",q.summary,x+233,202,319,34,{size:18,color:mid,align:"right"});
    shape(s,subject+"两图底色",x,246,552,247,"#102C3A");
    await pic(s,subject+"回放叠图",photo,x,246,380,213.75,main);
    const ratio=380/main.width;
    const fx=x+(focus.left-main.left)*ratio,fy=246+(focus.top-main.top)*ratio;
    const fw=focus.width*ratio;
    frame(s,subject+"局部金框",fx,fy,fw,fw,lightGold,1.7);
    route(s,subject+"放大引线",[[fx+fw,fy+fw/2],[x+396,fy+fw/2],[x+396,354],[x+407,354]],lightGold,1.1);
    await pic(s,subject+"框重叠细节",photo,x+407,282,141,141,focus);
    frame(s,subject+"放大图边",x+407,282,141,141,lightGold,1.5);
    label(s,subject+"细节重合度","双框 IoU "+q.iou,x+399,432,153,33,
      {size:16,bold:true,color:"#EAF4F4",align:"center"});
    label(s,subject+"光源阶段","光源复判",x+11,515,164,26,{size:17,color:mid});
    label(s,subject+"火焰框阶段","火焰框复核",x+232,515,309,26,{size:17,color:mid});
    line(s,subject+"状态轴",x+11,550,530,edge);
    shape(s,subject+"节点一",x+10,546,9,9,edge,"none",0,"ellipse");
    shape(s,subject+"节点二",x+231,546,9,9,q.tone,"none",0,"ellipse");
    label(s,subject+"光源判定","撤回告警",x+11,564,155,44,{size:23,bold:true});
    label(s,subject+"框复核判定",q.final,x+232,564,309,44,{size:23,bold:true,color:q.tone});
  }
}

{
  const s=pages.get(9);
  const report=JSON.parse((await fs.readFile(path.join(replay,"result_1200.json"),"utf8")).replace(/^\uFEFF/,""));
  const keys=["visual","A1","light","C","A1_plus_C"];
  const seriesMap=report.full.metrics;
  const labels=["21 视图初判","初判＋高光","初判＋光源","初判＋光源＋火焰框","完整组合"];
  const fp=keys.map(key=>seriesMap[key].fp), tp=keys.map(key=>seriesMap[key].tp);
  if(JSON.stringify([fp,tp])!==JSON.stringify([[152,142,134,141,133],[78,78,58,76,76]])){
    throw new Error("Unexpected replay counts");
  }
  shape(s,"回放图清晰衬底",64,192,1152,307,"#F6FAFB/90");
  line(s,"回放图顶线",64,192,1152,edge);
  shape(s,"误报图例色块",88,208,13,13,warm);
  label(s,"误报图例","误报",111,199,77,30,{size:18,bold:true,color:warm});
  shape(s,"真火图例色块",201,208,13,13,teal);
  label(s,"真火图例","真火命中",224,199,128,30,{size:18,bold:true,color:teal});
  s.charts.add("bar",{
    position:{left:161,top:235,width:1069,height:249},
    categories:labels,hasLegend:false,
    series:[{name:"误报",values:fp,valuesFormatCode:"0",fill:warm},
            {name:"真火命中",values:tp,valuesFormatCode:"0",fill:teal}],
    barOptions:{direction:"column",grouping:"clustered",gapWidth:110,overlap:-20,varyColors:false},
    chartFill:"none",chartLine:noLine,plotAreaFill:"none",plotAreaLine:noLine,
    xAxis:{tickLabelPosition:"none",textStyle:{typeface:font,fontSize:17,fill:mid},line:{style:"solid",fill:edge,width:1}},
    yAxis:{min:0,max:180,majorUnit:60,numberFormatCode:"0",textStyle:{typeface:font,fontSize:14,fill:mid},
      majorGridlines:{style:"solid",fill:"#DBE8E9",width:1},line:noLine},
    dataLabels:{showValue:true,position:"outEnd",numberFormatCode:"0",numberFormatSourceLinked:false,
      textStyle:{typeface:font,fontSize:20,bold:true,fill:ink}}
  });

  const rows=[
    ["回放指标",...labels],
    ["小火命中",...keys.map(k=>seriesMap[k].small_hits+"/"+seriesMap[k].small_total)],
    ["未加权 F1",...keys.map(k=>seriesMap[k].f1.toFixed(4))]
  ];
  const widths=[144,201.6,201.6,201.6,201.6,201.6];
  const heights=[41,45,45];
  const t=s.tables.add({rows:3,columns:6,left:64,top:495,width:1152,height:131,
    values:rows,columnWidths:widths});
  t.borders.assign({style:"solid",fill:"#C8DCDE",width:1});
  rows.forEach((row,i)=>{
    t.rows[i].height=heights[i];
    row.forEach((_,j)=>{
      const cell=t.getCell(i,j);
      cell.fill=i===0?(j===5?teal:"#E0EFF1"):(j===5?"#D4EAE7":j===0?"#EAF3F4":"#FAFDFD");
      cell.text.style={typeface:font,fontSize:i===0?18:22,bold:i===0||j===5,
        color:i===0&&j===5?"#FFFFFF":ink,alignment:j===0?"left":"center",verticalAlignment:"middle",
        insets:{left:j===0?10:3,right:3,top:2,bottom:2},wrap:"none"};
    });
  });
}

{
  const s=pages.get(10);
  const time=[["03","0.0 s"],["07","0.4 s"],["12","0.9 s"]];
  const focus={left:179,top:138,width:128,height:104};
  label(s,"同一火点的时间序列","同一机位 · 同一局部",64,220,714,38,
    {size:24,bold:true,color:"#E8F5F7"});
  for(const [i,[frameNo,second]] of time.entries()){
    const x=64+i*240;
    await pic(s,"FireSense 原视频局部 "+second,path.join(work,"qa","temporal-"+frameNo+".png"),
      x,270,216,175.5,focus);
    frame(s,second+"时间画面边线",x,270,216,175.5,"#7C9AA0",1.3);
    line(s,second+"时点标记",x+108,454,1,"#A5B7BE",29);

    label(s,second+"时间标记",second,x,495,216,37,{size:23,bold:true,color:"#F6E3AE",align:"center"});
  }
  arrow(s,"多帧时间轴",168,479,508,9,"#C5D5D7");
  for(const i of [0,1,2]){
    shape(s,"时间节点金 "+i,167+i*240,478.5,10,10,lightGold,"none",0,"ellipse");
  }
  label(s,"时间信息用途","用闪烁与轮廓变化辅助区分火焰和灯光",64,551,752,39,
    {size:25,bold:true,color:"#EDF8F9"});
  label(s,"展望视频署名","FireSense 视频节选",64,615,733,25,
    {size:15,color:"#C9E1E6"});
}

{
  const s=pages.get(11);
  const source=path.join(replay,"n3_055","overlays");
  const groups=[
    {x:64,id:"R149",file:"032.png",score:"0.995",fx:724,fy:942},
    {x:656,id:"R322",file:"037.png",score:"0.999",fx:873,fy:490}
  ];
  label(s,"人工复核标签","两例均经人工复核为小火",64,150,1152,35,{size:20,color:mid});
  for(const {x,id,file,score,fx,fy} of groups){
    line(s,id+"案例分隔",x,205,560,edge);
    label(s,id+"编号",id,x,211,170,33,{size:24,bold:true});
    label(s,id+"初判分","初判 "+score,x+253,211,307,33,{size:22,bold:true,color:teal,align:"right"});
    const y=254, photoWidth=389, photoHeight=218.81;
    frame(s,id+"原图浅边",x,y,photoWidth,photoHeight,edge,1);
    const cx=x+fx*photoWidth/1920, cy=y+fy*photoHeight/1080;
    const size=31;
    frame(s,id+"火点取景框",cx-size/2,cy-size/2,size,size,lightGold,1.7);
    const insetX=x+410,insetY=296;
    route(s,id+"原图局部连线",[[cx+size/2,cy],[x+397,cy],[x+397,357],[insetX,357]],lightGold,1.5);
    await pic(s,id+"火点局部放大",path.join(source,file),insetX,insetY,150,120,
      {left:fx-75,top:fy-60,width:150,height:120});
    frame(s,id+"火点局部边框",insetX,insetY,150,120,gold,1.9);
    shape(s,id+"火苗细圈",insetX+60,insetY+45,30,30,"none",lightGold,1.6,"ellipse");
    label(s,id+"局部说明","火点局部",insetX,422,150,28,{size:17,bold:true,color:mid,align:"center"});
  }
  const xs=[64,457,847];
  line(s,"判定横线",64,520,1152,edge);
  for(const [i,q] of [
    ["光源复判","撤回告警",ink],["火焰框复核","无合格配对",ink],["最终判定","漏报",warm]
  ].entries()){
    if(i>0) arrow(s,"备答步骤连接 "+i,xs[i]-89,581,43,12,edge);
    label(s,"备答阶段 "+i,q[0],xs[i]+8,540,310,27,{size:18,color:mid});
    label(s,"阶段结果 "+i,q[1],xs[i]+8,575,310,47,{size:29,bold:true,color:q[2]});
  }
}

await (await PresentationFile.exportPptx(deck)).save(path.join(work,"objects.pptx"));
