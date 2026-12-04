import path from "node:path";
import { fileURLToPath } from "node:url";
import { Presentation, PresentationFile } from "@oai/artifact-tool";

const work=path.dirname(fileURLToPath(import.meta.url));
const deck=Presentation.create({slideSize:{width:1280,height:720}});
const s=deck.slides.add();
const noLine={style:"solid",fill:"none",width:0};
const teal="#176A73", faint="#78939F", mid="#365869", dark="#112F3D";

function shape(name,geometry,x,y,w,h,fill="none",radius){
  return s.shapes.add({name,geometry,position:{left:x,top:y,width:w,height:h},fill,line:noLine,
    ...(radius?{borderRadius:radius}:{})});
}
function text(name,value,x,y,w,h,size,color,bold=false){
  const t=shape(name,"textbox",x,y,w,h);
  t.text=value;
  t.text.style={typeface:"Microsoft YaHei",fontSize:size,bold,color,
    alignment:"center",verticalAlignment:"middle",insets:0,wrap:"none",autoFit:"none"};
}
function pathShape(name,bounds,commands,stroke,weight){
  const [left,top,width,height]=bounds;
  return s.shapes.add({name,geometry:"custom",position:{left,top,width,height},fill:"none",
    line:{style:"solid",fill:stroke,width:weight},
    customPaths:[{width,height,commands}]});
}
function elbow(name,x1,y1,x2,y2,color){
  const x=Math.min(x1,x2), span=Math.max(1,Math.abs(x2-x1)), height=y2-y1;
  const a=x1-x,b=x2-x;
  return pathShape(name,[x,y1,span,height],
    [{moveTo:{x:a,y:0}},{cubicBezTo:{x1:a,y1:27,x2:b,y2:height-30,x:b,y:height}}],
    color,1.8);
}
function arrowhead(name,x,y,color){
  return pathShape(name,[x-7,y-4,7,8],
    [{moveTo:{x:0,y:0}},{lineTo:{x:7,y:4}},{lineTo:{x:0,y:8}}],color,1.9);
}

shape("模型训练强调线","rect",64,156,3,25,"#AF8747");
shape("训练与推断轻分隔","rect",64,192,1152,1,"#9FBCC2/75");

const scaleX=[185,489,786,1092];
const railY=486;
const stages=[
  ["p ≥ 0.55",185,489],["通过或跳过",489,786],["光源撤回",786,1092]
];
for (const [label,from,to] of stages){
  shape(label+"主路径","rect",from,railY-1,to-from,2,"#5F9AA0");
  const x=(from+to)/2;
  arrowhead(label+"方向",to-20,railY,teal);
  text(label+"边条件",label,x-73,456,146,27,16,"#1A606B",true);
}

const exits=[
  {from:185,to:177,condition:"p < 0.55",outcome:"无告警",active:false},
  {from:489,to:473,condition:"复评分 < 0.55",outcome:"撤回告警",active:false},
  {from:786,to:790,condition:"未命中光源规则",outcome:"保留告警",active:true},
  {from:1092,to:1029,condition:"配对合格",outcome:"恢复告警",active:true},
  {from:1092,to:1155,condition:"无合格配对",outcome:"无告警",active:false}
];
for(const [i,q] of exits.entries()){
  const line=q.active?teal:faint;
  elbow(q.condition+"分支",q.from,railY,q.to,544,line);
  shape(q.condition+"分支落点","ellipse",q.to-3,541,6,6,line);
  const maxWidth=i===2?154:124;
  text(q.condition+"条件文本",q.condition,q.to-maxWidth/2,551,maxWidth,28,17,mid);
  shape(q.condition+"结果底","roundRect",q.to-56,588,112,37,q.active?"#D3EAE6":"#DFE8EA",11);
  text(q.condition+"结果文本",q.outcome,q.to-56,588,112,37,20,q.active?"#125E69":dark,true);
}
for(const [i,x] of scaleX.entries()){
  shape("第 "+(i+1)+" 站外圈","ellipse",x-8,railY-8,16,16,"#E9F4F5");
  shape("第 "+(i+1)+" 站节点","ellipse",x-5,railY-5,10,10,i===0?"#193F51":teal);
}
await (await PresentationFile.exportPptx(deck)).save(path.join(work,"additions.pptx"));
