import path from "node:path";
import { fileURLToPath } from "node:url";
import { Presentation, PresentationFile } from "@oai/artifact-tool";

const work = path.dirname(fileURLToPath(import.meta.url));
const deck = Presentation.create({slideSize:{width:1280,height:720}});
const slide = deck.slides.add();
const none = {style:"solid",fill:"none",width:0};
const ink = "#112F3D";
const routeColor = "#447A86";
const muted = "#456575";
const warm = "#A3472D";
const teal = "#176775";

function shape(name,x,y,w,h,{fill="none",stroke="none",width=0,geometry="rect",radius}={}) {
  return slide.shapes.add({
    name,geometry,position:{left:x,top:y,width:w,height:h},fill,
    line:width>0?{style:"solid",fill:stroke,width}:none,
    ...(radius?{borderRadius:radius}:{})
  });
}

function label(name,value,x,y,w,h,{size=22,bold=false,color=ink}={}) {
  const text=shape(name,x,y,w,h,{geometry:"textbox"});
  text.text=value;
  text.text.style={typeface:"Microsoft YaHei",fontSize:size,bold,color,
    alignment:"center",verticalAlignment:"middle",insets:0,wrap:"none",autoFit:"none"};
  return text;
}

function branch(name,xStart,yStart,xEnd,yEnd,stroke) {
  const left=Math.min(xStart,xEnd);
  const span=Math.abs(xEnd-xStart);
  const start=xStart-left,end=xEnd-left;
  const corner=end+Math.sign(start-end)*12;
  const commands=[
    {moveTo:{x:start,y:0}},
    {lineTo:{x:corner,y:0}},
    {quadBezTo:{x1:end,y1:0,x:end,y:12}},
    {lineTo:{x:end,y:yEnd-yStart}}
  ];
  return slide.shapes.add({name,geometry:"custom",
    position:{left,top:yStart,width:span,height:yEnd-yStart},fill:"none",
    line:{style:"solid",fill:stroke,width:2},
    customPaths:[{width:span,height:yEnd-yStart,commands}]});
}

for (const step of [
  {x:355,title:"光源复判",status:"撤回告警",fill:"#F7FBFC",edge:"#A6C3CA",text:ink,secondary:muted},
  {x:681,title:"火焰框复核",status:"双框配对通过",fill:"#133C4A",edge:"#133C4A",text:"#F3FAFB",secondary:"#CDE6E9"}
]) {
  shape(step.title+"流程底",step.x,510,244,62,
    {fill:step.fill,stroke:step.edge,width:1.1,radius:7});
  label(step.title+"流程名称",step.title,step.x+9,514,226,32,
    {size:22,bold:true,color:step.text});
  label(step.title+"流程状态",step.status,step.x+9,543,226,24,
    {size:16,color:step.secondary});
}
shape("撤回原图进入复核",611,534,57,12,{geometry:"rightArrow",fill:routeColor});
shape("火焰框复核分支主干",802,572,2,20,{fill:routeColor});
branch("分支到路灯案例",803,591,340,624,"#BE704C");
branch("分支到小火案例",803,591,940,624,"#2F8589");
shape("双框通过分支节点",799,587,8,8,{geometry:"ellipse",fill:routeColor});

for(const result of [
  {x:170,cx:340,text:"误恢复路灯告警",fill:"#F7ECE6",edge:"#E0B8A3",ink:warm,line:"#BE704C"},
  {x:770,cx:940,text:"恢复小火告警",fill:"#E0F1EE",edge:"#A2C9C3",ink:teal,line:"#2F8589"}
]) {
  shape(result.text+"结果底",result.x,627,340,49,
    {fill:result.fill,stroke:result.edge,width:1.1,radius:6});
  shape(result.text+"箭头端",result.cx-5,616,10,13,{geometry:"downArrow",fill:result.line});
  label(result.text+"结果名称",result.text,result.x+10,629,320,44,
    {size:23,bold:true,color:result.ink});
}

await (await PresentationFile.exportPptx(deck)).save(path.join(work,"light-review-flow.pptx"));
