import path from "node:path";
import { fileURLToPath } from "node:url";
import { Presentation, PresentationFile } from "@oai/artifact-tool";

const work=path.dirname(fileURLToPath(import.meta.url));
const deck=Presentation.create({slideSize:{width:1280,height:720}});
const slide=deck.slides.add();
const noLine={style:"solid",fill:"none",width:0};
const signal="#1C6571", inactive="#6B8894", ink="#112F3D", sub="#365869";

function add(name,geometry,x,y,w,h,fill="none",radius){
  return slide.shapes.add({name,geometry,position:{left:x,top:y,width:w,height:h},
    fill,line:noLine,...(radius?{borderRadius:radius}:{})});
}

function label(name,value,x,y,w,h,options={}){
  const element=add(name,"textbox",x,y,w,h);
  element.text=value;
  element.text.style={typeface:"Microsoft YaHei",fontSize:options.size??16,bold:options.bold??false,
    color:options.color??sub,alignment:"center",verticalAlignment:"middle",insets:0,wrap:"none",autoFit:"none"};
}

function custom(name,bounds,commands,fill="none",stroke="none",width=0){
  const [left,top,w,h]=bounds;
  return slide.shapes.add({name,geometry:"custom",position:{left,top,width:w,height:h},fill,
    line:width?{style:"solid",fill:stroke,width}:noLine,customPaths:[{width:w,height:h,commands}]});
}

const point=(x,y)=>({lineTo:{x,y}});
function flatArrow(name,x,y){
  custom(name,[x,y,42,11],[
    {moveTo:{x:0,y:4.35}},point(32,4.35),point(32,0),point(42,5.5),point(32,11),
    point(32,6.65),point(0,6.65),{close:{}}
  ],signal);
}
function downTip(name,center,y,tone){
  custom(name,[center-4.5,y,9,6],[
    {moveTo:{x:0,y:0}},point(9,0),point(4.5,6),{close:{}}
  ],tone);
}

add("模型训练强调线","rect",64,156,3,25,"#AF8747");
add("训练与推断轻分隔","rect",64,192,1152,1,"#9FBCC2/75");

for(const link of [
  {x:341,tag:"p ≥ 0.55"}, {x:638,tag:"通过或跳过"}, {x:936,tag:"光源撤回"}
]){
  label(link.tag+"横向条件",link.tag,link.x-45,298,90,25,{size:15,bold:true,color:signal});
  flatArrow(link.tag+"短箭头",link.x-21,328);
}

const exits=[
  {x:185,condition:"p < 0.55",outcome:"无告警"},
  {x:489,condition:"复评分 < 0.55",outcome:"撤回告警"},
  {x:786,condition:"未命中光源规则",outcome:"保留告警",keep:true},
  {x:1029,condition:"配对合格",outcome:"恢复告警",keep:true,fork:true},
  {x:1155,condition:"无合格配对",outcome:"无告警",fork:true}
];
const headY=520;
add("火焰框复核出线","rect",1091.1,474,1.8,15,"#6B8894");
for(const route of exits){
  const color=route.keep?signal:inactive;
  if(route.fork){
    const span=Math.abs(route.x-1092);
    const origin=Math.min(route.x,1092);
    const start=1092-origin,end=route.x-origin;
    const bend=end+Math.sign(start-end)*8;
    custom(route.condition+"圆角分支",[origin,489,span,headY-489],[
      {moveTo:{x:start,y:0}},point(bend,0),{quadBezTo:{x1:end,y1:0,x:end,y:8}},
      point(end,headY-489)
    ],"none",color,1.8);
  }else{
    add(route.condition+"出口短线","rect",route.x-.9,474,1.8,headY-474,color);
  }
  downTip(route.condition+"箭头",route.x,headY,color);
  const width=route.x===786?155:124;
  label(route.condition+"条件说明",route.condition,route.x-width/2,537,width,30);
  add(route.condition+"结果底","roundRect",route.x-56,577,112,37,route.keep?"#D3EAE6":"#DFE8EA",11);
  label(route.condition+"结果",route.outcome,route.x-56,577,112,37,
    {size:20,bold:true,color:route.keep?"#125E69":ink});
}

await (await PresentationFile.exportPptx(deck)).save(path.join(work,"additions.pptx"));
