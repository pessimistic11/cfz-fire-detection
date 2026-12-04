import path from "node:path";
import { fileURLToPath } from "node:url";
import { Presentation, PresentationFile } from "@oai/artifact-tool";

const work=path.dirname(fileURLToPath(import.meta.url));
const deck=Presentation.create({slideSize:{width:1280,height:720}});
const slide=deck.slides.add();
const invisible={style:"solid",fill:"none",width:0};
const dark="#112F3D", mid="#385C6B", teal="#17646D", warm="#A3472D";

function rect(name,x,y,w,h,fill){
  return slide.shapes.add({name,geometry:"rect",fill,line:invisible,
    position:{left:x,top:y,width:w,height:h}});
}
function text(name,value,x,y,w,h,{size=20,color=dark,bold=false,align="left"}={}){
  const element=slide.shapes.add({name,geometry:"textbox",fill:"none",line:invisible,
    position:{left:x,top:y,width:w,height:h}});
  element.text=value;
  element.text.style={typeface:"Microsoft YaHei",fontSize:size,bold,color,alignment:align,
    verticalAlignment:"middle",insets:0,wrap:"none",autoFit:"none"};
}

for(const pane of [
  {x:64,tone:teal,name:"小火命中",scope:"共 40 张小火",delta:"+23"},
  {x:664,tone:warm,name:"误报张数",scope:"",delta:"+136"}
]){
  const {x,tone,name,scope,delta}=pane;
  rect(name+"强调线",x,173,3,36,tone);
  text(name+"标题",name,x+13,166,147,46,{size:27,bold:true,color:tone});
  if(scope) text("小火分母",scope,x+133,181,153,25,{size:16,color:mid});
  text(name+"增量口径","21 视图较整图",x+311,181,117,25,{size:15,color:mid,align:"right"});
  text(name+"增量焦点",delta+" 张",x+434,162,118,47,{size:29,bold:true,color:tone,align:"right"});
}

rect("趋势图与实拍的分隔",64,426,1152,1,"#B7CFD4");
await (await PresentationFile.exportPptx(deck)).save(path.join(work,"elements.pptx"));
