import sharp from "sharp";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { Presentation, PresentationFile } from "@oai/artifact-tool";

const root=path.dirname(fileURLToPath(import.meta.url));
const generated=path.resolve(root,"../../output/答辩素材包_20261125/架构图/流程插图/01_多视图视觉初判_监控原帧_20261127.png");
const {data:bytes,info}=await sharp(generated).resize({width:1000,withoutEnlargement:true})
  .jpeg({quality:90,mozjpeg:true}).toBuffer({resolveWithObject:true});
const deck=Presentation.create({slideSize:{width:1280,height:720}});
const slide=deck.slides.add();

const noLine={style:"solid",fill:"none",width:0};
const ink="#112F3D";
const cyan="#68D7D8";
const gold="#FFD47D";
const w=112,h=w*info.height/info.width;
const original={x:74,y:294,w,h};
const windowX=208,windowW=88;

function rect(name,x,y,w,h,fill="none",stroke="none",weight=0){
  return slide.shapes.add({name,position:{left:x,top:y,width:w,height:h},geometry:"rect",fill,
    line:weight?{style:"solid",fill:stroke,width:weight}:noLine});
}

function label(name,value,x,y,w,h,color=ink){
  const item=slide.shapes.add({name,geometry:"textbox",position:{left:x,top:y,width:w,height:h},fill:"none",line:noLine});
  item.text=value;
  item.text.style={typeface:"Microsoft YaHei",fontSize:15,bold:true,color,
    verticalAlignment:"middle",insets:0,wrap:"none",autoFit:"none"};
}

function image(caption,x,y,w,crop=null){
  const aspect=crop ? (info.height*(1-crop.top-crop.bottom))/(info.width*(1-crop.left-crop.right))
                    : info.height/info.width;
  const picture=slide.images.add({blob:bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength),
    contentType:"image/jpeg",alt:caption,lockAspectRatio:false,
    position:{left:x,top:y,width:w,height:w*aspect},...(crop?{crop}:{})});
  return picture;
}

function route(name,begin,end,color){
  const left=Math.min(begin[0],end[0]),top=Math.min(begin[1],end[1]);
  const w=Math.abs(begin[0]-end[0]),h=Math.abs(begin[1]-end[1]);
  return slide.shapes.add({name,geometry:"custom",position:{left,top,width:w,height:h},fill:"none",
    line:{style:"solid",fill:color,width:1.65},
    customPaths:[{width:w,height:h,commands:[
      {moveTo:{x:begin[0]-left,y:begin[1]-top}},{lineTo:{x:end[0]-left,y:end[1]-top}}
    ]}]});
}

image("整张监控示意图",original.x,original.y,original.w);
rect("整图边框",original.x,original.y,original.w,original.h,"none","#77959B",1);
label("整图标签","整图",original.x,272,original.w,20);

for(const data of [
  {scale:.6,y:258,tag:"60% 局部",tone:cyan,text:"#12616A"},
  {scale:.3,y:328,tag:"30% 局部",tone:gold,text:"#7E531E"}
]){
  const iw=Math.ceil(info.width*data.scale);
  const ih=Math.ceil(info.height*data.scale);
  // Bottom-right window is present in both regular grids in the production view generator.
  const crop={left:(info.width-iw)/info.width,top:(info.height-ih)/info.height,right:0,bottom:0};
  const windowH=windowW*ih/iw;
  const startY=original.y+original.h*crop.top+ (data.scale===.6?2:8);
  const targetY=data.y+windowH*.5;
  route(data.tag+"引线",[original.x+original.w,startY],[windowX,targetY],data.tone);
  rect(data.tag+"原图窗口",original.x+w*crop.left,original.y+h*crop.top,w*(1-crop.left),
    h*(1-crop.top),"none",data.tone,2);
  image(data.tag+"，裁自同一监控示意图",windowX,data.y,windowW,crop);
  rect(data.tag+"放大图边框",windowX,data.y,windowW,windowH,"none",data.tone,2);
  label(data.tag+"标签",data.tag,windowX,data.y+windowH+2,windowW,18,data.text);
}

await (await PresentationFile.exportPptx(deck)).save(path.join(root,"overview-inset.pptx"));
