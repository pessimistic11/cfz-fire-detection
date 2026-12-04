import fs from "node:fs/promises";
import path from "node:path";
import {fileURLToPath} from "node:url";
import {FileBlob,Presentation,PresentationFile} from "@oai/artifact-tool";

const work=path.dirname(fileURLToPath(import.meta.url));
const project=path.resolve(work,"../..");
const [input]=process.argv.slice(2);
const config=JSON.parse((await fs.readFile(path.join(work,"variants.json"),"utf8")).replace(/^\uFEFF/,""));
const deck=await PresentationFile.importPptx(await FileBlob.load(input));
const fragments=Presentation.create({slideSize:{width:1280,height:720}});
const noLine={style:"solid",fill:"none",width:0};
const sectionNames=["总览","训练与验证","多视图","告警复核","回放结果","备答"];
const subtitles={architecture:"浅青蓝仓储线稿背景",cases:"冷灰折光背景",results:"暖白香槟光背景"};
const shapes=(slide,name)=>slide.shapes.items.find(q=>q.name===name);

function shape(slide,name,geometry,left,top,width,height,fill="none"){
  return slide.shapes.add({name,geometry,position:{left,top,width,height},fill,line:noLine});
}
function text(slide,name,value,x,y,w,h,size,color,bold=false,align="left"){
  const q=shape(slide,name,"textbox",x,y,w,h);
  q.text=value;
  q.text.style={typeface:"Microsoft YaHei",fontSize:size,color,bold,alignment:align,
    verticalAlignment:"middle",insets:0,autoFit:"none",wrap:"none"};
}
function header(slide,current,chapter){
  shape(slide,"栏目条浅色底","rect",0,0,1280,64,"#E9F0F3");
  shape(slide,"栏目条下边线","rect",0,63,1280,1,"#B3C5CC");
  slide.shapes.add({
    name:"当前小节深青斜切底",geometry:"custom",
    position:{left:0,top:0,width:415,height:63},
    fill:{type:"gradient",gradientKind:"linear",angleDeg:0,stops:[
      {offset:0,color:"#0C2B3A"},{offset:100000,color:"#155767"}
    ]},line:noLine,
    customPaths:[{width:415,height:63,commands:[
      {moveTo:{x:0,y:0}},{lineTo:{x:348,y:0}},{lineTo:{x:415,y:63}},
      {lineTo:{x:0,y:63}},{close:{}}
    ]}]
  });
  shape(slide,"当前小节浅金标记","rect",38,20,3,24,"#E9C989");
  text(slide,"当前小节",current,53,10,320,43,current.length>10?25:30,"#F6F9F8",true);
  const first=421, width=133;
  for(const [i,title] of sectionNames.entries()){
    const x=first+i*width;
    const active=i===chapter;
    if(i) shape(slide,"章节分隔 "+i,"rect",x,20,1,23,"#B9C8CF");
    text(slide,(active?"当前章节 ":"章节栏目 ")+title,title,x+5,13,width-10,34,20,
      active?"#0E4B56":"#465C65",active,"center");
    if(active) shape(slide,"当前章节浅金指示","rect",x+(width-58)/2,51,58,3,"#BC9150");
  }
}

for(const {slide,chapter,art} of config.sections){
  const original=deck.slides.getItem(slide-1);
  const current=shapes(original,"章节")?.text.toString();
  if(!current) throw new Error("Expected section label on slide "+slide);
  const q=fragments.slides.add();
  const file=path.join(project,"output","答辩素材包_20261125","背景",config.assets[art]);
  const bytes=await fs.readFile(file);
  q.images.add({blob:bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength),
    contentType:"image/png",alt:subtitles[art],fit:"cover",
    position:{left:0,top:0,width:1280,height:720}});
  header(q,current,chapter);
}

const closing=deck.slides.getItem(9);
if(shapes(closing,"收束小标题")?.text.toString()!=="结论与下一步"){
  throw new Error("Expected closing section on slide ten");
}
const q=fragments.slides.add();
text(q,"收束小标题","结论与展望",110,46,550,35,18,"#E9CF96",true);
text(q,"方案展望标签","方案展望",64,430,690,36,22,"#E9CF96",true);
text(q,"多帧动态检测展望","引入多帧图像，做动态火焰检测",64,473,765,47,29,"#FAFDFD",true);
text(q,"多帧动态检测说明","利用火焰的闪烁和轮廓变化，辅助区分灯光干扰。",64,524,795,41,24,"#E9F5F6");
await (await PresentationFile.exportPptx(fragments)).save(path.join(work,"navigation-parts.pptx"));

