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
const subtitles={overhead:"青蓝仓库俯视",fire:"青蓝装卸区和局部火情",loading:"青蓝卷帘门和地面反光",camera:"青蓝梁架与摄像头","left-racks":"青蓝左侧货架与托盘",residential:"青蓝左侧居民区入口",garage:"青蓝地下车库",street:"青蓝左侧沿街商铺"};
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
  shape(slide,"栏目条浅色底","rect",0,0,1280,64,"#E4F1F5");
  shape(slide,"栏目条下边线","rect",0,63,1280,1,"#A2BEC8");
  slide.shapes.add({
    name:"当前小节深青斜切底",geometry:"custom",
    position:{left:0,top:0,width:415,height:63},
    fill:{type:"gradient",gradientKind:"linear",angleDeg:0,stops:[
      {offset:0,color:"#102F3D"},{offset:100000,color:"#174C5D"}
    ]},line:noLine,
    customPaths:[{width:415,height:63,commands:[
      {moveTo:{x:0,y:0}},{lineTo:{x:348,y:0}},{lineTo:{x:415,y:63}},
      {lineTo:{x:0,y:63}},{close:{}}
    ]}]
  });
  shape(slide,"当前小节浅金标记","rect",38,20,3,24,"#E9C989");
  text(slide,"当前小节",current,53,10,320,43,current.length>10?25:30,"#F3FAFC",true);
  const first=421, width=133;
  for(const [i,title] of sectionNames.entries()){
    const x=first+i*width;
    const active=i===chapter;
    if(i) shape(slide,"章节分隔 "+i,"rect",x,20,1,23,"#ACC7D0");
    text(slide,(active?"当前章节 ":"章节栏目 ")+title,title,x+5,13,width-10,34,20,
      active?"#0F4F60":"#3B5B66",active,"center");
    if(active) shape(slide,"当前章节浅金指示","rect",x+(width-58)/2,51,58,3,"#BD9250");
  }
}

for(const {slide,chapter,art,wash} of config.sections){
  const original=deck.slides.getItem(slide-1);
  const current=shapes(original,"当前小节")?.text.toString();
  if(!current) throw new Error("Expected section label on slide "+slide);
  const q=fragments.slides.add();
  const file=path.join(project,"output","答辩素材包_20261125","背景",config.assets[art]);
  const bytes=await fs.readFile(file);
  q.images.add({blob:bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength),
    contentType:"image/png",alt:subtitles[art],fit:"cover",
    position:{left:0,top:0,width:1280,height:720}});
  if (wash) shape(q,"场景上方青蓝柔化层","rect",0,0,1280,720,"#F1F7F9/"+wash);
  function veil(name,y,w,h,details) {
    shape(q,name,"rect",0,y,w,h,{type:"gradient",gradientKind:"linear",angleDeg:90,
      stops:details.map(([offset,opacity])=>({offset,color:"#F1F7F9/"+opacity}))});
  }
  if (art==="residential") veil("场景局部过渡·标题",64,1278,159,[[0,70],[65000,48],[100000,0]]);
  if (art==="street") veil("场景局部过渡·文字",483,1280,237,[[0,0],[22000,61],[73000,59],[100000,5]]);
  header(q,current,chapter);
}

await (await PresentationFile.exportPptx(fragments)).save(path.join(work,"navigation-parts.pptx"));



