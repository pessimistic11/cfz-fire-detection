import fs from "node:fs/promises";
import path from "node:path";
import { Presentation, PresentationFile } from "@oai/artifact-tool";

const project = process.cwd();
const build = path.join(project, "build", "cover-arc");
await fs.mkdir(build,{recursive:true});
const deck = Presentation.create({ slideSize: { width: 1280, height: 720 } });
const font = "Microsoft YaHei";
const c = {
  ink:"#142B39", mid:"#395969", muted:"#4D6572", teal:"#176F79",
  pale:"#F2F7F9", cloud:"#E0EDF0", line:"#B7CBD3", dark:"#0B2634",
  white:"#FAFDFD", soft:"#CEE6E9", gold:"#F2D69D", orange:"#AA471E"
};
const noLine = {style:"solid",fill:"none",width:0};

function rect(s,name,x,y,w,h,fill,line="none",stroke=0,geometry="rect") {
  return s.shapes.add({name,geometry,position:{left:x,top:y,width:w,height:h},
    fill,line:stroke ? {style:"solid",fill:line,width:stroke} : noLine});
}
function tx(s,name,value,x,y,w,h,o={}) {
  const sh=rect(s,name,x,y,w,h,"none","none",0,"textbox");
  sh.text=value;
  sh.text.style={typeface:font,fontSize:o.size ?? 25,color:o.color ?? c.ink,bold:o.bold ?? false,
    insets:0,alignment:o.align ?? "left",verticalAlignment:"middle",autoFit:"none",wrap:o.wrap ?? "none"};
  return sh;
}
async function asset(name) {
  const b=await fs.readFile(path.join(project,"assets",name));
  return b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength);
}
async function picture(s,file,alt,x,y,w,h,fit="cover") {
  return s.images.add({blob:await asset(file),contentType:"image/png",alt,fit,
    position:{left:x,top:y,width:w,height:h}});
}
function head(s,name,description) {
  s.background.fill=c.pale;
  tx(s,"页标题",name,72,48,1136,63,{size:46,bold:true});
  tx(s,"页说明",description,74,119,1132,38,{size:24,color:c.mid});
  rect(s,"标题区下方分隔线",73,182,1134,1,c.line);
  rect(s,"标题区青蓝色定位线",73,181,94,3,c.teal);
}


function shade(s,name,opacity) {
  rect(s,name,0,0,925,720,{
    type:"gradient",gradientKind:"linear",angleDeg:0,
    stops:[{offset:0,color:"#0B2534/"+opacity},{offset:53500,color:"#0B2534/"+opacity},
           {offset:100000,color:"#0B2534/0"}]
  });
}
// Arc cover based on user's composition reference.
{
  const s=deck.slides.add();
  s.background.fill=c.dark;
  await picture(s,"cover-arc.png","仓库监控俯视与右侧局部火情的封面示意",0,0,1280,720);
  const event=s.shapes.add({name:"赛事信息条",geometry:"roundRect",borderRadius:16,
    position:{left:74,top:113,width:224,height:38},fill:"#355C69/88",
    line:{style:"solid",fill:"#789EA5/80",width:1}});
  tx(s,"赛事名称","算法挑战赛决赛",91,114,194,35,{size:20,bold:true,color:"#EEF6F7"});
  await picture(s,"title-gold.png","浅金书写主标题 监控火情识别",58,155,695,232,"contain");
  tx(s,"封面副标题","高光复判与火焰空间保护",77,368,665,53,{size:35,bold:true,color:c.white});
  rect(s,"标题下金色短线",77,442,113,1.5,"#E6C888/90");
  s.speakerNotes.text="弧线版封面。背景使用题材示意图，左侧为赛事信息、浅金书写标题及副标题。原有字形和新背景分别为可替换的独立图片层。赛道行与副标题是可编辑文本。";
}

// Section opener: the cooler chamfered glass scene is the companion reference.
{
  const s=deck.slides.add();
  s.background.fill=c.dark;
  await picture(s,"section-steel.png","蓝灰仓库取景框章节场景示意",0,0,1280,720);
  shade(s,"蓝灰章节渐隐罩层",78);
  tx(s,"章节小标题","研究方案",78,191,440,35,{size:24,bold:true,color:c.soft});
  tx(s,"章节标题","告警撤回与恢复",74,246,574,88,{size:57,bold:true,color:c.white});
  rect(s,"章节分隔线",78,356,92,2,"#73C1CA");
  tx(s,"章节说明","A1 高光复判与 C 火焰空间保护",78,384,560,46,{size:27,color:c.white});
  s.speakerNotes.text="章节页。蓝灰取景框背景来自选定的第二个设计方向，内容全部是可编辑文本。右侧为生成的场景示意。";
}

// Method: flat technical layout and four native process elements.
{
  const s=deck.slides.add();
  head(s,"高光复判与空间保护","先用 21 视图初筛，再按告警状态逐步复判");
  const methods=[
    ["视觉初筛","同一模型看 21 个视图","原分 ≥ 0.55 进入复判"],
    ["A1 高光复判","高分近灰图压低高光","重算概率，低分撤回"],
    ["光源复判","在原图定位亮区","应用固定光源规则"],
    ["C 空间保护","只处理光源撤回图","两个种子框一致则恢复"],
  ];
  const start=73, gap=22, width=267;
  for (const [i,stage] of methods.entries()) {
    const x=start+i*(width+gap);
    rect(s,"流程标题色带 " + stage[0],x,250,width,7,i===3 ? c.teal : "#7298A9");
    tx(s,"流程节点 " + stage[0],stage[0],x,281,width,46,{size:30,bold:true});
    tx(s,"流程说明 " + stage[0],stage[1],x,348,width,34,{size:22,color:c.mid});
    tx(s,"流程门槛 " + stage[0],stage[2],x,392,width,34,{size:22,color:c.mid});
    if(i<methods.length-1) {
      rect(s,"箭头连接 " + stage[0],x+width-1,299,19,13,"#87A9B5","none",0,"rightArrow");
    }
  }
  rect(s,"底部框规则色底",73,500,1134,86,c.cloud);
  rect(s,"底部规则左侧标线",73,500,5,86,c.teal);
  tx(s,"框规则名","C 的恢复条件",98,521,190,42,{size:23,bold:true,color:c.teal});
  tx(s,"框规则细节","两框置信度均 ≥ 0.25，IoU ≥ 0.30，且框中心在最高分视图内",298,521,886,42,{size:22,color:c.ink});
  s.speakerNotes.text="来自项目答辩讲稿及歧路复核。A1 入口为 p≥0.90 且整图低色度像素≥98%。C 仅恢复光源规则撤回的告警。研究参照为纯 0.55，与正式提交包阈值不同。";
}

// Evidence images are replaceable, and all captions and frames are native.
{
  const s=deck.slides.add();
  head(s,"火焰空间保护的两种结果","相同的框一致性规则既可能救回小火，也可能放回眩光误报");
  const cases=[
    {x:73,file:"case-C0017.png",alt:"C0017 灰度小火叠图",name:"C0017  灰度小火",text:"框与小火位置一致，恢复告警",accent:c.teal},
    {x:659,file:"case-D724.png",alt:"D724 过曝路灯叠图",name:"D724  过曝路灯",text:"多个种子把眩光框成火焰，放回误报",accent:c.orange},
  ];
  for (const q of cases) {
    rect(s,"取景框底 "+q.name,q.x,212,548,270,"#182C37");
    await picture(s,q.file,q.alt,q.x+1,213,546,268,"contain");
    rect(s,"可编辑的蓝灰取景边框 "+q.name,q.x,212,548,270,"none","#99B2BE",1.4);
    rect(s,"案例状态标线 "+q.name,q.x,512,4,85,q.accent);
    tx(s,"案例标题 "+q.name,q.name,q.x+20,511,518,44,{size:29,bold:true});
    tx(s,"案例说明 "+q.name,q.text,q.x+20,565,518,34,{size:23,color:c.mid});
  }
  tx(s,"图例","项目同图回放叠图，彩框表示模型的空间响应",73,637,1134,25,{size:18,color:c.muted});
  s.speakerNotes.text="图源为 A_C跨场景验证_20261124/C/R0_anchors_02/both/n3/overlays/001.png 和 002.png。真实标签来自项目回放记录。";
}

// Results: fully native table and a single, concrete takeaway.
{
  const s=deck.slides.add();
  head(s,"组合回放结果","按同一张图串接 A1 与 C 的缓存结果");
  const rows=[
    ["样本与指标","纯 0.55","A1","C","A1 + C","历史 0.55 + HSV"],
    ["历史 284 图加权 F1","0.5935","0.6074","0.6109","0.6219","0.6787"],
    ["外部回顾 49 图 F1","0.8571","0.8571","0.8571","0.8571","0.7600"],
    ["35 图诊断小火命中","24/26","24/26","23/26","23/26","0/26"],
  ];
  const table=s.tables.add({rows:4,columns:6,left:73,top:222,width:1134,height:254,
    values:rows,columnWidths:[280,150,130,120,190,264]});
  table.borders.assign({style:"solid",fill:"#ADC1CC",width:1});
  for(let r=0;r<rows.length;r++){
    table.rows[r].height=r===0?62:64;
    for(let ci=0;ci<rows[r].length;ci++){
      const cell=table.getCell(r,ci);
      cell.fill=r===0?(ci===4?c.teal:"#254452"):(ci===4?"#D8ECED":(r%2?"#FFFFFF":"#EDF4F6"));
      cell.text.style={typeface:font,fontSize:ci===0?22:23,
        color:r===0?c.white:c.ink,bold:r===0||ci===4,
        alignment:ci===0?"left":"center",verticalAlignment:"middle",
        insets:{left:ci===0?13:6,right:6,top:5,bottom:5},wrap:"none"};
    }
  }
  rect(s,"结果说明分隔线",73,514,1134,1,c.line);
  tx(s,"关键结论","历史组误报从 43 降至 35，命中真火仍为 52 张",74,534,1131,52,
     {size:30,bold:true,color:c.teal});
  tx(s,"口径说明","35 图诊断中的灰度小火来自同一火事件。",75,605,1129,34,{size:19,color:c.muted});
  s.speakerNotes.text="数据来自 CFZ答辩AC组合回放_20261124.json。历史 HSV 表示历史 0.55 加 HSV 比较方案。组合回放为回顾性评估。";
}

// Closing layout: high contrast, usable for conclusions or questions.
{
  const s=deck.slides.add();
  s.background.fill=c.dark;
  await picture(s,"cover-teal.png","仓库火情场景作为收尾页的右侧设计图",0,0,1280,720);
  shade(s,"青蓝收尾渐隐罩层",96);
  tx(s,"收尾标题","结论与后续验证",72,100,550,86,{size:53,bold:true,color:c.white});
  rect(s,"收尾强调线",74,211,114,2,"#72BCC4");
  tx(s,"第一组要点标题","当前证据",74,267,535,45,{size:28,bold:true,color:c.gold});
  tx(s,"第一组要点","组合可解释告警的撤回与恢复",74,324,535,44,{size:25,color:c.white});
  tx(s,"第二组要点标题","场景验证",74,434,535,45,{size:28,bold:true,color:c.gold});
  tx(s,"第二组要点","按监控机位和火事件隔离评估",74,491,535,44,{size:25,color:c.white});
  s.speakerNotes.text="收尾页或问答页模板。右侧为可更换的生成示意图，左侧全部为可编辑文本。";
}

const draftPath=path.join(build,"candidate.pptx");
await (await PresentationFile.exportPptx(deck)).save(draftPath);
for(const [i,s] of deck.slides.items.entries()){
  const blob=await deck.export({slide:s,format:"png",scale:1});
  await fs.writeFile(path.join(build,"preview-"+(i+1)+".png"),new Uint8Array(await blob.arrayBuffer()));
}
console.log("Exported", deck.slides.items.length, draftPath);

