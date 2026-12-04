import { FileBlob, PresentationFile } from "@oai/artifact-tool";

const [source, target] = process.argv.slice(2);
const presentation = await PresentationFile.importPptx(await FileBlob.load(source));
const slide = presentation.slides.getItem(4);
function get(name) {
  const shape = slide.shapes.items.find(item => item.name === name);
  if (!shape) throw new Error("Expected slide shape missing: " + name);
  return shape;
}
if (get("章节").text.toString() !== "多视图实测" ||
    get("局部栏标题").text.toString() !== "同一窗口放大") {
  throw new Error("The D296 zoom slide is not in the expected position.");
}

const whole = get("单视图得分");
const window = get("21 视图得分");
const wholeScore = whole.text.toString();
const windowScore = window.text.toString();
if (wholeScore !== "0.004" || windowScore !== "0.999") {
  throw new Error("Unexpected D296 visual scores.");
}

const noLine = {style:"solid",fill:"none",width:0};
function shape(name, geometry, left, top, width, height, fill = "none") {
  return slide.shapes.add({name, geometry, position:{left,top,width,height}, fill,line:noLine});
}
function label(name, text, x, y, w, h, size, color, bold = false) {
  const item = shape(name, "textbox", x, y, w, h);
  item.text = text;
  item.text.style = {typeface:"Microsoft YaHei",fontSize:size,color,bold,alignment:"left",
    verticalAlignment:"middle",insets:0,autoFit:"none",wrap:"none"};
}
function slideScore({name,caption,value,x,y,w,h,numberX,accent,captionColor,numberColor,numberSize}) {
  shape(name+"底板","rect",x,y,w,h,"#102B38/94");
  shape(name+"左边线","rect",x,y,3,h,accent);
  label(name+"说明",caption,x+14,y,w-numberX-18,h,18,captionColor);
  label(name+"数值",value,x+numberX,y,w-numberX-10,h,numberSize,numberColor,true);
}

slideScore({name:"整图内模型得分",caption:"整图得分",value:wholeScore,x:76,y:451,w:200,h:43,
  numberX:103,accent:"#AEC7CB",captionColor:"#E2EEF0",numberColor:"#F5F9F7",numberSize:28});
slideScore({name:"放大图内模型得分",caption:"该窗口得分",value:windowScore,x:952,y:245,w:250,h:55,
  numberX:127,accent:"#E9BB67",captionColor:"#F4E2BD",numberColor:"#FFD07C",numberSize:37});

whole.delete();
window.delete();
function move(name, left, width) {
  const item = get(name);
  const {top,height} = item.position;
  item.position = {left,top,width,height};
}
move("单视图分数分隔线",177,1);
move("单视图结果",194,286);
const multiview = get("21 视图策略");
multiview.text.replace("21 视图","21 视图取最高分");
move("21 视图策略",579,189);
move("21 视图分数分隔线",771,1);
move("21 视图结果",787,400);
get("数据口径").text.replace("同一分类器，告警阈值均为 0.55。","同一分类器，视觉初判阈值 0.55。");

await (await PresentationFile.exportPptx(presentation)).save(target);
