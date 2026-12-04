import fs from "node:fs/promises";
import path from "node:path";
import { FileBlob, PresentationFile } from "@oai/artifact-tool";

const [source, target] = process.argv.slice(2);
const root = path.resolve(path.dirname(source), "../..");
const samplePath = path.join(root, "output", "答辩素材包_20261125", "真实样本", "样本索引.json");
const index = JSON.parse((await fs.readFile(samplePath, "utf8")).replace(/^\uFEFF/, ""));
const record = index.research_images.find(entry => entry.id === "D296");
const presentation = await PresentationFile.importPptx(await FileBlob.load(source));
const slide = presentation.slides.getItem(4);
if (presentation.slides.items.length !== 11 ||
    !slide.shapes.items.some(shape => shape.text.toString() === "多视图实测") ||
    slide.images.items.length !== 3) {
  throw new Error("The expected D296 comparison must be the fifth slide.");
}

const keepNames = new Set(["青蓝顶边", "浅金章节线", "章节", "标题", "副标题", "页脚边线"]);
const removed = slide.shapes.items.filter(shape => !keepNames.has(shape.name));
if (removed.length < 10) throw new Error("Comparison elements were not found.");
for (const shape of removed) shape.delete();

const [imageW, imageH] = record.pixel_size;
const [left, top, right, bottom] = record.highest_view_box;
const width = right - left;
const height = bottom - top;
const original = { x: 64, y: 263, w: 432, h: 432 * imageH / imageW };
const magnified = { x: 566, y: 232, w: 650, h: 650 * height / width };
const frame = { x0: original.x + left * original.w / imageW, y0: original.y + top * original.h / imageH,
  x1: original.x + right * original.w / imageW, y1: original.y + bottom * original.h / imageH };
const noLine = { style: "solid", fill: "none", width: 0 };
const ink = "#102B38";
const teal = "#135B55";
const gold = "#F7C56C";
const darkGold = "#92703D";
function box(name, geometry, x, y, w, h, fill = "none", line = noLine) {
  return slide.shapes.add({name, geometry, position: {left:x, top:y, width:w, height:h}, fill, line});
}
function lineStyle(color, size) {
  return { style: "solid", fill: color, width: size };
}
function label(name, content, x, y, w, h, size, color = ink, bold = false) {
  const shape = box(name, "textbox", x, y, w, h);
  shape.text = content;
  shape.text.style = {typeface:"Microsoft YaHei", fontSize:size, color, bold, insets:0,
    alignment:"left", verticalAlignment:"middle", autoFit:"none", wrap:"none"};
}
function place(image, {x, y, w, h}) {
  image.position = {left:x, top:y, width:w, height:h};
}
function pathShape(name, points, fill, line, closed = false) {
  const x = Math.min(...points.map(p=>p[0]));
  const y = Math.min(...points.map(p=>p[1]));
  const w = Math.max(...points.map(p=>p[0])) - x;
  const h = Math.max(...points.map(p=>p[1])) - y;
  const commands = points.map(([px, py], i)=>({[i === 0 ? "moveTo" : "lineTo"]:{x:px-x,y:py-y}}));
  if (closed) commands.push({close:{}});
  slide.shapes.add({name, geometry:"custom", position:{left:x,top:y,width:w,height:h}, fill, line,
    customPaths:[{width:w,height:h,commands}]});
}

const [, whole, crop] = slide.images.items;
if (whole.position.left !== 64 || crop.position.left !== 672) {
  throw new Error("Unexpected original and crop positions in the source slide.");
}
place(whole, original);
place(crop, magnified);
box("整图外沿", "rect", original.x, original.y, original.w, original.h, "none", lineStyle("#6F8C96",1));
const masks = [
  [original.x, original.y, original.w, frame.y0-original.y],
  [original.x, frame.y1, original.w, original.y+original.h-frame.y1],
  [original.x, frame.y0, frame.x0-original.x, frame.y1-frame.y0],
  [frame.x1, frame.y0, original.x+original.w-frame.x1, frame.y1-frame.y0],
];
for (const [i, dims] of masks.entries()) box("窗外区域降亮 " + (i+1), "rect", ...dims, "#071E29/35");

pathShape("原图取景框到同窗放大的连接区",
  [[frame.x1,frame.y0],[magnified.x,magnified.y],[magnified.x,magnified.y+magnified.h],[frame.x1,frame.y1]],
  "#E9C885/21", lineStyle("#BA8C43",1.5), true);
box("原图金框 · 最高分窗口", "rect", frame.x0, frame.y0, frame.x1-frame.x0, frame.y1-frame.y0,
  "none", lineStyle(gold,3));
box("放大图金框 · 同一窗口", "rect", magnified.x, magnified.y, magnified.w, magnified.h,
  "none", lineStyle("#C59755",2));

label("整图栏标题", "整图取窗", 64, 216, 432, 34, 26, ink, true);
label("局部栏标题", "同一窗口放大", 566, 185, 650, 36, 27, teal, true);
box("图例金框", "rect", 65, 522, 17, 13, "none", lineStyle(darkGold,2));
label("整图取窗图例", "21 视图中得分最高的窗口", 94, 514, 361, 31, 19, ink);

box("盆内火苗定位圈", "ellipse", 949, 381, 36, 36, "none", lineStyle("#FFE8B1",2.3));
pathShape("火苗标注引线", [[980,386],[1006,357]], "none", lineStyle("#FFE8B1",1.6));
box("火苗标注底", "rect", 1004, 328, 104, 32, "#102B38/88");
label("火苗标注", "盆中火苗", 1013, 329, 88, 30, 19, "#FFF4DD", true);

const scoresSource = JSON.parse((await fs.readFile(path.join(root, "..", "答辩算法证据_20261124",
  "视觉视图数量对照_20261124.json"),"utf8")).replace(/^\uFEFF/,""));
const scored = scoresSource.groups.historical_D.rows.find(row => row.image_id === record.id);
const rows = [
  { key:"1", x:64, w:432, tag:"单视图",             fill:"#E4EEF0", tone:ink },
  { key:"21",x:566,w:650, tag:"21 视图",            fill:"#D6EDE7", tone:teal },
];
for (const { key,x,w,tag,fill,tone } of rows) {
  const score = scored.scores[key].toFixed(3);
  const decision = scored.predictions[key] ? "告警（命中）" : "未告警（漏报）";
  const tagWidth = key === "1" ? 114 : 127;
  box(tag+"告警结果底色", "rect", x, 608, w, 43, fill);
  label(tag+"策略", tag, x+13, 612, tagWidth-15, 34, 20, tone, true);
  label(tag+"得分", score, x+tagWidth, 609, 108, 39, 31, tone, true);
  box(tag+"分数分隔线", "rect", x+tagWidth+112, 619, 1, 21, "#A0BBBD");
  label(tag+"结果", decision, x+tagWidth+125, 612, w-tagWidth-130, 34, 20, tone, true);
}
label("数据口径", "同一分类器，告警阈值均为 0.55。右图直接裁剪放大。", 65, 663, 1145, 29, 17, "#526C75");
await (await PresentationFile.exportPptx(presentation)).save(target);


