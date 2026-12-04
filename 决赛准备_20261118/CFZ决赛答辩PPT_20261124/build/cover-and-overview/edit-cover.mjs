import path from "node:path";
import { FileBlob, PresentationFile } from "@oai/artifact-tool";

const [source, target] = process.argv.slice(2);
const presentation = await PresentationFile.importPptx(await FileBlob.load(source));
const cover = presentation.slides.getItem(0);
if (presentation.slides.items.length !== 12 ||
    !cover.shapes.items.some(q => q.name === "赛事名称") ||
    !presentation.slides.getItem(2).shapes.items.some(q => q.text.toString() === "训练与单帧告警流程")) {
  throw new Error("The current presentation does not match the reviewed cover and outline.");
}

const noLine = { style: "solid", fill: "none", width: 0 };
function addShape(name, geometry, left, top, width, height, fill = "none") {
  return cover.shapes.add({
    name: "封面更新 · " + name, geometry,
    position: { left, top, width, height }, fill, line: noLine
  });
}
function label(name, value, left, top, width, height, fontSize, color, bold = false) {
  const shape = addShape(name, "textbox", left, top, width, height);
  shape.text = value;
  shape.text.style = {
    typeface: "Microsoft YaHei", fontSize, color, bold, insets: 0,
    alignment: "left", verticalAlignment: "middle", autoFit: "none", wrap: "none"
  };
}

label("队名", "CFZ 队", 80, 486, 120, 45, 32, "#F2D9A1", true);
addShape("学校前分隔线", "rect", 202, 499, 1, 22, "#DBC591/66");
label("学校", "杭州电子科技大学", 220, 489, 286, 42, 23, "#E4F1F0");
label("队员提示", "队员", 80, 536, 66, 37, 20, "#B5CED3");
label("队员姓名", "陈乐观　周凯琦　樊雨泽", 149, 534, 370, 41, 24, "#F7F8F2");

const corners = [
  ["左上", 982, 329, 1, 1],
  ["右上", 1132, 329, -1, 1],
  ["左下", 982, 488, 1, -1],
  ["右下", 1132, 488, -1, -1]
];
const cornerColor = "#F4D899/76";
const arm = 20;
const stroke = 2.5;
for (const [name, x, y, dx, dy] of corners) {
  addShape("火情区域" + name + "横边", "rect",
    dx > 0 ? x : x - arm, dy > 0 ? y : y - stroke, arm, stroke, cornerColor);
  addShape("火情区域" + name + "竖边", "rect",
    dx > 0 ? x : x - stroke, dy > 0 ? y : y - arm, stroke, arm, cornerColor);
}
addShape("示意标签底", "rect", 982, 294, 127, 29, "#102D38/88");
label("火情区域示意", "火情区域示意", 992, 294, 117, 29, 17, "#F4DCAC");
await (await PresentationFile.exportPptx(presentation)).save(path.resolve(target));
