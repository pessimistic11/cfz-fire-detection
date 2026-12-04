const pptxgen = require("pptxgenjs");
const path = require("path");

const EV = "C:/Users/34756/Desktop/人工智能挑战赛/docs/coordination/reports/school_selection/evidence/ui_optimize_20260829/";
const PB = "C:/Users/34756/Desktop/人工智能挑战赛/docs/deliverables/ppt_build/";
const OUT = "C:/Users/34756/Desktop/人工智能挑战赛/docs/deliverables/校赛展示PPT_超详细素材版_20260830.pptx";

const BG = "FFFFFF", DARK = "1B2431", PRIMARY = "B4232A", ACCENT = "E8590C";
const TEXT = "1F2937", MUTED = "6B7280", TINT = "FAEDEA", LINEC = "E5E7EB";
const DMUTE = "9CA3AF", DSOFT = "E5E7EB", AMBER = "F0A202", GREEN = "2F9E44";
const F = "Microsoft YaHei";
const W = 13.33, H = 7.5, M = 0.5;

let p = new pptxgen();
p.layout = "LAYOUT_WIDE";
p.author = "Fire Vision Warning Team";
p.title = "可见明火智能预警系统 · 超详细素材版";

const T = (s, t, o) => s.addText(t, Object.assign({ fontFace: F, margin: 0 }, o));
const head = (s, t, tag) => {
  T(s, t, { x: M, y: 0.32, w: W - 2 * M - 1.5, h: 0.62, fontSize: 26, bold: true, color: TEXT });
  if (tag) T(s, tag, { x: W - M - 1.5, y: 0.42, w: 1.5, h: 0.4, fontSize: 11, color: MUTED, align: "right" });
};
const src = (s, t) => T(s, t, { x: M, y: 7.1, w: W - 2 * M, h: 0.3, fontSize: 10.5, color: MUTED });
const box = (s, x, y, w, h, fill, lineC) => s.addShape(p.shapes.ROUNDED_RECTANGLE, {
  x, y, w, h, rectRadius: 0.06, fill: { color: fill }, line: lineC ? { color: lineC, width: 1 } : { type: "none" }
});
const shadow = () => ({ type: "outer", color: "000000", blur: 7, offset: 2, angle: 60, opacity: 0.16 });
const sq = (s, x, y, c) => s.addShape(p.shapes.RECTANGLE, { x, y, w: 0.12, h: 0.12, fill: { color: c || PRIMARY }, line: { type: "none" } });
const rows = (s, x, y, w, items, step, fs1, fs2) => items.forEach((it, i) => {
  sq(s, x, y + i * step + 0.06, it[2] || PRIMARY);
  T(s, it[0], { x: x + 0.27, y: y + i * step, w: w - 0.27, h: 0.32, fontSize: fs1 || 13.5, bold: true, color: TEXT });
  T(s, it[1], { x: x + 0.27, y: y + i * step + 0.33, w: w - 0.27, h: step - 0.38, fontSize: fs2 || 11.5, color: MUTED });
});
// montage slide factory
function montageSlide(title, img, dispW, pw, ph, capText, rightItems, bandText, notes, srcT, tag) {
  const s = p.addSlide(); s.background = { color: BG };
  head(s, title, tag);
  const imW = dispW, imH = dispW * ph / pw;
  const imX = M, imY = 1.28;
  s.addImage({ path: img, x: imX, y: imY, w: imW, h: imH });
  s.addShape(p.shapes.RECTANGLE, { x: imX, y: imY, w: imW, h: imH, fill: { type: "none" }, line: { color: LINEC, width: 1 } });
  T(s, capText, { x: imX, y: imY + imH + 0.1, w: imW, h: 0.72, fontSize: 11, color: MUTED });
  const rx = imX + imW + 0.35, rw = W - rx - M;
  rows(s, rx, 1.32, rw, rightItems, 1.14, 13, 11);
  if (bandText) {
    box(s, rx, 6.0, rw, 0.95, TINT);
    T(s, bandText, { x: rx + 0.22, y: 6.12, w: rw - 0.44, h: 0.72, fontSize: 11.5, color: TEXT, valign: "middle" });
  }
  src(s, srcT);
  s.addNotes(notes);
  return s;
}

// ---------- 1 cover (dark) ----------
let s = p.addSlide(); s.background = { color: DARK };
T(s, "浙江省大学生人工智能竞赛 · 校赛展示", { x: 0.7, y: 0.5, w: 6.5, h: 0.3, fontSize: 12.5, color: DMUTE, charSpacing: 2 });
T(s, "可见明火智能预警系统", { x: 0.7, y: 1.15, w: 7.2, h: 1.0, fontSize: 42, bold: true, color: "FFFFFF" });
T(s, "超详细素材版 —— 全部图证、消融与讲解，供挑选合并", { x: 0.7, y: 2.25, w: 7.2, h: 0.4, fontSize: 16, color: ACCENT });
T(s, "图像级明火识别 · 视频分级预警 · 可审计结果导出", { x: 0.7, y: 2.78, w: 7.2, h: 0.35, fontSize: 13, color: DSOFT });
const stat = (x, num, lab, c) => {
  T(s, num, { x, y: 3.9, w: 2.3, h: 0.75, fontSize: 38, bold: true, color: c });
  T(s, lab, { x, y: 4.62, w: 2.4, h: 0.55, fontSize: 11.5, color: DMUTE });
};
stat(0.7, "0.8891", "跨来源 OOF F1（冻结阈值）", ACCENT);
stat(3.2, "10 条", "闭环消融路线全部裁决", "FFFFFF");
stat(5.7, "60 张", "冻结管线实拍框选样本", "FFFFFF");
s.addImage({ path: path.join(EV, "isa101_single_positive_fire.png"), x: 8.1, y: 1.35, w: 4.7, h: 2.94 });
s.addShape(p.shapes.RECTANGLE, { x: 8.1, y: 1.35, w: 4.7, h: 2.94, fill: { type: "none" }, line: { color: "3A4356", width: 1 } });
T(s, "单图检测实况：集成分数 0.6011、正例投票 3/3", { x: 8.1, y: 4.4, w: 4.7, h: 0.35, fontSize: 10.5, color: DMUTE });
s.addImage({ path: path.join(PB, "dv_wall_high.png"), x: 8.1, y: 4.95, w: 4.7, h: 1.58 });
s.addShape(p.shapes.RECTANGLE, { x: 8.1, y: 4.95, w: 4.7, h: 1.58, fill: { type: "none" }, line: { color: "3A4356", width: 1 } });
T(s, "高置信明火框选墙（本素材版新增）", { x: 8.1, y: 6.6, w: 4.7, h: 0.35, fontSize: 10.5, color: DMUTE });
T(s, "2026-08", { x: 0.7, y: 6.85, w: 2, h: 0.3, fontSize: 11, color: DMUTE });
s.addNotes("这份是素材库版本：所有图证页都可以整页搬进正式版。封面右侧上下两张就是系统实况与新增的框选墙。");

// ---------- 2 guide ----------
s = p.addSlide(); s.background = { color: BG };
head(s, "素材导览：五个图证专题 + 治理与消融全量", "导览");
const guide = [
  ["图证 A（P5）", "高置信明火框选墙：9 张 0.72+ 的正类，看“框得准”"],
  ["图证 B（P6）", "低分真火墙：9 张 0.08–0.45 的远/小/暗火，看“召回从哪来”"],
  ["图证 C（P7）", "多 seed 分歧：4 张分歧最大的图，看“软投票怎么纠偏”"],
  ["图证 D/E（P8–9）", "误报放大镜：高分档 8 张 + 中低分档 8 张，按档位上色"],
  ["分布与阈值（P10–13）", "158 个误报分布、权衡曲线、0.10 档对比、0.55 档对比"],
  ["系统与消融（P14–21）", "数据集总览、方案、主结果、训练侧/复核器消融、B6 三页界面、方法论"],
];
guide.forEach((g, i) => {
  const gy = 1.35 + i * 0.92;
  box(s, M, gy, 12.33, 0.78, i % 2 ? "F7F8FA" : "FFFFFF", LINEC);
  T(s, g[0], { x: 0.75, y: gy + 0.08, w: 2.6, h: 0.6, fontSize: 13.5, bold: true, color: PRIMARY, valign: "middle" });
  T(s, g[1], { x: 3.5, y: gy + 0.08, w: 9.2, h: 0.6, fontSize: 12.5, color: TEXT, valign: "middle" });
});
src(s, "使用建议：挑整页并入正式版即可，每页备注栏都写好了独立成立的小讲稿（不必依赖前后页）。");
s.addNotes("导览页：这份素材版按专题组织。每个图证页的备注都是独立小讲稿，单独拿去也能讲。与正式版重复的页面（数据集、主结果、消融表）也保留在这里，方便对照着挑。");

// ---------- 3 task ----------
s = p.addSlide(); s.background = { color: BG };
head(s, "任务与挑战：极度不平衡下的 0/1 明火判定", "背景");
box(s, M, 1.2, 5.9, 1.9, "FFFFFF", LINEC);
T(s, [
  { text: "输入单张图像，输出 0/1：是否存在「可见明火」", options: { fontSize: 15, bold: true, color: TEXT, breakLine: true } },
  { text: "官方数据：训练池 1,100 张 · 测试 1,198 张（未发布）", options: { fontSize: 13, color: TEXT, breakLine: true } },
  { text: "评分：图像级 F1，同分时取 Recall 高者", options: { fontSize: 13, color: TEXT } },
], { x: 0.75, y: 1.38, w: 5.5, h: 1.6, fontFace: F, paraSpaceAfter: 8, margin: 0 });
const ch = (y, lead, desc) => {
  sq(s, 0.55, y + 0.07, PRIMARY);
  T(s, lead, { x: 0.82, y, w: 5.6, h: 0.32, fontSize: 14.5, bold: true, color: TEXT });
  T(s, desc, { x: 0.82, y: y + 0.33, w: 5.6, h: 0.62, fontSize: 12.5, color: MUTED });
};
T(s, "三个真正难的地方", { x: 0.55, y: 3.35, w: 5.6, h: 0.35, fontSize: 14, bold: true, color: PRIMARY });
ch(3.8, "极端类别不平衡", "负类仅 21.5%（236/1100），全部判「有火」就有 F1 0.880 的保底分");
ch(4.85, "干扰源密集", "台灯、夕阳、反光、纯烟雾在检测器眼里都像火——P4/P8/P9 三页全是实证");
ch(5.9, "误报经济学", "边际兑换率 1 TP ≈ 2 FP：官方 F1 下，消 2 个误报才抵得过漏 1 个真火");
T(s, "官方训练池类别构成", { x: 7.0, y: 1.25, w: 5.5, h: 0.35, fontSize: 14, bold: true, color: TEXT });
s.addChart(p.charts.DOUGHNUT, [{ name: "类别", labels: ["正类（有明火）864", "负类（无明火）236"], values: [864, 236] }], {
  x: 7.0, y: 1.7, w: 5.6, h: 3.3, holeSize: 62, chartColors: [PRIMARY, "D1D5DB"],
  showPercent: true, dataLabelColor: "FFFFFF", dataLabelFontSize: 12, dataLabelFontFace: F,
  showLegend: true, legendPos: "b", legendFontSize: 11, legendFontFace: F, showTitle: false,
  chartArea: { fill: { color: "FFFFFF" } },
});
box(s, 7.0, 5.25, 5.6, 1.35, TINT);
T(s, [
  { text: "0.880", options: { fontSize: 26, bold: true, color: ACCENT, breakLine: true } },
  { text: "全判正平凡基线 F1 —— 任何方案必须先跑赢这条线。", options: { fontSize: 12.5, color: TEXT } },
], { x: 7.25, y: 5.42, w: 5.1, h: 1.05, fontFace: F, paraSpaceAfter: 4, valign: "middle" });
src(s, "数据来源：官方训练池（本机逐图审计，SHA 登记）；类别计数 864/236 来自权威 OOF 逐图 CSV。");
s.addNotes("任务一句话：单张图进、0/1 出。难点三个：不平衡（全判正0.88）、干扰像火、以及官方F1下1真火≈2误报的兑换率——最后这条决定了我们所有改进的评判方式。");

// ---------- 4 dataset ----------
s = p.addSlide(); s.background = { color: BG };
head(s, "数据集总览：1,100 张官方训练池", "数据");
s.addImage({ path: path.join(PB, "dataset_montage.png"), x: M, y: 1.3, w: 7.4, h: 2.94 });
s.addShape(p.shapes.RECTANGLE, { x: M, y: 1.3, w: 7.4, h: 2.94, fill: { type: "none" }, line: { color: LINEC, width: 1 } });
T(s, "上排：各来源族最高置信正类；下排：四类典型干扰（灯光反射 / 强光眩光 / 夕阳逆光 / 烟雾阴霾，人工终审确认无火）", { x: M, y: 4.35, w: 7.4, h: 0.6, fontSize: 11, color: MUTED });
rows(s, 0.55, 5.15, 7.3, [
  ["864 正 / 236 负，5 个数据来源族", "来源族是来源隔离分折的单位，杜绝同场景泄漏"],
  ["1,235 张疑似困难样本逐图人工终审", "1,030 无火 / 84 纯烟 / 84 火焰 / 27 不确定 / 10 硬隔离"],
  ["47 对 pHash≤4 近重复按来源排除", "训练/评估两侧不得出现近似重复图"],
], 0.62, 12.5, 11);
box(s, 8.35, 1.3, 4.48, 5.3, TINT);
T(s, [
  { text: "治理时间线", options: { fontSize: 14.5, bold: true, color: PRIMARY, breakLine: true } },
  { text: "① 全部图片/标签 SHA 登记", options: { fontSize: 12, color: TEXT, breakLine: true } },
  { text: "② 1,235 张疑似困难样本逐图人工终审（含语义复核三轮）", options: { fontSize: 12, color: TEXT, breakLine: true } },
  { text: "③ 近重复排除 + 来源隔离分折", options: { fontSize: 12, color: TEXT, breakLine: true } },
  { text: "④ 外部数据（DFS 1,114 张）另走独立审核，仅用于消融与压力集，最终模型未使用", options: { fontSize: 12, color: TEXT, breakLine: true } },
  { text: "", options: { fontSize: 6, breakLine: true } },
  { text: "测试集 1,198 张全程零接触。", options: { fontSize: 12, bold: true, color: TEXT } },
], { x: 8.6, y: 1.55, w: 4.0, h: 4.9, fontFace: F, paraSpaceAfter: 8, margin: 0 });
src(s, "样例取自官方训练池；终审记录见 reports/data/DFS 负样本语义复核与训练白名单事实报告。");
s.addNotes("数据集两排对照：上排正类覆盖五个来源族，下排是四类最典型的干扰。右侧治理时间线：SHA、人工终审、近重复排除、外部数据隔离——每一步都有记录可查。");

// ---------- 5 wall_high ----------
montageSlide("图证 A：高置信明火框选墙（9 张）", path.join(PB, "dv_wall_high.png"), 6.3, 932, 728,
  "全部为官方正类、集成分数 ≥0.72；绿/蓝/黄框 = 三个 seed 各自候选（S21/S22/S23 + 置信度，仅显示每 seed 前两名）",
  [
    ["多火源各自成框", "油桶火能同时框出两三个独立火点，互不粘连"],
    ["暗光小火也稳", "夜色里的火把、角落火苗照样三票满票"],
    ["框贴合火区", "框位置随火焰形态收放，不是“全图一个大框”"],
    ["OOF 分数 0.72–0.89", "这一档是模型的舒适区：FP 几乎为零"],
  ],
  "读法：三种颜色的框代表三个独立训练的 seed——它们互不通气却框在同一处，这就是三 seed 投票的直观含义。",
  "30秒。这一页回答“框得准不准”：9 张高置信明火，三个独立模型各自画框，颜色不同位置却一致；多火源的图各自成框。这一页只展示舒适区，下一页看难的情况。",
  "推理：scripts/school_selection/unified_infer.py（冻结权重，imgsz 640）；样本取官方正类置信 ≥0.72 的分层确定性子集。格下分数/票数 = OOF 口径（排名权威、可复算），框选 = 重推理实跑。", "图证A");

// ---------- 6 wall_low ----------
montageSlide("图证 B：低分真火墙——召回从哪来（9 张）", path.join(PB, "dv_wall_low.png"), 6.3, 932, 728,
  "全部为官方正类、集成分数 0.08–0.45 的「难正类」：远处、小目标、暗光、半遮挡的火——红边 = 正确报警",
  [
    ["低分 ≠ 没框", "分数低是因为火小/远，框仍然贴在火上"],
    ["票数 2–3/3", "即使单个 seed 犹豫，多数票仍把真火捞回来"],
    ["召回的来源", "官方口径 Recall 0.947 里，这类低分真火贡献了相当部分"],
    ["它们也是代价", "下一组阈值页里，第一个被抬阈值牺牲的就是这一排"],
  ],
  "读法：这一页和“误报墙”对照着看——低分区间既住着真火也住着误报，这正是单纯调阈值无法两全的图像证据。",
  "30秒。低分不等于错：这9张全是官方标签的真火，只是火小、远、暗所以分数低。它们能被多数票捞回来，是Recall 0.947的主要来源。记住这一页——后面讲抬阈值的代价时，被牺牲的就是它们。",
  "推理与样本同图证A；置信带 0.08–0.45 分层确定性抽取。格下分数/票数 = OOF 口径（排名权威、可复算），框选 = 重推理实跑。", "图证B");

// ---------- 7 seed split ----------
montageSlide("图证 C：多 seed 分歧与软投票（4 张）", path.join(PB, "dv_seed_split.png"), 5.6, 624, 488,
  "四张 seed 分歧最大的正类（OOF 分差 ≈0.40，仍全部正确报警）；框色 = seed，框上标签 = 各 seed 重推理置信度，格下 = OOF 集成分数与分歧度",
  [
    ["为什么用三个 seed", "单次训练有随机性：同一张图，不同 seed 的置信可能差 0.3+"],
    ["软投票 = 等权平均", "集成分数是三个 seed 分数的算术平均，票数 = 超过阈值的 seed 数"],
    ["分歧大仍判对", "四张图 seed 间最大分差 ≈0.40（0.2–0.4 段内最大），集成后方向一致"],
    ["为什么不搜权重", "等权是防过拟合的保守选择（协议 weight_search=false）"],
  ],
  "读法：一张图里三种颜色框的位置差 = seed 间的“意见分歧”；框重合越多，模型越有把握。",
  "30秒。三个seed就像三个独立评委：这四张图分歧最大——有的seed0.6有的seed0.2——但等权平均后方向仍然正确。这就是我们不做权重搜索的原因：等权本身就是抗过拟合的设计。",
  "样本 = 官方正类中 seed 分数极差最大的 4 张（排除高置信墙重复）；推理口径同前。", "图证C");

// ---------- 8 fp high ----------
montageSlide("图证 D：误报放大镜——高分档（8 张）", path.join(PB, "dv_fp_high.png"), 8.6, 1240, 488,
  "官方标签为无火、集成分数 ≥0.30 的误报（橙边）；绿/蓝/黄框 = 三 seed 候选——分数 0.30–0.88，其中 ≥0.55 的高分段连 0.55 都压不住",
  [
    ["误报像什么", "厨房蒸汽、强反光、红/橙色物体、暗光大面积亮斑"],
    ["为什么像火", "检测器学到的表征接近「暖色高亮区域 = 火」"],
    ["票数多为 3/3", "三个 seed 一起错——说明是系统性表征问题，不是偶然"],
    ["量化位置", "≥0.30 共 35 个；其中 ≥0.55 的硬骨头全项目仅 14 个（9%）"],
  ],
  "读法：每一个框都在演示「暖色高亮 = 火」这条捷径；≥0.55 段阈值压不住，0.30–0.55 段抬线可治——治理页的权衡表因此而来。",
  "30秒。高分误报长这样：蒸汽、反光、红色物体、暗光亮区。注意票数大多是3/3——三个seed一起错，说明这是表征的系统性问题。其中 ≥0.55 的全项目只有14个，都是阈值无解的硬骨头。",
  "样本 = 官方负类中集成分数 ≥0.30 的分层确定性子集。格下分数/票数 = OOF 口径（排名权威、可复算），框选 = 重推理实跑。", "图证D");

// ---------- 9 fp midlow ----------
montageSlide("图证 E：误报放大镜——中低分档（8 张）", path.join(PB, "dv_fp_midlow.png"), 8.6, 1240, 488,
  "官方标签为无火、集成分数 <0.30 的误报；黄边 = 中分档（0.10–0.55，本页取 0.10–0.30 段），灰边 = 低分档（<0.10，0.10 即可压）",
  [
    ["中分档（0.10–0.55）", "烛光色餐桌、烟雾工位、路灯光斑——抬阈值能压，但会连带压低分真火（本页 8 张取 0.10–0.30 段）"],
    ["低分档（<0.10）", "香烟、阴影、弱反光——0.10 阈值即可消除，召回几乎无损"],
    ["长尾分布", "158 个误报 = 高 14 / 中 87 / 低 57（下一页给全量数字）"],
    ["误报≠随机噪声", "每一格都能说出“它像火的那一点”——可解释、可治理"],
  ],
  "读法：中低分误报是阈值的目标客户；高分误报（上一页）是表征的问题。把两者分开，治理策略就清楚了。",
  "30秒。中低分档的误报更“生活化”：餐桌烛光、工位烟雾、路面阴影。它们分数低、好治理——0.10就能压掉低分档。真正难的是上一页的高分档。这个分法直接给出治理路线图。",
  "样本 = 官方负类中集成分数 <0.30 的分层确定性子集。格下分数/票数 = OOF 口径（排名权威、可复算），框选 = 重推理实跑。", "图证E");

// ---------- 10 distribution ----------
s = p.addSlide(); s.background = { color: BG };
head(s, "158 个误报的分布：治理必须先看分布", "分布");
s.addChart(p.charts.BAR, [{ name: "误报数", labels: ["≥0.55 高分档", "0.10–0.55 中分档", "<0.10 低分档"], values: [14, 87, 57] }], {
  x: M, y: 1.4, w: 6.6, h: 4.4, barDir: "col", chartColors: [ACCENT, AMBER, "9AA3AF"], varyColors: true,
  showValue: true, dataLabelPosition: "outEnd", dataLabelColor: TEXT, dataLabelFontSize: 13, dataLabelFontFace: F,
  catAxisLabelColor: TEXT, catAxisLabelFontSize: 12.5, catAxisLabelFontFace: F,
  valAxisLabelColor: MUTED, valAxisLabelFontSize: 10, valAxisMaxVal: 100,
  valGridLine: { color: LINEC, size: 0.5 }, catGridLine: { style: "none" }, showLegend: false, showTitle: false,
  chartArea: { fill: { color: "FFFFFF" } },
});
T(s, "横轴 = 阈值档位，纵轴 = 该档误报数（共 158，阈值 0.0327 下）", { x: M, y: 5.9, w: 6.6, h: 0.35, fontSize: 11, color: MUTED });
rows(s, 7.5, 1.45, 5.3, [
  ["0.10 档：救回 57 个（36%）", "官方 Recall 0.947→0.819、误报 158→101 —— 代价最小的一档"],
  ["0.55 档：累计救回 144（91%）", "误报只剩 14 个，但 Recall→0.309 —— 演示可用、报警不可用"],
  ["剩下 14 个高分误报", "阈值无解，只能靠表征改进：更难的数据 + 更强的语义模型"],
  ["对策结论", "低分段用阈值、高分段换表征——两页拼图（图证B/D）就是样本级证据", ACCENT],
], 1.25, 14, 11.5);
src(s, "分布由权威 OOF CSV（SHA dcecd4ab…）复算；阈值 0.10/0.55 的官方召回来自同一 CSV 的全阈值扫描。");
s.addNotes("把误报从“现象”升级成“分布”：158个误报里只有14个是硬骨头，57个低于0.10，87个在中间。于是治理路线自然分两段——阈值管中低段，表征改进行业段。这个分布是治理页那张权衡表的数字底稿。");

// ---------- 11 tradeoff chart ----------
s = p.addSlide(); s.background = { color: BG };
head(s, "阈值权衡曲线：误报与召回的两难", "治理");
s.addChart(p.charts.LINE, [
  { name: "日常场景报警率（723 帧标定集）", labels: ["0.0327", "0.05", "0.08", "0.10", "0.20"], values: [49.9, 45.2, 39.8, 37.3, 25.9] },
  { name: "官方召回率（排名口径）", labels: ["0.0327", "0.05", "0.08", "0.10", "0.20"], values: [94.7, 90.6, 85.3, 81.9, 67.6] },
], {
  x: M, y: 1.4, w: 6.6, h: 4.6, lineSize: 2.5,
  chartColors: [ACCENT, PRIMARY], lineDataSymbol: "circle", lineDataSymbolSize: 7,
  showValue: true, dataLabelPosition: "t", dataLabelColor: TEXT, dataLabelFontSize: 10, dataLabelFontFace: F, dataLabelFormatCode: '0.0"%"',
  catAxisLabelColor: MUTED, catAxisLabelFontSize: 11, catAxisLabelFontFace: F,
  valAxisLabelColor: MUTED, valAxisLabelFontSize: 10, valAxisMinVal: 0, valAxisMaxVal: 100,
  showCatAxisTitle: true, catAxisTitle: "部署阈值", catAxisTitleFontSize: 11, catAxisTitleColor: MUTED, catAxisTitleFontFace: F,
  valGridLine: { color: LINEC, size: 0.5 }, catGridLine: { style: "none" },
  showLegend: true, legendPos: "b", legendFontSize: 11, legendFontFace: F, showTitle: false,
  chartArea: { fill: { color: "FFFFFF" } },
});
rows(s, 7.5, 1.45, 5.3, [
  ["723 帧日常标定集", "灯干扰 422 + 无烟日常 300 + 用户实拍 1，全部人工预筛确认无明火、与训练零重叠"],
  ["噪声地板", "分数 P99 = 0.65：阈值治中分段、治不了表征"],
  ["页面级阈值覆写", "写独立运行时文件，冻结配置一字不动"],
  ["两口径分离", "排名 0.0327 对 F1 负责；部署按场景调 0.10/0.20/0.55"],
], 1.25, 14, 11.5);
src(s, "数据来源：B6 部署阈值标定报告 calibration_report.json；0.55 档官方指标由权威 CSV 复算（R 0.309 / F1 0.466）。");
s.addNotes("权衡曲线是治理页的核心：橙线是日常误报、红线是官方召回，一个降另一个也降。723帧标定集给了这条线的每一个点。结论两句话：阈值治中分段；排名口径永远冻结。");

// ---------- 11.5 threshold sweep ----------
s = p.addSlide(); s.background = { color: BG };
head(s, "阈值全量扫描：F1 与 Recall 如何随阈值变化", "扫描");
const sweepCats = ["0", "0.01", "0.02", "0.033", "0.05", "0.08", "0.11", "0.15", "0.20", "0.30", "0.45", "0.65", "0.90"];
const f1v = [0.8798, 0.8801, 0.8871, 0.8891, 0.8763, 0.8600, 0.8378, 0.8151, 0.7750, 0.6905, 0.5593, 0.3447, 0];
const rcv = [1.0000, 0.9769, 0.9641, 0.9468, 0.9062, 0.8530, 0.8009, 0.7500, 0.6759, 0.5486, 0.3958, 0.2106, 0];
const frozenPt = sweepCats.map((c, i) => (i === 3 ? 0.8891 : null));
s.addChart(p.charts.LINE, [
  { name: "F1（正类）", labels: sweepCats, values: f1v },
  { name: "Recall", labels: sweepCats, values: rcv },
  { name: "冻结工作点 0.0327", labels: sweepCats, values: frozenPt },
], {
  x: M, y: 1.35, w: 7.7, h: 4.85, lineSize: 2.5, lineSmooth: false,
  chartColors: [ACCENT, PRIMARY, "111827"], lineDataSymbol: "circle", lineDataSymbolSize: 7,
  catAxisLabelColor: MUTED, catAxisLabelFontSize: 10, catAxisLabelFontFace: F,
  valAxisLabelColor: MUTED, valAxisLabelFontSize: 10, valAxisMinVal: 0, valAxisMaxVal: 1.0, valAxisMajorUnit: 0.2,
  valGridLine: { color: LINEC, size: 0.5 }, catGridLine: { style: "none" },
  showLegend: true, legendPos: "b", legendFontSize: 11, legendFontFace: F, showTitle: false,
  chartArea: { fill: { color: "FFFFFF" } },
});
T(s, "横轴 = 判定阈值（标注值非等距）；F1 在冻结阈值 0.0327 处达到峰值 0.8891（黑点）", { x: M, y: 6.3, w: 7.7, h: 0.4, fontSize: 11, color: MUTED });
rows(s, 8.55, 1.4, 4.3, [
  ["峰值 = 冻结点", "F1 0.8891 @ 0.0327：左右都略低，且是宽平台（平局链选其中点冻结）"],
  ["Recall 单调下降", "从 1.00 一路降到 0.31 @0.55——「抬阈值的代价」的完整曲线", ACCENT],
  ["三个常用档位", "0.0327 → F1 0.889（排名）｜0.10 → 0.846｜0.55 → 0.466"],
  ["与图证 F/G 的关系", "这条曲线是 0.10/0.55 两页对比的「全量视角」——那两页是曲线上两个点的实拍"],
], 1.24, 13.5, 11.5);
box(s, 8.55, 6.1, 4.28, 0.85, TINT);
T(s, "这就是「阈值不是手调的」的图形证明：冻结在扫描出的峰值上。", { x: 8.8, y: 6.22, w: 3.8, h: 0.62, fontSize: 11.5, color: TEXT, valign: "middle" });
src(s, "F1/Recall 逐点复算自权威 CSV（SHA dcecd4ab…）；0.0327 为冻结阈值 0.03267567345 的轴标签。");
s.addNotes("30秒。曲线把校准协议画出来：橙线F1在0.0327达到峰值0.8891、红线Recall单调下降。和前后页的关系：上一页权衡曲线讲部署端报警率，这一页讲官方F1/Recall的完整扫描；后面0.10和0.55两页就是这条曲线上两个点的实拍对照。每个点可从权威CSV复算。");

// ---------- 12 t010 ----------
montageSlide("图证 F：阈值 0.10 档——同一批 16 张（代价最小的一档）", path.join(PB, "dv_t010.png"), 6.35, 1240, 968,
  "与冻结口径相同的 16 张分层样本，判定阈值抬到 0.10：绿边 = 6 张误报中 2 张低分档被抑制，红边 = 正类 10/10 仍然全部检出（最低 0.381 > 0.10）",
  [
    ["误报 6 → 4", "两张 <0.10 的低分误报消失，四张中高分仍误报"],
    ["真火 10 → 10", "正类最低 0.381，0.10 档毫发无损"],
    ["官方全量口径", "误报 158→101（-36%），Recall 0.947→0.819"],
    ["适用场景", "报警主链可接受 0.10 的召回；演示端可再抬"],
  ],
  "读法：绿边两格是“白捡的治理”——不用改任何模型，只动旋钮，召回一分未损。",
  "30秒。0.10是性价比最高的一档：这16张里两张低分误报被压掉、10张真火全部安然无恙；官方全量口径误报降36%、召回降到0.819。适合做报警主链的可选档。",
  "推理与样本同图证对应页；0.10 档官方指标由权威 CSV 复算。格下分数/票数 = OOF 口径（排名权威、可复算），框选 = 重推理实跑。", "图证F");

// ---------- 13 t055 ----------
montageSlide("图证 G：阈值 0.55 档——误报 6→2，真火 10→7", path.join(PB, "montage16_t055.png"), 6.35, 1080, 852,
  "同一批 16 张抬到 0.55：绿边 = 干扰抑制（4 张），琥珀边 = 低分真火被连带压掉（3 张 0.38–0.40），橙边 = 2 张高分误报连 0.55 都压不住",
  [
    ["正面：误报 6 → 2", "低/中分档全灭，只剩 2 张高分档"],
    ["背面：真火 10 → 7", "三张低分真火陪葬——图证B那一排的代价"],
    ["官方口径 @0.55", "Recall 0.309 / F1 0.466 / FP 14（权威 CSV 复算）"],
    ["结论", "0.55 只属于演示与低误报场景；排名永远 0.0327"],
  ],
  "读法：这一页把“旋钮的两面”印在同一张图上——上一页捡到的白捡治理，在这里开始偿还。",
  "30秒。0.55的代价出现了：误报6变2的同时，三张0.38-0.40的真火被连带压掉——图证B说“召回来自低分真火”，这一页就是证据。官方口径召回只剩0.309，所以0.55只给演示用。",
  "推理与样本同前；0.55 档官方指标由权威 CSV 复算。格下分数/票数 = OOF 口径（排名权威、可复算），框选 = 重推理实跑。", "图证G");

// ---------- 14 frozen reference ----------
montageSlide("图证 H：冻结口径 0.0327 的同一批 16 张（基准）", path.join(PB, "montage16_t00327.png"), 6.35, 1080, 852,
  "排名口径下的判定结果：10 正类全检出（红边）+ 6 负类全部误报（橙边）——图证F/G 都以这一页为对照基准",
  [
    ["正类 10/10", "含三张 0.38–0.40 低分真火，全部 ≥2 票"],
    ["负类 6/6 误报", "官方口径 158 个 FP 的分层缩影（0.10–0.88）"],
    ["个别标签存疑", "烟雾类样本语义有争议——1,235 张人工终审因此存在"],
    ["全部可复跑", "冻结权重 + unified_infer，现场 4 s/图"],
  ],
  "读法：这页是“什么是误报”的定义页——官方标签 0 而模型 ≥0.0327。看错与看对都摆在明面上。",
  "30秒。这是基准口径：0.0327下正类全检出、负类全误报。后面F页和G页的所有“抑制/压掉”，都以这一页为对照。个别烟雾样本标签有争议我们也如实标注。",
  "推理与样本同前。格下分数/票数 = OOF 口径（排名权威、可复算），框选 = 重推理实跑。", "图证H");

// ---------- 15 system ----------
s = p.addSlide(); s.background = { color: BG };
head(s, "系统方案：三 seed 等权集成 + 冻结阈值", "方案");
const steps = [
  ["输入图像", "单张，任意尺寸"],
  ["YOLO11n × 3", "seed 21/22/23 独立训练"],
  ["图像分数", "fire 框最大置信度，无框为 0"],
  ["等权平均", "三 seed 固定 1/3，不搜权重"],
  ["冻结阈值判定", "≥ 0.0327 → 有火"],
];
const bw = 2.12, gap = 0.38; let bx = 0.55;
steps.forEach((st, i) => {
  const last = i === steps.length - 1;
  box(s, bx, 1.5, bw, 1.25, last ? PRIMARY : "FFFFFF", last ? null : LINEC);
  T(s, [
    { text: st[0], options: { fontSize: 14.5, bold: true, color: last ? "FFFFFF" : TEXT, breakLine: true } },
    { text: st[1], options: { fontSize: 10.5, color: last ? "FADBD5" : MUTED } },
  ], { x: bx + 0.12, y: 1.62, w: bw - 0.24, h: 1.0, fontFace: F, paraSpaceAfter: 4, margin: 0 });
  if (!last) s.addShape(p.shapes.LINE, { x: bx + bw + 0.04, y: 2.12, w: gap - 0.08, h: 0, line: { color: MUTED, width: 1.6, endArrowType: "triangle" } });
  bx += bw + gap;
});
box(s, M, 3.35, 12.33, 1.72, TINT);
T(s, [
  { text: "阈值从哪来（预注册校准，非手调）", options: { fontSize: 15, bold: true, color: TEXT, breakLine: true } },
  { text: "官方 1,100 张按数据来源族分 5 折做隔离 OOF：每张图都由「没见过它这一族」的折模型打分；池化后全阈值扫描取最大 F1，平局依次比 Recall、平台宽度、贴近历史阈值，最后取获胜平台中点 0.0326757 冻结。", options: { fontSize: 13, color: TEXT } },
], { x: 0.75, y: 3.52, w: 11.85, h: 1.45, fontFace: F, paraSpaceAfter: 6, margin: 0 });
const m3 = (x, n, l) => { T(s, n, { x, y: 5.5, w: 2.3, h: 0.6, fontSize: 30, bold: true, color: PRIMARY }); T(s, l, { x, y: 6.12, w: 2.6, h: 0.55, fontSize: 11.5, color: MUTED }); };
m3(0.55, "5 折", "按来源族隔离，非随机分折");
m3(3.35, "1,100", "每张恰好作为留出一次");
m3(6.15, "2,000 次", "paired bootstrap 置信区间");
m3(8.95, "0 次", "集成权重搜索（防挑参）");
src(s, "校准协议与实现：configs/n3_yolo_final_20260820.json + scripts/n3_calibrate_oof.py。");
s.addNotes("方案页：三个seed独立训练等权平均，阈值来自来源隔离OOF的全阈值扫描——规则全部预注册，连平局怎么破都写死。2000次bootstrap给了置信区间。");

// ---------- 16 results ----------
s = p.addSlide(); s.background = { color: BG };
head(s, "主结果：0.8891，且每一个数字可复算", "结果");
T(s, "0.8891", { x: M, y: 1.35, w: 4.6, h: 1.15, fontSize: 66, bold: true, color: ACCENT });
T(s, "跨来源 OOF F1（冻结阈值 0.0327）", { x: M, y: 2.55, w: 4.6, h: 0.35, fontSize: 13.5, bold: true, color: TEXT });
T(s, "全判正平凡基线 0.8798 → 增量 +0.0093，全部来自「正确压下的 78 张负样本」", { x: M, y: 2.98, w: 4.5, h: 0.7, fontSize: 12.5, color: MUTED });
const cm = [["818", "TP 真火正确报警"], ["158", "FP 误报"], ["46", "FN 漏报"], ["78", "TN 正确排除"]];
cm.forEach((c, i) => {
  const cx = M + (i % 2) * 2.3, cy = 3.85 + Math.floor(i / 2) * 1.15;
  T(s, c[0], { x: cx, y: cy, w: 2.1, h: 0.5, fontSize: 24, bold: true, color: TEXT });
  T(s, c[1], { x: cx, y: cy + 0.5, w: 2.2, h: 0.3, fontSize: 11, color: MUTED });
});
T(s, "Recall 0.947 ／ Precision 0.838", { x: M, y: 6.25, w: 4.6, h: 0.35, fontSize: 13, bold: true, color: PRIMARY });
s.addChart(p.charts.BAR, [{ name: "F1", labels: ["全判正基线", "社区模型最好", "本系统 N3"], values: [0.8798, 0.8820, 0.8891] }], {
  x: 5.3, y: 1.5, w: 4.4, h: 3.9, barDir: "bar", chartColors: ["9CA3AF", "9CA3AF", ACCENT], varyColors: true,
  showValue: true, dataLabelPosition: "outEnd", dataLabelColor: TEXT, dataLabelFontSize: 12, dataLabelFontFace: F, dataLabelFormatCode: "0.0000",
  catAxisLabelColor: TEXT, catAxisLabelFontSize: 12, catAxisLabelFontFace: F,
  valAxisLabelColor: MUTED, valAxisLabelFontSize: 10, valAxisMinVal: 0, valAxisMaxVal: 1.0, valAxisMajorUnit: 0.2,
  valGridLine: { color: LINEC, size: 0.5 }, catGridLine: { style: "none" }, showLegend: false, showTitle: false,
  chartArea: { fill: { color: "FFFFFF" } },
});
box(s, 10.05, 1.5, 2.78, 3.9, TINT);
T(s, [
  { text: "候选晋级门槛", options: { fontSize: 13.5, bold: true, color: TEXT, breakLine: true } },
  { text: "F1 ≥ 0.8941", options: { fontSize: 20, bold: true, color: PRIMARY, breakLine: true } },
  { text: "且 Recall ≥ 0.940", options: { fontSize: 12.5, color: TEXT, breakLine: true } },
  { text: "", options: { fontSize: 6, breakLine: true } },
  { text: "十条路线没有一个越过这条线。", options: { fontSize: 11.5, color: TEXT } },
], { x: 10.3, y: 1.75, w: 2.3, h: 3.5, fontFace: F, paraSpaceAfter: 6, margin: 0 });
src(s, "复算入口：权威逐图 CSV（SHA dcecd4ab…）；N3 无官方测试分数，OOF 为保守估计。");
s.addNotes("主结果页：0.8891对比全判正0.8798。诚实点：增量只有0.9个点，全部来自正确压下的78张负样本。社区最好的模型0.882也没我们高。门槛0.8941谁都没过——这是消融的伏笔。");

// ---------- 17 ablation 1 ----------
s = p.addSlide(); s.background = { color: BG };
head(s, "严格消融（一）：训练侧五条路线，全部闭环", "消融");
const ab1 = [
  ["路线", "唯一变量", "关键结果（权威 OOF 口径）", "裁决"],
  ["N5.H 难负样本过采样", "烟雾/灯光/过曝负样本 1.25–2× 重复", "最高 +0.0066，仍低于门槛 0.8941", "STOP"],
  ["N5.R 高分辨率", "训练+推理 640 → 960", "未过单 seed 冻结门槛", "STOP"],
  ["DFS.H25 外部困难负样本", "+1,114 张人工审核负样本（≤25%）", "ΔF1 −0.0020，校准阈值塌缩至 0", "STOP"],
  ["N6.B 类别 1:1 平衡", "官方负例 1:1 确定性过采样", "+0.0013；部署口径 Recall 仅 0.579", "STOP"],
  ["N6.F 九模型融合", "9 成员等权委员会", "0.8905，差门槛 0.0037；十模型 0.8920 仍不过", "KEEP_N3"],
];
s.addTable(ab1.map((r, i) => r.map((c, j) => ({
  text: c, options: {
    fontFace: F, fontSize: i === 0 ? 12.5 : 12, bold: i === 0 || j === 3,
    color: i === 0 ? "FFFFFF" : (j === 3 ? PRIMARY : TEXT),
    fill: { color: i === 0 ? DARK : (i % 2 ? "FFFFFF" : "F7F8FA") },
    align: j === 3 ? "center" : "left", valign: "middle",
  }
}))), { x: M, y: 1.3, w: 12.33, colW: [2.5, 3.5, 4.53, 1.8], rowH: 0.58, border: { pt: 0.5, color: LINEC }, margin: 0.06 });
box(s, M, 5.35, 12.33, 1.25, TINT);
T(s, [
  { text: "合并读法（剂量响应）：", options: { fontSize: 14, bold: true, color: PRIMARY } },
  { text: "过采样 +0.0066 → 外部注入 −0.0020 → 1:1 平衡 +0.0013 —— 类别配比这根杠杆已经摇到底了。", options: { fontSize: 13.5, color: TEXT } },
], { x: 0.75, y: 5.55, w: 11.85, h: 0.85, fontFace: F, valign: "middle" });
src(s, "每条路线启动前冻结协议与门槛，跑完由评估代码出裁决 JSON。");
s.addNotes("训练侧五条路线全部闭环。合并读法是剂量响应：从+0.0066到负增长，配比杠杆到头了。");

// ---------- 18 ablation 2 ----------
s = p.addSlide(); s.background = { color: BG };
head(s, "严格消融（二）：复核器与外部对照", "消融");
const cards = [
  ["B5 轻量复核器（MobileNetV3-Small crop 二审）", "成功消掉 32 个误报，但误杀 36 个真火；F1 0.8826、Recall 0.905，双门槛失败。", "REJECT —— 交换比 1:1.1，注定亏损"],
  ["Qwen LoRA 复核（fold1 资格实验）", "LoRA 有真实学习（+10 找回），但 F1 0.735 < 资格线 0.80、Recall 0.632。", "未解锁 —— 按冻结资格线停止"],
  ["N8 基座 VLM 零样本否决", "冻结提示词下全带退化输出、0 否决；诊断对照显示模型看得见火，塌缩在 JSON 输出契约。", "KEEP_N3 —— 路线以全量事实关闭"],
  ["开源社区模型 ×3（D-Fire 系公开权重）", "两个塌缩为全判正（0.880），最好 0.8820；79% 误报与本系统错误图谱重合。", "仅作对照 —— 全部弱于本系统"],
];
cards.forEach((c, i) => {
  const cx = M + (i % 2) * 6.42, cy = 1.35 + Math.floor(i / 2) * 2.5;
  s.addShape(p.shapes.ROUNDED_RECTANGLE, { x: cx, y: cy, w: 5.9, h: 2.25, rectRadius: 0.07, fill: { color: "FFFFFF" }, line: { color: LINEC, width: 1 }, shadow: shadow() });
  T(s, [
    { text: c[0], options: { fontSize: 14, bold: true, color: TEXT, breakLine: true } },
    { text: c[1], options: { fontSize: 12, color: TEXT, breakLine: true } },
    { text: c[2], options: { fontSize: 12, bold: true, color: PRIMARY } },
  ], { x: cx + 0.25, y: cy + 0.18, w: 5.4, h: 1.95, fontFace: F, paraSpaceAfter: 7, margin: 0 });
});
box(s, M, 6.15, 12.33, 0.85, TINT);
T(s, [
  { text: "合并读法：", options: { fontSize: 13.5, bold: true, color: PRIMARY } },
  { text: "训练型复核器「误杀」、零样本基座「沉默」——两种互补的失败模式，把 VLM 否决路线以全量事实关闭。", options: { fontSize: 13, color: TEXT } },
], { x: 0.75, y: 6.28, w: 11.85, h: 0.6, fontFace: F, valign: "middle" });
src(s, "证据：B5/Qwen/N8 三份事实报告与机器裁决 JSON、社区基线报告。");
s.addNotes("复核器四条路线：小模型误杀、LoRA没过资格线、VLM沉默但看得见火（输出契约塌缩）、社区模型更弱。两种互补失败把VLM否决路线关了，但留下了判据：1:2交换率。");

// ---------- 19 B6 livecam ----------
s = p.addSlide(); s.background = { color: BG };
head(s, "部署系统：视频分级预警 + 实时摄像头", "部署");
s.addImage({ path: path.join(EV, "b6_livecam_1024.png"), x: M, y: 1.35, w: 5.55, h: 4.34 });
s.addShape(p.shapes.RECTANGLE, { x: M, y: 1.35, w: 5.55, h: 4.34, fill: { type: "none" }, line: { color: LINEC, width: 1 } });
T(s, "实时摄像头页：CLEAR/ALARM 状态条与逐帧标注同屏", { x: M, y: 5.78, w: 5.55, h: 0.35, fontSize: 11, color: MUTED });
rows(s, 6.45, 1.35, 6.35, [
  ["同页双能力", "单图检测（官方 JSON 导出）与视频/摄像头预警一个入口；B0 三 seed 是决策权威"],
  ["报警状态机", "最近 5 帧至少 3 帧正例才 ALARM，连续 5 帧负例才解除——单帧噪声不触发"],
  ["用数据校准部署", "723 帧日常标定集：现行阈值报警率 49.9%，P99 = 0.65"],
  ["全程可审计", "逐帧 CSV/JSONL、摘要 JSON、H.264 标注视频一键导出"],
], 1.28, 14, 11.5);
src(s, "B6 不参与官方静态图片排名；排名口径冻结于 0.0327。");
s.addNotes("B6部署：单图+视频+摄像头一个入口；状态机抑单帧噪声；723帧标定集量化误报；全程可审计导出。");

// ---------- 20 B6 UI details ----------
s = p.addSlide(); s.background = { color: BG };
head(s, "部署系统界面细节：阈值旋钮与审计输出", "部署");
s.addImage({ path: path.join(EV, "threshold_settings_popup_open.png"), x: M, y: 1.35, w: 5.5, h: 3.44 });
s.addShape(p.shapes.RECTANGLE, { x: M, y: 1.35, w: 5.5, h: 3.44, fill: { type: "none" }, line: { color: LINEC, width: 1 } });
T(s, "页面级阈值设置：写独立运行时文件，冻结配置永不修改", { x: M, y: 4.9, w: 5.5, h: 0.35, fontSize: 11, color: MUTED });
s.addImage({ path: path.join(EV, "b6_summary_json.png"), x: 6.55, y: 1.35, w: 6.28, h: 3.68 });
s.addShape(p.shapes.RECTANGLE, { x: 6.55, y: 1.35, w: 6.28, h: 3.68, fill: { type: "none" }, line: { color: LINEC, width: 1 } });
T(s, "分析完成：摘要 JSON / 时间线 / 标注视频（H.264）可下载", { x: 6.55, y: 5.14, w: 6.28, h: 0.35, fontSize: 11, color: MUTED });
rows(s, M, 5.7, 12.3, [
  ["三个阈值各就各位", "排名口径 0.0327（冻结）｜页面演示阈值（可调）｜治理研究档 0.10/0.55——互不覆盖"],
  ["审计三件套", "逐帧 CSV/JSONL、摘要 JSON、标注视频——评委会上任何一帧都能回放定位"],
], 0.62, 13, 11.5);
src(s, "截图取自校赛演示系统真实运行；对应证据包 ui_optimize_20260829。");
s.addNotes("界面细节页：阈值弹窗演示“旋钮在用户手里”，摘要JSON演示“结果可审计”。三个阈值各就各位是最值得讲的一句。");

// ---------- 21 methodology ----------
s = p.addSlide(); s.background = { color: BG };
head(s, "方法论：让每个数字可审计", "方法");
const met = [
  ["01", "预注册协议 + 机器裁决", "门槛先冻结、跑完由评估代码出裁决 JSON——十条路线无一例外，杜绝“跑完再找理由”。"],
  ["02", "来源隔离 OOF", "按数据来源族分折而非随机分折，杜绝同一场景同时出现在训练与打分两侧的乐观偏差。"],
  ["03", "错误图谱人工终审", "1,235 张疑似困难样本逐图人工复核（1,030 无火 / 84 纯烟 / 84 火焰 / 27 不确定 / 10 硬隔离）。"],
  ["04", "全链 SHA 冻结", "权重、配置、逐图分数、阈值全部 SHA-256 登记；提交基线有冻结书与机器可读 manifest。"],
];
met.forEach((m, i) => {
  const my = 1.35 + i * 1.4;
  s.addShape(p.shapes.ROUNDED_RECTANGLE, { x: M, y: my, w: 0.72, h: 0.5, rectRadius: 0.08, fill: { color: PRIMARY }, line: { type: "none" } });
  T(s, m[0], { x: M, y: my + 0.02, w: 0.72, h: 0.46, fontSize: 16, bold: true, color: "FFFFFF", align: "center" });
  T(s, m[1], { x: 1.45, y: my, w: 6.9, h: 0.35, fontSize: 15, bold: true, color: TEXT });
  T(s, m[2], { x: 1.45, y: my + 0.37, w: 6.9, h: 0.85, fontSize: 11.5, color: MUTED });
});
box(s, 8.85, 1.35, 3.98, 5.35, TINT);
T(s, [
  { text: "诚信边界", options: { fontSize: 16, bold: true, color: PRIMARY, breakLine: true } },
  { text: "不使用 OpenFire；不接触 blind/lockbox；328 张压力集全程零接触。", options: { fontSize: 12, color: TEXT, breakLine: true } },
  { text: "官方测试集发布后不看图调参，只跑冻结管线出分。", options: { fontSize: 12, color: TEXT, breakLine: true } },
  { text: "N3 无官方测试分数——OOF 是保守估计。", options: { fontSize: 12, color: TEXT, breakLine: true } },
  { text: "", options: { fontSize: 8, breakLine: true } },
  { text: "失败实验即证据：10 条闭环路线本身就是最硬的答辩素材。", options: { fontSize: 12.5, bold: true, color: TEXT } },
], { x: 9.1, y: 1.6, w: 3.5, h: 4.9, fontFace: F, paraSpaceAfter: 10, margin: 0 });
src(s, "治理规则见 CLAUDE.md 与官方规则合规审计；每份事实报告区分「事实 / 推断 / 未验证」。");
s.addNotes("方法论四条+诚信边界：预注册、来源隔离、人工终审、全链SHA。主动说没有官方测试分数。");

// ---------- 22 closing ----------
s = p.addSlide(); s.background = { color: DARK };
T(s, "总结", { x: 0.7, y: 0.55, w: 3, h: 0.35, fontSize: 13, color: DMUTE, charSpacing: 3 });
T(s, "一个诚实的系统", { x: 0.7, y: 1.15, w: 6.5, h: 0.85, fontSize: 40, bold: true, color: "FFFFFF" });
T(s, "能判定的，给出分数与依据；判不了的，留下证据与下一步。", { x: 0.7, y: 2.1, w: 6.3, h: 0.7, fontSize: 15, color: DSOFT });
T(s, "0.8891", { x: 0.7, y: 3.15, w: 2.3, h: 0.65, fontSize: 30, bold: true, color: ACCENT });
T(s, "跨来源 OOF F1", { x: 0.7, y: 3.8, w: 2.4, h: 0.5, fontSize: 11, color: DMUTE });
T(s, "10 条", { x: 3.2, y: 3.15, w: 2.3, h: 0.65, fontSize: 30, bold: true, color: "FFFFFF" });
T(s, "闭环路线 · 门槛裁决", { x: 3.2, y: 3.8, w: 2.4, h: 0.5, fontSize: 11, color: DMUTE });
T(s, "60 张", { x: 5.7, y: 3.15, w: 2.3, h: 0.65, fontSize: 30, bold: true, color: "FFFFFF" });
T(s, "冻结管线实拍框选样本", { x: 5.7, y: 3.8, w: 2.6, h: 0.5, fontSize: 11, color: DMUTE });
T(s, "面向官方测试集：冻结管线一键导出官方 JSON，发布后不看图调参。", { x: 0.7, y: 4.75, w: 6.4, h: 0.6, fontSize: 12.5, color: DMUTE });
s.addImage({ path: path.join(EV, "isa101_home_1440.png"), x: 7.5, y: 1.35, w: 5.2, h: 3.25 });
s.addShape(p.shapes.RECTANGLE, { x: 7.5, y: 1.35, w: 5.2, h: 3.25, fill: { type: "none" }, line: { color: "3A4356", width: 1 } });
T(s, "火灾视觉预警系统 · 统一入口", { x: 7.5, y: 4.7, w: 5.2, h: 0.35, fontSize: 11, color: DMUTE });
T(s, "谢谢聆听 · 欢迎质询任何数字", { x: 0.7, y: 5.9, w: 8, h: 0.6, fontSize: 22, bold: true, color: "FFFFFF" });
T(s, "每个数字都有事实报告与 SHA 凭证：docs/coordination/reports/", { x: 0.7, y: 6.55, w: 9, h: 0.35, fontSize: 12, color: DMUTE });
s.addNotes("收尾页。素材版使用完毕后，把选中的页搬进15页正式版即可。");

p.writeFile({ fileName: OUT }).then(() => console.log("written:", OUT));
