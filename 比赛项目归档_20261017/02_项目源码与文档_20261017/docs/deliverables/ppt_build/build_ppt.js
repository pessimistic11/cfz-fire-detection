const pptxgen = require("pptxgenjs");
const path = require("path");

const EV = "C:/Users/34756/Desktop/人工智能挑战赛/docs/coordination/reports/school_selection/evidence/ui_optimize_20260829/";
const OUT = "C:/Users/34756/Desktop/人工智能挑战赛/docs/deliverables/校赛展示PPT_20260830.pptx";

// palette — fire-safety: deep charcoal + alarm red + flame orange
const BG = "FFFFFF", DARK = "1B2431", PRIMARY = "B4232A", ACCENT = "E8590C";
const TEXT = "1F2937", MUTED = "6B7280", TINT = "FAEDEA", LINEC = "E5E7EB";
const DMUTE = "9CA3AF", DSOFT = "E5E7EB";
const F = "Microsoft YaHei";
const W = 13.33, H = 7.5, M = 0.5;

let p = new pptxgen();
p.layout = "LAYOUT_WIDE";
p.author = "Fire Vision Warning Team";
p.title = "可见明火智能预警系统 · 校赛展示";

const T = (s, t, o) => s.addText(t, Object.assign({ fontFace: F, margin: 0 }, o));
const head = (s, t) => T(s, t, { x: M, y: 0.32, w: W - 2 * M, h: 0.62, fontSize: 28, bold: true, color: TEXT });
const src = (s, t) => T(s, t, { x: M, y: 7.08, w: W - 2 * M, h: 0.3, fontSize: 11, color: MUTED });
const box = (s, x, y, w, h, fill, lineC) => s.addShape(p.shapes.ROUNDED_RECTANGLE, {
  x, y, w, h, rectRadius: 0.06, fill: { color: fill }, line: lineC ? { color: lineC, width: 1 } : { type: "none" }
});
const shadow = () => ({ type: "outer", color: "000000", blur: 7, offset: 2, angle: 60, opacity: 0.16 });
const card = (s, x, y, w, h) => s.addShape(p.shapes.ROUNDED_RECTANGLE, {
  x, y, w, h, rectRadius: 0.07, fill: { color: "FFFFFF" }, line: { color: LINEC, width: 1 }, shadow: shadow()
});
const hline = (s, x, y, w) => s.addShape(p.shapes.LINE, { x, y, w, h: 0, line: { color: LINEC, width: 1 } });
const sq = (s, x, y, c) => s.addShape(p.shapes.RECTANGLE, { x, y, w: 0.12, h: 0.12, fill: { color: c }, line: { type: "none" } });



// ---------- S1 cover (dark) ----------
let s = p.addSlide();
s.background = { color: DARK };
T(s, "浙江省大学生人工智能竞赛 · 校赛展示", { x: 0.7, y: 0.5, w: 6.5, h: 0.3, fontSize: 12.5, color: DMUTE, charSpacing: 2 });
T(s, "可见明火智能预警系统", { x: 0.7, y: 1.15, w: 6.6, h: 1.0, fontSize: 42, bold: true, color: "FFFFFF" });
T(s, "图像级明火识别 · 视频分级预警 · 可审计结果导出", { x: 0.7, y: 2.25, w: 6.5, h: 0.4, fontSize: 16, color: DSOFT });
T(s, "三 seed YOLO 等权集成 ｜ 来源隔离 OOF 校准 ｜ 预注册消融治理", { x: 0.7, y: 2.78, w: 6.5, h: 0.35, fontSize: 12.5, color: DMUTE });
const stat = (x, num, lab, c) => {
  T(s, num, { x, y: 3.9, w: 2.1, h: 0.75, fontSize: 38, bold: true, color: c });
  T(s, lab, { x, y: 4.62, w: 2.15, h: 0.55, fontSize: 11.5, color: DMUTE });
};
stat(0.7, "0.8891", "跨来源 OOF F1（冻结阈值）", ACCENT);
stat(3.0, "10 条", "闭环消融路线全部裁决", "FFFFFF");
stat(5.3, "1,100", "官方训练池逐图可复算", "FFFFFF");
s.addImage({ path: path.join(EV, "isa101_single_positive_fire.png"), x: 7.35, y: 1.35, w: 5.3, h: 3.31 });
s.addShape(p.shapes.RECTANGLE, { x: 7.35, y: 1.35, w: 5.3, h: 3.31, fill: { type: "none" }, line: { color: "3A4356", width: 1 } });
T(s, "单图检测实况：维修场景明火，集成分数 0.6011、正例投票 3/3、三 seed 分数条同屏可查", { x: 7.35, y: 4.78, w: 5.3, h: 0.6, fontSize: 11, color: DMUTE });
T(s, "2026-08", { x: 0.7, y: 6.85, w: 2, h: 0.3, fontSize: 11, color: DMUTE });
s.addNotes("30秒。开场：我们做的是图像级可见明火识别系统，面向监控场景，覆盖单图判定、视频分级预警和可审计导出。三个关键词先立住：跨来源OOF F1 0.8891、10条闭环消融路线、1100张官方训练池全部可复算。");

// ---------- S3 system ----------
s = p.addSlide(); s.background = { color: BG };
head(s, "算法（一）：三 seed 等权集成架构");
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
  box(s, bx, 1.35, bw, 1.25, last ? PRIMARY : "FFFFFF", last ? null : LINEC);
  T(s, [
    { text: st[0], options: { fontSize: 14.5, bold: true, color: last ? "FFFFFF" : TEXT, breakLine: true } },
    { text: st[1], options: { fontSize: 10.5, color: last ? "FADBD5" : MUTED } },
  ], { x: bx + 0.12, y: 1.47, w: bw - 0.24, h: 1.0, fontFace: F, paraSpaceAfter: 4, margin: 0 });
  if (!last) s.addShape(p.shapes.LINE, { x: bx + bw + 0.04, y: 1.97, w: gap - 0.08, h: 0, line: { color: MUTED, width: 1.6, endArrowType: "triangle" } });
  bx += bw + gap;
});
const why = (y, lead, desc) => {
  sq(s, 0.55, y + 0.06, PRIMARY);
  T(s, lead, { x: 0.82, y, w: 6.1, h: 0.32, fontSize: 13.5, bold: true, color: TEXT });
  T(s, desc, { x: 0.82, y: y + 0.33, w: 6.15, h: 0.62, fontSize: 11.5, color: MUTED });
};
T(s, "四个设计决策与理由", { x: 0.55, y: 2.95, w: 6.3, h: 0.35, fontSize: 14, bold: true, color: PRIMARY });
why(3.4, "为什么三个 seed 等权投票", "单次训练有随机性；三份独立训练互为复核，N6.F 实验证明更多成员不再增益");
why(4.42, "为什么等权、不搜权重", "权重搜索会在 1,100 张评估集上过拟合（协议 weight_search = false）");
why(5.44, "为什么用最大框置信度", "图像级任务与检测头对齐：有火必有框，分数即证据、可解释可回放");
why(6.46, "为什么 YOLO11n", "640 输入单卡秒级推理；更大/异构配方在该数据上塌缩为全判正（见消融）");
box(s, 7.15, 2.95, 5.68, 3.85, TINT);
T(s, [
  { text: "推理与部署规格", options: { fontSize: 14.5, bold: true, color: PRIMARY, breakLine: true } },
  { text: "输入 640×640；conf ≥ 0.001 保留完整分数分布（校准需要）", options: { fontSize: 12, color: TEXT, breakLine: true } },
  { text: "图像分数 = fire 框最大置信度；无框记 0", options: { fontSize: 12, color: TEXT, breakLine: true } },
  { text: "集成 = 三 seed 算术平均；判定 = 集成分数 ≥ 冻结阈值", options: { fontSize: 12, color: TEXT, breakLine: true } },
  { text: "端到端约 4.2 s/图（演示机 CPU）；GPU 更快", options: { fontSize: 12, color: TEXT, breakLine: true } },
  { text: "统一推理入口 unified_infer：单图/目录、bbox JSONL、官方 JSON 一键导出；ONNX/TensorRT 导出就绪", options: { fontSize: 12, color: TEXT } },
], { x: 7.4, y: 3.15, w: 5.2, h: 3.5, fontFace: F, paraSpaceAfter: 8, margin: 0 });
src(s, "训练与推理协议：configs/n3_yolo_final_20260820.json；推理入口 scripts/school_selection/unified_infer.py。");
s.addNotes("45秒。算法两句话：三个独立训练的YOLO11n各自给分、等权平均、和一个冻结阈值比较。然后讲四个设计决策：为什么三seed（抗随机性）、为什么等权（防挑参）、为什么最大框置信度（与图像级任务对齐、可解释）、为什么YOLO11n（轻量+消融证明大模型在此数据塌缩）。右侧是推理规格：640输入、保留完整分数分布、CPU 4秒一张、官方JSON一键导出。");

// ---------- S3.7 threshold sweep ----------
s = p.addSlide(); s.background = { color: BG };
head(s, "算法（二）：阈值校准——来源隔离 OOF + 全阈值扫描");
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
const sw = (y, lead, desc, c) => {
  sq(s, 8.55, y + 0.06, c || PRIMARY);
  T(s, lead, { x: 8.82, y, w: 4.0, h: 0.32, fontSize: 13.5, bold: true, color: TEXT });
  T(s, desc, { x: 8.82, y: y + 0.33, w: 4.05, h: 0.75, fontSize: 11.5, color: MUTED });
};
sw(1.35, "① 来源隔离 5 折 OOF", "1,100 张按来源族分 5 折；每张图由未见过其来源族的折模型打分，每张恰好留出一次");
sw(2.65, "② 池化全阈值扫描", "全阈值扫描取最大 F1 = 0.8891；左右邻点都略低——这是一段宽平台");
sw(3.95, "③ 平局链 → 冻结", "Recall → 平台宽度 → 贴近历史阈值 0.11；取获胜平台中点 0.0326757 冻结");
sw(5.25, "④ 2,000 次 bootstrap", "paired 重采样给出置信区间；三档位：0.0327→0.889｜0.10→0.846｜0.55→0.466");
box(s, 8.55, 6.1, 4.28, 0.85, TINT);
T(s, "Recall 单调下降——抬阈值的完整代价曲线（对应部署页的权衡）。", { x: 8.8, y: 6.22, w: 3.8, h: 0.62, fontSize: 11.5, color: TEXT, valign: "middle" });
src(s, "F1/Recall 逐点复算自权威 CSV（SHA dcecd4ab…）；0.0327 为冻结阈值 0.03267567345 的轴标签。");
s.addNotes("45秒。校准协议四步：一、来源隔离5折OOF——打分的图模型一定没见过它；二、池化全阈值扫描取最大F1；三、平局链（Recall、平台宽度、贴近历史阈值）之后取平台中点冻结；四、2000次bootstrap检验。曲线上黑点就是冻结工作点；Recall单调下降就是抬阈值的代价，和后面部署页呼应。");

// ---------- S4 results ----------
s = p.addSlide(); s.background = { color: BG };
head(s, "主结果：0.8891，且每一个数字可复算");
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
T(s, "三个公开 D-Fire 系社区模型：两个塌缩为全判正，最好的 rabahdev 也低于本系统", { x: 5.3, y: 5.5, w: 4.4, h: 0.6, fontSize: 11.5, color: MUTED });
box(s, 10.05, 1.5, 2.78, 3.9, TINT);
T(s, [
  { text: "候选晋级门槛", options: { fontSize: 13.5, bold: true, color: TEXT, breakLine: true } },
  { text: "F1 ≥ 0.8941", options: { fontSize: 20, bold: true, color: PRIMARY, breakLine: true } },
  { text: "且 Recall ≥ 0.940", options: { fontSize: 12.5, color: TEXT, breakLine: true } },
  { text: "", options: { fontSize: 6, breakLine: true } },
  { text: "十条路线没有一个越过这条线——包括最好的融合 0.8905。", options: { fontSize: 11.5, color: TEXT } },
], { x: 10.3, y: 1.75, w: 2.3, h: 3.5, fontFace: F, paraSpaceAfter: 6, margin: 0 });
src(s, "复算入口：权威逐图 CSV（SHA dcecd4ab…）按冻结阈值重算，pred 列零偏差；N3 无官方测试分数，OOF 为保守估计。");
s.addNotes("30秒。主数字：跨来源OOF F1 0.8891，只比全判正高0.9个点——我们不回避这一点：增量全部来自正确压下的78张负样本。社区三个公开模型最好的也只有0.882。强调右侧：所有候选的晋级门槛是0.8941，谁都没过，这是后面消融的伏笔。");

// ---------- S2 task & challenge ----------
s = p.addSlide(); s.background = { color: BG };
head(s, "为什么这个成绩难得：极度不平衡 + 干扰源");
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
ch(3.8, "极端类别不平衡", "负类仅 21.5%，全部判「有火」就有 F1 0.880 的保底分");
ch(4.85, "干扰源密集", "台灯、夕阳、反光、纯烟雾在检测器眼里都像火");
ch(5.9, "误报经济学", "边际兑换率 1 TP ≈ 2 FP，压误报极易误杀真火");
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
s.addNotes("30秒。任务本身一句话讲完，难点才是重点：负类只有两成，全判正就能拿0.88；灯光夕阳反光纯烟都长得像火；而且官方F1下1个真火约等于2个误报的兑换价值——这决定了我们后面所有改进的评判方式。");

// ---------- S2.5 dataset & live detection ----------
s = p.addSlide(); s.background = { color: BG };
head(s, "数据集与实测：明火、干扰，同屏给依据");
const MONT = "C:/Users/34756/Desktop/人工智能挑战赛/docs/deliverables/ppt_build/dataset_montage.png";
s.addImage({ path: MONT, x: M, y: 1.32, w: 6.7, h: 2.66 });
s.addShape(p.shapes.RECTANGLE, { x: M, y: 1.32, w: 6.7, h: 2.66, fill: { type: "none" }, line: { color: LINEC, width: 1 } });
T(s, "上排：各来源族最高置信正类样例；下排：灯光反射 / 强光眩光 / 夕阳逆光 / 烟雾阴霾——四类典型干扰（人工终审确认无火）", { x: M, y: 4.08, w: 6.7, h: 0.55, fontSize: 11.5, color: MUTED });
const dfact = (y, lead, desc) => {
  sq(s, 0.55, y + 0.06, PRIMARY);
  T(s, lead, { x: 0.82, y, w: 6.3, h: 0.3, fontSize: 13.5, bold: true, color: TEXT });
  T(s, desc, { x: 0.82, y: y + 0.31, w: 6.35, h: 0.55, fontSize: 11.5, color: MUTED });
};
dfact(4.78, "864 正 / 236 负，5 个数据来源族", "来源族是来源隔离分折的单位，杜绝同场景泄漏");
dfact(5.68, "1,235 张疑似困难样本逐图人工终审", "1,030 无火 / 84 纯烟 / 84 火焰 / 27 不确定 / 10 硬隔离；另排除 47 对 pHash≤4 近重复");
dfact(6.58, "全链 SHA 登记", "训练池图片、标签、逐图分数全部可校验；官方测试集 1,198 张未发布、全程零接触");
s.addImage({ path: path.join(EV, "isa101_single_negative_clear.png"), x: 7.5, y: 1.32, w: 5.33, h: 3.33 });
s.addShape(p.shapes.RECTANGLE, { x: 7.5, y: 1.32, w: 5.33, h: 3.33, fill: { type: "none" }, line: { color: LINEC, width: 1 } });
T(s, "网页实测（干扰排除）：夕阳山景 → 「未检测到火情」，集成分数 0.0007、正例投票 0/3，候选框与逐 seed 分数同屏", { x: 7.5, y: 4.75, w: 5.33, h: 0.75, fontSize: 11.5, color: MUTED });
box(s, 7.5, 5.62, 5.33, 1.15, TINT);
T(s, [
  { text: "封面页是「有火」的网页实测；", options: { fontSize: 12.5, bold: true, color: TEXT, breakLine: true } },
  { text: "这一页是「无火」的网页实测——两个方向都给出分数与依据。", options: { fontSize: 12.5, color: TEXT } },
], { x: 7.75, y: 5.76, w: 4.85, h: 0.9, fontFace: F, paraSpaceAfter: 3, margin: 0 });
src(s, "样例取自官方训练池（SHA 登记）；困难样本终审记录见 reports/data/ 事实报告。");
s.addNotes("25秒。给评委看两样东西：一是数据集长什么样——上排是模型最有把握的明火，下排是灯光、强光、夕阳、烟雾这些真正难的负类，1235张疑似困难样本全部人工逐图终审过；二是网页实测——夕阳山景被0.0007分、0票正确排除，依据同屏。封面页是有火的实测，这一页是无火的实测。");

// ---------- S3.5 model box-annotated results (16-image stratified) ----------
s = p.addSlide(); s.background = { color: BG };
head(s, "模型框选结果：16 张分层样本，模型的视角");
const DET = "C:/Users/34756/Desktop/人工智能挑战赛/docs/deliverables/ppt_build/montage16_t00327.png";
s.addImage({ path: DET, x: M, y: 1.3, w: 6.35, h: 5.01 });
s.addShape(p.shapes.RECTANGLE, { x: M, y: 1.3, w: 6.35, h: 5.01, fill: { type: "none" }, line: { color: LINEC, width: 1 } });
T(s, "绿/蓝/黄框 = 三个 seed 的候选框（S21/S22/S23 + 置信度）；红边 = 官方正类，橙边 = 官方负类被误报", { x: M, y: 6.4, w: 6.35, h: 0.55, fontSize: 11, color: MUTED });
const dr = (y, lead, desc, c) => {
  sq(s, 7.05, y + 0.06, c || PRIMARY);
  T(s, lead, { x: 7.32, y, w: 5.5, h: 0.32, fontSize: 13.5, bold: true, color: TEXT });
  T(s, desc, { x: 7.32, y: y + 0.33, w: 5.55, h: 0.72, fontSize: 11.5, color: MUTED });
};
dr(1.3, "10 张正类：10/10 检出", "置信 0.38–0.90 跨四个档位，含三张 0.38–0.40 的低分真火——召回来自这里");
dr(2.42, "6 张负类：6/6 误报", "分层选自官方 158 个误报（0.10–0.88）：厨房蒸汽、消防车红灯、反光、暗光", ACCENT);
dr(3.54, "口径说明", "「误报」= 官方标签 0 而模型 ≥0.0327；个别烟雾类样本的标签语义存在争议——这正是 1,235 张人工终审存在的原因");
dr(4.66, "全部来自冻结管线", "unified_infer 实时推理（CPU 约 4 s/图），分数、票数、框位置现场可复跑");
box(s, 7.05, 5.6, 5.78, 1.15, TINT);
T(s, [
  { text: "读法：", options: { fontSize: 12.5, bold: true, color: PRIMARY } },
  { text: "红边十格全部检出、橙边六格全部误报——「非火长得像火」与「小火必须检出」同屏出现，这就是本任务的全部难度。", options: { fontSize: 12, color: TEXT } },
], { x: 7.3, y: 5.75, w: 5.3, h: 0.9, fontFace: F, valign: "middle" });
src(s, "推理入口：scripts/school_selection/unified_infer.py（冻结权重 seed21/22/23，imgsz 640，阈值 0.0327）；样本按置信度分层确定性抽取。格下分数/票数 = OOF 协议口径（排名权威、可复算），框选 = 重推理实跑。");
s.addNotes("25秒。样本从8张扩到16张、按置信度分层：10张正类从0.90到0.38全部检出——包括三张低分小火，召回就是从这里来的；6张官方负类全部误报：厨房蒸汽、消防车红灯、反光、暗光，是158个误报的分层缩影。诚实说明：个别烟雾样本标签本身有语义争议，这也是1235张人工终审存在的原因。");

// ---------- S5 ablation 1 ----------
s = p.addSlide(); s.background = { color: BG };
head(s, "严格消融（一）：训练侧五条路线，全部闭环");
const rows = [
  ["路线", "唯一变量", "关键结果（权威 OOF 口径）", "裁决"],
  ["N5.H 难负样本过采样", "烟雾/灯光/过曝负样本 1.25–2× 重复", "最高 +0.0066，仍低于门槛 0.8941", "STOP"],
  ["N5.R 高分辨率", "训练+推理 640 → 960", "未过单 seed 冻结门槛", "STOP"],
  ["DFS.H25 外部困难负样本", "+1,114 张人工审核负样本（≤25%）", "ΔF1 −0.0020，校准阈值塌缩至 0", "STOP"],
  ["N6.B 类别 1:1 平衡", "官方负例 1:1 确定性过采样", "+0.0013；部署口径 Recall 仅 0.579", "STOP"],
  ["N6.F 九模型融合", "9 成员等权委员会", "0.8905，差门槛 0.0037；十模型 0.8920 仍不过", "KEEP_N3"],
];
s.addTable(rows.map((r, i) => r.map((c, j) => ({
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
src(s, "每条路线启动前冻结协议与门槛，跑完由评估代码出裁决 JSON；五份事实报告 + 五个机器裁决文件可查。");
s.addNotes("30秒。这页是方法论的核心证据：五条训练侧路线，每条只改一个变量，每条都有预注册门槛和机器裁决。结果全部没有越过0.8941。合并起来看，负样本从轻到重的剂量响应收敛到正负千分之几——配比这条路到头了。");

// ---------- S6 ablation 2 ----------
s = p.addSlide(); s.background = { color: BG };
head(s, "严格消融（二）：复核器与外部对照");
const cards = [
  ["B5 轻量复核器（MobileNetV3 crop 二审）", "成功消掉 32 个误报，但误杀 36 个真火；F1 0.8826、Recall 0.905，双门槛失败。", "REJECT —— 交换比 1:1.1，注定亏损"],
  ["Qwen LoRA 复核（fold1 资格实验）", "LoRA 有真实学习（+10 找回），但 F1 0.735 低于资格线 0.80、Recall 0.632。", "未解锁 —— 按冻结资格线停止"],
  ["N8 基座 VLM 零样本否决", "冻结提示词下全带退化输出、0 否决；诊断对照显示模型看得见火，塌缩在 JSON 输出契约。", "KEEP_N3 —— 路线以全量事实关闭"],
  ["开源社区模型 ×3（D-Fire 系公开权重）", "两个塌缩为全判正（0.880），最好 0.8820；79% 误报与本系统错误图谱重合。", "仅作对照 —— 全部弱于本系统"],
];
cards.forEach((c, i) => {
  const cx = M + (i % 2) * 6.42, cy = 1.35 + Math.floor(i / 2) * 2.5;
  card(p.slides ? s : s, cx, cy, 5.9, 2.25);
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
src(s, "证据：B5 五折 OOF 事实报告、Qwen 资格实验报告、N8 事实报告与 n8_formal_verdict.json、社区基线报告。");
s.addNotes("30秒。检测器之外我们还系统地试了“二审”路线：轻量网络复核会1:1地误杀真火；Qwen微调没过资格线；基座VLM零样本在冻结提示词下完全沉默——但我们做了诊断对照，证明它看得见火，是输出格式塌缩。社区模型全部更弱。失败也被我们做成了证据。");

// ---------- S7 findings ----------
s = p.addSlide(); s.background = { color: BG };
head(s, "三条关键发现");
const finds = [
  ["01", "类别配比杠杆已耗尽", "五条训练侧路线收益收敛在 ±0.007 内，无法稳定越过 0.8941 门槛——继续调比例不再产生信息。"],
  ["02", "瓶颈在特征表示", "“暖色高亮 = 火”：日常场景噪声分数 P99 = 0.65、328 张压力集误报 92.7%、社区模型同样塌缩——三组独立证据指向同一结论。"],
  ["03", "改进必须按交换率定价", "官方 F1 下 1 TP ≈ 2 FP：任何二审组件每误杀 1 个真火，至少要消掉 2 个误报才不亏（B5 实测仅 1:1.1）。"],
];
finds.forEach((f, i) => {
  const fy = 1.45 + i * 1.85;
  T(s, f[0], { x: M, y: fy, w: 1.6, h: 1.0, fontSize: 48, bold: true, color: i === 1 ? ACCENT : PRIMARY });
  T(s, f[1], { x: 2.15, y: fy + 0.02, w: 10.6, h: 0.42, fontSize: 18, bold: true, color: TEXT });
  T(s, f[2], { x: 2.15, y: fy + 0.48, w: 10.6, h: 0.75, fontSize: 13, color: MUTED });
  if (i < 2) hline(s, 2.15, fy + 1.55, 10.6);
});
src(s, "数字出处：723 帧日常标定报告、328 张压力集基线、社区模型评估报告、B5/N8 裁决文件。");
s.addNotes("30秒。把10条路线压缩成三句话：调比例没用了；问题是“暖色高亮=火”这种表征本身，有三组独立证据；以后任何改进先算兑换率，1换2起步才值得做。这三条也是我们判断“接下来该做什么、不该做什么”的依据。");

// ---------- S8 deployment B6 ----------
s = p.addSlide(); s.background = { color: BG };
head(s, "部署系统：视频分级预警 + 实时摄像头");
s.addImage({ path: path.join(EV, "b6_livecam_1024.png"), x: M, y: 1.35, w: 5.55, h: 4.34 });
s.addShape(p.shapes.RECTANGLE, { x: M, y: 1.35, w: 5.55, h: 4.34, fill: { type: "none" }, line: { color: LINEC, width: 1 } });
T(s, "实时摄像头页：绿色 CLEAR / 红色 ALARM 状态条与逐帧标注同屏", { x: M, y: 5.78, w: 5.55, h: 0.35, fontSize: 11, color: MUTED });
const dep = [
  ["同页双能力", "单图检测（官方 JSON 导出）与视频/摄像头预警一个入口；B0 三 seed 是决策权威，B6 只做视频状态平滑"],
  ["报警状态机", "最近 5 帧至少 3 帧正例才进入 ALARM，ALARM 后连续 5 帧负例才解除——单帧噪声不触发、不粘滞"],
  ["用数据校准部署", "723 帧日常负样本标定集（灯干扰 422 + 无烟日常 300 + 用户实拍 1）：现行阈值报警率 49.9%，分数 P99 = 0.65"],
  ["页面级阈值可调", "覆写文件不动冻结配置：0.10 → 日常报警 49.9%→37.3%（官方 Recall 0.819），演示口径自己权衡"],
  ["全程可审计", "逐帧 CSV/JSONL、摘要 JSON、H.264 标注视频一键导出"],
];
dep.forEach((d, i) => {
  const dy = 1.35 + i * 1.08;
  sq(s, 6.45, dy + 0.06, i === 3 ? ACCENT : PRIMARY);
  T(s, d[0], { x: 6.72, y: dy, w: 6.1, h: 0.32, fontSize: 14, bold: true, color: TEXT });
  T(s, d[1], { x: 6.72, y: dy + 0.33, w: 6.15, h: 0.68, fontSize: 11.5, color: MUTED });
});
src(s, "B6 不参与官方静态图片排名；排名口径冻结于 0.0327（冻结书 + manifest，SHA 全登记）。");
s.addNotes("30秒。演示系统：同一入口支持单图、上传视频和实时摄像头；视频端用3/5帧状态机抑制单帧噪声。更重要的是我们用723帧日常负样本标定集把“部署端误报”量化了，并做了页面级阈值覆写——要安静还是要敏感，一个滑块的事，且完全不碰冻结的排名配置。");

// ---------- S11.6 FP gallery + distribution ----------
s = p.addSlide(); s.background = { color: BG };
head(s, "误报现象：12 张样本 + 158 个误报的分布");
const GAL = "C:/Users/34756/Desktop/人工智能挑战赛/docs/deliverables/ppt_build/fp_gallery12.png";
s.addImage({ path: GAL, x: M, y: 1.3, w: 7.1, h: 4.21 });
s.addShape(p.shapes.RECTANGLE, { x: M, y: 1.3, w: 7.1, h: 4.21, fill: { type: "none" }, line: { color: LINEC, width: 1 } });
T(s, "与第 7 页框选不重复的另外 12 张官方负类（全部被模型误报）：橙边 = 高分档（0.55 也压不住）、黄边 = 中分档、灰边 = 低分档；绿/蓝/黄框 = 三 seed 候选", { x: M, y: 5.62, w: 7.1, h: 0.7, fontSize: 11, color: MUTED });
const gs = (y, lead, desc, c = PRIMARY) => {
  sq(s, 7.85, y + 0.06, c);
  T(s, lead, { x: 8.12, y, w: 4.7, h: 0.32, fontSize: 13.5, bold: true, color: TEXT });
  T(s, desc, { x: 8.12, y: y + 0.33, w: 4.75, h: 0.72, fontSize: 11.5, color: MUTED });
};
gs(1.3, "158 个误报的分数分布", "≥0.55：14 个（9%）｜0.10–0.55：87 个（55%）｜<0.10：57 个（36%）——长尾分布，不是几个孤例");
gs(2.42, "阈值 0.10 能救回 36%", "压掉 57 个低分误报，官方 Recall 0.947→0.819、误报 158→101");
gs(3.54, "阈值 0.55 能救回 91%", "再压 87 个，误报只剩 14 个——但 Recall 掉到 0.309（上一页的三张真火就死在这段");
gs(4.66, "最后的 14 个", "高分误报（蒸汽/反光/红光）阈值无解，只能靠表征改进：更难的数据与更好的语义模型", ACCENT);
box(s, 7.85, 5.6, 5.0, 1.15, TINT);
T(s, [
  { text: "治理必须先看分布、再选工具", options: { fontSize: 12.5, bold: true, color: PRIMARY, breakLine: true } },
  { text: "低分段用阈值，高分段换表征——两页拼图就是这套结论的样本级证据。", options: { fontSize: 12, color: TEXT } },
], { x: 8.1, y: 5.75, w: 4.5, h: 0.9, fontFace: F, valign: "middle" });
src(s, "分布由权威 OOF CSV（SHA dcecd4ab…）复算；12 张图全部来自官方训练池，与前面页面不重复。");
s.addNotes("25秒。误报到底长什么样？再看12张：厨房蒸汽、雾夜路灯、摩托车强光、消防车红灯、香烟……然后给全量数字：158个误报里，只有14个是0.55都压不住的高分误报，57个低于0.10，87个在中间。所以阈值0.10能救36%、0.55能救91%但召回崩——治理必须先看分布再选工具，最后那14个只能靠表征改进。");

// ---------- S8.5 deployment threshold governance ----------
s = p.addSlide(); s.background = { color: BG };
head(s, "部署端误报治理：先量化，再给旋钮");
s.addChart(p.charts.LINE, [
  { name: "日常场景报警率（723 帧标定集）", labels: ["0.0327", "0.05", "0.08", "0.10", "0.20"], values: [49.9, 45.2, 39.8, 37.3, 25.9] },
  { name: "官方召回率（排名口径）", labels: ["0.0327", "0.05", "0.08", "0.10", "0.20"], values: [94.7, 90.6, 85.3, 81.9, 67.6] },
], {
  x: M, y: 1.4, w: 6.4, h: 4.7, lineSize: 2.5, lineSmooth: false,
  chartColors: [ACCENT, PRIMARY], lineDataSymbol: "circle", lineDataSymbolSize: 7,
  showValue: true, dataLabelPosition: "t", dataLabelColor: TEXT, dataLabelFontSize: 10, dataLabelFontFace: F, dataLabelFormatCode: '0.0"%"',
  catAxisLabelColor: MUTED, catAxisLabelFontSize: 11, catAxisLabelFontFace: F,
  valAxisLabelColor: MUTED, valAxisLabelFontSize: 10, valAxisMinVal: 0, valAxisMaxVal: 100,
  showCatAxisTitle: true, catAxisTitle: "部署阈值", catAxisTitleFontSize: 11, catAxisTitleColor: MUTED, catAxisTitleFontFace: F,
  valGridLine: { color: LINEC, size: 0.5 }, catGridLine: { style: "none" },
  showLegend: true, legendPos: "b", legendFontSize: 11, legendFontFace: F, showTitle: false,
  chartArea: { fill: { color: "FFFFFF" } },
});
T(s, "抬高阈值：误报降、召回同步降——旋钮存在，但没有免费午餐", { x: M, y: 6.2, w: 6.4, h: 0.4, fontSize: 11.5, color: MUTED });
const gov = [
  ["先量化", "723 帧日常负样本标定集（灯干扰 422 + 无烟日常 300 + 用户实拍 1），全部人工预筛确认无明火、与训练数据零重叠"],
  ["量化结论", "噪声分数 P99 = 0.65：抬到 0.20 仍有 25.9% 误报——阈值能治中分段，治不了「暖色高亮 = 火」的表征"],
  ["给旋钮", "页面级阈值覆写，写独立运行时文件；冻结配置 deployment_b0.json 一字不动"],
  ["两口径分离", "排名口径 0.0327 对 F1 负责、永不改；部署口径按场景权衡——安全报警与产品演示分开治理"],
];
gov.forEach((g, i) => {
  const gy = 1.4 + i * 1.22;
  sq(s, 7.25, gy + 0.06, i === 2 ? ACCENT : PRIMARY);
  T(s, g[0], { x: 7.52, y: gy, w: 5.3, h: 0.32, fontSize: 14, bold: true, color: TEXT });
  T(s, g[1], { x: 7.52, y: gy + 0.33, w: 5.35, h: 0.85, fontSize: 11.5, color: MUTED });
});
box(s, 7.25, 6.28, 5.58, 0.62, TINT);
T(s, "把「误报烦人」变成一张可查的权衡表", { x: 7.5, y: 6.38, w: 5.1, h: 0.42, fontSize: 13, bold: true, color: PRIMARY, valign: "middle" });
src(s, "数据来源：B6 部署阈值标定报告（calibration_report.json，冻结规则 T_candidate 与逐帧分数留档 F 盘）。");
s.addNotes("25秒。这一页回答一个真实问题：系统在生活场景里会不会乱报警？我们不是拍脑袋调——先建了723帧日常负样本标定集把误报量化，再给出页面级阈值旋钮和这张权衡表。要点是两句话：阈值能缓解不能根治（P99=0.65）；排名口径冻结不动，部署口径按场景调。");

// ---------- S11.5 after-threshold-adjustment (16-image) ----------
s = p.addSlide(); s.background = { color: BG };
head(s, "调整阈值后（演示口径 0.55）：同一批 16 张的对比");
const DET2 = "C:/Users/34756/Desktop/人工智能挑战赛/docs/deliverables/ppt_build/montage16_t055.png";
s.addImage({ path: DET2, x: M, y: 1.3, w: 6.35, h: 5.01 });
s.addShape(p.shapes.RECTANGLE, { x: M, y: 1.3, w: 6.35, h: 5.01, fill: { type: "none" }, line: { color: LINEC, width: 1 } });
T(s, "只把判定阈值从 0.0327 抬到 0.55：绿边 = 干扰被抑制，琥珀边 = 低分真火被连带压掉，红边 = 照常报警", { x: M, y: 6.4, w: 6.35, h: 0.55, fontSize: 11, color: MUTED });
const tv = (y, lead, desc, c = PRIMARY) => {
  sq(s, 7.05, y + 0.06, c);
  T(s, lead, { x: 7.32, y, w: 5.5, h: 0.32, fontSize: 13.5, bold: true, color: TEXT });
  T(s, desc, { x: 7.32, y: y + 0.33, w: 5.55, h: 0.72, fontSize: 11.5, color: MUTED });
};
tv(1.3, "误报 6 → 2", "低/中分档 4 张全部抑制（0.10–0.50）；两张高分档 0.757/0.883 连 0.55 都压不住", ACCENT);
tv(2.42, "代价：真火 10 → 7", "三张 0.38–0.40 的低分真火被连带压掉（琥珀边）——旋钮的两面在同一页可见");
tv(3.54, "官方口径 @0.55（如实标注）", "权威 OOF 复算：Recall 0.947→0.309、F1 0.889→0.466、FP 158→14——高阈值不能上安全报警主链");
tv(4.66, "口径分工", "排名永远冻结在 0.0327；0.55 只属于演示/低误报场景。「误报低 + 召回高」要靠表征改进，阈值给不了");
box(s, 7.05, 5.6, 5.78, 1.15, TINT);
T(s, [
  { text: "一张旋钮的正面与背面", options: { fontSize: 12.5, bold: true, color: PRIMARY, breakLine: true } },
  { text: "正面是误报清了四格，背面是三格真火陪葬——我们把两面都印出来。", options: { fontSize: 12, color: TEXT } },
], { x: 7.3, y: 5.75, w: 5.3, h: 0.9, fontFace: F, valign: "middle" });
src(s, "官方指标由权威 OOF CSV 复算（SHA dcecd4ab…）；0.55 仅作演示口径展示，不回写任何冻结配置。");
s.addNotes("25秒。同一批16张、只动一个旋钮：误报6变2——低分误报全抑制；但代价也看得见：三张0.38–0.40的低分真火被连带压成漏报。官方口径复算召回只剩0.309。所以结论还是那句：0.55只给演示用，排名冻结在0.0327，根治要靠表征改进。");

// ---------- S9 methodology ----------
s = p.addSlide(); s.background = { color: BG };
head(s, "方法论：让每个数字可审计");
const met = [
  ["01", "预注册协议 + 机器裁决", "门槛先冻结、跑完由评估代码出裁决 JSON——十条路线无一例外，杜绝“跑完再找理由”。"],
  ["02", "来源隔离 OOF", "按数据来源族分折而非随机分折，杜绝同一场景同时出现在训练与打分两侧的乐观偏差。"],
  ["03", "错误图谱人工终审", "1,235 张疑似困难样本逐图人工复核（1,030 无火 / 84 纯烟 / 84 可见火焰 / 27 不确定 / 10 硬隔离），终审后才入清单。"],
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
  { text: "不使用 OpenFire；不接触 blind/lockbox；328 张压力集全程零接触、仅留一次性额度。", options: { fontSize: 12, color: TEXT, breakLine: true } },
  { text: "官方测试集发布后不看图调参，只跑冻结管线出分。", options: { fontSize: 12, color: TEXT, breakLine: true } },
  { text: "N3 无官方测试分数——OOF 是保守估计，我们在每一页都这么说。", options: { fontSize: 12, color: TEXT, breakLine: true } },
  { text: "", options: { fontSize: 8, breakLine: true } },
  { text: "失败实验即证据：10 条闭环路线本身就是最硬的答辩素材。", options: { fontSize: 12.5, bold: true, color: TEXT } },
], { x: 9.1, y: 1.6, w: 3.5, h: 4.9, fontFace: F, paraSpaceAfter: 10, margin: 0 });
src(s, "治理规则见 CLAUDE.md 与官方规则合规审计；每份事实报告区分「事实 / 推断 / 未验证」三区。");
s.addNotes("25秒。这一页讲我们怎么保证数字可信：门槛先冻结、机器裁决；按来源族分折防泄漏；一千多张疑似困难样本逐图人工终审；全链SHA。右边的诚信边界我们主动写出来——包括“没有官方测试分数”这件事本身。");

// ---------- S10 closing (dark) ----------
s = p.addSlide(); s.background = { color: DARK };
T(s, "总结", { x: 0.7, y: 0.55, w: 3, h: 0.35, fontSize: 13, color: DMUTE, charSpacing: 3 });
T(s, "一个诚实的系统", { x: 0.7, y: 1.15, w: 6.5, h: 0.85, fontSize: 40, bold: true, color: "FFFFFF" });
T(s, "能判定的，给出分数与依据；判不了的，留下证据与下一步。", { x: 0.7, y: 2.1, w: 6.3, h: 0.7, fontSize: 15, color: DSOFT });
const st10 = (x, n, l) => { T(s, n, { x, y: 3.15, w: 2.1, h: 0.65, fontSize: 30, bold: true, color: x === 0.7 ? ACCENT : "FFFFFF" }); T(s, l, { x, y: 3.8, w: 2.4, h: 0.55, fontSize: 11, color: DMUTE }); };
st10(0.7, "0.8891", "跨来源 OOF F1");
st10(3.0, "10 条", "闭环路线 · 门槛裁决");
st10(5.3, "4.2 s", "演示机端到端单图");
T(s, "面向官方测试集：冻结管线一键导出官方 JSON，发布后不看图调参。", { x: 0.7, y: 4.75, w: 6.4, h: 0.6, fontSize: 12.5, color: DMUTE });
s.addImage({ path: path.join(EV, "isa101_home_1440.png"), x: 7.5, y: 1.35, w: 5.2, h: 3.25 });
s.addShape(p.shapes.RECTANGLE, { x: 7.5, y: 1.35, w: 5.2, h: 3.25, fill: { type: "none" }, line: { color: "3A4356", width: 1 } });
T(s, "火灾视觉预警系统 · 统一入口", { x: 7.5, y: 4.7, w: 5.2, h: 0.35, fontSize: 11, color: DMUTE });
T(s, "谢谢聆听 · 欢迎质询任何数字", { x: 0.7, y: 5.9, w: 8, h: 0.6, fontSize: 22, bold: true, color: "FFFFFF" });
T(s, "每个数字都有事实报告与 SHA 凭证：docs/coordination/reports/", { x: 0.7, y: 6.55, w: 9, h: 0.35, fontSize: 12, color: DMUTE });
s.addNotes("25秒。收尾一句话：这是一个诚实的系统——能判定给依据，判不了留证据。三个数字收束：0.8891、10条闭环、端到端4.2秒。最后把“欢迎质询任何数字”说出口，我们的证据链经得起翻。");

p.writeFile({ fileName: OUT }).then(() => console.log("written:", OUT));
