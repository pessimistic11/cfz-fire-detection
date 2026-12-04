import fs from "node:fs/promises";
import path from "node:path";
import { Presentation, PresentationFile } from "file:///C:/Users/34756/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs";

const ROOT = "C:/Users/34756/Desktop/人工智能挑战赛";
const OUT = path.join(ROOT, "docs/deliverables/校赛展示材料_20260901");
const BUILD = path.join(OUT, "build");

const FONT = "Microsoft YaHei";
const C = {
  ink: "#17212B",
  paper: "#F5F3EF",
  white: "#FFFFFF",
  muted: "#68717A",
  line: "#D9D5CF",
  orange: "#F36C2D",
  red: "#C93A2B",
  green: "#17A673",
  amber: "#F4A12C",
  blue: "#2F6FED",
  dark: "#111820",
  dark2: "#202A34",
};

const A = {
  dataset: path.join(ROOT, "docs/deliverables/ppt_build/dataset_montage.png"),
  detection: path.join(ROOT, "docs/deliverables/ppt_build/detection_montage_t055.png"),
  fp: path.join(ROOT, "docs/deliverables/ppt_build/fp_gallery12.png"),
  uiSingle: path.join(ROOT, "docs/coordination/reports/school_selection/evidence/ui_optimize_20260829/isa101_single_positive_fire.png"),
  uiB6: path.join(ROOT, "docs/coordination/reports/school_selection/evidence/b6_fix_20260827/after_real.png"),
  stress: path.join(ROOT, "runs/dfs_reliability_20260829/baseline_stress/contact_sheets/n3_seed23_stress_top_fp_001.jpg"),
  stressFallback: path.join(ROOT, "data/dfs_reliability_20260829/semantic_review/contact_sheets/high_risk_other/dfs_high_risk_other_001.jpg"),
};

async function existing(primary, fallback) {
  try { await fs.access(primary); return primary; } catch { return fallback; }
}

async function imageBytes(p) {
  const b = await fs.readFile(p);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
}

function addText(slide, text, x, y, w, h, size, color = C.ink, bold = false, align = "left", name = "text") {
  const box = slide.shapes.add({
    geometry: "textbox",
    name,
    position: { left: x, top: y, width: w, height: h },
    fill: "none",
    line: { style: "solid", fill: "none", width: 0 },
  });
  box.text = text;
  box.text.style = {
    fontSize: size,
    typeface: FONT,
    color,
    bold,
    alignment: align,
    verticalAlignment: "middle",
    autoFit: "shrinkText",
  };
  return box;
}

function rect(slide, x, y, w, h, fill, radius = "rounded-lg", line = "none", name = "shape") {
  return slide.shapes.add({
    geometry: radius ? "roundRect" : "rect",
    name,
    position: { left: x, top: y, width: w, height: h },
    fill,
    line: { style: "solid", fill: line, width: line === "none" ? 0 : 1 },
    ...(radius ? { borderRadius: radius } : {}),
  });
}

async function addImage(slide, p, x, y, w, h, fit = "cover", radius = "rounded-lg", alt = "项目证据图", crop = undefined) {
  const ext = path.extname(p).toLowerCase();
  const contentType = ext === ".jpg" || ext === ".jpeg" ? "image/jpeg" : "image/png";
  slide.images.add({
    blob: await imageBytes(p),
    contentType,
    alt,
    fit,
    position: { left: x, top: y, width: w, height: h },
    geometry: radius ? "roundRect" : "rect",
    ...(crop ? { crop } : {}),
    ...(radius ? { borderRadius: radius } : {}),
  });
}

function footer(slide, n, dark = false) {
  addText(slide, `校赛展示  ·  2026.09`, 72, 672, 300, 22, 14, dark ? "#9EABB7" : C.muted, false, "left", `footer-${n}`);
  addText(slide, String(n).padStart(2, "0"), 1180, 672, 40, 22, 14, dark ? "#9EABB7" : C.muted, true, "right", `page-${n}`);
}

function notes(slide, talk, sources) {
  slide.speakerNotes.textFrame.setText(`${talk}\n\nSources:\n${sources.map((s) => `- ${s}`).join("\n")}`);
  slide.speakerNotes.setVisible(false);
}

function title(slide, text, dark = false) {
  addText(slide, text, 72, 46, 1136, 78, 48, dark ? C.white : C.ink, true, "left", "slide-title");
  rect(slide, 72, 132, 76, 5, C.orange, null, "title-accent");
}

async function makeDeck() {
  await fs.mkdir(BUILD, { recursive: true });
  const p = Presentation.create({ slideSize: { width: 1280, height: 720 } });

  // 1 — cover
  {
    const s = p.slides.add();
    s.background.fill = C.dark;
    await addImage(s, A.uiSingle, 660, 0, 620, 720, "cover", null, "真实单图检测界面");
    rect(s, 626, 0, 84, 720, C.dark, null, "cover-mask");
    rect(s, 72, 92, 82, 6, C.orange, null, "cover-accent");
    addText(s, "火灾视觉预警系统", 72, 142, 540, 150, 64, C.white, true, "left", "cover-title");
    addText(s, "把图像级明火识别，做成\n可验证、可部署的预警闭环", 72, 316, 520, 106, 30, "#D8E0E7", false, "left", "cover-subtitle");
    addText(s, "三 seed YOLO · 来源隔离 OOF · 错误图谱 · 视频状态机", 72, 492, 530, 48, 20, "#A9B4BF", false, "left", "cover-kicker");
    addText(s, "监控场景火情识别算法设计和实现", 72, 616, 500, 32, 17, "#7F8C98", false, "left", "cover-task");
    notes(s,
      "各位老师好，我们的项目是火灾视觉预警系统。我们没有把目标停留在训练一个检测器，而是围绕可见明火这一比赛口径，建立了从可靠评估、错误诊断、消融验证到视频预警和结果导出的完整闭环。",
      ["local:docs/deliverables/校赛技术报告_20260830.md", "local:docs/coordination/reports/school_selection/evidence/ui_optimize_20260829/isa101_single_positive_fire.png"]);
  }

  // 2 — task boundary
  {
    const s = p.slides.add();
    s.background.fill = C.paper;
    title(s, "真正难点不是“看到火”，而是只对可见明火报警");
    addText(s, "官方任务是图像级 0/1 判定：纯烟、灯光、夕阳和反光都必须归为无火。", 72, 152, 1110, 48, 24, C.muted, false, "left", "task-subtitle");
    await addImage(s, A.dataset, 474, 222, 734, 368, "contain", "rounded-xl", "官方样本与干扰样本对照");

    const items = [
      ["1198", "张隐藏测试图", C.orange],
      ["F1", "主排名指标", C.red],
      ["Recall", "同分时优先", C.green],
      ["JSON", "文件名 → 0/1", C.blue],
    ];
    items.forEach(([big, small, color], i) => {
      const y = 228 + i * 86;
      addText(s, big, 76, y, 150, 48, 36, color, true, "left", `task-big-${i}`);
      addText(s, small, 226, y + 3, 210, 42, 21, C.ink, false, "left", `task-small-${i}`);
    });
    rect(s, 72, 592, 1136, 52, "#FFF1E9", "rounded-lg", "task-rule");
    addText(s, "评价口径决定了系统必须同时控制漏检与误报；“纯烟不报警”是业务边界，不是附加功能。", 94, 598, 1090, 40, 21, C.red, true, "center", "task-takeaway");
    footer(s, 2);
    notes(s,
      "比赛最终不是检测框比赛，而是每张图片输出零或一。测试集共一千一百九十八张，以 F1 排名，F1 相同时比较 Recall。更关键的是，只有可见明火算正类，纯烟雾必须判零。因此模型既要尽量不漏掉真实火焰，也要压住灯光、夕阳、反光和烟雾造成的误报。",
      ["local:docs/deliverables/校赛技术报告_20260830.md#1-任务与评价口径", "local:docs/deliverables/ppt_build/dataset_montage.png"]);
  }

  // 3 — baseline
  {
    const s = p.slides.add();
    s.background.fill = C.dark;
    title(s, "N3 是来源隔离后冻结的稳健基线，而不是一次幸运训练", true);
    addText(s, "YOLO11n 三个独立 seed 等权平均；阈值只在来源隔离 OOF 上确定一次。", 72, 152, 1120, 46, 23, "#B8C3CD", false, "left", "baseline-subtitle");

    const stats = [
      ["0.8891", "F1", C.orange],
      ["0.9468", "Recall", C.green],
      ["0.8381", "Precision", C.blue],
    ];
    stats.forEach(([v, lab, col], i) => {
      const x = 72 + i * 252;
      rect(s, x, 226, 220, 142, C.dark2, "rounded-xl", "#34414D", `metric-${i}`);
      addText(s, v, x + 20, 244, 180, 64, 42, col, true, "left", `metric-value-${i}`);
      addText(s, lab, x + 20, 312, 180, 30, 18, "#C8D0D8", false, "left", `metric-label-${i}`);
    });

    addText(s, "来源隔离 5 折 OOF", 72, 414, 300, 34, 24, C.white, true, "left", "oof-title");
    addText(s, "按拍摄来源族分折，避免相似场景同时出现在训练与验证中。旧随机 dev 的 0.9402 与此口径不可直接比较。", 72, 454, 684, 90, 21, "#B8C3CD", false, "left", "oof-body");
    rect(s, 72, 568, 684, 54, "#25303A", "rounded-lg", "threshold-box");
    addText(s, "冻结阈值  0.03267567345", 92, 575, 640, 40, 23, C.white, true, "left", "threshold");

    addText(s, "818", 842, 236, 140, 52, 38, C.green, true, "center", "tp");
    addText(s, "TP", 842, 286, 140, 26, 17, "#B8C3CD", false, "center", "tp-label");
    addText(s, "158", 1034, 236, 140, 52, 38, C.orange, true, "center", "fp");
    addText(s, "FP", 1034, 286, 140, 26, 17, "#B8C3CD", false, "center", "fp-label");
    addText(s, "46", 842, 386, 140, 52, 38, C.red, true, "center", "fn");
    addText(s, "FN", 842, 436, 140, 26, 17, "#B8C3CD", false, "center", "fn-label");
    addText(s, "78", 1034, 386, 140, 52, 38, C.blue, true, "center", "tn");
    addText(s, "TN", 1034, 436, 140, 26, 17, "#B8C3CD", false, "center", "tn-label");
    addText(s, "1100 张官方训练池的逐图留出预测", 820, 516, 376, 56, 19, "#9EABB7", false, "center", "cm-caption");
    footer(s, 3, true);
    notes(s,
      "我们的正式基线叫 N3，由三个独立随机种子的 YOLO11n 等权集成。评估采用按来源族隔离的五折 OOF，每张图都由没有见过其来源族的模型预测。冻结结果是 F1 零点八八九一、Recall 零点九四六八、Precision 零点八三八一，对应八百一十八个 TP、一百五十八个 FP、四十六个 FN 和七十八个 TN。这个结果比随机切分更保守，但更接近未知测试集。",
      ["local:docs/coordination/N3提交基线冻结书_20260830.md", "local:configs/frozen_candidates/20260830_n3_submission_baseline.json", "local:docs/deliverables/校赛技术报告_20260830.md#3-主结果"]);
  }

  // 4 — reliability gap
  {
    const s = p.slides.add();
    s.background.fill = C.paper;
    title(s, "高 F1 背后，可靠性短板集中在暖色高亮干扰");
    addText(s, "我们把 158 个 FP 与 46 个 FN 做成逐图错误图谱，再用独立压力集验证。", 72, 152, 1120, 44, 23, C.muted, false, "left", "gap-subtitle");
    await addImage(s, A.fp, 72, 218, 792, 396, "contain", "rounded-xl", "误报图谱：灯光、反光、烟雾与红橙物体");
    rect(s, 894, 218, 314, 396, C.dark, "rounded-xl", "#2F3B46", "gap-panel");
    addText(s, "158", 924, 248, 112, 60, 46, C.orange, true, "left", "fp-count");
    addText(s, "官方 OOF 误报", 1030, 260, 150, 38, 18, "#D1D9E0", false, "left", "fp-caption");
    addText(s, "46", 924, 330, 112, 60, 46, C.red, true, "left", "fn-count");
    addText(s, "官方 OOF 漏检", 1030, 342, 150, 38, 18, "#D1D9E0", false, "left", "fn-caption");
    rect(s, 924, 420, 254, 2, "#465461", null, "gap-rule");
    addText(s, "92.68%", 924, 446, 240, 50, 38, C.amber, true, "left", "stress-rate");
    addText(s, "328 张独立困难负样本\n按冻结阈值的误报率", 924, 500, 240, 64, 18, "#D1D9E0", false, "left", "stress-caption");
    addText(s, "结论：分数可分性不足，模型把“暖色高亮”当成了火焰捷径。", 72, 626, 1136, 36, 21, C.red, true, "left", "gap-takeaway");
    footer(s, 4);
    notes(s,
      "高 F1 并不等于可靠。我们把一百五十八个误报和四十六个漏检逐图分类，发现误报高度集中在灯、太阳、红橙物体、反光和烟雾。随后在完全独立的三百二十八张困难负样本上做压力测试，冻结阈值下误报三百零四张，误报率达到百分之九十二点六八。它说明当前瓶颈不是推理速度，而是模型把暖色高亮当成了火焰的视觉捷径。",
      ["local:docs/coordination/reports/data/N4错误图谱语义预审核事实报告_20260827.md", "local:docs/coordination/reports/yolo/DFS压力测试与H25清单准备事实报告_20260829.md", "local:docs/deliverables/ppt_build/fp_gallery12.png"]);
  }

  // 5 — experiments and inference
  {
    const s = p.slides.add();
    s.background.fill = C.white;
    title(s, "十条预注册路线把瓶颈定位到“特征表示”");
    addText(s, "每条路线先冻结变量与门槛，再训练、再由机器裁决；失败结果同样进入证据链。", 72, 152, 1120, 44, 23, C.muted, false, "left", "ablation-subtitle");

    const rows = [
      ["训练数据", "困难负样本 / 类别平衡 / 日常负样本", "收益收敛或恶化", C.orange],
      ["模型与融合", "960 分辨率 / 九模型委员会", "最好 F1 0.8905，未过线", C.blue],
      ["二阶段复核", "MobileNetV3 / Qwen2-VL", "消 32 FP，却误杀 36 TP", C.red],
      ["外部对照", "3 个社区 D-Fire 权重", "最好 F1 0.8820", C.green],
    ];
    rows.forEach(([k, method, result, color], i) => {
      const y = 222 + i * 84;
      rect(s, 72, y, 8, 58, color, null, `row-accent-${i}`);
      addText(s, k, 102, y, 178, 58, 24, C.ink, true, "left", `row-key-${i}`);
      addText(s, method, 292, y, 492, 58, 20, C.muted, false, "left", `row-method-${i}`);
      addText(s, result, 814, y, 394, 58, 21, color, true, "left", `row-result-${i}`);
      if (i < rows.length - 1) rect(s, 102, y + 70, 1106, 1, C.line, null, `row-line-${i}`);
    });
    rect(s, 72, 574, 1136, 70, C.dark, "rounded-xl", "ablation-conclusion");
    addText(s, "可辩护的创新不是“叠更多模型”，而是用可复现实验排除伪改进，定位真正瓶颈。", 104, 586, 1072, 46, 24, C.white, true, "center", "ablation-takeaway");
    footer(s, 5);
    notes(s,
      "我们没有在看到结果后反复调参，而是先冻结门槛，再完成十条路线。困难负样本、类别平衡和日常负样本没有稳定收益；九模型融合最高也只有零点八九零五；MobileNet 复核器纠正三十二个误报，却误杀三十六个真火；Qwen 资格实验也没有过线；三个社区模型全部弱于 N3。多组互相独立的失败证据共同把搜索空间收敛到一个结论：瓶颈是特征表示，而不是数据配比、阈值或模型数量。",
      ["local:docs/deliverables/校赛消融总表_20260830.md", "local:docs/coordination/reports/yolo/N6F九模型融合事实报告_20260830.md", "local:docs/coordination/reports/school_selection/N8基座VLM零样本否决器事实报告_20260830.md"]);
  }

  // 6 — data governance
  {
    const s = p.slides.add();
    s.background.fill = C.paper;
    title(s, "数据不是越多越好：先审计、再隔离、最后才允许训练");
    addText(s, "DFS 外部数据经过精确去重、近重复隔离和 1235 张逐图语义复核。", 72, 152, 1120, 44, 23, C.muted, false, "left", "data-subtitle");
    const stress = await existing(A.stress, A.stressFallback);
    await addImage(s, stress, 720, 218, 488, 322, "cover", "rounded-xl", "独立困难负样本联系表");

    const flow = [
      ["9,462", "原始图片"],
      ["8,939", "精确唯一"],
      ["1,235", "人工复核"],
      ["1,114", "批准使用"],
      ["328", "独立压力集"],
    ];
    flow.forEach(([v, lab], i) => {
      const y = 220 + i * 70;
      addText(s, v, 84, y, 132, 42, 30, i === 4 ? C.orange : C.ink, true, "right", `flow-value-${i}`);
      rect(s, 238, y + 10, 10, 10, i === 4 ? C.orange : C.blue, "rounded-full", "none", `flow-dot-${i}`);
      if (i < flow.length - 1) rect(s, 242, y + 24, 2, 54, C.line, null, `flow-line-${i}`);
      addText(s, lab, 270, y, 210, 42, 21, C.ink, false, "left", `flow-label-${i}`);
    });
    rect(s, 494, 226, 178, 230, "#EDE9E2", "rounded-xl", "data-audit");
    addText(s, "0", 520, 244, 126, 52, 40, C.green, true, "center", "data-zero");
    addText(s, "训练 / 压力集\nSHA 与近重复交叉", 512, 306, 142, 70, 18, C.ink, true, "center", "data-zero-caption");
    addText(s, "47 张官方近重复\n已从外部数据隔离", 512, 382, 142, 58, 17, C.muted, false, "center", "data-overlap");
    rect(s, 72, 574, 1136, 70, "#FFF1E9", "rounded-xl", "data-conclusion");
    addText(s, "H25 最终失败也有价值：它证明“加更多负样本”不能替代更好的表征。", 96, 586, 1088, 46, 23, C.red, true, "center", "data-takeaway");
    footer(s, 6);
    notes(s,
      "在外部数据上，我们先审计九千四百六十二张图片，精确去重后剩八千九百三十九张；从中筛出一千二百三十五张候选逐图复核，最终一千一百一十四张获准使用，并单独保留三百二十八张压力集。训练与压力集之间的哈希和近重复交叉都是零。虽然 H25 训练没有提升，但这次失败排除了‘只要继续加负样本就能解决误报’这一假设。",
      ["local:docs/coordination/reports/data/DFS负样本语义复核与训练白名单事实报告_20260829.md", "local:docs/coordination/reports/yolo/DFS困难负样本单seed五折事实报告_20260829.md", `local:${path.relative(ROOT, stress).replaceAll("\\", "/")}`]);
  }

  // 7 — deployment and close
  {
    const s = p.slides.add();
    s.background.fill = C.dark;
    title(s, "最终交付不是一个权重，而是一套能跑、能解释、能回溯的系统", true);
    await addImage(s, A.uiSingle, 72, 170, 548, 330, "cover", "rounded-xl", "单图检测与三seed证据");
    await addImage(s, A.uiB6, 660, 170, 548, 330, "cover", "rounded-xl", "B6视频逐帧标注与报警摘要", { left: 0.04, top: 0.03, right: 0.04, bottom: 0.58 });
    addText(s, "单图判定 + 官方 JSON", 92, 516, 508, 34, 22, C.white, true, "center", "deploy-left-label");
    addText(s, "视频逐帧 + 3/5 报警状态机", 680, 516, 508, 34, 22, C.white, true, "center", "deploy-right-label");

    const bottom = [
      ["12.54 ms", "单 seed TensorRT FP16 延迟"],
      ["72.87 img/s", "单 seed吞吐"],
      ["H.264", "浏览器可播放结果视频"],
    ];
    bottom.forEach(([v, lab], i) => {
      const x = 72 + i * 380;
      addText(s, v, x, 576, 180, 40, 28, i === 2 ? C.orange : C.green, true, "left", `deploy-value-${i}`);
      addText(s, lab, x + 182, 578, 190, 38, 16, "#B8C3CD", false, "left", `deploy-label-${i}`);
    });
    addText(s, "排名端冻结 N3；部署端用 B6 做时序稳定。下一阶段优先改变视觉表征，而不是继续堆配方。", 72, 634, 1136, 36, 21, C.white, true, "center", "close-takeaway");
    footer(s, 7, true);
    notes(s,
      "最终我们交付的不只是一个权重。单图页面同时给出三个 seed 的框、分数、投票和官方 JSON；视频端逐帧调用同一判定入口，用最近五帧至少三帧为正进入报警，连续五帧为负才解除，并固定导出 H.264。单 seed TensorRT FP16 的平均延迟是十二点五四毫秒，吞吐七十二点八七张每秒。我们的结论是：排名端继续冻结 N3，部署端由 B6 提供时序稳定；下一阶段优先改变视觉表征，而不是继续堆训练配方。谢谢各位老师。",
      ["local:docs/coordination/reports/school_selection/B6视频报警状态机实现与冒烟报告_20260827.md", "local:docs/coordination/reports/school_selection/B6视频结果不显示修复事实报告_20260827.md", "local:docs/coordination/reports/deployment/N0_TensorRT_FP16部署事实报告_20260823.md", "local:docs/coordination/reports/school_selection/evidence/ui_optimize_20260829/isa101_single_positive_fire.png", "local:docs/coordination/reports/school_selection/evidence/b6_fix_20260827/after_real.png"]);
  }

  for (const [i, slide] of p.slides.items.entries()) {
    const stem = `slide-${String(i + 1).padStart(2, "0")}`;
    const png = await p.export({ slide, format: "png", scale: 2 });
    await fs.writeFile(path.join(BUILD, `${stem}.png`), new Uint8Array(await png.arrayBuffer()));
    const layout = await slide.export({ format: "layout" });
    await fs.writeFile(path.join(BUILD, `${stem}.layout.json`), await layout.text());
  }
  const montage = await p.export({ format: "webp", montage: true, scale: 1 });
  await fs.writeFile(path.join(BUILD, "deck-montage.webp"), new Uint8Array(await montage.arrayBuffer()));
  const inspect = await p.inspect({ kind: "slide,textbox,shape,image,notes,layout", maxChars: 50000 });
  await fs.writeFile(path.join(BUILD, "deck-inspect.ndjson"), inspect.ndjson, "utf8");
  const pptx = await PresentationFile.exportPptx(p);
  await pptx.save(path.join(OUT, "校赛五分钟展示_独立重构版_20260901.pptx"));
}

makeDeck().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
