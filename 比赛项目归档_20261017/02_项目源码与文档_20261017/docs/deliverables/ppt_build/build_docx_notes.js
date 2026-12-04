// 逐页大白话讲解 Word 文档生成器（配套：校赛展示PPT_超详细素材版_20260830.pptx 23页）
// 每节 = PPT 一页截图 + 四块讲解：这页在讲什么 / 名词逐个拆 / 数字怎么读 / 被问到怎么答
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  ImageRun, PageBreak, Header, Footer, PageNumber, NumberFormat,
  AlignmentType, HeadingLevel, WidthType, BorderStyle, ShadingType,
  TableOfContents, SectionType, TableLayoutType, VerticalAlign, TabStopType,
} = require("docx");
const fs = require("fs");
const path = require("path");

const PB = __dirname; // ppt_build
const SLIDES = path.join(PB, "docx_slides");
const OUT = "C:/Users/34756/Desktop/人工智能挑战赛/docs/deliverables/校赛PPT逐页大白话讲解_20260915.docx";

// ---------- palette（封面走 ED-1 暖灰；正文标题用 PPT 品牌红，保持与演示文稿同族） ----------
const C = {
  text: "1F2937", muted: "6B7280", brand: "B4232A", brandDark: "8A1F24",
  tint: "FAEDEA", line: "E5E7EB", soft: "F7F8FA", grey: "D4D4D0",
};
const CP = { bg: "F7F5F2", titleColor: "2C2C2C", subtitleColor: "6B6B6B", metaColor: "9A9A9A", footerColor: "9A9A9A" };

const NB = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
const noBorders = { top: NB, bottom: NB, left: NB, right: NB };
const allNoBorders = { top: NB, bottom: NB, left: NB, right: NB, insideHorizontal: NB, insideVertical: NB };
const FONT = { ascii: "Calibri", eastAsia: "Microsoft YaHei" };

// ---------- helpers ----------
const body = (text, opts = {}) => new Paragraph({
  alignment: AlignmentType.JUSTIFIED,
  indent: { firstLine: 420 },
  spacing: { line: 312, after: opts.after ?? 80 },
  children: [new TextRun({ text, size: 21, color: C.text, font: FONT, bold: !!opts.bold })],
});
const bodyRuns = (runs, opts = {}) => new Paragraph({
  alignment: AlignmentType.JUSTIFIED,
  indent: { firstLine: 420 },
  spacing: { line: 312, after: opts.after ?? 80 },
  children: runs.map(r => new TextRun({ size: 21, color: C.text, font: FONT, ...r })),
});
const label = (text) => new Paragraph({
  keepNext: true,
  spacing: { before: 220, after: 90, line: 312 },
  border: { left: { style: BorderStyle.SINGLE, size: 18, color: C.brand, space: 8 } },
  indent: { left: 160 },
  children: [new TextRun({ text, size: 22, bold: true, color: C.brandDark, font: FONT })],
});
const h1 = (text, breakBefore) => new Paragraph({
  heading: HeadingLevel.HEADING_1,
  pageBreakBefore: !!breakBefore,
  spacing: { before: 60, after: 140, line: 312 },
  children: [new TextRun({ text, bold: true, size: 30, color: C.brand, font: FONT })],
});
const cell = (text, o = {}) => new TableCell({
  width: { size: o.w, type: WidthType.PERCENTAGE },
  margins: { top: 60, bottom: 60, left: 120, right: 120 },
  shading: o.fill ? { type: ShadingType.CLEAR, fill: o.fill } : undefined,
  children: [new Paragraph({
    spacing: { line: 312 },
    children: [new TextRun({ text, size: 20, bold: !!o.bold, color: o.color || C.text, font: FONT })],
  })],
});
const twoColTable = (headA, headB, rows, wA, wB) => new Table({
  width: { size: 100, type: WidthType.PERCENTAGE },
  borders: {
    top: { style: BorderStyle.SINGLE, size: 6, color: C.grey },
    bottom: { style: BorderStyle.SINGLE, size: 6, color: C.grey },
    left: NB, right: NB,
    insideHorizontal: { style: BorderStyle.SINGLE, size: 2, color: C.line },
    insideVertical: NB,
  },
  rows: [
    new TableRow({
      tableHeader: true, cantSplit: true,
      children: [cell(headA, { w: wA, bold: true, fill: C.tint, color: C.brandDark }), cell(headB, { w: wB, bold: true, fill: C.tint, color: C.brandDark })],
    }),
    ...rows.map((r, i) => new TableRow({
      cantSplit: true,
      children: [
        cell(r[0], { w: wA, bold: true, fill: i % 2 ? C.soft : undefined }),
        cell(r[1], { w: wB, fill: i % 2 ? C.soft : undefined }),
      ],
    })),
  ],
});
const termTable = (rows) => [label("名词逐个拆"), twoColTable("名词", "大白话解释", rows, 26, 74)];
const numTable = (rows) => [label("数字怎么读"), twoColTable("数字", "它是什么意思", rows, 22, 78)];
const qa = (text) => [label("被问到怎么答"), body(text, { after: 120 })];
const slideImage = (file, pageNo) => {
  const buf = fs.readFileSync(path.join(SLIDES, file));
  return [
    new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { before: 40, after: 40 },
      children: [new ImageRun({ data: buf, transformation: { width: 586, height: 330 }, type: "jpg" })],
    }),
    new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { after: 60 },
      children: [new TextRun({ text: `超详细素材版 第 ${pageNo} 页原样截图`, size: 17, color: C.muted, font: FONT })],
    }),
  ];
};

// ---------- 23 页讲解数据 ----------
const PAGES = [
  {
    no: 1, title: "封面：可见明火智能预警系统", img: "p01.jpg",
    summary: "这是整套汇报的名片页。左边三个大数字就是全场的成绩单：0.8891 是模型判图的成绩（后面几页会拆开讲它怎么来的），10 条是我们认真试过并留下裁决记录的改进路线数量，60 张是本素材库各图证页实际用到的冻结管线实拍样本。右边两张小图是系统真实运行的样子：上面是单张图的检测实况，下面是一面高置信明火框选墙。",
    terms: [
      ["集成分数", "三个模型各自打分后取平均得到的最终把握度，范围 0 到 1，越高越有把握。"],
      ["正例投票 3/3", "三个独立训练的模型都认为有火，像三位评委一致举手。"],
      ["冻结管线", "定死不再改动的整套流程（模型权重、及格线、判定规则），保证任何人任何时候重跑结果都一样。"],
    ],
    numbers: [
      ["0.8891", "模型在 1,100 张官方训练图上隔离模考的 F1 成绩（满分 1 分），全场最重要的一串数字。"],
      ["10 条", "十种改进方案全部按预先立好的规矩试完并留下裁决，没有烂尾。"],
      ["60 张", "本素材库各图证页实际用到的冻结管线实拍样本数（备选池共 103 张，全部真实推理所得）。"],
      ["0.6011", "右侧示例图三个模型打分的平均值，超过 0.0327 的及格线，所以判有火。"],
    ],
    qa: "队友只需先记住两件事：0.8891 是成绩，0.0327 是及格线；后面所有页面的数字都围绕这两个展开。",
  },
  {
    no: 2, title: "素材导览：五个图证专题 + 治理与消融全量", img: "p02.jpg",
    summary: "这页是整份素材库的地图：把 23 页按六个专题分组。别人问你哪页讲误报、哪页讲部署，照这张表指就行。设计上每一页的备注栏都写了独立的小讲稿，所以任何一页单独抽出来也能讲，不依赖前后文。",
    terms: [
      ["图证", "用真实图片当证据：不是示意图或动画，全部是模型真实跑出来的框和分数。"],
      ["专题分组", "图证A到E看模型能力（P5 至 P9），分布与阈值看治理（P10 至 P14），系统与消融看全貌（P15 至 P22）。"],
    ],
    numbers: [
      ["P5 至 P9", "五面图证墙的页码索引：高置信、低分真火、seed分歧、高分误报、中低分误报。"],
      ["P10 至 P14", "误报分布、权衡曲线、全量扫描、0.10 档、0.55 档：阈值治理一条线。"],
      ["P15 至 P21", "冻结基准、系统方案、主结果、两页消融、两页部署界面。"],
    ],
    qa: "被问素材版怎么用：每页的备注栏都写好了独立小讲稿，挑喜欢的整页搬进正式版即可，不用改文案。",
  },
  {
    no: 3, title: "任务与挑战：极度不平衡下的 0/1 明火判定", img: "p03.jpg",
    summary: "比赛题目一句话：给一张图，回答有没有可见明火，有输出 1、没有输出 0。听起来简单，难在三点。第一，1,100 张训练图里没火的只占 21.5%，模型只要无脑全喊有火就能白拿 0.880 的分，所以我们的成绩必须和这条躺平线比才有意义。第二，生活里太多东西长得像火：台灯、夕阳、反光、纯烟雾。第三，官方用 F1 计分，而 F1 的算法天然造成多抓 1 个真火大约等于冤枉 2 张好图的交换率，一切改进都要用这把尺子量。",
    terms: [
      ["图像级 0/1 判定", "整张图只输出一个答案（有火/没火），不是把每处火都框出来单独汇报。"],
      ["F1", "精确率和召回率的合体分数：精确率看报出来的火有多少是真的，召回率看真火有多少被抓住了。官方用它排名，同分时比召回率。"],
      ["类别不平衡", "正负样本数量差很多：864 张有火对 236 张没火。"],
      ["全判正基线", "无脑策略：所有图都喊有火。它的 F1 是 0.8798，叫躺平分。任何方案必须先跑赢它，否则等于白干。"],
      ["交换率 1TP 约 2FP", "在官方 F1 的算法下，多抓 1 张真火加的分和冤枉 2 张没火的图扣的分差不多；所以消掉 2 个误报才抵得上救回 1 个真火。"],
    ],
    numbers: [
      ["1,100 / 1,198", "官方训练池和官方测试集的张数。测试集从未发布，我们全程没碰。"],
      ["21.5%（236/1100）", "训练池里没火的图占比，全判正躺平分因此这么高。"],
      ["0.880", "全判正的躺平 F1，保留到四位是 0.8798。"],
    ],
    qa: "记住一个反直觉点：这场比赛的起点不是 0 分而是 0.880 分，因为全喊有火就有 0.880。我们的价值体现在比 0.880 多出来的部分。",
  },
  {
    no: 4, title: "数据集总览：1,100 张官方训练池", img: "p04.jpg",
    summary: "介绍我们用的课本：官方 1,100 张训练图。上排是各来源族里最有把握的真火例子，下排是四类最典型的长得像火但不是火的干扰（灯光反射、强光眩光、夕阳逆光、烟雾阴霾），全部经人工终审确认无火。右侧是数据治理四步：登记指纹、人工逐图终审、排除近似重复、外部数据隔离。",
    terms: [
      ["来源族", "同一批拍摄或同一来源的图算一家人（比如同一段视频抽出的很多帧）。分模考考场时一家人必须同场，防止考试考到课本里的双胞胎照片。"],
      ["人工终审", "1,235 张疑似困难的图，人眼一张一张确认真实标签：1,030 张确认无火、84 张纯烟（有烟无明火）、84 张确认有火、27 张看不准、10 张硬隔离。"],
      ["pHash 近重复", "给每张图算一个指纹；两张图指纹几乎一样就视为近似重复。训练和评估两边不允许出现双胞胎，否则成绩虚高。"],
      ["DFS 1,114", "外部公开数据集里的困难负样本，独立审核后只用于消融实验和压力测试，最终提交的模型没有用它训练。"],
      ["测试集零接触", "官方测试集 1,198 张从未发布，我们从没见过。所有成绩都是隔离模考口径（OOF），不是偷看题的分数。"],
    ],
    numbers: [
      ["864 / 236", "训练池里有火/没火的张数，来自权威逐图成绩单。"],
      ["5 个来源族", "训练池按来源分成五家人，是后面五折隔离分折的单位。"],
      ["1,235", "逐图人工终审的张数（含三轮语义复核）。"],
      ["47 对", "被排除的近似重复图片对数。"],
      ["1,114", "DFS 外部困难负样本张数（仅消融用）。"],
    ],
    qa: "被问你们自己造数据了吗：没有。1,100 张全部来自官方训练池；我们做的只是清洗与审核（SHA 登记、人工终审、近重复排除），外部数据只进消融、不进最终模型。",
  },
  {
    no: 5, title: "图证A：高置信明火框选墙（9 张）", img: "p05.jpg",
    summary: "九张模型最有把握的真火图，分数全部在 0.72 以上。绿、蓝、黄三种框是三个独立训练的学生各自画的框：它们互相不知道对方的存在，却把框画在了同一处。这一页回答的是框得准不准，是三 seed 集成最直观的证据。",
    terms: [
      ["seed（随机种子）", "训练 AI 像洗牌发牌，seed 决定洗牌方式。21、22、23 是我们选的三个 seed，相当于三个教材相同但刷题路径不同的学生。"],
      ["框（bbox）", "模型圈出火在哪的矩形框，框上的数字是该模型对框内是火的把握度。"],
      ["高置信", "把握度高（0.72 以上）。这一档是模型的舒适区，误报几乎为零。"],
      ["分层确定性抽样", "选样本不靠随机抽，而是按分数段和来源族定死规则抽，保证每次抽出的都是同一批，结果可复现、可审计。"],
      ["两套分数口径", "格下分数与票数是 OOF 协议口径（排名权威、可复算）；截图里的框和框上小字来自冻结管线重推理实跑。最终权重训练时见过这批图，两套数逐图略有差异，一律以 OOF 为准。"],
    ],
    numbers: [
      ["0.72 至 0.89", "这九张图的 OOF 集成分数范围（入选线 0.72）：全项目的舒适区。"],
      ["3/3", "多数图三个 seed 全部过线，一致认为有火。"],
    ],
    qa: "一句话：三种颜色的框互不通气却画在同一处，这就是三个模型投票能比一个模型稳的看图证据。",
  },
  {
    no: 6, title: "图证B：低分真火墙，召回从哪来（9 张）", img: "p06.jpg",
    summary: "九张分数很低但确实有火的图：远处的火、小火苗、暗光里的火、被遮挡的火。它们分数低（0.08 至 0.45）是因为火太小太远，不等于没有火。这页解释了召回率 0.947 从哪来：大量真火是靠低分也有票捞回来的。",
    terms: [
      ["召回率 Recall", "真火里有多少被报出来。0.947 的意思是每 100 起真火抓住约 95 起。"],
      ["低分不等于没火", "分数衡量模型的把握程度，不等于对错。远处的小火把握低，但它确实是火。"],
      ["票数 2–3/3", "三个学生里有几个认为过了及格线。即使有一个犹豫，多数票仍把真火捞回来。"],
    ],
    numbers: [
      ["0.08 至 0.45", "这些真火的集成分数区间：分数虽低但都超过 0.0327 的及格线，所以判有火。"],
      ["0.947", "官方口径的召回率，这排低分真火贡献了相当部分。"],
    ],
    qa: "这页要和 0.55 阈值那页连起来看：抬及格线时第一个被牺牲的就是这一排真火，这是后面对照的关键伏笔。",
  },
  {
    no: 7, title: "图证C：多 seed 分歧与软投票（4 张）", img: "p07.jpg",
    summary: "挑出四张三个学生意见分歧最大的图：有的学生打 0.6、有的打 0.2。但把三个分数平均之后，方向仍然判对。这页回答为什么用三个模型平均而不是训练一个更强的：因为平均本身就是抗过拟合的保守设计，不偏心任何一个学生。",
    terms: [
      ["软投票/等权平均", "集成分数等于三个 seed 分数的算术平均，各占三分之一，不偏爱谁。"],
      ["分歧度", "三个分数之间的最大差距。差距大说明模型们犹豫，框重合越多说明越有把握。"],
      ["过拟合", "把课本背得滚瓜烂熟、换张新题就懵的现象。靠平均、靠隔离模考、靠不搜权重来防。"],
      ["不做权重搜索（协议写死）", "预注册协议里 weight_search 为 false：不许偷偷调三个模型的偏向来刷分，防止挑参数。"],
    ],
    numbers: [
      ["0.40 上下", "这四张图上三个 seed 的最大分差（0.2–0.4 分差段里最大的一批），是模型间意见分歧最直观的展示。"],
      ["方向一致", "分差虽大，平均后都超过及格线，判定全部正确。"],
    ],
    qa: "如果评委问为什么不搜权重：等权平均本身就是抗过拟合的设计，协议预注册时写死了，这是保守但站得住的选择。",
  },
  {
    no: 8, title: "图证D：误报放大镜，高分档（8 张）", img: "p08.jpg",
    summary: "八张模型非常确信、官方却说没火的图：厨房蒸汽、强反光、红橙色物体、暗光大面积亮斑。注意票数大多是 3/3，三个学生一起看走眼。这说明这是模型把暖色高亮当成火的系统性认知问题，不是偶然手滑；其中 ≥0.55 的高分段连 0.55 的及格线都压不住，这样的硬骨头全项目一共只有 14 个（占 9%），0.30–0.55 段抬阈值可治。",
    terms: [
      ["误报（FP）", "官方标签没火、模型却报了火的图，全项目共 158 个。"],
      ["表征/捷径学习", "模型学到的火的特征接近于暖色加高亮区域。像学生总结出红颜色的题都选C，能蒙对一部分，但一定会遇到反例。"],
      ["系统性错误", "多个模型在同样的图上一起错。说明不是随机噪声，而是认知方式的问题：只能靠更难的数据和更强的模型改，调阈值没用。"],
    ],
    numbers: [
      ["0.30 至 0.88", "这批 ≥0.30 误报样例的 OOF 分数区间，其中最高分的几张连 0.55 档都压不住。"],
      ["14 个（占 9%）", "≥0.55 高分档误报在全部 158 个误报里的数量和占比（≥0.30 的共 35 个）：少而硬。"],
    ],
    qa: "被问这种误报怎么办：≥0.55 的高分段调阈值压不住（0.55 都在它之上），只能靠更难的数据和更强的语义模型；0.30–0.55 段抬线可治。10 条改进路线已按预注册试完并留有裁决记录。",
  },
  {
    no: 9, title: "图证E：误报放大镜，中低分档（8 张）", img: "p09.jpg",
    summary: "八张分数更低、更生活化的误报：烛光色餐桌、烟雾工位、路灯光斑、香烟、阴影。按分数分两档上色：中分档（0.10 到 0.30）抬阈值能压但会连带误伤低分真火；低分档（0.10 以下）抬到 0.10 就能白捡消除。这页和上一页合起来给出治理路线图：中低分靠阈值，高分靠换表征。",
    terms: [
      ["中分档/低分档", "按误报分数分的段位。段位不同，治理手段不同：低分档抬线就消，中分档抬线要付代价，高分档抬线也没用。"],
      ["阈值可治 vs 阈值无解", "分数低的误报抬及格线就能排除；分数高的误报无论抬多高都在线上，阈值对它无能为力。"],
      ["长尾分布", "大部分误报挤在低分区、越往高分越少（57、87、14），治理优先级自然从低分往高分排。"],
    ],
    numbers: [
      ["0.10 至 0.55 / 低于 0.10", "官方中分档与低分档的界线：黄边与灰边的区别（本页 8 张取 0.10–0.30 段）。"],
      ["158 = 14 + 87 + 57", "误报总数等于高分、中分、低分三档之和，下一页展开。"],
    ],
    qa: "被问误报能不能全消：能消大头。57 个低于 0.10 抬线即消、87 个中分档抬线可压但有代价；剩下 14 个高分档阈值无解，属于模型认知问题。",
  },
  {
    no: 10, title: "158 个误报的分布：治理必须先看分布", img: "p10.jpg",
    summary: "把 158 个误报按分数画成柱状图：低分档 57 个、中分档 87 个、高分档 14 个。结论一目了然：及格线抬到 0.10 能白捡 57 个（占 36%）误报且代价最小；抬到 0.55 累计消掉 91%，但真火大量陪葬；剩下 14 个高分误报是硬骨头，只能靠改进模型本身。",
    terms: [
      ["治理", "系统性减少误报的工作。核心方法论是先看分布再动手：不问误报有多少，先问误报都住在哪个分数段。"],
      ["剂量响应", "像调药剂量一样调阈值，观察药效（误报和召回的变化）再决定处方。"],
    ],
    numbers: [
      ["57（36%）", "抬到 0.10 档能消除的误报数，占全体的 36%，召回几乎无损。"],
      ["91%", "抬到 0.55 档累计消除的误报比例（144 个），但召回只剩 0.309。"],
      ["158 变 101", "0.10 档下全量误报从 158 降到 101。"],
      ["0.947 变 0.819", "0.10 档对应的官方召回率变化：这是白捡治理的少量代价。"],
    ],
    qa: "被问为什么先看分布：因为不同分数段的误报对应不同治理手段。低分用阈值、高分换表征，治理路线图就是从这张分布图推出来的。",
  },
  {
    no: 11, title: "阈值权衡曲线：误报与召回的两难", img: "p11.jpg",
    summary: "这页讲部署端的两难：橙线是日常场景的报警率（越低越好），红线是官方召回率（越高越好），阈值一抬两条线一起降，误报少了真火也少报了。给这条曲线提供每个点数据的是 723 帧日常标定集。结论两句话：部署端可以按场景选档位；排名口径永远冻结不动。",
    terms: [
      ["723 帧标定集", "专门体检日常误报体验的录像帧：422 帧灯光干扰加 300 帧无烟日常加 1 帧用户实拍，人工预筛确认全部无明火，且与训练数据零重叠。"],
      ["报警率", "723 帧里被判有火的比例。没人放火却一直报警，就是误报体验差。"],
      ["噪声地板 P99 = 0.65", "把 723 帧的分数从低到高排，第 99% 位置的值是 0.65：意思是 99% 的日常画面分数都低于 0.65，0.10 到 0.65 之间挤着一大段日常噪声。这就是阈值只能治中分段、治不了高分表征问题的数字依据。"],
      ["页面级阈值覆写", "B6 网页上可以调阈值，但只写进独立运行时副本，冻结的排名配置一个字都不动：演示随便调，成绩不作废。"],
      ["两口径分离", "排名口径 0.0327 对 F1 负责；部署口径按场景选 0.10、0.20、0.55。两本账分开记，谁也不污染谁。"],
    ],
    numbers: [
      ["49.9% 变 25.9%", "阈值从 0.0327 抬到 0.20 时，日常场景报警率的变化。"],
      ["94.7% 变 67.6%", "同区间官方召回率的变化：这就是两难的形状。"],
      ["422 + 300 + 1", "标定集的三类构成：灯光干扰、无烟日常、用户实拍。"],
    ],
    qa: "被问为什么不把阈值定高些让误报少点：因为抬阈值真火也少报（两条线一起降），官方排名会掉分；我们把排名口径冻结、部署端按场景选档，两本账分开。",
  },
  {
    no: 12, title: "阈值全量扫描：F1 与 Recall 如何随阈值变化", img: "p12.jpg",
    summary: "把及格线从 0 到 1 挨个试一遍，画出 F1 和 Recall 两条曲线：橙线 F1 在 0.0327 处达到最高 0.8891（黑点即冻结工作点），红线 Recall 从 1.00 单调下降。这页是阈值不是拍脑袋定的图形证明：及格线就是扫描出来的峰值。",
    terms: [
      ["全阈值扫描", "把 0 到 1 的每个及格线都试一遍，记录每档的 F1 和 Recall，得到这张成绩地形图。"],
      ["平局链", "多条及格线的 F1 并列最高时，依次比三样：召回率高的优先、平台更宽的优先、更贴近历史阈值的优先。最后取获胜平台的中间点，就是 0.03267567345。"],
      ["宽平台", "F1 在 0.0327 附近一大段都差不多高。选平台中点而不是某个边缘值，避免刚好卡在悬崖边上。"],
      ["图像级 F1", "官方的计分口径：按整张图 0/1 算，而不是按框算。"],
    ],
    numbers: [
      ["0.8891 @ 0.0327", "F1 峰值和对应的及格线：全场成绩的来源。"],
      ["0.10 档 0.846 / 0.55 档 0.466", "两个常用备选档的 F1：阈值越抬分越低。"],
      ["1.00 变 0.31", "Recall 从全报到 0.55 档的完整下降：抬阈值代价的完整曲线。"],
    ],
    qa: "被问阈值为什么是 0.0327 这个怪数字：它是全量扫描的峰值平台中点，由平局链规则自动选出、预注册在先，不是手调的吉利数。",
  },
  {
    no: 13, title: "图证F：阈值 0.10 档，同一批 16 张（代价最小的一档）", img: "p13.jpg",
    summary: "和冻结口径完全相同的 16 张分层样本，把及格线抬到 0.10：两张低分误报（绿边）被压掉，十张真火全部安然无恙（本批最低 0.381，远高于 0.10）。官方全量口径：误报 158 降 36% 变 101，召回 0.947 降到 0.819。这是白捡的治理：不改模型，只动旋钮。",
    terms: [
      ["白捡治理", "不重新训练、不花算力，只调及格线就白拿的误报下降。"],
      ["低分档误报", "分数低于 0.10 的误报，及格线一抬就消失，且不会碰到任何真火（本批真火最低 0.381）。"],
    ],
    numbers: [
      ["6 变 4", "这 16 张样本里的误报从 6 张降到 4 张。"],
      ["10 变 10", "真火检出数不变：0.10 档对本批真火零伤害。"],
      ["0.381", "本批真火的最低集成分数，明显高于 0.10，所以安全。"],
      ["158 变 101 / 0.947 变 0.819", "官方全量口径下 0.10 档的收益和代价。"],
    ],
    qa: "被问为什么不把排名阈值直接用 0.10：0.10 档 F1 只有 0.846，低于峰值 0.889；排名用分数最高的口径，部署才按场景选档——两本账分开记。",
  },
  {
    no: 14, title: "图证G：阈值 0.55 档，误报 6 变 2、真火 10 变 7", img: "p14.jpg",
    summary: "同一批 16 张抬到 0.55：误报从 6 降到 2，但三张 0.38 到 0.40 的低分真火被连带压掉（琥珀色边框特意标出）。图证B说过召回来自低分真火，这一页就是代价的实物证据。官方口径召回只剩 0.309。结论：0.55 只属于演示和低误报场景，排名永远用 0.0327。",
    terms: [
      ["连带伤害", "抬阈值时，低分真火和低分误报住在同一个分数段，会被一起压掉。这是阈值治理的本质代价。"],
      ["琥珀边框", "我们特意给被压掉的真火标橙色边框：不遮丑，把代价明明白白摆在图上。"],
    ],
    numbers: [
      ["6 变 2", "这 16 张样本的误报数量：低分中分档全灭，只剩 2 张高分档。"],
      ["10 变 7", "真火检出从 10 张降到 7 张：三张低分真火陪葬。"],
      ["0.309 / 0.466 / 14", "0.55 档官方全量口径的召回、F1 和剩余误报数（由权威成绩单复算）。"],
    ],
    qa: "一句话：0.55 的世界里演示很干净，但十起火要漏掉七起——所以它只给演示用，排名永远 0.0327。",
  },
  {
    no: 15, title: "图证H：冻结口径 0.0327 的同一批 16 张（基准）", img: "p15.jpg",
    summary: "对照系列的基准页：排名口径 0.0327 之下，同一批 16 张 = 十张真火全部检出（红边）加六张负类全部误报（橙边）。图证F和图证G里所有的压掉都以这一页为对照。个别烟雾样本的标签有争议我们也如实标注，这正是 1,235 张人工终审存在的原因。",
    terms: [
      ["冻结口径/基准", "所有对比的出发点：0.0327 及格线加冻结权重，任何人任何时候重跑结果一致。"],
      ["标签存疑", "个别烟雾图到底算不算火存在语义争议。我们如实承认并已做人工终审，不假装标签完美。"],
      ["可复跑", "冻结权重加统一推理脚本，现场单张图约 4 秒：演示可以当场复现。"],
    ],
    numbers: [
      ["10/10 与 6/6", "正类全部检出、负类全部误报：基准口径下的全貌。"],
      ["0.10 至 0.88", "这六张误报的 OOF 分数跨度，是全项目 158 个误报的分层缩影。"],
      ["4 s/图", "现场单图推理耗时，演示可复现的底气。"],
    ],
    qa: "被问为什么主动展示误报：把错处摆在明面上正是这套系统的态度——误报定义、标签争议、分数跨度全部可查，比只报喜更有说服力。",
  },
  {
    no: 16, title: "系统方案：三 seed 等权集成 + 冻结阈值", img: "p16.jpg",
    summary: "全系统的流水线：输入图像，三个 YOLO11n 模型（seed 21、22、23）各自找火框，每张图取火框最大置信度当这张图的分数，三个分数等权平均，最后和冻结阈值 0.0327 比较，报有火或无火。下方横幅讲阈值从哪来：按来源族分五折的隔离 OOF，池化后全阈值扫描取最大 F1，平局时按平局链打破，最后取平台中点冻结。",
    terms: [
      ["YOLO11n", "一种目标检测模型。YOLO 的意思是整张图只看一遍就报出哪里有什么；n（nano）是最小号，最轻最快。我们训练了三个不同 seed 的 YOLO11n。"],
      ["图像分数 = 最大框置信度", "一张图可能框出多个火，取最有把握那个框的分数作为整张图的分数；一个框都没有就是 0 分。"],
      ["等权平均", "三个分数各占三分之一平均。不搜权重是防过拟合的保守选择，预注册协议写死。"],
      ["五折（5-fold）", "把 1,100 张训练图按来源族分成 5 份，轮流 4 份当课本、1 份当考卷，共考 5 轮。"],
      ["OOF（折外预测）", "每张图当考卷那一轮拿到的分数。考它的是没学过它这一族的模型，所以这个分数诚实可靠，相当于全班隔离模考成绩单。"],
      ["按来源族分折", "分考场时同一家的图必须同场：要么都进课本、要么都进考卷。防止考卷出现课本里双胞胎照片造成的虚高。"],
      ["paired bootstrap", "统计方法：有放回地重抽 1,100 张成绩单 2,000 次，看 F1 的波动范围，报告置信区间，证明分数不是运气。"],
      ["0 次权重搜索", "集成权重一次都没搜过，写死等权：宁可保守也不给挑参数留门。"],
    ],
    numbers: [
      ["5 折", "按来源族隔离的五折，不是随机五折。"],
      ["1,100", "每张图恰好当过一次考卷：OOF 每图一分的完整成绩单。"],
      ["2,000 次", "paired bootstrap 重抽次数，用来算置信区间。"],
      ["0.0326757", "冻结阈值的完整精度写法，PPT 上简写为 0.0327。注意不能随手四舍五入成 0.033：边界上有一张 0.032697 的图，差一点点整个 F1 就掉下去。"],
    ],
    qa: "被问为什么不用一个更大的模型：单模型有随机性、把握度不稳；三个 seed 平均像三位评委一起打分，抗过拟合，且协议写死不搜权重，保守但站得住。",
  },
  {
    no: 17, title: "主结果：0.8891，且每一个数字可复算", img: "p17.jpg",
    summary: "成绩单页：F1 0.8891（冻结阈值 0.0327）。诚实解读：比躺平线 0.8798 只高 0.0093，这点增量全部来自正确压下的 78 张没火的图（TN）。中间的混淆矩阵四格：818 张真火正确报警、158 张误报、46 张漏报、78 张正确排除。召回 0.947、精确率 0.838。社区最好的模型 0.8820 也没超过我们。右侧的 0.8941 是给候选方案设的晋级门槛，十条路线没有一个越过它，所以冠军仍然是 N3。",
    terms: [
      ["TP/FP/FN/TN（混淆矩阵四格）", "TP 有火报火（818）；FP 没火报火，即误报（158）；FN 有火没报，即漏报（46）；TN 没火没报，即正确排除（78）。四格相加等于 1,100。"],
      ["Recall 0.947", "818 除以 818 加 46：每 100 起真火抓住 94.7 起。"],
      ["Precision 0.838", "818 除以 818 加 158：报警里 83.8% 真有火。"],
      ["全判正基线 0.8798", "全喊有火的躺平分。我们比它高的部分才是真本事。"],
      ["晋级门槛 0.8941", "给其他改进路线立的预注册门槛（F1 不低于 0.8941 且召回不低于 0.940）。它是及格线不是成绩，千万别和 0.8891 混。"],
      ["N3", "最终冻结方案的编号：三个 seed 的 YOLO11n 等权集成。"],
      ["OOF 是保守估计", "官方测试集没发布，我们没有官方考试成绩；OOF 模考分是能报告的最诚实数字，所以主动说明。"],
    ],
    numbers: [
      ["0.8891", "N3 冻结方案的 OOF F1：全场成绩。"],
      ["+0.0093", "比躺平线高出的增量，全部来自 78 张正确排除的负样本。"],
      ["818 / 158 / 46 / 78", "混淆矩阵四格：报对、误报、漏报、排除。"],
      ["0.947 / 0.838", "召回率与精确率：一个管不漏、一个管不冤。"],
      ["0.8820", "开源社区最好模型的成绩：低于我们的 0.8891。"],
      ["0.8941 与 0.940", "晋级门槛的两个条件：F1 和召回都要达标。"],
    ],
    qa: "最容易被追问的是增量只有 0.0093。答法：这个任务躺平就有 0.8798，压负样本极其困难；我们全部增量来自 78 张正确排除，且每一个数字都能从权威成绩单复算。",
  },
  {
    no: 18, title: "严格消融（一）：训练侧五条路线，全部闭环", img: "p18.jpg",
    summary: "五条训练侧改进路线，全部按预注册门槛裁决：难负样本过采样最高 +0.0066 仍不过门槛；高分辨率 960 没过单 seed 门槛；外部困难负样本注入反而 -0.0020 且阈值塌缩到 0；1:1 类别平衡只 +0.0013 且部署召回掉到 0.579；九模型融合 0.8905 差门槛 0.0037。合并读法是剂量响应：过采样加一点、外部注入变负、1:1 平衡回正——类别配比这根杠杆已经摇到底了。",
    terms: [
      ["消融实验", "想证明某个零件有用，就把它去掉、换掉或加倍，看分数怎么动。像逐个拆发动机零件做测试。"],
      ["难负样本过采样", "把特别容易误报的负样本（烟雾、灯光、过曝）多复印几份塞进课本，让模型多练。"],
      ["高分辨率 960", "把训练和推理的图从 640 像素加大到 960 像素：细节更清楚，但没过门槛。"],
      ["DFS.H25", "掺入 1,114 张外部人工审核的困难负样本（配比不超过 25%）：校准阈值塌缩到 0，F1 反而降 0.0020。"],
      ["1:1 平衡", "把有火/没火数量强制调成 1:1 再训练：部署口径召回只剩 0.579，报警漏一半。"],
      ["九模型融合（N6.F）", "9 个成员等权投票得 0.8905，离门槛 0.0037；十模型 0.8920 也不过。规模红利到头了。"],
      ["STOP 与 KEEP_N3", "预注册的裁决标签：STOP 表示路线关闭，KEEP_N3 表示保留原方案。"],
      ["闭环", "每条路线都走到有机器裁决记录的终点，没有烂尾，也没有只报好不报坏。"],
    ],
    numbers: [
      ["+0.0066", "难负样本过采样拿到的最高增量：仍低于门槛 0.8941。"],
      ["-0.0020 与塌缩到 0", "外部数据注入反而降分，校准出的阈值缩到 0：路线判死。"],
      ["0.579", "1:1 平衡后的部署口径召回：一半真火漏报，不可接受。"],
      ["0.8905 与 0.8920", "九模型与十模型融合的成绩：都差门槛一点点。"],
      ["0.0037", "九模型融合离门槛的差距：就差这最后一步，但差就是差。"],
    ],
    qa: "被问试了这么多全失败是不是浪费：不浪费。每条路线都按预注册门槛裁决，剂量响应证明类别配比这根杠杆已到头——失败实验就是下一步方向的证据。",
  },
  {
    no: 19, title: "严格消融（二）：复核器与外部对照", img: "p19.jpg",
    summary: "四条复核器与对照路线。B5 轻量复核器做二审：消掉 32 个误报但误杀 36 个真火，净亏本；Qwen LoRA 微调有真实学习（找回 10 张）但没过 0.80 资格线；N8 大模型零样本否决器在冻结提示词下输出全部退化成沉默，诊断对照证明它看得见火，问题出在输出格式契约；开源社区模型三个全都弱于我们，最好 0.8820，且 79% 的误报和我们是同一批图。合并读法：训练型复核器误杀、零样本基座沉默，两种互补的失败把 VLM 否决路线以全量事实关闭。",
    terms: [
      ["复核器（二审）", "在主模型后面再挂一个审核员模型，专门复审主模型报出的火是真是假。"],
      ["MobileNetV3-Small", "又一个小号模型，B5 里当二审员看火框小图：消 32 个误报、误杀 36 个真火，交换比 1:1.1，远低于 1:2 的及格线，注定亏损。"],
      ["Qwen LoRA", "对视觉语言大模型 Qwen2-VL 做轻量微调（LoRA 是只调一小部分参数的技术）。学到了真东西但 F1 只有 0.735，没过 0.80 资格线。"],
      ["资格线", "给复核器定的入场门槛：先证明有资格，再谈上岗。按冻结资格线停止，不放宽。"],
      ["N8 零样本", "不训练，直接用大模型加固定提示词答题。2,318 次生成全部输出没火、置信 0、无证据：完全沉默。"],
      ["输出契约塌缩", "诊断对照实验证明模型看得见火，但它把自己锁死在固定的 JSON 输出格式里，永远输出同一种安全答案。像答题卡坏了的学生：不是不认识题，是写不出来。"],
      ["D-Fire 与社区模型", "D-Fire 是公开火灾数据集；社区模型即基于它训练的公开权重，作为对照组。"],
      ["79% 重合", "社区最好模型的误报有 79% 和我们的误报是同一批图：大家都在同样的地方跌倒，说明误报源本身困难。"],
    ],
    numbers: [
      ["32 对 36", "B5 复核器消掉的误报数与误杀的真火数：净亏 4 个。"],
      ["1:1.1", "B5 的交换比：消 1 个误报要杀 1.1 个真火，远差于 1:2 及格线。"],
      ["0.735 对 0.80", "Qwen LoRA 的 F1 与资格线：差 0.065，按预注册停止。"],
      ["2,318", "N8 零样本生成的总次数：全部退化为同一种沉默输出。"],
      ["0.8820 与 79%", "社区最好成绩与其误报和我们重合的比例：对照双双落败。"],
    ],
    qa: "被问 VLM 那条路还有救吗：当前形态没有。B5 误杀、N8 沉默是两种互补的失败；基于全量事实关掉它，不是拍脑袋。",
  },
  {
    no: 20, title: "部署系统：视频分级预警 + 实时摄像头", img: "p20.jpg",
    summary: "部署系统 B6：单图检测（官方 JSON 导出）、视频分析、实时摄像头三合一网页。视频报警不是一帧定音，而是状态机：最近 5 帧里至少 3 帧判有火才报警，连续 5 帧无火才解除，单帧噪声不会触发。723 帧标定集量化了日常报警体验（现行阈值下 49.9%），全程可审计导出。",
    terms: [
      ["B6", "部署演示系统的版本代号。官方排名只看静态图片，B6 不参与排名；排名口径冻结在 0.0327。"],
      ["状态机（5 帧里 3 正）", "报警的冷静规则：像门卫连续观察一段时间、确认多数时刻有情况才拉警报，避免一帧误报乱叫。"],
      ["审计三件套", "逐帧 CSV/JSONL 判定记录、摘要 JSON、H.264 标注视频：评委问哪一帧都能回放定位。"],
    ],
    numbers: [
      ["5 帧至少 3 帧", "触发 ALARM 的条件；连续 5 帧无火才解除。"],
      ["49.9%", "现行冻结阈值下 723 帧日常画面的报警率：部署端治理的动机。"],
      ["P99 = 0.65", "日常分数的噪声天花板（详见 P11 名词块）。"],
    ],
    qa: "被问现场演示会不会乱报警：视频有 5 帧里 3 帧正例的状态机兜底，单帧噪声不触发；日常报警率 49.9% 我们如实展示，这正是阈值治理的动机。",
  },
  {
    no: 21, title: "部署系统界面细节：阈值旋钮与审计输出", img: "p21.jpg",
    summary: "界面细节页，最值得讲的一句话：三个阈值各就各位。排名口径 0.0327 冻结动不得；页面演示阈值用户可调，写进独立运行时文件；治理研究档 0.10 和 0.55 专门做实验。三者互不覆盖，现场调演示阈值不会弄脏成绩。",
    terms: [
      ["独立运行时文件", "网页上调的阈值只存临时副本，不改冻结的正式配置。相当于把试驾模式和出厂设置分开。"],
      ["审计三件套", "逐帧记录、摘要 JSON、标注视频（同 P20 名词块）。"],
      ["治理研究档", "0.10 与 0.55 两个专门做阈值治理实验的档位，与排名、演示互不干扰。"],
    ],
    numbers: [
      ["0.0327", "排名口径：冻结，永不因演示改动。"],
      ["0.10 / 0.55", "治理研究档：一个代价最小、一个演示档，均由权威成绩单复算。"],
    ],
    qa: "被问现场调了阈值成绩还算数吗：算。页面阈值只写独立运行时副本，冻结配置一字不动；排名口径 0.0327 谁也改不了。",
  },
  {
    no: 22, title: "方法论：让每个数字可审计", img: "p22.jpg",
    summary: "四条方法论：一，预注册协议加机器裁决，门槛先冻结、跑完由评估代码自动出裁决，杜绝考完再找理由；二，来源隔离 OOF，按来源族分折防泄漏；三，1,235 张疑似困难样本逐图人工终审；四，全链 SHA-256 冻结，权重、配置、逐图分数、阈值全部登记指纹。右侧是诚信边界：不用 OpenFire、不碰 blind/lockbox、压力集 328 张零接触、官方测试集发布后不看图调参。最后一句：失败实验即证据，十条闭环路线本身就是最硬的答辩素材。",
    terms: [
      ["预注册协议", "先立字据再考试：门槛、规则、平局怎么破，全部在实验前写死。"],
      ["机器裁决", "跑完由评估代码自动输出过或不过的 JSON，人为无法干预结果。"],
      ["SHA-256 冻结", "给每个文件算指纹并登记。内容改一个字节指纹就完全不同，用来证明谁也没动过权重、配置和成绩单。"],
      ["OpenFire / blind / lockbox", "其他公开火灾数据集与官方保留的隐藏评测集：按诚信承诺完全不碰，不训练也不偷看。"],
      ["压力集 328", "我们自建的 328 张困难图，只在最终做一次性评估，从不参与训练和调参。"],
      ["事实报告三分法", "所有结论文档强制区分事实、推断、未验证三档，不把猜测写成事实。"],
    ],
    numbers: [
      ["1,235（1,030/84/84/27/10）", "人工终审张数及其结论分布：确认无火、纯烟、确认有火、不确定、硬隔离。"],
      ["328", "压力集张数：全程零接触，一次性评估用。"],
      ["10 条", "闭环路线数：每条都有预注册门槛与机器裁决。"],
    ],
    qa: "被问怎么证明没偷看测试集：测试集从未发布，无从偷看；全部行为留有 SHA 指纹与事实报告，压力集 328 张也零接触，全程可审计。",
  },
  {
    no: 23, title: "总结：一个诚实的系统", img: "p23.jpg",
    summary: "深色收尾页。一句话总结全场：能判定的，给出分数与依据；判不了的，留下证据与下一步。三个数字回顾：0.8891 成绩、10 条闭环路线、60 张实拍框选样本。对官方测试集的态度：发布后只跑冻结管线出分，不看图调参。最后一行是态度：谢谢聆听，欢迎质询任何数字。",
    terms: [
      ["闭环", "每条实验路线都走到有裁决记录的终点：十条里没有一条烂尾，失败也是证据。"],
      ["冻结管线一键导出", "官方测试集发布后，用冻结的权重与配置直接批量出分导出官方 JSON，期间不做任何看图调参。"],
    ],
    numbers: [
      ["0.8891 / 10 条 / 60 张", "成绩、过程、证据三个维度的收口数字，均在前文出现过。"],
    ],
    qa: "如果评委只记住一句话，就是这句：能判定的给分数，判不了的留证据。",
  },
];

// ---------- 附录A：名词速查表 ----------
const GLOSSARY = [
  ["YOLO11n", "最小号的实时目标检测模型，负责找火框；我们训了三个不同 seed。", "P16"],
  ["seed（随机种子）", "训练时的洗牌方式；21、22、23 相当于三个独立学生。", "P5 / P16"],
  ["集成 / 等权平均", "三个模型分数各取三分之一平均，抗过拟合的保守设计。", "P7 / P16"],
  ["软投票 / 票数", "分数超过及格线的 seed 个数，3 个里有几票。", "P7"],
  ["目标检测 vs 分类", "检测还要框出位置；分类只回答有无。我们先检测再归一成 0/1。", "P5 / P16"],
  ["置信度 / 分数", "模型对框内是火的把握程度，0 到 1。", "P5"],
  ["图像分数", "一张图取最大火框置信度，无框为 0。", "P16"],
  ["阈值（及格线）", "分数不低于线就判有火；冻结值 0.03267567345（简写 0.0327）。", "P12 / P16"],
  ["五折（5-fold）", "1,100 张按来源族分 5 份，轮流 4 份当课本、1 份当考卷。", "P16"],
  ["OOF（折外预测）", "每张图当考卷那轮的分数：诚实的隔离模考成绩。", "P16"],
  ["来源族 / 来源隔离", "同源图必须同场考试，防止双胞胎照片泄漏。", "P4 / P16"],
  ["全阈值扫描", "及格线从 0 到 1 挨个试，找 F1 峰值。", "P12"],
  ["平局链 / 平台中点", "并列时依次比召回、平台宽度、贴近历史阈值，取中点冻结。", "P12"],
  ["冻结", "权重、阈值、配置写死封存，任何演示不改排名口径。", "P15 / P21"],
  ["TP / FP / FN / TN", "报对 818、误报 158、漏报 46、正确排除 78。", "P17"],
  ["Precision 精确率", "报警里真火的比例：0.838。", "P17"],
  ["Recall 召回率", "真火里被抓住的比例：0.947。", "P17"],
  ["F1", "精确率与召回率的调和平均；官方图像级计分。", "P3"],
  ["全判正基线", "全喊有火的躺平分：0.8798。", "P3"],
  ["交换率 1TP 约 2FP", "官方 F1 下多抓 1 真火约等于冤枉 2 张好图。", "P3"],
  ["过拟合", "背课本换题就懵；用 OOF、等权、预注册来防。", "P7"],
  ["paired bootstrap", "重抽 2,000 次成绩单看波动，报告置信区间。", "P16"],
  ["消融实验", "拆零件看每个部件的贡献；10 条路线全部闭环裁决。", "P18 / P19"],
  ["预注册协议 + 机器裁决", "先立门槛再实验，跑完由评估代码自动裁决。", "P22"],
  ["pHash 近重复", "图像指纹几乎一样的双胞胎图，训练评估两侧禁止同时出现。", "P4"],
  ["DFS 1,114", "外部困难负样本，独立审核，仅消融用，最终模型未用。", "P4"],
  ["压力集 328", "一次性评估的隐藏考卷，全程零接触。", "P22"],
  ["723 帧标定集", "日常误报体检题：灯 422 + 无烟日常 300 + 用户实拍 1。", "P11"],
  ["P99 = 0.65", "99% 的日常画面分数低于 0.65：噪声天花板。", "P11"],
  ["报警率 49.9%", "冻结阈值下 723 帧日常被判有火的比例。", "P11 / P20"],
  ["B6", "部署演示网页：单图 + 视频 + 摄像头，三阈值各就各位。", "P20 / P21"],
  ["状态机 5 帧 3 正", "最近 5 帧至少 3 帧有火才报警，连续 5 帧无火才解除。", "P20"],
  ["复核器（二审）", "主模型后挂的审核员模型；B5 路线因误杀被否决。", "P19"],
  ["N8 / VLM 零样本", "大模型不训练当否决器；输出契约塌缩成沉默，路线关闭。", "P19"],
  ["LoRA", "大模型轻量微调技术；Qwen 路线因未过资格线停止。", "P19"],
  ["D-Fire", "公开火灾数据集；社区模型对照组的训练来源。", "P19"],
  ["SHA-256", "文件指纹；证明权重、配置、成绩单谁都没动过。", "P22"],
  ["KEEP_N3 / STOP / REJECT", "预注册裁决标签：保留原方案 / 路线关闭 / 方案否决。", "P18 / P19"],
];
const GLOSSARY2 = [
  ["0.8891", "N3 冻结方案的 OOF F1 成绩（冠军分）。", "P17"],
  ["0.8941", "候选晋级门槛（还要召回不低于 0.940）；不是成绩，十条路线全没过。", "P17"],
  ["0.8798", "全判正躺平基线 F1。", "P3"],
  ["+0.0093", "比躺平线的增量，全部来自 78 张正确排除（TN）。", "P17"],
  ["0.03267567345", "冻结阈值完整精度；PPT 简写 0.0327，不能随手四舍五入。", "P16"],
  ["0.10", "治理档：误报降 36%，召回 0.819，代价最小。", "P13"],
  ["0.55", "演示档：误报剩 14 个，召回只剩 0.309。", "P14"],
  ["0.947 / 0.838", "召回率 / 精确率。", "P17"],
  ["818 / 158 / 46 / 78", "混淆矩阵四格：TP / FP / FN / TN。", "P17"],
  ["1,100 / 1,198", "官方训练池 / 官方测试集张数（测试集全程零接触）。", "P3"],
  ["864 / 236", "训练池有火 / 没火张数（负类占 21.5%）。", "P3 / P4"],
  ["1,235", "人工逐图终审的困难样本数。", "P4"],
  ["47 对", "被排除的 pHash 近重复图片对。", "P4"],
  ["1,114", "DFS 外部困难负样本（仅消融用）。", "P4"],
  ["158 = 14 + 87 + 57", "误报总数 = 高 / 中 / 低分三档之和。", "P10"],
  ["723", "日常标定集帧数（灯 422 + 日常 300 + 实拍 1）。", "P11"],
  ["49.9%", "冻结阈值下的日常报警率（部署治理动机）。", "P11"],
  ["P99 = 0.65", "723 帧分数的第 99 百分位：噪声天花板。", "P11"],
  ["0.6011 / 3 票", "封面示例图的集成分数与全票。", "P1"],
  ["0.72 至 0.95", "高置信墙的分数带（舒适区）。", "P5"],
  ["0.08 至 0.45", "低分真火墙的分数带（召回来源）。", "P6"],
  ["0.2 至 0.4", "seed 分歧页的最大分差。", "P7"],
  ["0.8820", "开源社区最好模型成绩（低于我们）。", "P17 / P19"],
  ["5 帧 3 正 / 连续 5 帧", "B6 报警状态机的触发与解除条件。", "P20"],
  ["4 s/图", "现场单图推理耗时（可当场复现）。", "P15"],
];

// ---------- 封面（R6 Editorial Warm，validated recipe） ----------
function calcTitleLayoutR6(title, availW, preferredPt, minPt) {
  const step = 2;
  for (let pt = preferredPt; pt >= minPt; pt -= step) {
    const cw = pt * 23 * 0.5;
    const cpl = Math.floor(availW / cw);
    if (title.length <= cpl) return { titlePt: pt, titleLines: [title] };
  }
  for (let pt = preferredPt; pt >= minPt; pt -= step) {
    const cw = pt * 23 * 0.5;
    const cpl = Math.floor(availW / cw);
    const lines = splitTitleLines(title, cpl);
    if (lines.length <= 2) return { titlePt: pt, titleLines: lines };
  }
  const cw = minPt * 23 * 0.5;
  const cpl = Math.floor(availW / cw);
  return { titlePt: minPt, titleLines: splitTitleLines(title, cpl) };
}
function splitTitleLines(title, charsPerLine) {
  if (title.length <= charsPerLine) return [title];
  const breakAfter = new Set([...("，。、；：！？的与和及之在于为-_—–·/ \t")]);
  const lines = [];
  let remaining = title;
  while (remaining.length > charsPerLine) {
    let breakAt = -1;
    for (let i = charsPerLine; i >= Math.floor(charsPerLine * 0.6); i--) {
      if (i < remaining.length && breakAfter.has(remaining[i - 1])) { breakAt = i; break; }
    }
    if (breakAt === -1) {
      const limit = Math.min(remaining.length, Math.ceil(charsPerLine * 1.3));
      for (let i = charsPerLine + 1; i < limit; i++) {
        if (breakAfter.has(remaining[i - 1])) { breakAt = i; break; }
      }
    }
    if (breakAt === -1) {
      breakAt = charsPerLine;
      const p = remaining[breakAt - 1], n = remaining[breakAt];
      if (p && n && !breakAfter.has(p) && !breakAfter.has(n) && /[\u4e00-\u9fff]/.test(p) && /[\u4e00-\u9fff]/.test(n)) breakAt -= 1;
    }
    lines.push(remaining.slice(0, breakAt).trim());
    remaining = remaining.slice(breakAt).trim();
  }
  if (remaining) lines.push(remaining);
  if (lines.length > 1 && lines[lines.length - 1].length <= 2) {
    const last = lines.pop();
    lines[lines.length - 1] += last;
  }
  return lines;
}
function buildCoverR6(config) {
  const P = config.palette;
  const PAD_L = 1300, PAD_R = 1100;
  const ind = { left: PAD_L, right: PAD_R };
  const FOOTER_H = 900;
  const CONTENT_H = 16838 - FOOTER_H;
  const shading = { fill: P.bg || "F7F7F5", type: ShadingType.CLEAR };
  const availW = 11906 - PAD_L - PAD_R;
  const { titlePt, titleLines } = calcTitleLayoutR6(config.title, availW, 36, 22);
  const titleSize = titlePt * 2;
  const lineH = Math.ceil(titlePt * 23 * 1.3);
  const titleH = titleLines.length * (titleSize * 10 + 200);
  const categoryH = 22 * 10 + 900;
  const subtitleH = config.subtitle ? (28 * 10 + 1200) : 0;
  const fieldsH = (config.metaLines || []).length * (24 * 10 + 100);
  const contentH = categoryH + titleH + subtitleH + fieldsH;
  const remaining = Math.max(CONTENT_H - 1200 - contentH, 400);
  const topSpacing = Math.min(Math.floor(remaining * 0.55), 4800);
  const children = [];
  children.push(new Paragraph({ indent: ind, spacing: { before: topSpacing } }));
  if (config.englishLabel) {
    children.push(new Paragraph({
      indent: ind, spacing: { after: 900 },
      children: [new TextRun({ text: config.englishLabel, size: 22, color: P.metaColor || "9A9A9A", font: FONT, characterSpacing: 60 })],
    }));
  }
  for (let i = 0; i < titleLines.length; i++) {
    children.push(new Paragraph({
      indent: ind,
      spacing: { after: i < titleLines.length - 1 ? 60 : 300, line: lineH, lineRule: "atLeast" },
      children: [new TextRun({ text: titleLines[i], size: titleSize, color: P.titleColor || "2C2C2C", font: FONT, characterSpacing: 30 })],
    }));
  }
  if (config.subtitle) {
    children.push(new Paragraph({
      indent: ind, spacing: { after: 1200 },
      children: [new TextRun({ text: config.subtitle, size: 28, color: P.subtitleColor || "6B6B6B", font: FONT, characterSpacing: 15 })],
    }));
  }
  for (const line of (config.metaLines || [])) {
    const sep = line.indexOf("：") !== -1 ? "：" : (line.indexOf(":") !== -1 ? ":" : null);
    const lbl = sep ? line.split(sep)[0].trim() : line;
    const val = sep ? line.split(sep).slice(1).join(sep).trim() : "";
    children.push(new Paragraph({
      indent: ind, spacing: { after: 100 },
      tabStops: [{ type: TabStopType.LEFT, position: PAD_L + 1600 }],
      children: [
        new TextRun({ text: lbl, size: 22, color: P.metaColor || "9A9A9A", font: FONT, characterSpacing: 20 }),
        ...(val ? [new TextRun({ text: "\t" }), new TextRun({ text: val, size: 24, color: P.subtitleColor || "6B6B6B", font: FONT, characterSpacing: 8 })] : []),
      ],
    }));
  }
  const footerLeft = config.footerLeft || "";
  const footerRight = config.footerRight || "";
  const flSize = footerLeft.length > 60 ? 14 : (footerLeft.length > 40 ? 16 : 18);
  const flSpacing = footerLeft.length > 60 ? 5 : (footerLeft.length > 40 ? 10 : 20);
  const footerTable = new Table({
    width: { size: 100, type: WidthType.PERCENTAGE },
    layout: TableLayoutType.FIXED, borders: allNoBorders,
    rows: [new TableRow({
      children: [
        new TableCell({
          width: { size: 70, type: WidthType.PERCENTAGE }, borders: noBorders, shading,
          children: [new Paragraph({ indent: { left: PAD_L }, children: [new TextRun({ text: footerLeft, size: flSize, color: P.footerColor || "9A9A9A", font: { ascii: "Calibri" }, characterSpacing: flSpacing })] })],
        }),
        new TableCell({
          width: { size: 30, type: WidthType.PERCENTAGE }, borders: noBorders, shading,
          children: [new Paragraph({ alignment: AlignmentType.RIGHT, indent: { right: PAD_R }, children: [new TextRun({ text: footerRight, size: 18, color: P.footerColor || "9A9A9A", font: { ascii: "Calibri" }, characterSpacing: 20 })] })],
        }),
      ],
    })],
  });
  return [new Table({
    width: { size: 100, type: WidthType.PERCENTAGE },
    layout: TableLayoutType.FIXED, borders: allNoBorders,
    rows: [
      new TableRow({
        height: { value: CONTENT_H, rule: "exact" },
        children: [new TableCell({ shading, borders: noBorders, margins: { top: 0, bottom: 0, left: 0, right: 0 }, verticalAlign: VerticalAlign.TOP, children })],
      }),
      new TableRow({
        height: { value: FOOTER_H, rule: "exact" },
        children: [new TableCell({ shading, borders: noBorders, margins: { top: 0, bottom: 0, left: 0, right: 0 }, verticalAlign: VerticalAlign.CENTER, children: [footerTable] })],
      }),
    ],
  })];
}

// ---------- 组装 ----------
const pageNumFooter = () => new Footer({
  children: [new Paragraph({
    alignment: AlignmentType.CENTER,
    children: [new TextRun({ children: [PageNumber.CURRENT], size: 18, color: C.muted, font: FONT })],
  })],
});
const docHeader = () => new Header({
  children: [new Paragraph({
    alignment: AlignmentType.RIGHT,
    border: { bottom: { style: BorderStyle.SINGLE, size: 4, color: C.line, space: 4 } },
    children: [new TextRun({ text: "超详细版PPT · 逐页大白话讲解（队友培训）", size: 16, color: C.muted, font: FONT })],
  })],
});

// 正文：23 页 + 附录
const bodyChildren = [];
PAGES.forEach((pg) => {
  bodyChildren.push(h1(`P${pg.no}｜${pg.title}`, pg.no !== 1));
  bodyChildren.push(...slideImage(pg.img, pg.no));
  bodyChildren.push(label("这页在讲什么"));
  const summaryParas = Array.isArray(pg.summary) ? pg.summary : [pg.summary];
  summaryParas.forEach((para) => bodyChildren.push(body(para)));
  bodyChildren.push(...termTable(pg.terms));
  bodyChildren.push(...numTable(pg.numbers));
  if (pg.qa) bodyChildren.push(...qa(pg.qa));
});

// 附录A/B
bodyChildren.push(h1("附录A｜名词速查表（按出场顺序）", true));
bodyChildren.push(body("查法：看完某页忘了词，按页码在第三列找到出处。这张表也可以打印出来带着排练。"));
bodyChildren.push(new Table({
  width: { size: 100, type: WidthType.PERCENTAGE },
  borders: {
    top: { style: BorderStyle.SINGLE, size: 6, color: C.grey },
    bottom: { style: BorderStyle.SINGLE, size: 6, color: C.grey },
    left: NB, right: NB,
    insideHorizontal: { style: BorderStyle.SINGLE, size: 2, color: C.line },
    insideVertical: NB,
  },
  rows: [
    new TableRow({
      tableHeader: true, cantSplit: true,
      children: [cell("名词", { w: 22, bold: true, fill: C.tint, color: C.brandDark }), cell("一句话解释", { w: 64, bold: true, fill: C.tint, color: C.brandDark }), cell("详见", { w: 14, bold: true, fill: C.tint, color: C.brandDark })],
    }),
    ...GLOSSARY.map((r, i) => new TableRow({
      cantSplit: true,
      children: [
        cell(r[0], { w: 22, bold: true, fill: i % 2 ? C.soft : undefined }),
        cell(r[1], { w: 64, fill: i % 2 ? C.soft : undefined }),
        cell(r[2], { w: 14, fill: i % 2 ? C.soft : undefined, color: C.muted }),
      ],
    })),
  ],
}));
bodyChildren.push(h1("附录B｜关键数字一览（防混淆）", true));
bodyChildren.push(body("全场数字都列在这里。最重要的一行防混淆：0.8891 是成绩，0.8941 是门槛，0.8798 是躺平线——三个 0.88 别串。"));
bodyChildren.push(new Table({
  width: { size: 100, type: WidthType.PERCENTAGE },
  borders: {
    top: { style: BorderStyle.SINGLE, size: 6, color: C.grey },
    bottom: { style: BorderStyle.SINGLE, size: 6, color: C.grey },
    left: NB, right: NB,
    insideHorizontal: { style: BorderStyle.SINGLE, size: 2, color: C.line },
    insideVertical: NB,
  },
  rows: [
    new TableRow({
      tableHeader: true, cantSplit: true,
      children: [cell("数字", { w: 20, bold: true, fill: C.tint, color: C.brandDark }), cell("大白话解读", { w: 66, bold: true, fill: C.tint, color: C.brandDark }), cell("详见", { w: 14, bold: true, fill: C.tint, color: C.brandDark })],
    }),
    ...GLOSSARY2.map((r, i) => new TableRow({
      cantSplit: true,
      children: [
        cell(r[0], { w: 20, bold: true, fill: i % 2 ? C.soft : undefined }),
        cell(r[1], { w: 66, fill: i % 2 ? C.soft : undefined }),
        cell(r[2], { w: 14, fill: i % 2 ? C.soft : undefined, color: C.muted }),
      ],
    })),
  ],
}));

// 前置节：目录 + 使用说明
const frontChildren = [
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { before: 480, after: 360 },
    children: [new TextRun({ text: "目  录", bold: true, size: 32, font: { eastAsia: "SimHei", ascii: "Calibri" }, color: C.text })],
  }),
  new TableOfContents("Table of Contents", { hyperlink: true, headingStyleRange: "1-1" }),
  new Paragraph({
    spacing: { before: 200 },
    children: [new TextRun({ text: "说明：本目录由域代码生成。若编辑后页码变化，请在目录上点击右键并选择更新域，以刷新页码。", italics: true, size: 18, color: "888888", font: FONT })],
  }),
  new Paragraph({ children: [new PageBreak()] }),
  new Paragraph({
    spacing: { before: 120, after: 200 },
    children: [new TextRun({ text: "使用说明：怎么用这份文档", bold: true, size: 32, color: C.brand, font: FONT })],
  }),
  body("这份文档给完全不碰代码的队友用：把超详细素材版 PPT 的 23 页每页截了原图，每页配四块讲解——这页在讲什么、名词逐个拆、数字怎么读、被问到怎么答。名词全部用生活比喻讲（例如五折像分考场模考、OOF 像没学过的考卷成绩、集成像三位评委打分），数字全部给出读法。看每一节时先看图，再顺着四块读，遇到生词当场查表即可。"),
  label("建议学习路线（三步）"),
  body("第一步，先动手（10 分钟）：按交接包 05_演示系统 里的启动教程把网页跑起来，扔两张图进去看看分数和框，先有体感。第二步，再理论：顺着本文档从 P1 读到 P23，读不懂的名词立刻查表格和附录A。第三步，后串词：对照交接包里的逐字稿，把每页用自己的话讲 30 秒，两人一组互相讲、互相挑刺。"),
  label("六个必背数字（加一个防混淆）"),
  bodyRuns([
    { text: "0.8891", bold: true },
    { text: " 是成绩；" },
    { text: "0.0327", bold: true },
    { text: " 是及格线；" },
    { text: "0.8798", bold: true },
    { text: " 是躺平线；" },
    { text: "0.947", bold: true },
    { text: " 是召回；" },
    { text: "0.838", bold: true },
    { text: " 是精确；" },
    { text: "1TP 约 2FP", bold: true },
    { text: " 是交换率。防混淆：0.8941 是给候选方案设的晋级门槛，不是我们的成绩——0.88 和 0.89 千万别串。" },
  ]),
  label("三个最容易搞混的点"),
  body("一，0.8891（成绩）与 0.8941（门槛）：门槛是给其他十条路线立的及格线，全部没过，所以冠军还是 N3。二，0.0327（排名冻结口径）与 0.10、0.55（部署与演示档）：排名口径永远不动，部署端按场景调档，两本账分开记。三，OOF 模考分与官方测试分：官方测试集从未发布，我们所有成绩都是 OOF 口径的保守估计，答辩时主动说明这一点是加分项。"),
  label("配套材料在哪"),
  body("交接包 01_汇报主材料：两版 PPT、逐字稿、评委问答、导师提问准备；05_演示系统：网页启动教程与代码；04_数字凭证：冻结书与校准报告（本档所有数字的原始出处）。本文档与《校赛队友入门讲解》互补：那份重方法路线，这份逐页对照 PPT。"),
];

const doc = new Document({
  creator: "Fire Vision Warning Team",
  title: "超详细版PPT逐页大白话讲解",
  styles: {
    default: {
      document: {
        run: { font: FONT, size: 21, color: C.text },
        paragraph: { spacing: { line: 312 } },
      },
      heading1: {
        run: { font: FONT, size: 30, bold: true, color: C.brand },
        paragraph: { spacing: { before: 60, after: 140, line: 312 }, outlineLevel: 0 },
      },
    },
  },
  sections: [
    { // 封面
      properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 0, bottom: 0, left: 0, right: 0 } } },
      children: buildCoverR6({
        palette: CP,
        englishLabel: "TEAM TRAINING NOTES · PAGE BY PAGE",
        title: "超详细版PPT逐页大白话讲解",
        subtitle: "校赛展示PPT（超详细素材版 23 页）配套培训文档 · 零基础队友专用",
        metaLines: [
          "用途：队友自学与互讲排练",
          "配套：校赛展示PPT_超详细素材版_20260830.pptx",
          "整理日期：2026年9月15日",
        ],
        footerLeft: "FIRE VISION WARNING TEAM · INTERNAL TRAINING",
        footerRight: "2026-09",
      }),
    },
    { // 前置：目录 + 使用说明（罗马页码）
      properties: {
        type: SectionType.NEXT_PAGE,
        page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, bottom: 1440, left: 1701, right: 1417 }, pageNumbers: { start: 1, formatType: NumberFormat.UPPER_ROMAN } },
      },
      headers: { default: docHeader() },
      footers: { default: pageNumFooter() },
      children: frontChildren,
    },
    { // 正文（阿拉伯页码从 1 起）
      properties: {
        type: SectionType.NEXT_PAGE,
        page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, bottom: 1440, left: 1701, right: 1417 }, pageNumbers: { start: 1, formatType: NumberFormat.DECIMAL } },
      },
      headers: { default: docHeader() },
      footers: { default: pageNumFooter() },
      children: bodyChildren,
    },
  ],
});

Packer.toBuffer(doc).then((buf) => {
  const TMP = OUT.replace(".docx", "_tmp.docx");
  fs.writeFileSync(TMP, buf);
  console.log("written:", TMP, Math.round(buf.length / 1024), "KB");
});
