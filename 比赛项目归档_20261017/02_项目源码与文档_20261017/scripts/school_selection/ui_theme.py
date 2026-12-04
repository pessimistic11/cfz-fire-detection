"""Pure presentation layer for the school-selection Gradio demo.

This module owns the visual theme, custom CSS and display-only HTML builders.
It never touches inference: every number it renders is read from the record /
summary dicts produced by the authoritative B0 pipeline and formatted as-is.
No remote fonts, icons or CDN resources are referenced, so the page keeps
working fully offline during the defense presentation.

Visual language: ISA-101 "high performance HMI" — the neutral grayscale page
is the default state, and color is reserved exclusively for abnormal states
(fire / PREALARM / uncertainty notes). Seed box colors stay multicolor because
they are functional identifiers matching the boxes drawn on the image.
"""
from __future__ import annotations

# 与 visualization.SEED_COLORS 一一对应（外观常量，供图例复用）。
# 这是功能性标识色（对应带框图上的框色），不属于告警用色，保持不变。
SEED_HEX = ("#2ECC71", "#3498DB", "#F1C40F")

# B6 状态语义（ISA-101）：文本不含 emoji，颜色由 CSS 状态类控制。
# ALARM=红、PREALARM=琥珀（异常/偏离态），CLEAR=中性灰（正常态不着色）。
STATE_BADGES = {
    "ALARM": ("state-alarm", "ALARM 检测到火情"),
    "PREALARM": ("state-prealarm", "PREALARM 疑似火情"),
    "CLEAR": ("state-clear", "CLEAR 未检测到火情"),
}


CUSTOM_CSS = """
.gradio-container {
  --bg: #F2F3F5;
  --card: #FFFFFF;
  --text: #1F2329;
  --muted: #646A73;
  --line: #DEE0E3;
  --alarm: #C0392B;
  --prealarm: #B26B0C;
  --normal-dot: #8A8F99;
}
body, .gradio-container { background: var(--bg) !important; }
body { color-scheme: light !important; }
footer { visibility: hidden !important; }

/* ---------- 系统深色模式兜底：答辩演示固定浅色观感 ---------- */
.dark {
  --body-background-fill: #F2F3F5;
  --background-fill-primary: #FFFFFF;
  --background-fill-secondary: #F2F3F5;
  --panel-background-fill: #FFFFFF;
  --block-background-fill: #FFFFFF;
  --block-label-background-fill: #F2F3F5;
  --block-label-text-color: #646A73;
  --block-title-text-color: #1F2329;
  --block-border-color: #DEE0E3;
  --border-color-primary: #DEE0E3;
  --border-color-accent: #DEE0E3;
  --body-text-color: #1F2329;
  --body-text-color-subdued: #646A73;
  --input-background-fill: #FFFFFF;
  --input-border-color: #DEE0E3;
  --checkbox-background-color: #FFFFFF;
  --prose-text-size: 16px;
  color-scheme: light !important;
}

/* ---------- 页头：扁平白色条，无渐变无装饰 ---------- */
.app-header {
  background: var(--card);
  border: 1px solid var(--line);
  border-radius: 6px;
  padding: 18px 24px 16px;
  color: var(--text);
}
.app-header h1 { color: var(--text); font-size: 1.35em; font-weight: 700; margin: 0 0 6px; }
.app-header p { color: var(--muted); margin: 0; font-size: 0.95em; }
.app-chips { margin-top: 10px; display: flex; gap: 8px; flex-wrap: wrap; }
.app-chip {
  background: transparent;
  border: 1px solid var(--line);
  color: var(--muted);
  padding: 2px 10px; border-radius: 4px;
  font-size: .82em; font-weight: 500;
}

/* ---------- 卡片：白底、1px 边框、小圆角、无阴影 ---------- */
.demo-card {
  background: var(--card) !important;
  border: 1px solid var(--line) !important;
  border-radius: 6px !important;
  padding: 14px 16px !important;
}
.card-title {
  font-size: 1.0em; font-weight: 700; color: var(--text);
  margin: 0 0 10px; display: flex; align-items: center; gap: 8px;
}
.card-title::before {
  content: ""; display: inline-block; width: 3px; height: 14px;
  border-radius: 1px; background: var(--text);
}
.hint-text { color: var(--muted); font-size: .85em; line-height: 1.6; }

/* ---------- 单图判定横幅：有火=红色实块（唯一异常色），无火=中性灰 ---------- */
.verdict-banner {
  display: flex; align-items: center; justify-content: space-between; gap: 14px;
  padding: 14px 20px; border-radius: 6px; flex-wrap: wrap;
}
.verdict-fire { background: var(--alarm); color: #FFFFFF; }
.verdict-clear { background: var(--card); color: var(--text); border: 1px solid var(--line); }
.verdict-main { font-size: 1.3em; font-weight: 700; letter-spacing: 1px; }
.verdict-main small { font-size: .55em; font-weight: 600; opacity: .85; margin-left: 10px; letter-spacing: 2px; }
.verdict-sub { font-size: .92em; opacity: .92; text-align: right; line-height: 1.55; }

/* 不确定性提示：琥珀色（偏离态允许用色） */
.route-note {
  margin-top: 10px; padding: 8px 14px; border-radius: 4px;
  background: #FBF3E4; color: var(--prealarm);
  font-size: .88em; line-height: 1.5;
}

/* 阈值偏离警告：判定结果由非冻结阈值产生时显示 */
.deviation-notice {
  margin-bottom: 10px; padding: 10px 14px; border-radius: 4px;
  background: #FBF3E4; color: var(--prealarm);
  font-size: .88em; line-height: 1.6;
}

/* 页头齿轮小按钮 */
.app-chip.app-gear { cursor: pointer; user-select: none; transition: background .15s; }
.app-chip.app-gear:hover { background: #EDEFF2; color: var(--text); }

/* 隐藏按钮方案已废弃：设置弹窗常驻 DOM，由齿轮 chip 切换 .open 类 */
#gear-trigger { display: none !important; }

/* ⚙ 设置弹窗：固定定位浮层，默认隐藏，点击页头齿轮后显示；不占页面布局 */
#settings-popup {
  display: none;
  position: fixed !important;
  top: 158px;
  right: max(16px, calc((100% - 1240px) / 2));
  width: min(640px, calc(100vw - 32px));
  z-index: 1000;
  background: #FFFFFF;
  border: 1px solid #DEE0E3;
  border-radius: 8px;
  box-shadow: 0 10px 28px rgba(22, 32, 51, .14);
  padding: 14px 20px 16px;
}
#settings-popup.open {
  display: flex;
  flex-direction: column;
}
/* Gradio 在 Group 内包了一层 .styler，flex 需作用其上才能让按钮钉底 */
#settings-popup > .styler {
  display: flex;
  flex-direction: column;
  flex: 1;
  background: transparent !important;
  border: none !important;
}
/* 排版：标题 + 一句话说明 + 滑块 + 状态行 + 右下角按钮 */
#settings-popup .block { background: #FFFFFF !important; border: none !important; }
#settings-popup .settings-title {
  font-size: 1.02em;
  font-weight: 700;
  color: var(--text);
  margin-bottom: 2px;
}
#settings-popup .hint-text {
  font-size: .8em;
  margin-bottom: 2px;
}
#settings-popup .threshold-hint {
  font-size: .8em;
  border-top: 1px solid var(--line);
  padding-top: 8px;
  margin-top: auto;
}
/* 底部操作行：紧凑按钮靠右，紧贴状态行 */
#settings-popup .settings-actions {
  justify-content: flex-end;
  gap: 10px;
}
#settings-popup .settings-actions button {
  flex: 0 0 auto !important;
  min-width: 128px;
  border-radius: 8px !important;
}

/* 设置状态提示 */
.threshold-hint { color: var(--muted); font-size: .84em; line-height: 1.7; margin-top: 2px; }
.threshold-hint .hint-dev { color: var(--prealarm); font-weight: 600; }

/* ---------- 指标卡：数值一律深色，不引入彩色强调 ---------- */
.metric-row { display: flex; gap: 10px; flex-wrap: wrap; margin-top: 12px; }
.metric-card {
  flex: 1 1 120px; min-width: 112px;
  background: var(--bg); border: 1px solid var(--line);
  border-radius: 6px; padding: 10px 14px;
}
.metric-value { font-size: 1.22em; font-weight: 700; color: var(--text); font-variant-numeric: tabular-nums; }
.metric-label { font-size: .78em; color: var(--muted); margin-top: 3px; }

/* ---------- 三 seed 分数条（功能性标识色 + 深色阈值刻度） ---------- */
.seedbar-row { display: flex; align-items: center; gap: 10px; margin-top: 9px; }
.seedbar-name { width: 84px; flex: none; font-size: .85em; color: var(--muted); font-weight: 600; }
.seedbar-track { flex: 1; height: 12px; background: #E7E9EC; border-radius: 3px; position: relative; }
.seedbar-fill { height: 100%; border-radius: 3px; min-width: 3px; }
.seedbar-val { width: 96px; flex: none; text-align: right; font-size: .85em; color: var(--text); font-weight: 600; font-variant-numeric: tabular-nums; }
.threshold-marker { position: absolute; top: -5px; bottom: -5px; width: 2px; background: var(--text); border-radius: 1px; }
.threshold-caption { font-size: .8em; color: var(--muted); margin-top: 8px; line-height: 1.6; }

/* ---------- 图例 ---------- */
.legend-row { display: flex; gap: 16px; flex-wrap: wrap; align-items: center; font-size: .85em; color: var(--muted); margin-top: 10px; }
.legend-dot { display: inline-block; width: 12px; height: 12px; border-radius: 3px; margin-right: 6px; vertical-align: -1px; border: 1px solid rgba(0,0,0,.18); }

/* ---------- B6 状态徽章：圆点 + 文字，颜色仅用于异常态 ---------- */
.b6-banner {
  padding: 12px 18px; border-radius: 6px;
  font-size: 1.08em; font-weight: 600;
}
.b6-banner .state-dot { font-size: .9em; margin-right: 8px; }
.b6-banner .b6-detail { font-weight: 400; font-size: .88em; opacity: .9; }
.b6-banner.state-alarm { background: var(--alarm); color: #FFFFFF; }
.b6-banner.state-prealarm { background: #F5E5C2; color: var(--prealarm); }
.b6-banner.state-clear { background: var(--card); color: var(--text); border: 1px solid var(--line); }
.b6-banner.state-alarm .state-dot { color: #FFFFFF; }
.b6-banner.state-prealarm .state-dot { color: var(--prealarm); }
.b6-banner.state-clear .state-dot { color: var(--normal-dot); }
.b6-banner.state-idle { background: var(--card); color: var(--muted); border: 1px solid var(--line); }

/* ---------- 按钮 ---------- */
.run-button { font-size: 1.05em !important; font-weight: 600 !important; }

/* ---------- 折叠与 JSON ---------- */
.app-json { max-height: 360px; overflow: auto; }

/* ---------- 分栏防挤压：竖屏视频等大固有宽度内容不得撑破分栏 ---------- */
.app-split { flex-wrap: nowrap !important; }
.app-split > div { min-width: 0 !important; }
.app-split [data-testid="video"],
.app-split [data-testid="image"] {
  width: 100% !important;
  min-width: 0 !important;
  max-width: 100% !important;
}
/* Gradio 在视频/摄像头组件里保留一个 .hide 隐藏预览 video：
   它必须保持 display:none，否则会占据一行高度，把
   "Click to Access Webcam" 与底部 Upload/Camera 小图标挤到一起重叠。
   摄像头开启后 Gradio 会移除 .hide，届时正常套用下方尺寸规则。 */
[data-testid="video"] video.hide,
[data-testid="image"] video.hide {
  display: none !important;
}
.app-split [data-testid="video"] video:not(.hide) {
  width: 100% !important;
  height: auto !important;
  max-height: 340px !important;
  object-fit: contain !important;
  display: block;
}
.app-split [data-testid="image"] img {
  max-width: 100% !important;
  object-fit: contain !important;
}

/* ---------- 窄屏响应 ---------- */
@media (max-width: 768px) {
  .app-split { flex-direction: column !important; }
  .app-split > div { width: 100% !important; min-width: 0 !important; }
  .metric-card { flex: 1 1 45%; }
  .verdict-sub { text-align: left; }
}
"""

# 答辩演示固定浅色观感：移除 Gradio 跟随系统深色模式的 body.dark，
# 并在系统主题动态切换时保持移除（答辩投影环境常为深色系统主题）。
# js 可能在 document.body 就绪前执行，因此全部访问都做了防御。
FORCE_LIGHT_JS = """
() => {
  const keepLight = () => {
    if (document.body) {
      document.body.classList.remove('dark');
      document.body.style.colorScheme = 'light';
    }
  };
  keepLight();
  new MutationObserver(keepLight).observe(document.documentElement, {
    attributes: true, attributeFilter: ['class'],
  });
  if (document.body) {
    new MutationObserver(keepLight).observe(document.body, {
      attributes: true, attributeFilter: ['class'],
    });
  } else {
    document.addEventListener('DOMContentLoaded', () => {
      keepLight();
      new MutationObserver(keepLight).observe(document.body, {
        attributes: true, attributeFilter: ['class'],
      });
    }, { once: true });
  }
  window.addEventListener('load', keepLight);
  // 页头「⚙ 阈值设置」小按钮：点击显示/隐藏设置弹窗（事件委托，兼容组件延迟渲染）。
  // 弹窗组件常驻 DOM，仅切换 CSS 类，不经过 Gradio 事件队列。
  document.addEventListener('click', (e) => {
    const chip = e.target && e.target.closest ? e.target.closest('#app-gear-chip') : null;
    if (!chip) return;
    const popup = document.getElementById('settings-popup');
    if (popup) popup.classList.toggle('open');
  });
  // 弹窗内「确定」按钮（elem_id 直接落在 button 上）：后端保存后关闭弹窗
  document.addEventListener('click', (e) => {
    const btn = e.target && e.target.closest ? e.target.closest('#settings-confirm') : null;
    if (!btn) return;
    const popup = document.getElementById('settings-popup');
    if (popup) popup.classList.remove('open');
  });
}
"""


def build_theme():
    """Local-system-font Gradio theme; falls back to stock Soft on any API drift."""
    import gradio as gr

    try:
        return gr.themes.Soft(
            primary_hue="blue",
            secondary_hue="blue",
            neutral_hue="slate",
            font=["system-ui", "Segoe UI", "Microsoft YaHei", "PingFang SC", "sans-serif"],
            font_mono=["Consolas", "ui-monospace", "monospace"],
        )
    except Exception:
        return gr.themes.Soft()


def _fmt(value, digits: int = 4) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "--"


def _frozen_threshold(record: dict) -> float:
    """Recover the frozen threshold from ensemble score + distance.

    Same arithmetic as visualization.presentation_summary: for a positive the
    distance is (score - threshold), for a negative it is (threshold - score),
    so this always returns the frozen threshold itself.
    """
    ensemble = float(record.get("global_ensemble_score") or 0.0)
    distance = float(record.get("threshold_distance") or 0.0)
    return ensemble - distance if int(record.get("final_label", 0)) == 1 else ensemble + distance


def header_html() -> str:
    return (
        "<div class='app-header'>"
        "<h1>火灾视觉预警系统</h1>"
        "<p>面向监控场景的图片检测、视频分级预警与可审计结果导出</p>"
        "<div class='app-chips'>"
        "<span class='app-chip'>B0：三模型图片判定</span>"
        "<span class='app-chip'>B6：视频时序预警</span>"
        "<span class='app-chip'>决策权威：N3 三 seed YOLO</span>"
        "<span class='app-chip app-gear' id='app-gear-chip' title='打开阈值设置'>⚙ 阈值设置</span>"
        "</div></div>"
    )


def verdict_banner_html(record: dict) -> str:
    label = int(record.get("final_label", 0))
    ensemble = _fmt(record.get("global_ensemble_score"))
    votes = record.get("positive_votes")
    votes_text = f"{int(votes)}/3" if votes is not None else "--"
    if label == 1:
        cls, cn, en = "verdict-fire", "检测到火情", "FIRE"
    else:
        cls, cn, en = "verdict-clear", "未检测到火情", "NO FIRE"
    return (
        f"<div class='verdict-banner {cls}'>"
        f"<div class='verdict-main'>{cn}<small>{en}</small></div>"
        f"<div class='verdict-sub'>B0 三 seed 等权集成判定<br>"
        f"集成分数 {ensemble} ｜ 正例投票 {votes_text}</div></div>"
    )


def route_note_html(record: dict) -> str:
    if not record.get("research_route_recommended"):
        return ""
    return (
        "<div class='route-note'>⚠ 不确定性提示：该样本被建议进入研究复核。"
        "这只是不确定性提示，最终 0/1 标签始终由 B0 决定，不受复核建议影响。</div>"
    )


def _seed_labels(record: dict | None) -> list[str]:
    seed_ids = (record or {}).get("global_seed_ids") or [1, 2, 3]
    return [f"Seed {str(sid)[-2:]}" for sid in seed_ids]


def seed_legend_html(record: dict | None = None) -> str:
    labels = _seed_labels(record)
    dots = "".join(
        f"<span><span class='legend-dot' style='background:{color};'></span>{labels[i] if i < len(labels) else f'Seed {i + 1}'}</span>"
        for i, color in enumerate(SEED_HEX)
    )
    return f"<div class='legend-row'>{dots}<span>框上标签 = Seed 缩写 + 置信度</span></div>"


def score_metrics_html(record: dict, frozen: float | None = None) -> str:
    ensemble = float(record.get("global_ensemble_score") or 0.0)
    threshold = _frozen_threshold(record)
    deviated = frozen is not None and abs(threshold - float(frozen)) > 1e-9
    threshold_label = (
        f"判定阈值（≠ 冻结 {float(frozen):.4f}）" if deviated else "冻结阈值"
    )
    votes = record.get("positive_votes")
    votes_text = f"{int(votes)}/3" if votes is not None else "--"
    latency = (record.get("latency_ms") or {}).get("total_batch_share")
    latency_text = f"{float(latency):,.0f} ms" if latency is not None else "--"

    def card(value: str, label_text: str) -> str:
        return (
            f"<div class='metric-card'>"
            f"<div class='metric-value'>{value}</div>"
            f"<div class='metric-label'>{label_text}</div></div>"
        )

    return (
        "<div class='metric-row'>"
        + card(f"{ensemble:.4f}", "B0 集成分数")
        + card(f"{threshold:.4f}", threshold_label)
        + card(votes_text, "正例投票（3 seed）")
        + card(latency_text, "推理耗时")
        + "</div>"
    )


def seed_bars_html(record: dict, frozen: float | None = None) -> str:
    scores = record.get("global_seed_scores") or []
    ensemble = float(record.get("global_ensemble_score") or 0.0)
    label = int(record.get("final_label", 0))
    threshold = _frozen_threshold(record)
    deviated = frozen is not None and abs(threshold - float(frozen)) > 1e-9
    marker_left = min(100.0, max(0.0, threshold * 100.0))
    labels = _seed_labels(record)

    bars = []
    for index, score in enumerate(scores):
        width = min(100.0, max(1.2, float(score) * 100.0))
        color = SEED_HEX[index % len(SEED_HEX)]
        name = labels[index] if index < len(labels) else f"Seed {index + 1}"
        bars.append(
            f"<div class='seedbar-row'>"
            f"<div class='seedbar-name'>{name}</div>"
            f"<div class='seedbar-track'>"
            f"<div class='seedbar-fill' style='width:{width:.1f}%;background:{color};'></div>"
            f"<div class='threshold-marker' style='left:{marker_left:.2f}%;'></div>"
            f"</div>"
            f"<div class='seedbar-val'>{float(score):.6f}</div>"
            f"</div>"
        )
    marker_desc = (
        f"黑色竖线 = 当前判定阈值 {threshold:.4f}（已偏离冻结阈值 {float(frozen):.4f}）"
        if deviated
        else f"黑色竖线 = 冻结阈值 {threshold:.4f}"
    )
    caption = (
        f"<div class='threshold-caption'>{marker_desc}；集成分数 ≥ 阈值判为有火"
        f"（本例 {ensemble:.4f} {'≥' if label == 1 else '<'} {threshold:.4f} → "
        f"{'有火' if label == 1 else '无火'}）。条形刻度 0–1，数字直接来自推理记录。</div>"
    )
    return "".join(bars) + caption


def score_panel_html(record: dict, frozen: float | None = None) -> str:
    """Legend + metric cards + seed bars; `frozen` enables deviation labeling."""
    return (
        seed_legend_html(record)
        + score_metrics_html(record, frozen)
        + seed_bars_html(record, frozen)
    )


def threshold_notice_html(demo_threshold: float | None, frozen: float) -> str:
    """Amber warning shown when the displayed verdict was produced by a
    non-frozen page-level threshold. Empty string when equal to frozen."""
    if demo_threshold is None or abs(float(demo_threshold) - float(frozen)) <= 1e-9:
        return ""
    t = float(demo_threshold)
    return (
        f"<div class='deviation-notice'>⚠ 当前页面阈值 {t:.4f} ≠ 冻结阈值 {float(frozen):.7f}，"
        "本次判定已按当前页面阈值产生。此设置只存在于演示页面（配置文件未被修改）；"
        "结果若用于官方提交，请先在「⚙ 阈值设置」中恢复冻结值并重新检测。</div>"
    )


def threshold_hint_html(current: float | None, frozen: float) -> str:
    cur = float(frozen) if current is None else float(current)
    deviated = abs(cur - float(frozen)) > 1e-9
    state = "<span class='hint-dev'>已偏离冻结值</span>" if deviated else "等于冻结值"
    return (
        f"<div class='threshold-hint'>当前 {cur:.4f}（{state}）。"
        "改后点「开始检测 / 运行 B6 / 开始实时检测」生效；偏离时结果区会显示琥珀色警告。</div>"
    )


def single_result_html(record: dict) -> str:
    """Banner + uncertainty note shown above the annotated image."""
    return verdict_banner_html(record) + route_note_html(record)


def idle_badge_html(prefix: str, text: str) -> str:
    return (
        "<div class='b6-banner state-idle'>⏳ "
        f"{prefix}：{text}</div>"
    )


def live_badge_html(live: dict | None, prefix: str = "实时判定") -> str:
    if not live:
        return idle_badge_html(prefix, "等待分析数据…")
    css_class, label = STATE_BADGES.get(live["b6_state"], ("state-idle", f"{live['b6_state']} 状态未知"))
    window = live.get("window_positives")
    window_text = f"　｜　最近5帧窗口阳性 {window}/5" if window is not None else ""
    return (
        f"<div class='b6-banner {css_class}'><span class='state-dot'>●</span>{label}"
        f"（B6 {live['b6_state']}）"
        f"<span class='b6-detail'>　｜　B0正帧 {live['b0_positive']}/{live['processed']}"
        f"{window_text}</span></div>"
    )
