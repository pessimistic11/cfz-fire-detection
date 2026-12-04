"""Gradio school-selection demo backed by the authoritative B0 inference core."""
from __future__ import annotations

import argparse
import json
import logging
import os
import queue
import sys
import threading
import time
import uuid
from functools import lru_cache
from pathlib import Path

# Allow launching both as a module and as a plain script
# (`python scripts\school_selection\gradio_app.py`) from the project root.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.school_selection import ui_theme
from scripts.school_selection.live_infer import LiveFireMonitor
from scripts.school_selection.official_json import write_submission
from scripts.school_selection.ui_theme import live_badge_html  # noqa: F401 - re-exported display helper
from scripts.school_selection.unified_infer import run_b0
from scripts.school_selection.visualization import presentation_summary, render_record
from scripts.school_selection.video_infer import run_video_b6


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "school_selection_20260826" / "deployment_b0.json"
SESSION_DIR = PROJECT_ROOT / "runs" / "school_selection_20260826" / "stage4" / "demo_sessions"

logger = logging.getLogger("school_demo")

STATUS_PENDING = "待执行：上传输入后点击运行按钮"
IDLE_VIDEO_STATUS = "待执行：上传视频后点击“运行B6视频预警”"


def _frozen_threshold() -> float:
    """Read the frozen decision threshold from the deployment config."""
    try:
        return float(json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))["image_threshold"])
    except Exception:
        return 0.03267567345


FROZEN_THRESHOLD = _frozen_threshold()

# 页面级阈值设置持久化：写入独立的运行时文件，deployment_b0.json 永不被修改。
THRESHOLD_OVERRIDE_PATH = (
    PROJECT_ROOT / "runs" / "school_selection_20260826" / "stage4" / "ui_settings.json"
)


def load_active_threshold() -> float:
    """Load the persisted page threshold; fall back to the frozen value."""
    try:
        data = json.loads(THRESHOLD_OVERRIDE_PATH.read_text(encoding="utf-8"))
        value = float(data["active_threshold"])
        if 0.001 <= value <= 1.0:
            return value
    except Exception:
        pass
    return FROZEN_THRESHOLD


def save_active_threshold(value: float) -> None:
    THRESHOLD_OVERRIDE_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "active_threshold": float(value),
        "frozen_threshold": FROZEN_THRESHOLD,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": "页面级演示设置；deployment_b0.json 保持冻结值不变",
    }
    THRESHOLD_OVERRIDE_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _user_error(message: str) -> Exception:
    """Build a Gradio-visible error so failures never render as a silent blank output."""
    import gradio as gr

    return gr.Error(message)


@lru_cache(maxsize=3)
def _cached_yolo(model_path: str):
    settings = PROJECT_ROOT / ".ultralytics"
    settings.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(settings))
    from ultralytics import YOLO
    return YOLO(model_path)


def infer_for_demo(
    image_path: str,
    device: str,
    config_path: Path = DEFAULT_CONFIG,
    threshold_override: float | None = None,
):
    import gradio as gr

    if not image_path:
        gr.Warning("请先上传一张图片")
        return gr.update(), gr.update(), gr.update(), gr.update()
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if threshold_override is not None:
            # Page-level demo setting only; the config file on disk stays frozen.
            config["image_threshold"] = float(threshold_override)
        previous = Path.cwd()
        try:
            os.chdir(PROJECT_ROOT)
            record = run_b0([Path(image_path).resolve()], config, device, model_factory=_cached_yolo)[0]
        finally:
            os.chdir(previous)
        annotated = render_record(image_path, record)
        summary = presentation_summary(record)
        SESSION_DIR.mkdir(parents=True, exist_ok=True)
        submission_path = SESSION_DIR / f"submission_{uuid.uuid4().hex}.json"
        write_submission(submission_path, {record["file_name"]: int(record["final_label"])})
        return annotated, summary, record, str(submission_path)
    except Exception as exc:
        logger.error("单图检测失败：%s", image_path, exc_info=True)
        raise _user_error(f"单图检测失败：{exc}") from exc


def infer_for_demo_ui(image_path: str, device: str, demo_threshold: float | None = None):
    """Display wrapper around ``infer_for_demo``.

    ``demo_threshold`` is the page-level setting from the ⚙ settings popup;
    ``None`` or the frozen value produces byte-identical behavior to the
    untouched callback. Returns 7 items including a deviation notice that
    warns whenever the displayed verdict came from a non-frozen threshold.
    """
    import gradio as gr

    if not image_path:
        gr.Warning("请先上传一张图片")
        return (gr.update(),) * 7
    threshold_used = FROZEN_THRESHOLD if demo_threshold is None else float(demo_threshold)
    annotated, summary, record, submission_path = infer_for_demo(
        image_path, device, threshold_override=threshold_used
    )
    score_panel = ui_theme.score_panel_html(record, frozen=FROZEN_THRESHOLD)
    notice = ui_theme.threshold_notice_html(threshold_used, FROZEN_THRESHOLD)
    return (
        annotated,
        ui_theme.single_result_html(record),
        score_panel,
        notice,
        summary,
        record,
        submission_path,
    )


def update_threshold_setting(current: float | None):
    """Persist the slider value and refresh the settings hint."""
    value = FROZEN_THRESHOLD if current is None else float(current)
    save_active_threshold(value)
    return ui_theme.threshold_hint_html(value, FROZEN_THRESHOLD)


def reset_threshold():
    """Restore the frozen threshold and persist the reset."""
    save_active_threshold(FROZEN_THRESHOLD)
    return FROZEN_THRESHOLD, ui_theme.threshold_hint_html(FROZEN_THRESHOLD, FROZEN_THRESHOLD)


# 浏览器 <video> 可直接解码的容器后缀与编码。手机 HEVC、监控 MJPG AVI、
# OpenCV 默认 mp4v 等都会让预览报 "Video not playable"，需要转 H.264 副本。
_BROWSER_SAFE_SUFFIX = {".mp4", ".mov", ".m4v", ".webm"}
_BROWSER_SAFE_FOURCC = {"avc1", "h264", "vp09", "vp08", "av01"}


def _ffmpeg_exe() -> str | None:
    import shutil

    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _video_fourcc(video_path: str) -> str:
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            return ""
        code = int(cap.get(cv2.CAP_PROP_FOURCC))
        return "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4)).strip()
    finally:
        cap.release()


def _transcode_to_h264(video_path: str) -> str | None:
    """Re-encode a copy to browser-safe H.264 mp4 next to the source file."""
    import subprocess

    ffmpeg = _ffmpeg_exe()
    if not ffmpeg:
        return None
    src = Path(video_path)
    dst = src.with_name(src.stem + "_h264.mp4")
    cmd = [
        ffmpeg, "-y", "-i", str(src),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-pix_fmt", "yuv420p", "-an", "-movflags", "+faststart",
        str(dst),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=600, check=False)
    except Exception:
        return None
    if proc.returncode != 0 or not dst.exists():
        return None
    if _video_fourcc(str(dst)) not in _BROWSER_SAFE_FOURCC:
        return None
    return str(dst)


def ensure_browser_playable_video(video_path: str | None):
    """Upload hook for the B6 video input.

    Files the browser can already decode (H.264 mp4 etc.) pass through
    untouched — byte-for-byte, so analysis behaves exactly as before. Files
    the browser cannot preview (HEVC from phones, MJPG AVI, OpenCV mp4v, …)
    are re-encoded to an H.264 mp4 copy; analysis then runs on that copy
    because the original could not survive the client's playability check.
    Never raises: on any failure the original upload is kept as-is.
    """
    import gradio as gr

    if not video_path or not isinstance(video_path, str):
        return gr.update()
    src = Path(video_path)
    if not src.exists():
        return gr.update()
    if src.suffix.lower() in _BROWSER_SAFE_SUFFIX and _video_fourcc(video_path) in _BROWSER_SAFE_FOURCC:
        return gr.update()
    converted = _transcode_to_h264(video_path)
    if converted is None:
        # Keep the original: cv2-based B6 may still read it even when the
        # browser preview cannot, and the pre-existing error path applies.
        return gr.update()
    gr.Warning("该视频格式浏览器无法直接预览，已自动转换为 H.264 预览副本；分析、时间轴与导出均使用该副本。")
    return converted


def infer_video_for_demo(
    video_path: str,
    device: str,
    frame_stride: int,
    max_frames: int,
    config_path: Path = DEFAULT_CONFIG,
    progress_callback=None,
    threshold_override: float | None = None,
):
    if not video_path:
        raise ValueError("请先上传一个视频")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if threshold_override is not None:
        # Page-level demo setting only; the config file on disk stays frozen.
        config["image_threshold"] = float(threshold_override)
    previous = Path.cwd()
    try:
        os.chdir(PROJECT_ROOT)
        output_video, summary, timeline_csv, timeline_jsonl = run_video_b6(
            video_path,
            config=config,
            device=device,
            model_factory=_cached_yolo,
            frame_stride=int(frame_stride),
            max_frames=int(max_frames),
            progress_callback=progress_callback,
        )
    finally:
        os.chdir(previous)
    return str(output_video), summary, str(timeline_csv), str(timeline_jsonl)


def video_demo_flow(video_path: str, device: str, frame_stride: int, max_frames: int,
                    demo_threshold: float | None = None):
    """Generator callback: streams live progress, annotated-frame preview and a
    real-time fire-detection badge into the UI while the analysis runs.

    The heavy work runs in a worker thread so the generator can keep yielding
    updates. The four-item return contract stays inside ``infer_video_for_demo``.
    ``demo_threshold`` is the page-level setting from the ⚙ settings popup.
    """
    import gradio as gr

    if not video_path:
        # A non-fatal warning keeps all output components intact; raising an
        # error here would flip the whole panel into an error state.
        gr.Warning("请先上传一个视频再点击运行；实时检测请使用下方「实时摄像头」区域")
        yield "❌ 请先上传一个视频：上传后点击运行；实时检测请使用下方「实时摄像头」区域", gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
        return

    threshold_used = FROZEN_THRESHOLD if demo_threshold is None else float(demo_threshold)
    events: queue.Queue = queue.Queue()

    def progress_callback(stage: str, done: int, total: int, detail: str = "",
                          preview=None, live: dict | None = None) -> None:
        events.put(("progress", (stage, done, total, detail, preview, live)))

    def worker() -> None:
        try:
            results = infer_video_for_demo(
                video_path, device, frame_stride, max_frames,
                progress_callback=progress_callback,
                threshold_override=threshold_used,
            )
            events.put(("done", results))
        except Exception as exc:  # noqa: BLE001 - surfaced to the UI below
            logger.error("B6视频分析失败：%s", video_path, exc_info=True)
            events.put(("error", exc))

    threading.Thread(target=worker, daemon=True).start()

    stage_labels = {"sample": "抽帧", "analyze": "逐帧分析", "transcode": "H.264转码"}
    started = time.perf_counter()
    last_stage = None
    stage_started = started
    idle_polls = 0
    while True:
        try:
            kind, payload = events.get(timeout=0.5)
        except queue.Empty:
            idle_polls += 1
            if idle_polls % 4 == 0:  # heartbeat every ~2s between stage updates
                yield (
                    f"⏳ 处理中（已运行 {time.perf_counter() - started:.0f}s）…",
                    gr.update(), gr.update(), None, None, None, None,
                )
            continue
        if kind == "error":
            yield (
                f"❌ 分析失败：{payload}",
                live_badge_html(None, prefix="分析失败"), gr.update(), None, None, None, None,
            )
            raise gr.Error(f"B6视频分析失败：{payload}") from payload
        if kind == "progress":
            stage, done, total, detail, preview, live = payload
            now = time.perf_counter()
            if stage != last_stage:
                last_stage, stage_started = stage, now
            pct = f"{done / total * 100:.0f}%" if total else ""
            stage_elapsed = now - stage_started
            eta = ""
            if stage == "analyze" and done > 0 and total > done:
                eta = f"，预计剩余 {(total - done) * stage_elapsed / done:.0f}s"
            preview_update = preview if preview is not None else gr.update()
            yield (
                f"⏳ {stage_labels.get(stage, stage)} {done}/{total}（{pct}）{detail}{eta}"
                f" | 总耗时 {now - started:.0f}s",
                live_badge_html(live) if live else gr.update(),
                preview_update,
                None, None, None, None,
            )
            continue
        # kind == "done"
        output_video, summary, timeline_csv, timeline_jsonl = payload
        elapsed = time.perf_counter() - started
        final_live = {
            "processed": summary.get("处理帧数", 0),
            "b0_positive": summary.get("B0正帧数", 0),
            "b6_state": summary.get("最终状态", "CLEAR"),
            "window_positives": None,
        }
        badge = live_badge_html(
            {k: v for k, v in final_live.items() if v is not None}, prefix="最终判定"
        ) if final_live["processed"] else gr.update()
        yield (
            f"✅ 分析完成：右侧为标注视频，下方为摘要与时间线下载（耗时 {elapsed:.0f}s）",
            badge,
            gr.update(),  # keep the last live frame; the final video appears beside it
            output_video, summary, timeline_csv, timeline_jsonl,
        )
        return


def live_start_session(device: str, demo_threshold: float | None = None):
    """Open a new live-monitor session; camera frames start flowing on their own.

    ``demo_threshold`` is the page-level setting from the ⚙ settings popup;
    ``None`` keeps the frozen threshold from the deployment config.
    """
    config = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    if demo_threshold is not None:
        config["image_threshold"] = float(demo_threshold)
    monitor = LiveFireMonitor(config=config, device=device, model_factory=_cached_yolo)
    return monitor, "⏳ 实时检测已开启：摄像头每帧都会经过B0三seed判定与B6状态机", live_badge_html(None)


def live_stream_frame(frame, monitor: LiveFireMonitor | None, device: str):
    """Per-frame streaming callback; passthrough when no session is open."""
    import gradio as gr

    if frame is None or monitor is None or monitor._finalized:
        return gr.update(), gr.update(), monitor, gr.update()
    frame_bgr = frame[:, :, ::-1]
    try:
        result = monitor.process_frame(frame_bgr)
    except Exception as exc:
        logger.error("实时帧处理失败", exc_info=True)
        return (
            None,
            live_badge_html(None, prefix=f"实时中断：{exc}"),
            monitor, gr.update(),
        )
    elapsed = time.perf_counter() - monitor.started_monotonic
    return (
        result["frame_rgb"],
        live_badge_html(result["live"]),
        monitor,
        f"⏳ 实时检测中：已处理 {result['live']['processed']} 帧 | 会话 {elapsed:.0f}s | 设备 {device}",
    )

def live_stop_session(monitor: LiveFireMonitor | None):
    """Finalize the live session and surface its artifacts."""
    import gradio as gr

    if monitor is None or monitor._finalized:
        return None, None, None, None, "当前没有进行中的实时会话", None, gr.update()
    summary, timeline_csv, timeline_jsonl, video_path = monitor.finalize()
    badge = live_badge_html({
        "processed": summary["处理帧数"],
        "b0_positive": summary["B0正帧数"],
        "b6_state": summary["最终状态"],
    }, prefix="最终判定")
    status = f"✅ 实时会话已结束并导出（{summary['处理帧数']} 帧，会话 {summary['会话时长秒']}s）"
    return (
        str(video_path) if video_path else None,
        summary,
        str(timeline_csv) if timeline_csv else None,
        str(timeline_jsonl) if timeline_jsonl else None,
        status,
        None,
        badge,
    )


BOUNDARY_MARKDOWN = """**权威链路**
- 静态图片与视频逐帧判定：B0 N3 三 seed YOLO 等权集成 + 冻结阈值；
- 视频报警状态：B0 逐帧标签 → 冻结的 B6 TemporalAlarm（最近 5 帧中至少 3 帧为正进入 ALARM，ALARM 后连续 5 帧负例解除）。

**研究模块边界**
- 四切分、Qwen 与 B5 为研究模块，未通过五折门槛，不参与当前最终报警，也不会修改任何 0/1 标签。

**结果解读**
- 页面中的验证结论来自研究验证数据（跨来源 OOF F1 0.889 / Recall 0.947），不是官方测试集成绩；
- 本页面是校赛演示的系统原型，定位为辅助预警，不承诺零误报或工业部署可靠性。

**审计与导出**
- 单图：官方格式 JSON；视频：报警时间轴 CSV 与完整审计 JSONL，均由后端推理记录直接生成。"""


def build_app():
    try:
        import gradio as gr
    except ImportError as exc:
        raise RuntimeError(
            "Gradio尚未安装，请执行：pip install -r requirements-school-demo.txt"
        ) from exc

    with gr.Blocks(
        title="火灾视觉预警系统",
        theme=ui_theme.build_theme(),
        css=ui_theme.CUSTOM_CSS,
        js=ui_theme.FORCE_LIGHT_JS,
    ) as app:
        gr.HTML(ui_theme.header_html())
        gr.Markdown(
            "<div class='app-boundary'>图片结果由 B0 三 seed YOLO 决定；"
            "B6 仅对视频连续帧进行状态平滑，不参与官方静态图片排名。</div>"
        )
        with gr.Accordion("算法说明与边界", open=False):
            gr.Markdown(BOUNDARY_MARKDOWN)

        # ---------------- 全局设置弹窗：点页头「⚙ 阈值设置」弹出（纯 CSS 显隐） ----------------
        with gr.Group(elem_id="settings-popup"):
            gr.Markdown(
                f"<div class='settings-title'>阈值设置</div>"
                f"<div class='hint-text'>单图与 B6 通用 · 持久保存 · 冻结值 {FROZEN_THRESHOLD:.4f} 来自 "
                "deployment_b0.json（该文件永不修改）</div>"
            )
            threshold_slider = gr.Slider(
                minimum=0.001, maximum=1.0, value=load_active_threshold(), step=0.001,
                label="判定阈值",
            )
            threshold_hint = gr.HTML(
                value=ui_theme.threshold_hint_html(load_active_threshold(), FROZEN_THRESHOLD)
            )
            with gr.Row(elem_classes=["settings-actions"]):
                reset_button = gr.Button("恢复冻结值", variant="secondary")
                confirm_button = gr.Button("确定", variant="primary", elem_id="settings-confirm")
        reset_button.click(
            fn=reset_threshold,
            inputs=None,
            outputs=[threshold_slider, threshold_hint],
        )
        # 「确定」= 显式保存当前滑块值并收起弹窗（收起由页内 JS 完成）
        confirm_button.click(
            fn=update_threshold_setting,
            inputs=[threshold_slider],
            outputs=[threshold_hint],
        )

        # ---------------- Tab 1: 单图检测 ----------------
        with gr.Tab("单图检测与官方 JSON"):
            with gr.Row(elem_classes=["app-split"]):
                with gr.Column(scale=2, elem_classes=["demo-card"]):
                    gr.HTML("<div class='card-title'>输入图片</div>")
                    image_input = gr.Image(type="filepath", label="拖拽或点击上传图片", height=300)
                    with gr.Accordion("高级设置", open=False):
                        image_device = gr.Dropdown(
                            choices=[("GPU（0）", "0"), ("CPU", "cpu")], value="0", label="推理设备"
                        )
                    run_button = gr.Button("开始检测", variant="primary", elem_classes=["run-button"])
                with gr.Column(scale=3, elem_classes=["demo-card"]):
                    gr.HTML("<div class='card-title'>检测结果</div>")
                    threshold_notice = gr.HTML(value="")
                    verdict_output = gr.HTML(
                        value=ui_theme.idle_badge_html("单图判定", "上传图片后点击「开始检测」")
                    )
                    annotated_output = gr.Image(type="pil", label="三 seed 候选框与 B0 判定")
                    score_panel_output = gr.HTML(
                        value="<div class='hint-text'>检测结果将在这里展示：三 seed 分数与图例、"
                              "集成分数、冻结阈值与正例投票。</div>"
                    )
            with gr.Accordion("审计记录（摘要与完整原始 JSON）", open=False):
                summary_output = gr.JSON(label="判定与路由摘要")
                record_output = gr.JSON(label="完整可审计记录", elem_classes=["app-json"])
            submission_output = gr.File(label="官方格式单图 JSON")
            run_button.click(
                fn=infer_for_demo_ui,
                inputs=[image_input, image_device, threshold_slider],
                outputs=[annotated_output, verdict_output, score_panel_output,
                         threshold_notice, summary_output, record_output, submission_output],
            )

        # ---------------- Tab 2: B6 视频分级预警 ----------------
        with gr.Tab("B6 视频分级预警"):
            gr.Markdown(
                "逐帧判定由 B0 产生；最近 5 帧中至少 3 帧为正才进入 ALARM，"
                "ALARM 后连续 5 帧为负才解除。B6 不参与官方静态图片排名。"
            )
            with gr.Row(elem_classes=["app-split"]):
                with gr.Column(scale=2):
                    with gr.Tabs():
                        with gr.Tab("上传视频分析"):
                            video_input = gr.Video(label="输入监控视频（预览限高）", height=300)
                            with gr.Accordion("高级设置", open=False):
                                video_device = gr.Dropdown(
                                    choices=[("GPU（0）", "0"), ("CPU", "cpu")], value="0", label="推理设备"
                                )
                                frame_stride = gr.Slider(1, 10, value=1, step=1, label="抽帧步长（1=每帧）")
                                max_frames = gr.Slider(30, 1200, value=300, step=30, label="最多处理帧数")
                                gr.Markdown(
                                    "<div class='hint-text'>抽帧步长与最多处理帧数只影响处理覆盖范围与速度，"
                                    "不是模型阈值，也不会改变逐帧判定结果。"
                                    "浏览器无法直接预览的格式（如手机 HEVC、AVI）上传后会自动转为 "
                                    "H.264 预览副本再分析。</div>"
                                )
                            video_button = gr.Button("运行 B6 视频预警", variant="primary", elem_classes=["run-button"])
                        with gr.Tab("实时摄像头预警"):
                            gr.Markdown(
                                "<div class='hint-text'>点击取景框开启摄像头，浏览器会请求摄像头权限；"
                                "开启后每帧自动经过 B0 三 seed 判定与 B6 状态机。"
                                "建议使用 Edge/Chrome 并允许摄像头访问。</div>"
                            )
                            live_camera = gr.Image(
                                sources=["webcam"],
                                streaming=True,
                                type="numpy",
                                label="实时摄像头",
                                height=260,
                            )
                            with gr.Row():
                                live_start = gr.Button("开始实时检测（新会话）", variant="primary", elem_classes=["run-button"])
                                live_stop = gr.Button("停止并导出结果")
                with gr.Column(scale=3, elem_classes=["demo-card"]):
                    gr.HTML("<div class='card-title'>实时状态与结果</div>")
                    live_badge = gr.HTML(
                        value=ui_theme.idle_badge_html(
                            "实时判定", "上传视频或开启摄像头后，这里将实时显示火情检测状态"
                        )
                    )
                    video_status = gr.Textbox(
                        value=IDLE_VIDEO_STATUS,
                        label="执行状态",
                        interactive=False,
                    )
                    live_preview = gr.Image(
                        label="最新标注帧（分析/直播过程中滚动更新）",
                        height=260,
                    )
                    video_output = gr.Video(label="最终标注视频（B0 检测框 + B6 报警状态）", height=340)
            video_summary = gr.JSON(label="视频报警摘要", elem_classes=["app-json"])
            with gr.Accordion("审计与导出（报警时间轴）", open=False):
                with gr.Row():
                    timeline_csv = gr.File(label="报警时间轴 CSV")
                    timeline_jsonl = gr.File(label="完整审计 JSONL")
            monitor_state = gr.State(None)
            video_input.upload(
                fn=ensure_browser_playable_video,
                inputs=video_input,
                outputs=video_input,
                show_progress="hidden",
            )
            video_button.click(
                fn=video_demo_flow,
                inputs=[video_input, video_device, frame_stride, max_frames, threshold_slider],
                outputs=[video_status, live_badge, live_preview, video_output,
                         video_summary, timeline_csv, timeline_jsonl],
            )
            live_start.click(
                fn=live_start_session,
                inputs=[video_device, threshold_slider],
                outputs=[monitor_state, video_status, live_badge],
            )
            live_camera.stream(
                fn=live_stream_frame,
                inputs=[live_camera, monitor_state, video_device],
                outputs=[live_preview, live_badge, monitor_state, video_status],
                stream_every=0.1,
                show_progress="hidden",
            )
            live_stop.click(
                fn=live_stop_session,
                inputs=[monitor_state],
                outputs=[video_output, video_summary, timeline_csv, timeline_jsonl,
                         video_status, monitor_state, live_badge],
            )
    return app


def health_check(server_name: str, server_port: int, timeout: float = 5.0) -> dict:
    """Probe the running demo over HTTP so shell scripts can verify it is alive."""
    import urllib.error
    import urllib.request

    url = f"http://{server_name}:{server_port}/"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            healthy = response.status == 200
            return {"ok": healthy, "url": url, "status": response.status}
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return {"ok": False, "url": url, "status": None, "error": str(exc)}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-name", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--health-check", action="store_true", help="探测服务是否存活后退出，不启动新服务")
    args = parser.parse_args()

    if args.health_check:
        result = health_check(args.server_name, args.server_port)
        print(json.dumps(result, ensure_ascii=False))
        raise SystemExit(0 if result["ok"] else 1)

    app = build_app()
    try:
        app.launch(server_name=args.server_name, server_port=args.server_port, share=args.share)
    except OSError as exc:
        logger.error(
            "演示服务启动失败（端口 %s 可能已被占用或不可监听）：%s。"
            "请先用 `--health-check` 确认端口状态，关闭旧进程或改用 --server-port 指定空闲端口。",
            args.server_port,
            exc,
        )
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
