"""UI-layer contract tests for the school-selection Gradio demo.

These guard the presentation refactor: component structure builds without
weights, the display wrapper keeps its arity, empty inputs still surface
Chinese warnings, and the live-callback arities (3/4/7) are unchanged.
Inference-dependent tests are skipped automatically when the N3 weights are
absent, mirroring the other school-selection suites.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.school_selection import gradio_app, ui_theme

PROJECT_ROOT = Path(gradio_app.__file__).resolve().parents[2]
POSITIVE_IMAGE = PROJECT_ROOT / "data/npu_smoke/images/20250526_firesmoke_00021.jpg"


def _weights_available() -> bool:
    try:
        config = json.loads(gradio_app.DEFAULT_CONFIG.read_text(encoding="utf-8"))
        paths = config["model_paths"]
    except Exception:
        return False
    if isinstance(paths, dict):
        candidates = list(paths.values())
    else:
        candidates = list(paths)
    return all(
        (PROJECT_ROOT / str(path)).exists() or Path(str(path)).exists()
        for path in candidates
    )


WEIGHTS_SKIP = pytest.mark.skipif(not _weights_available(), reason="N3 weights not available")


def test_build_app_constructs_without_weights():
    import gradio as gr

    app = gradio_app.build_app()
    assert isinstance(app, gr.Blocks)
    assert app.title == "火灾视觉预警系统"
    tabs = [block for block in app.blocks.values() if type(block).__name__ == "Tab"]
    assert len(tabs) >= 2  # 单图检测 + B6 视频分级预警（B6 内还有二级页签）


def test_ui_theme_badge_keeps_text_contract():
    badge = ui_theme.live_badge_html(
        {"b6_state": "ALARM", "b0_positive": 3, "processed": 7, "window_positives": 3}
    )
    assert "B0正帧" in badge
    assert "B6 ALARM" in badge
    assert "检测到火情" in badge
    idle = ui_theme.live_badge_html(None, prefix="实时判定")
    assert "等待" in idle


def test_ui_theme_threshold_formatting_matches_frozen_value():
    ensemble = 0.6011065443356832
    frozen_threshold = 0.03267567345
    record = {
        "final_label": 1,
        "global_seed_scores": [ensemble, ensemble, ensemble],
        "global_ensemble_score": ensemble,
        "threshold_distance": ensemble - frozen_threshold,
        "positive_votes": 3,
        "research_route_recommended": False,
        "global_seed_ids": [20260721, 20260722, 20260723],
        "latency_ms": {"total_batch_share": 1234.0},
    }
    metrics = ui_theme.score_metrics_html(record)
    assert "0.6011" in metrics
    assert "0.0327" in metrics  # 由 record 字段还原出的冻结阈值
    assert "3/3" in metrics
    bars = ui_theme.seed_bars_html(record)
    assert "冻结阈值" in bars


def test_live_callbacks_keep_return_arity():
    monitor, status, badge = gradio_app.live_start_session("cpu")
    assert status
    assert badge
    assert hasattr(monitor, "process_frame")

    passthrough = gradio_app.live_stream_frame(None, None, "cpu")
    assert len(passthrough) == 4

    stopped = gradio_app.live_stop_session(None)
    assert len(stopped) == 7
    assert "当前没有进行中的实时会话" in stopped[4]


def test_infer_for_demo_empty_input_returns_four_updates():
    import gradio as gr

    with pytest.warns(UserWarning):
        results = gradio_app.infer_for_demo("", "cpu")
    assert len(results) == 4
    assert all(isinstance(item, dict) and item.get("__type__") == "update" for item in results)


def test_infer_for_demo_ui_empty_input_returns_seven_updates():
    import gradio as gr

    with pytest.warns(UserWarning):
        results = gradio_app.infer_for_demo_ui("", "cpu")
    assert len(results) == 7
    assert all(isinstance(item, dict) and item.get("__type__") == "update" for item in results)


def test_threshold_notice_and_hint_html():
    frozen = gradio_app.FROZEN_THRESHOLD
    assert gradio_app.ui_theme.threshold_notice_html(None, frozen) == ""
    assert gradio_app.ui_theme.threshold_notice_html(frozen, frozen) == ""
    deviated = gradio_app.ui_theme.threshold_notice_html(0.5, frozen)
    assert "≠ 冻结阈值" in deviated and "恢复冻结值" in deviated

    hint_ok = gradio_app.ui_theme.threshold_hint_html(frozen, frozen)
    assert "已偏离" not in hint_ok and "等于冻结值" in hint_ok
    hint_dev = gradio_app.ui_theme.threshold_hint_html(0.5, frozen)
    assert "已偏离冻结值" in hint_dev


def test_active_threshold_persistence_roundtrip(tmp_path, monkeypatch):
    override_path = tmp_path / "ui_settings.json"
    monkeypatch.setattr(gradio_app, "THRESHOLD_OVERRIDE_PATH", override_path)
    assert gradio_app.load_active_threshold() == gradio_app.FROZEN_THRESHOLD
    gradio_app.save_active_threshold(0.25)
    assert override_path.exists()
    assert gradio_app.load_active_threshold() == 0.25
    gradio_app.reset_threshold()
    assert gradio_app.load_active_threshold() == gradio_app.FROZEN_THRESHOLD
    stored = json.loads(override_path.read_text(encoding="utf-8"))
    assert stored["active_threshold"] == gradio_app.FROZEN_THRESHOLD
    assert stored["frozen_threshold"] == gradio_app.FROZEN_THRESHOLD


def test_threshold_override_marks_deviated_labels_in_display_helpers():
    record = {
        "final_label": 0,
        "global_seed_scores": [0.5, 0.4, 0.3],
        "global_ensemble_score": 0.4,
        "threshold_distance": 0.3,  # threshold used = 0.7
        "positive_votes": 0,
        "research_route_recommended": False,
        "global_seed_ids": [20260721, 20260722, 20260723],
        "latency_ms": {"total_batch_share": 100.0},
    }
    frozen = 0.03267567345
    metrics = ui_theme.score_metrics_html(record, frozen=frozen)
    assert "判定阈值（≠ 冻结 0.0327）" in metrics and "0.7000" in metrics
    bars = ui_theme.seed_bars_html(record, frozen=frozen)
    assert "已偏离冻结阈值" in bars
    plain = ui_theme.score_metrics_html(record)
    assert "冻结阈值" in plain and "判定阈值（≠" not in plain


def test_live_start_session_applies_threshold_override():
    monitor, status, badge = gradio_app.live_start_session("cpu", demo_threshold=0.9)
    try:
        assert monitor.config["image_threshold"] == 0.9
        assert status
    finally:
        if not monitor._finalized:
            monitor.finalize()
    # 不传参时保持冻结阈值
    monitor2, _, _ = gradio_app.live_start_session("cpu")
    try:
        assert monitor2.config["image_threshold"] == gradio_app.FROZEN_THRESHOLD
    finally:
        if not monitor2._finalized:
            monitor2.finalize()


@WEIGHTS_SKIP
def test_video_flow_threshold_override_suppresses_fire():
    video = PROJECT_ROOT / ".agent_tmp/ui_optimize_20260829/assets/state_machine_h264.mp4"
    if not video.exists():
        pytest.skip("state-machine demo video unavailable")
    # 冻结阈值下该视频有 6 个 B0 正帧并触发 ALARM；阈值 0.9 时应全部判负
    outputs = list(gradio_app.video_demo_flow(str(video), "cpu", 1, 300, 0.9))
    assert len(outputs) >= 1
    final = outputs[-1]
    assert len(final) == 7
    summary = final[4]
    assert summary["B0正帧数"] == 0
    assert summary["是否进入ALARM"] is False
    assert summary["最终状态"] == "CLEAR"


@WEIGHTS_SKIP
def test_infer_for_demo_returns_four_valid_items():
    from PIL import Image

    annotated, summary, record, submission_path = gradio_app.infer_for_demo(
        str(POSITIVE_IMAGE), "cpu"
    )
    assert isinstance(annotated, Image.Image)
    assert isinstance(summary, dict)
    assert isinstance(record, dict)
    assert Path(submission_path).is_file()
    assert json.loads(Path(submission_path).read_text(encoding="utf-8"))


@WEIGHTS_SKIP
def test_infer_for_demo_ui_formats_display_from_record():
    from PIL import Image

    results = gradio_app.infer_for_demo_ui(str(POSITIVE_IMAGE), "cpu")
    assert len(results) == 7
    annotated, verdict_html, score_panel, notice, summary, record, submission_path = results
    assert isinstance(annotated, Image.Image)
    assert "检测到火情" in verdict_html and "FIRE" in verdict_html
    assert notice == ""  # 默认冻结阈值，无偏离警告
    assert "集成分数" in score_panel and "冻结阈值" in score_panel
    assert "Seed" in score_panel  # 三 seed 图例
    assert summary["主判定"] == "有火"
    assert record["final_label"] == 1
    assert Path(submission_path).is_file()


@WEIGHTS_SKIP
def test_infer_for_demo_ui_threshold_override_changes_verdict_and_warns():
    results = gradio_app.infer_for_demo_ui(str(POSITIVE_IMAGE), "cpu", demo_threshold=0.7)
    _, verdict_html, score_panel, notice, _, record, _ = results
    assert record["final_label"] == 0  # 0.6011 < 0.7 → 无火
    assert "未检测到火情" in verdict_html and "NO FIRE" in verdict_html
    assert "≠ 冻结阈值" in notice and "恢复冻结值" in notice
    assert "判定阈值（≠ 冻结" in score_panel  # 分数条区域诚实标注当前阈值


@WEIGHTS_SKIP
def test_infer_for_demo_ui_clear_verdict_for_negative_image():
    negative = PROJECT_ROOT / ".agent_tmp/ui_optimize_20260829/assets/negative_clear_AoF00008.jpg"
    if not negative.exists():
        pytest.skip("demo negative asset unavailable")
    results = gradio_app.infer_for_demo_ui(str(negative), "cpu")
    verdict_html, record = results[1], results[5]
    assert record["final_label"] == 0
    assert "未检测到火情" in verdict_html and "NO FIRE" in verdict_html


# ---------------------------------------------------------------------------
# B6 上传兜底：浏览器无法解码的视频自动转 H.264 预览副本
# ---------------------------------------------------------------------------

def _write_mp4v_video(path, frames=6, size=(64, 48)):
    import cv2
    import numpy as np

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 12, size)
    assert writer.isOpened()
    for i in range(frames):
        writer.write(np.full((size[1], size[0], 3), i * 20, dtype=np.uint8))
    writer.release()


def test_fourcc_and_passthrough_for_missing_file(tmp_path):
    video = tmp_path / "clip.mp4"
    _write_mp4v_video(video)
    # cv2 后端可能把 mp4v 报为 FMP4，关键是它不属于浏览器可解码集合
    assert gradio_app._video_fourcc(str(video)) not in gradio_app._BROWSER_SAFE_FOURCC

    # 缺失/无法打开的文件必须原样放行（返回 gr.update()），且绝不抛异常
    missing = gradio_app.ensure_browser_playable_video(str(tmp_path / "nope.mp4"))
    assert not isinstance(missing, str)  # 未产生新文件路径


def test_ensure_browser_playable_transcodes_mp4v(tmp_path):
    import cv2

    if gradio_app._ffmpeg_exe() is None:
        pytest.skip("ffmpeg unavailable")
    video = tmp_path / "clip.mp4"
    _write_mp4v_video(video, frames=6)

    result = gradio_app.ensure_browser_playable_video(str(video))
    assert isinstance(result, str) and result.endswith("_h264.mp4")
    converted = Path(result)
    assert converted.is_file()
    assert gradio_app._video_fourcc(result) in gradio_app._BROWSER_SAFE_FOURCC

    cap = cv2.VideoCapture(result)
    assert cap.isOpened()
    count = 0
    while cap.read()[0]:
        count += 1
    cap.release()
    assert count == 6  # 帧数保持一致


def test_transcode_failure_falls_back_to_original(tmp_path):
    junk = tmp_path / "broken.mp4"
    junk.write_bytes(b"not a video at all")
    result = gradio_app.ensure_browser_playable_video(str(junk))
    # 转码失败时返回 gr.update()，保留原上传值，绝不让上传进入错误态
    assert not isinstance(result, str)  # 未产生新文件路径
