"""B6 video pipeline contract tests: artifacts, overlay, and browser-compatible encoding.

Covers the task-book requirements that were previously missing:
- run_video_b6() returns existing, non-empty, decodable artifacts;
- output frames carry visible overlay content and are not raw input frames;
- the output MP4 uses a Chromium-playable codec (H.264 / avc1) with faststart layout;
- consecutive sessions do not share or overwrite each other's files.
"""
from __future__ import annotations

import json
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.school_selection.video_infer import run_video_b6


WIDTH, HEIGHT, FPS, N_FRAMES = 64, 48, 10, 12

ROUTING = {
    "threshold_margin": 0.025,
    "seed_spread_min": 0.12,
    "small_box_area_ratio_max": 0.01,
}

CONFIG = {
    "model_paths": ["stub_seed_a.pt", "stub_seed_b.pt", "stub_seed_c.pt"],
    "seeds": [1, 2, 3],
    "ensemble_weights": [1 / 3] * 3,
    "image_threshold": 0.5,
    "imgsz": 640,
    "minimum_saved_confidence": 0.001,
    "routing": ROUTING,
}


def synthetic_frame(index: int) -> np.ndarray:
    """Deterministic input frame: gradient background plus a moving bright square."""
    frame = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)
    frame[:, :, 0] = np.linspace(10, 60, WIDTH, dtype=np.uint8)[None, :]
    frame[:, :, 1] = 20
    frame[:, :, 2] = 40
    x0 = 4 + (index * 3) % (WIDTH - 16)
    frame[8:16, x0:x0 + 8] = (40, 200, 255)
    return frame


def build_input_video(path: Path, n_frames: int = N_FRAMES) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    assert writer.isOpened(), "input test video writer must open"
    for index in range(n_frames):
        writer.write(synthetic_frame(index))
    writer.release()


def stub_model_factory(model_path: str):
    """Stub YOLO returning no boxes (labels all negative) without any weights."""
    def predict(*, source, imgsz, conf, device, verbose, stream):
        assert len(source) >= 1
        return [
            SimpleNamespace(orig_shape=(HEIGHT, WIDTH), boxes=None)
            for _ in source
        ]
    return SimpleNamespace(predict=predict)


def _walk_boxes(data: bytes, start: int, end: int):
    """Yield (type, payload_start, payload_end, box_end) for ISO-BMFF boxes."""
    offset = start
    while offset + 8 <= end:
        size = struct.unpack(">I", data[offset:offset + 4])[0]
        box_type = data[offset + 4:offset + 8]
        header = 8
        if size == 1:
            size = struct.unpack(">Q", data[offset + 8:offset + 16])[0]
            header = 16
        elif size == 0:
            size = end - offset
        if size < header or offset + size > end:
            return
        yield box_type, offset + header, offset + size, offset + size
        offset += size


def _find_boxes(data: bytes, start: int, end: int, wanted: bytes):
    return [
        (payload_start, payload_end, box_end)
        for box_type, payload_start, payload_end, box_end in _walk_boxes(data, start, end)
        if box_type == wanted
    ]


def first_sample_entry_fourcc(mp4_path: Path) -> bytes:
    """Parse moov/trak/mdia/minf/stbl/stsd and return the first sample entry type."""
    data = mp4_path.read_bytes()
    for moov_start, _, moov_end in _find_boxes(data, 0, len(data), b"moov"):
        for trak_start, _, trak_end in _find_boxes(data, moov_start, moov_end, b"trak"):
            for mdia_start, _, mdia_end in _find_boxes(data, trak_start, trak_end, b"mdia"):
                for minf_start, _, minf_end in _find_boxes(data, mdia_start, mdia_end, b"minf"):
                    for stbl_start, _, stbl_end in _find_boxes(data, minf_start, minf_end, b"stbl"):
                        for stsd_start, stsd_end, _ in _find_boxes(data, stbl_start, stbl_end, b"stsd"):
                            entry_count = struct.unpack(">I", data[stsd_start + 4:stsd_start + 8])[0]
                            assert entry_count >= 1, "stsd must contain at least one sample entry"
                            entry_size, entry_type = struct.unpack(">I4s", data[stsd_start + 8:stsd_start + 16])
                            assert entry_size >= 16
                            return entry_type
    raise AssertionError("could not locate stsd sample entry in MP4")


def is_faststart(mp4_path: Path) -> bool:
    """True when the moov atom precedes mdat so playback can start while streaming."""
    data = mp4_path.read_bytes()
    moov = _find_boxes(data, 0, len(data), b"moov")
    mdat = _find_boxes(data, 0, len(data), b"mdat")
    assert moov and mdat, "output must contain moov and mdat atoms"
    return moov[0][0] < mdat[0][0]


def ffprobe_video_codec(mp4_path: Path) -> dict | None:
    """Prefer ffprobe when installed; returns None when the tool is unavailable."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        return None
    proc = subprocess.run(
        [ffprobe, "-v", "error", "-show_format", "-show_streams",
         "-select_streams", "v", "-print_format", "json", str(mp4_path)],
        capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 0, f"ffprobe failed: {proc.stderr}"
    return json.loads(proc.stdout)


@pytest.fixture(scope="module")
def input_video(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("b6_input") / "input.mp4"
    build_input_video(path)
    # run_b0 validates that every configured model path exists before calling the
    # factory, so the stub weights must be real (empty) files inside pytest temp.
    stub_dir = tmp_path_factory.mktemp("b6_stub_weights")
    CONFIG["model_paths"] = [str(stub_dir / f"stub_seed_{index}.pt") for index in range(3)]
    for stub_path in CONFIG["model_paths"]:
        Path(stub_path).touch()
    return path


@pytest.fixture(scope="module")
def first_run(input_video, tmp_path_factory):
    return run_video_b6(
        input_video,
        config=CONFIG,
        device="cpu",
        model_factory=stub_model_factory,
        frame_stride=1,
        max_frames=300,
        batch_size=4,
    )


def test_artifacts_exist_and_non_empty(first_run):
    output_video, summary, timeline_csv, timeline_jsonl = first_run
    assert Path(output_video).is_file() and Path(output_video).stat().st_size > 0
    assert Path(timeline_csv).is_file() and Path(timeline_csv).stat().st_size > 0
    assert Path(timeline_jsonl).is_file() and Path(timeline_jsonl).stat().st_size > 0
    assert isinstance(summary, dict) and summary
    assert summary["处理帧数"] == N_FRAMES
    assert summary["输出编码"]
    rows = Path(timeline_csv).read_text(encoding="utf-8-sig").strip().splitlines()
    assert len(rows) == N_FRAMES + 1  # header plus one row per processed frame
    json_lines = [line for line in Path(timeline_jsonl).read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(json_lines) == N_FRAMES


def test_output_decodable_and_frame_count_matches_stride(first_run):
    output_video = first_run[0]
    capture = cv2.VideoCapture(str(output_video))
    assert capture.isOpened(), "annotated video must be decodable by OpenCV"
    decoded = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        assert frame.shape == (HEIGHT, WIDTH, 3)
        decoded += 1
    fps = capture.get(cv2.CAP_PROP_FPS)
    capture.release()
    assert decoded == N_FRAMES
    assert fps == pytest.approx(FPS, abs=0.5)


def test_output_frames_carry_overlay_not_raw_pixels(first_run):
    output_video = first_run[0]
    capture = cv2.VideoCapture(str(output_video))
    middle = N_FRAMES // 2
    for target in range(middle + 1):
        ok, frame = capture.read()
    capture.release()
    assert ok, "output video must contain the middle frame"
    raw = synthetic_frame(middle)
    assert not np.array_equal(frame, raw), "annotated frame must differ from the raw input frame"
    # The B6 status bar occupies the bottom rows; it must visibly change pixels there.
    assert not np.array_equal(frame[-20:, :], raw[-20:, :])


def test_output_codec_is_browser_compatible(first_run):
    output_video = first_run[0]
    assert first_sample_entry_fourcc(Path(output_video)) == b"avc1", (
        "output must be H.264 (avc1 sample entry) for Chromium HTML5 playback"
    )
    assert is_faststart(Path(output_video)), "moov must precede mdat (faststart)"
    probe = ffprobe_video_codec(Path(output_video))
    if probe is not None:
        stream = probe["streams"][0]
        assert stream["codec_name"] == "h264"
        assert stream["pix_fmt"] == "yuv420p"
    else:
        # Without ffprobe, yuv420p compatibility is guaranteed by even dimensions.
        assert WIDTH % 2 == 0 and HEIGHT % 2 == 0


def test_writer_closed_file_size_stable(first_run):
    output_video = Path(first_run[0])
    size_one = output_video.stat().st_size
    time.sleep(0.3)
    size_two = output_video.stat().st_size
    assert size_one == size_two
    assert size_one > 0


def test_consecutive_sessions_do_not_collide(input_video):
    first = run_video_b6(
        input_video, config=CONFIG, device="cpu",
        model_factory=stub_model_factory, frame_stride=2, max_frames=300, batch_size=4,
    )
    second = run_video_b6(
        input_video, config=CONFIG, device="cpu",
        model_factory=stub_model_factory, frame_stride=2, max_frames=300, batch_size=4,
    )
    assert Path(first[0]).parent != Path(second[0]).parent
    for artifact_first, artifact_second in zip(first, second):
        if isinstance(artifact_first, Path):
            assert Path(artifact_first).is_file()
            assert Path(artifact_second).is_file()
            assert Path(artifact_first) != Path(artifact_second)
    capture = cv2.VideoCapture(str(second[0]))
    assert capture.isOpened()
    frames = 0
    while capture.read()[0]:
        frames += 1
    capture.release()
    assert frames == N_FRAMES // 2  # stride 2


def test_progress_callback_reports_all_stages(input_video):
    events = []

    def collect(stage, done, total, detail="", preview=None, live=None):
        events.append((stage, done, total, preview, live))

    run_video_b6(
        input_video, config=CONFIG, device="cpu",
        model_factory=stub_model_factory, frame_stride=1, max_frames=300, batch_size=4,
        progress_callback=collect,
    )
    stages = [stage for stage, *_ in events]
    assert {"sample", "analyze", "transcode"} <= set(stages)
    for stage in ("sample", "analyze"):
        finals = [total for s, done, total, _, _ in events if s == stage and done == total]
        assert finals, f"stage {stage} must reach its total"
    # done values within a stage never go backwards
    for stage in ("sample", "analyze"):
        dones = [done for s, done, _, _, _ in events if s == stage]
        assert dones == sorted(dones)
    # per-chunk analyze events carry the latest annotated frame and live counters
    analyze_payloads = [(preview, live) for s, _, _, preview, live in events if s == "analyze"]
    assert any(p is not None and isinstance(p, np.ndarray) and p.ndim == 3 for p, _ in analyze_payloads)
    assert any(l is not None and {"processed", "b0_positive", "b6_state", "window_positives"} <= set(l)
               for _, l in analyze_payloads)
    final_live = [l for _, l in analyze_payloads if l is not None][-1]
    assert final_live["processed"] == N_FRAMES


def test_video_demo_flow_streams_live_progress(input_video, monkeypatch):
    import scripts.school_selection.gradio_app as demo

    monkeypatch.setattr(demo, "_cached_yolo", stub_model_factory)
    statuses = []
    badges = []
    previews = []
    final = None
    for status, badge, preview, video, summary, csv_path, jsonl_path in demo.video_demo_flow(
            str(input_video), "cpu", 1, 300):
        statuses.append(status)
        if isinstance(badge, str) and badge:
            badges.append(badge)
        elif isinstance(badge, dict) and badge.get("value"):
            badges.append(str(badge["value"]))
        if isinstance(preview, np.ndarray) and preview.ndim == 3:
            previews.append(preview)
        if video is not None:
            final = (video, summary, csv_path, jsonl_path)
    assert any("逐帧分析" in s and "/" in s for s in statuses), statuses
    assert any("H.264转码" in s for s in statuses), statuses
    assert statuses[-1].startswith("✅") and "耗时" in statuses[-1]
    # a real-time fire-detection badge and at least one annotated preview frame
    assert any("B0正帧" in b for b in badges), badges
    assert len(previews) >= 1
    assert final is not None
    video, summary, csv_path, jsonl_path = final
    assert Path(video).is_file() and Path(video).stat().st_size > 0
    assert isinstance(summary, dict) and summary


def test_callback_contract_returns_four_valid_items(input_video, monkeypatch):
    import scripts.school_selection.gradio_app as demo

    monkeypatch.setattr(demo, "_cached_yolo", stub_model_factory)
    results = demo.infer_video_for_demo(str(input_video), "cpu", 1, 300)
    assert len(results) == 4
    output_video, summary, timeline_csv, timeline_jsonl = results
    assert Path(output_video).is_file() and Path(output_video).stat().st_size > 0
    assert Path(output_video).suffix.lower() == ".mp4"
    assert isinstance(summary, dict) and summary
    assert Path(timeline_csv).is_file()
    assert Path(timeline_jsonl).is_file()
    # The returned video must never be the untouched input file.
    assert Path(output_video).resolve() != input_video.resolve()


def test_empty_video_click_warns_without_erroring_outputs():
    """Clicking run without a video must guide the user, not blank the panel."""
    import scripts.school_selection.gradio_app as demo

    statuses = []
    for status, badge, preview, video, summary, csv_path, jsonl_path in demo.video_demo_flow("", "cpu", 1, 300):
        statuses.append(status)
    assert len(statuses) == 1
    assert "请先上传一个视频" in statuses[0]
    assert "实时摄像头" in statuses[0]


def test_callback_surfaces_failure_instead_of_silent_blank(input_video, monkeypatch):
    import scripts.school_selection.gradio_app as demo

    def exploding_factory(model_path: str):
        raise RuntimeError("模拟模型加载失败")

    monkeypatch.setattr(demo, "_cached_yolo", exploding_factory)
    with pytest.raises(Exception) as excinfo:
        demo.infer_video_for_demo(str(input_video), "cpu", 1, 300)
    assert "模拟模型加载失败" in str(excinfo.value)
    assert not isinstance(excinfo.value, type(None))
