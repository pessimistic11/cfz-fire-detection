"""Live webcam fire-monitor tests: authoritative B0 path with the frozen B6 rules."""
from __future__ import annotations

import csv
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.school_selection.live_infer import LiveFireMonitor


WIDTH, HEIGHT = 64, 48

ROUTING = {
    "threshold_margin": 0.025,
    "seed_spread_min": 0.12,
    "small_box_area_ratio_max": 0.01,
}


def make_config(tmp_path: Path) -> dict:
    stub_dir = tmp_path / "live_stub_weights"
    stub_dir.mkdir(exist_ok=True)
    paths = []
    for index in range(3):
        stub = stub_dir / f"stub_{index}.pt"
        stub.touch()
        paths.append(str(stub))
    return {
        "model_paths": paths,
        "seeds": [1, 2, 3],
        "ensemble_weights": [1 / 3] * 3,
        "image_threshold": 0.5,
        "imgsz": 640,
        "minimum_saved_confidence": 0.001,
        "routing": ROUTING,
    }


def frame_bgr(index: int) -> np.ndarray:
    frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    frame[:, :, 0] = 20 + index
    frame[10:20, 20:30] = (0, 255 * (index % 2), 255)
    return frame


class _Boxes:
    """Minimal ultralytics Boxes stand-in: len() plus detached xyxy/conf chains."""

    def __init__(self, xyxy_list, conf_list):
        self.xyxy = SimpleNamespace(
            detach=lambda: SimpleNamespace(cpu=lambda: SimpleNamespace(tolist=lambda: xyxy_list)))
        self.conf = SimpleNamespace(
            detach=lambda: SimpleNamespace(cpu=lambda: SimpleNamespace(tolist=lambda: conf_list)))

    def __len__(self) -> int:
        return len(self.xyxy.detach().cpu().tolist())


def factory(label_high: bool):
    """Stub YOLO: returns a high-confidence box (fire) or nothing per frame."""

    def predict(*, source, imgsz, conf, device, verbose, stream):
        results = []
        for _ in source:
            if label_high:
                results.append(SimpleNamespace(orig_shape=(HEIGHT, WIDTH),
                                               boxes=_Boxes([[10.0, 10.0, 40.0, 40.0]], [0.9])))
            else:
                results.append(SimpleNamespace(orig_shape=(HEIGHT, WIDTH), boxes=None))
        return results

    return SimpleNamespace(predict=predict)


def test_live_session_transitions_and_exports(tmp_path):
    config = make_config(tmp_path)
    monitor = LiveFireMonitor(config=config, device="cpu", model_factory=lambda _p: factory(True),
                              session_root=tmp_path / "live_sessions")

    # Five positive frames in a row must reach ALARM on the third (3-of-5 rule).
    states = []
    for index in range(5):
        result = monitor.process_frame(frame_bgr(index))
        states.append(result["live"]["b6_state"])
        assert isinstance(result["frame_rgb"], np.ndarray) and result["frame_rgb"].ndim == 3
    assert states == ["PREALARM", "PREALARM", "ALARM", "ALARM", "ALARM"]

    # Five negative frames must clear the alarm (release hysteresis).
    monitor.model_factory = lambda _p: factory(False)
    for index in range(5):
        result = monitor.process_frame(frame_bgr(100 + index))
    assert result["live"]["b6_state"] == "CLEAR"
    assert result["live"]["processed"] == 10
    assert result["live"]["b0_positive"] == 5

    summary, timeline_csv, timeline_jsonl, video_path = monitor.finalize()
    assert summary["处理帧数"] == 10
    assert summary["B0正帧数"] == 5
    assert summary["是否进入ALARM"] is True
    assert summary["最终状态"] == "CLEAR"
    assert "CLEAR->PREALARM" in summary["状态切换"] and "PREALARM->ALARM" in summary["状态切换"]
    assert summary["来源"] == "实时摄像头"
    assert timeline_csv is not None and timeline_csv.stat().st_size > 0
    assert timeline_jsonl.stat().st_size > 0
    rows = list(csv.DictReader(timeline_csv.read_text(encoding="utf-8-sig").splitlines()))
    assert len(rows) == 10
    assert video_path is not None and video_path.is_file() and video_path.stat().st_size > 0
    # recorded video decodes and matches the processed frame count (10 fps export)
    capture = cv2.VideoCapture(str(video_path))
    decoded = 0
    while capture.read()[0]:
        decoded += 1
    capture.release()
    assert decoded == 10


def test_mixed_size_frames_are_still_recorded(tmp_path):
    """Frontend frame sizes may vary; the recording must never silently drop them."""
    config = make_config(tmp_path)
    monitor = LiveFireMonitor(config=config, device="cpu", model_factory=lambda _p: factory(False),
                              session_root=tmp_path / "live_sessions")
    monitor.process_frame(frame_bgr(0))                     # 48x64
    monitor.process_frame(cv2.resize(frame_bgr(1), (96, 72)))  # different size
    summary, _, _, video_path = monitor.finalize()
    assert video_path is not None and video_path.stat().st_size > 0
    capture = cv2.VideoCapture(str(video_path))
    decoded = 0
    while capture.read()[0]:
        decoded += 1
    capture.release()
    assert decoded == 2


def test_finalize_twice_is_rejected(tmp_path):
    config = make_config(tmp_path)
    monitor = LiveFireMonitor(config=config, device="cpu", model_factory=lambda _p: factory(False),
                              session_root=tmp_path / "live_sessions")
    monitor.process_frame(frame_bgr(0))
    monitor.finalize()
    with pytest.raises(RuntimeError):
        monitor.finalize()
    with pytest.raises(RuntimeError):
        monitor.process_frame(frame_bgr(1))


def test_session_without_recording_returns_no_video(tmp_path):
    config = make_config(tmp_path)
    monitor = LiveFireMonitor(config=config, device="cpu", model_factory=lambda _p: factory(False),
                              record_video=False, session_root=tmp_path / "live_sessions")
    monitor.process_frame(frame_bgr(0))
    summary, timeline_csv, timeline_jsonl, video_path = monitor.finalize()
    assert video_path is None
    assert timeline_csv is not None
    assert summary["输出编码"] is None
