"""Live webcam fire monitoring: authoritative B0 per frame plus the frozen B6 state.

`LiveFireMonitor` wraps one live session. Each camera frame goes through the
same B0 three-seed inference (via a temporary JPEG so the authoritative
run_b0 code path is reused verbatim) and the frozen TemporalAlarm rules.
"""
from __future__ import annotations

import csv
import json
import logging
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from PIL import Image

from scripts.school_selection.temporal_alarm import TemporalAlarm
from scripts.school_selection.unified_infer import run_b0
from scripts.school_selection.video_infer import draw_temporal_overlay, render_record, transcode_to_h264


logger = logging.getLogger("school_demo")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LIVE_SESSION_ROOT = PROJECT_ROOT / "runs" / "school_selection_20260826" / "stage6" / "live_sessions"


class LiveFireMonitor:
    """One live session: state machine, counters, timeline, optional MP4."""

    def __init__(
        self,
        *,
        config: dict,
        device: str,
        model_factory: Callable[[str], object],
        record_video: bool = True,
        session_root: Path | None = None,
    ):
        self.config = config
        self.device = device
        self.model_factory = model_factory
        self.record_video = record_video
        root = Path(session_root) if session_root is not None else LIVE_SESSION_ROOT
        self.session_dir = root / uuid.uuid4().hex
        self.frame_dir = self.session_dir / "frames"
        self.frame_dir.mkdir(parents=True, exist_ok=True)
        self.alarm = TemporalAlarm()
        self.timeline: list[dict] = []
        self.counter = 0
        self.b0_seconds = 0.0
        self.started_monotonic = time.perf_counter()
        self.raw_video = self.session_dir / "b6_live_raw.mp4"
        self.output_video = self.session_dir / "b6_live.mp4"
        self._writer: cv2.VideoWriter | None = None
        self._writer_size: tuple[int, int] | None = None
        self._finalized = False
        # Stream events and the stop event may run concurrently; the lock keeps
        # writer release, the state machine and the timeline mutually consistent.
        self._lock = threading.Lock()

    def process_frame(self, frame_bgr: np.ndarray) -> dict:
        """Run B0 + B6 on one camera frame (BGR, cv2 convention)."""
        if self._finalized:
            raise RuntimeError("session already finalized")
        if frame_bgr is None or frame_bgr.ndim != 3:
            raise ValueError("live frame must be a 3-channel array")
        self.counter += 1
        frame_path = self.frame_dir / f"live_{self.counter:06d}.jpg"
        Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)).save(frame_path, quality=95)

        started = time.perf_counter()
        records = run_b0([frame_path], self.config, self.device, model_factory=self.model_factory)
        self.b0_seconds += time.perf_counter() - started
        record = records[0]

        timestamp = time.perf_counter() - self.started_monotonic
        with self._lock:
            if self._finalized:
                raise RuntimeError("session already finalized")
            event = self.alarm.update(
                int(record["final_label"]), frame_index=self.counter - 1, timestamp_seconds=timestamp
            )
            event.update({
                "file_name": record["file_name"],
                "b0_ensemble_score": float(record["global_ensemble_score"]),
                "b0_positive_votes": int(record["positive_votes"]),
                "b0_research_route_recommended": bool(record["research_route_recommended"]),
            })
            self.timeline.append(event)
            annotated_rgb = np.asarray(render_record(frame_path, record))
            overlay_bgr = draw_temporal_overlay(cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR), event)
            self._write_frame(overlay_bgr)

        return {
            "frame_rgb": cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB),
            "live": self._live_stats(),
            "event": event,
        }

    def _write_frame(self, overlay_bgr: np.ndarray) -> None:
        if not self.record_video:
            return
        height, width = overlay_bgr.shape[:2]
        if self._writer is None:
            self._writer = cv2.VideoWriter(
                str(self.raw_video), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (width, height)
            )
            self._writer_size = (width, height)
            if not self._writer.isOpened():
                logger.error("实时录像 writer 打开失败，本会话不录像：%s", self.raw_video)
                self._writer = None
                self.record_video = False
                return
        if (width, height) != self._writer_size:
            logger.info(
                "实时帧尺寸变化 %s -> %s，缩放后写入录像", self._writer_size, (width, height)
            )
            overlay_bgr = cv2.resize(overlay_bgr, self._writer_size)
        self._writer.write(overlay_bgr)

    def _live_stats(self) -> dict:
        return {
            "processed": len(self.timeline),
            "b0_positive": sum(item["frame_label"] for item in self.timeline),
            "b6_state": self.alarm.state,
            "window_positives": self.timeline[-1]["window_positive_count"] if self.timeline else 0,
        }

    def finalize(self) -> tuple[dict, Path | None, Path | None, Path | None]:
        """Close the session: export timeline/summary and transcode the recording."""
        with self._lock:
            if self._finalized:
                raise RuntimeError("session already finalized")
            self._finalized = True
            if self._writer is not None:
                self._writer.release()
                self._writer = None

        video_path = None
        summary_note = None
        if self.record_video and self.raw_video.is_file() and self.raw_video.stat().st_size > 0:
            try:
                transcode_to_h264(self.raw_video, self.output_video)
                self.raw_video.unlink(missing_ok=True)
                video_path = self.output_video
            except RuntimeError as exc:
                # Never lose the timeline because the recording failed; surface why.
                logger.error("实时录像转码失败：%s", exc)
                summary_note = f"录像导出失败：{exc}"
        else:
            summary_note = "本会话未录制视频（无帧或录像关闭）"

        timeline_jsonl = self.session_dir / "timeline.jsonl"
        with timeline_jsonl.open("w", encoding="utf-8") as handle:
            for event in self.timeline:
                handle.write(json.dumps(event, ensure_ascii=False) + "\n")
        timeline_csv = self.session_dir / "timeline.csv"
        if self.timeline:
            csv_rows = [{**event, "window": "".join(map(str, event["window"]))} for event in self.timeline]
            with timeline_csv.open("w", encoding="utf-8-sig", newline="") as handle:
                dict_writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
                dict_writer.writeheader()
                dict_writer.writerows(csv_rows)
        else:
            timeline_csv = None

        alarm_summary = self.alarm.summary()
        summary = {
            "决策权威": "B0_N3_three_seed + B6_temporal_state",
            "来源": "实时摄像头",
            "会话时长秒": round(time.perf_counter() - self.started_monotonic, 2),
            "处理帧数": len(self.timeline),
            "B0正帧数": sum(item["frame_label"] for item in self.timeline),
            "是否进入ALARM": alarm_summary["first_alarm_seconds"] is not None,
            "首次报警秒": alarm_summary["first_alarm_seconds"],
            "最终状态": alarm_summary["final_state"],
            "状态切换": [event["transition"] for event in self.timeline if event["transition"]],
            "平均B0推理毫秒每帧": (
                self.b0_seconds * 1000.0 / len(self.timeline) if self.timeline else None
            ),
            "输出编码": "H.264 (yuv420p, faststart)" if video_path else None,
            "录像状态": summary_note,
            "声明边界": "实时摄像头仅用于演示展示，不参与官方静态图片F1排名",
        }
        (self.session_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if self.frame_dir.exists():
            shutil.rmtree(self.frame_dir, ignore_errors=True)
        return summary, timeline_csv, timeline_jsonl, video_path
