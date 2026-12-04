"""B6 video inference: authoritative B0 frames plus a 3-of-5 temporal alarm state."""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from PIL import Image

from scripts.school_selection.temporal_alarm import TemporalAlarm
from scripts.school_selection.unified_infer import run_b0
from scripts.school_selection.visualization import render_record


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SESSION_ROOT = PROJECT_ROOT / "runs" / "school_selection_20260826" / "stage6" / "video_sessions"

OUTPUT_CODEC_LABEL = "H.264 (yuv420p, faststart)"


STATE_COLORS = {
    "CLEAR": (39, 174, 96),
    "PREALARM": (0, 165, 255),
    "ALARM": (43, 57, 192),
}


def draw_temporal_overlay(frame_bgr: np.ndarray, event: dict) -> np.ndarray:
    canvas = frame_bgr.copy()
    height, width = canvas.shape[:2]
    bar_height = max(44, round(height * 0.09))
    color = STATE_COLORS[event["state"]]
    cv2.rectangle(canvas, (0, height - bar_height), (width, height), color, thickness=-1)
    window_text = "".join(str(value) for value in event["window"])
    text = (
        f"B6 {event['state']} | window={window_text:<5} | positives={event['window_positive_count']}/5 "
        f"| negative_streak={event['consecutive_negatives']}"
    )
    cv2.putText(
        canvas,
        text,
        (8, height - max(12, bar_height // 3)),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.45, min(width, height) / 1000.0),
        (255, 255, 255),
        thickness=max(1, round(min(width, height) / 500)),
        lineType=cv2.LINE_AA,
    )
    return canvas


def resolve_ffmpeg() -> Path:
    """Locate an ffmpeg executable able to encode H.264 for browser playback.

    Order: B6_FFMPEG_PATH override, bundled imageio-ffmpeg binary, system PATH.
    Raises a user-actionable error when none is available.
    """
    candidates: list[Path] = []
    override = os.environ.get("B6_FFMPEG_PATH")
    if override:
        candidates.append(Path(override))
    try:
        import imageio_ffmpeg

        candidates.append(Path(imageio_ffmpeg.get_ffmpeg_exe()))
    except ImportError:
        pass
    on_path = shutil.which("ffmpeg")
    if on_path:
        candidates.append(Path(on_path))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise RuntimeError(
        "未找到可用的 ffmpeg，无法生成浏览器可播放的H.264视频。"
        "请在演示环境中执行 pip install imageio-ffmpeg，"
        "或设置环境变量 B6_FFMPEG_PATH 指向 ffmpeg.exe 后重试。"
    )


def transcode_to_h264(raw_path: Path, final_path: Path) -> dict:
    """Transcode the OpenCV intermediate to H.264/yuv420p MP4 with faststart.

    Writes to a .part file and atomically renames only after ffmpeg exits 0 and
    the output is non-empty, so the callback can never serve a half-written file.
    """
    ffmpeg = resolve_ffmpeg()
    part_path = final_path.with_suffix(".mp4.part")
    command = [
        str(ffmpeg), "-y", "-loglevel", "error", "-i", str(raw_path),
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "23",
        "-movflags", "+faststart", "-f", "mp4", "-an", str(part_path),
    ]
    completed = subprocess.run(command, capture_output=True, text=True)
    failed = (
        completed.returncode != 0
        or not part_path.is_file()
        or part_path.stat().st_size == 0
    )
    if failed:
        part_path.unlink(missing_ok=True)
        stderr_tail = (completed.stderr or "").strip()[-800:]
        raise RuntimeError(
            f"H.264转码失败（ffmpeg 返回码 {completed.returncode}，编码器：{ffmpeg}）：{stderr_tail}"
        )
    os.replace(part_path, final_path)
    return {"ffmpeg": str(ffmpeg), "container": "mp4", "codec": OUTPUT_CODEC_LABEL}


def run_video_b6(
    video_path: str | Path,
    *,
    config: dict,
    device: str,
    model_factory: Callable[[str], object],
    frame_stride: int = 1,
    max_frames: int = 600,
    batch_size: int = 16,
    progress_callback: Callable[..., None] | None = None,
) -> tuple[Path, dict, Path, Path]:
    """Run B0 per sampled frame plus the B6 temporal state machine.

    ``progress_callback(stage, done, total, detail="", preview=None, live=None)``
    optionally receives coarse progress for demo UI feedback; stage is one of
    sample/analyze/transcode. ``preview`` is the latest annotated RGB frame and
    ``live`` the running fire-detection counters emitted once per chunk.
    Progress failures never abort the analysis.
    """

    def report(stage: str, done: int, total: int, detail: str = "",
               preview=None, live: dict | None = None) -> None:
        if progress_callback is None:
            return
        try:
            progress_callback(stage, int(done), int(total), detail, preview=preview, live=live)
        except Exception:
            pass

    if frame_stride < 1 or max_frames < 1 or batch_size < 1:
        raise ValueError("frame_stride, max_frames and batch_size must be positive")
    source = Path(video_path).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    session_dir = SESSION_ROOT / uuid.uuid4().hex
    frame_dir = session_dir / "frames"
    session_dir.mkdir(parents=True)
    frame_dir.mkdir()
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError(f"cannot open video: {source}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps <= 0:
        fps = 25.0
    total_raw_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    raw_index = 0
    sampled: list[tuple[int, Path]] = []
    try:
        while len(sampled) < max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            if raw_index % frame_stride == 0:
                path = frame_dir / f"frame_{raw_index:08d}.jpg"
                # cv2.imwrite cannot reliably handle non-ASCII Windows paths.
                Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).save(path, quality=95)
                sampled.append((raw_index, path))
                if len(sampled) % 10 == 0:
                    report("sample", len(sampled), max_frames)
            raw_index += 1
    finally:
        capture.release()
    if not sampled:
        raise ValueError("video produced no readable frames")
    report("sample", len(sampled), len(sampled), f"覆盖 {sampled[0][0] / fps:.1f}s–{sampled[-1][0] / fps:.1f}s")

    with Image.open(sampled[0][1]) as first_image:
        width, height = first_image.size
    output_video = session_dir / "b6_annotated.mp4"
    raw_video = session_dir / "b6_annotated_raw.mp4"
    output_fps = max(1.0, fps / frame_stride)
    writer = cv2.VideoWriter(str(raw_video), cv2.VideoWriter_fourcc(*"mp4v"), output_fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError("failed to open MP4 writer")

    # Chunked analyze: infer one chunk, immediately render and write it, then
    # emit the latest annotated frame as a live preview. Per-image results and
    # their order are identical to a single batched pass.
    infer_chunk = max(batch_size, 60)
    alarm = TemporalAlarm()
    timeline = []
    b0_seconds = 0.0
    analyze_started = time.perf_counter()
    report("analyze", 0, len(sampled))
    try:
        for offset in range(0, len(sampled), infer_chunk):
            chunk = sampled[offset:offset + infer_chunk]
            chunk_started = time.perf_counter()
            records = run_b0([path for _, path in chunk], config, device, model_factory=model_factory)
            b0_seconds += time.perf_counter() - chunk_started
            if len(records) != len(chunk):
                raise RuntimeError("B0 video inference record count mismatch")
            latest_preview = None
            last_live = None
            for (frame_index, path), record in zip(chunk, records):
                timestamp = frame_index / fps
                event = alarm.update(int(record["final_label"]), frame_index=frame_index, timestamp_seconds=timestamp)
                event.update({
                    "file_name": record["file_name"],
                    "b0_ensemble_score": float(record["global_ensemble_score"]),
                    "b0_positive_votes": int(record["positive_votes"]),
                    "b0_research_route_recommended": bool(record["research_route_recommended"]),
                })
                annotated_rgb = np.asarray(render_record(path, record))
                writer.write(draw_temporal_overlay(cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR), event))
                timeline.append(event)
                latest_preview = annotated_rgb
                last_live = {
                    "processed": len(timeline),
                    "b0_positive": sum(item["frame_label"] for item in timeline),
                    "b6_state": event["state"],
                    "window_positives": event["window_positive_count"],
                }
            report(
                "analyze", min(offset + len(chunk), len(sampled)), len(sampled),
                detail=f"，已运行 {time.perf_counter() - analyze_started:.0f}s",
                preview=latest_preview, live=last_live,
            )
    finally:
        writer.release()

    # Chromium cannot decode OpenCV's mp4v (MPEG-4 Part 2); transcode to H.264
    # only after the writer is fully closed, then atomically swap in the result.
    report("transcode", 0, 1)
    encoder_info = transcode_to_h264(raw_video, output_video)
    raw_video.unlink(missing_ok=True)
    report("transcode", 1, 1)

    timeline_jsonl = session_dir / "timeline.jsonl"
    with timeline_jsonl.open("w", encoding="utf-8") as handle:
        for event in timeline:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")
    timeline_csv = session_dir / "timeline.csv"
    csv_rows = [{**event, "window": "".join(map(str, event["window"]))} for event in timeline]
    with timeline_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer_csv = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
        writer_csv.writeheader()
        writer_csv.writerows(csv_rows)

    alarm_summary = alarm.summary()
    summary = {
        "决策权威": "B0_N3_three_seed + B6_temporal_state",
        "B5状态": "已拒绝，不参与视频判定",
        "输入视频": source.name,
        "原始FPS": fps,
        "视频总帧数": total_raw_frames or None,
        "处理步长": frame_stride,
        "输出FPS": output_fps,
        "处理帧数": len(timeline),
        "处理覆盖": (
            f"原始第{sampled[0][0]}–{sampled[-1][0]}帧"
            f"（{sampled[0][0] / fps:.1f}s–{sampled[-1][0] / fps:.1f}s）"
            + (f"，共{total_raw_frames}帧" if total_raw_frames else "")
        ),
        "B0正帧数": sum(event["frame_label"] for event in timeline),
        "是否进入ALARM": alarm.first_alarm_seconds is not None,
        "首次正帧秒": alarm_summary["first_positive_seconds"],
        "首次报警秒": alarm_summary["first_alarm_seconds"],
        "确认延迟秒": alarm_summary["alarm_delay_seconds"],
        "最终状态": alarm_summary["final_state"],
        "状态切换": [event["transition"] for event in timeline if event["transition"]],
        "平均B0推理毫秒每帧": b0_seconds * 1000.0 / len(timeline),
        "输出编码": encoder_info["codec"],
        "声明边界": "B6用于视频报警稳定性展示，不参与官方静态图片F1排名",
    }
    (session_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.rmtree(frame_dir)
    return output_video, summary, timeline_csv, timeline_jsonl
