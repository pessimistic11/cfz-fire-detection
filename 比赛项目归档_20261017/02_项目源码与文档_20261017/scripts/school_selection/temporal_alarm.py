"""Pure B6 temporal fire-alarm state machine with 3-of-5 voting and release hysteresis."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


@dataclass
class TemporalAlarm:
    window_size: int = 5
    alarm_positive_min: int = 3
    release_negative_streak: int = 5
    state: str = "CLEAR"
    window: deque[int] = field(default_factory=lambda: deque(maxlen=5))
    consecutive_negatives: int = 0
    state_entered_seconds: float = 0.0
    first_positive_seconds: float | None = None
    first_alarm_seconds: float | None = None

    def __post_init__(self) -> None:
        if self.window_size != 5 or self.alarm_positive_min != 3 or self.release_negative_streak != 5:
            raise ValueError("B6 protocol is frozen to 3-of-5 voting and five-negative release")
        if self.window.maxlen != self.window_size:
            self.window = deque(self.window, maxlen=self.window_size)

    def update(self, label: int, *, frame_index: int, timestamp_seconds: float) -> dict:
        if label not in (0, 1):
            raise ValueError("frame label must be integer 0 or 1")
        if label == 1 and self.first_positive_seconds is None:
            self.first_positive_seconds = timestamp_seconds
        self.window.append(label)
        self.consecutive_negatives = self.consecutive_negatives + 1 if label == 0 else 0
        positives = sum(self.window)
        previous = self.state

        if self.state == "ALARM":
            if self.consecutive_negatives >= self.release_negative_streak:
                self.state = "CLEAR"
        elif positives >= self.alarm_positive_min:
            self.state = "ALARM"
        elif positives >= 1:
            self.state = "PREALARM"
        else:
            self.state = "CLEAR"

        transition = None
        if self.state != previous:
            transition = f"{previous}->{self.state}"
            self.state_entered_seconds = timestamp_seconds
            if self.state == "ALARM" and self.first_alarm_seconds is None:
                self.first_alarm_seconds = timestamp_seconds
        return {
            "frame_index": frame_index,
            "timestamp_seconds": timestamp_seconds,
            "frame_label": label,
            "window": list(self.window),
            "window_positive_count": positives,
            "consecutive_negatives": self.consecutive_negatives,
            "state": self.state,
            "transition": transition,
            "state_duration_seconds": max(0.0, timestamp_seconds - self.state_entered_seconds),
        }

    def summary(self) -> dict:
        return {
            "final_state": self.state,
            "first_positive_seconds": self.first_positive_seconds,
            "first_alarm_seconds": self.first_alarm_seconds,
            "alarm_delay_seconds": (
                self.first_alarm_seconds - self.first_positive_seconds
                if self.first_alarm_seconds is not None and self.first_positive_seconds is not None
                else None
            ),
        }
