"""Facial states from the Muse 2: eyes open or closed, and jaw clenches.

The eyes come from relative alpha power on TP9/TP10 (``relative_alpha_power``),
one window per second: at or above the wearer's threshold means closed. The
state changes only after ``confirm_windows`` windows in a row agree, so a
single noisy second does not flip it. A jaw clench is a burst of 25-100 Hz
muscle activity (``ClenchDetector``).

Clenching floods the EEG with muscle noise and hides the alpha rhythm, so a
window that overlaps a clench says nothing about the eyes and is skipped. The
eyes state at the onset of a clench is therefore the state from before it:
"eyes closed, then clench" or "eyes open, then clench". Nothing here moves the
arm.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from muse_mycobot.acquisition.stream import WindowAssembler
from muse_mycobot.decoding.clench import ClenchDetector
from muse_mycobot.decoding.signal import relative_alpha_power
from muse_mycobot.types import EEGWindow, SignalQuality
from muse_mycobot.sound import beep

OPEN, CLOSED, UNKNOWN = "open", "closed", "unknown"
EYES_TEXT = {OPEN: "MỞ MẮT", CLOSED: "NHẮM MẮT", UNKNOWN: "CHƯA RÕ MẮT"}
EMG_MARGIN_S = 0.25  # muscle noise this close to a window still spoils it
STALL_WARNING_S = 3.0


@dataclass(frozen=True)
class FaceEvent:
    t: float  # stream time
    kind: str  # "eyes", "clench" or "window"
    eyes: str  # OPEN, CLOSED or UNKNOWN: the eyes state at that moment
    text: str
    score: float | None = None
    quality: str | None = None


class FaceStateTracker:
    """Turn windows and clench onsets into eyes-state changes and clench events."""

    def __init__(self, threshold: float, confirm_windows: int = 2):
        if not 0 < threshold <= 1:
            raise ValueError("threshold must be above 0 and at most 1")
        if confirm_windows < 1:
            raise ValueError("confirm_windows must be at least 1")
        self.threshold = threshold
        self.confirm_windows = confirm_windows
        self.eyes = UNKNOWN
        self._candidate = UNKNOWN
        self._streak = 0

    def on_window(self, window: EEGWindow, muscle_noise: bool) -> list[FaceEvent]:
        t = window.end_time_s
        score, quality = relative_alpha_power(window)
        if quality != SignalQuality.VALID:
            self._candidate, self._streak = UNKNOWN, 0
            note = f"tín hiệu lỗi ({quality.value}): kiểm tra vòng đeo"
            events = [FaceEvent(t, "window", self.eyes, note, None, quality.value)]
            if self.eyes != UNKNOWN:
                self.eyes = UNKNOWN
                events.append(FaceEvent(t, "eyes", UNKNOWN, "-> CHƯA RÕ MẮT (tín hiệu lỗi)"))
            return events
        if muscle_noise:
            return [FaceEvent(t, "window", self.eyes,
                              "đang cắn hàm: bỏ qua giây này khi đoán mắt", score, quality.value)]
        seen = CLOSED if score >= self.threshold else OPEN
        if seen == self._candidate:
            self._streak += 1
        else:
            self._candidate, self._streak = seen, 1
        events = [FaceEvent(t, "window", self.eyes,
                            f"alpha={score:.3f} -> giống {EYES_TEXT[seen].lower()}",
                            score, quality.value)]
        if seen != self.eyes and self._streak >= self.confirm_windows:
            self.eyes = seen
            events.append(FaceEvent(t, "eyes", seen, f"-> {EYES_TEXT[seen]}"))
        return events

    def on_clench(self, onset: float) -> FaceEvent:
        if self.eyes == UNKNOWN:
            text = "NGHIẾN RĂNG (chưa rõ mắt đang mở hay nhắm)"
        else:
            text = f"{EYES_TEXT[self.eyes]} rồi NGHIẾN RĂNG"
        return FaceEvent(onset, "clench", self.eyes, text)


class MuscleNoise:
    """Remember when the clench detector last heard muscle activity."""

    def __init__(self, detector: ClenchDetector):
        self.detector = detector
        self.last_loud = float("-inf")

    def push(self, chunk) -> list[float]:
        onsets = self.detector.push(chunk)
        if self.detector.loud and len(chunk.times_s):
            self.last_loud = float(chunk.times_s[-1])
        for onset in onsets:
            self.last_loud = max(self.last_loud, onset)
        return onsets

    def spoils(self, window: EEGWindow) -> bool:
        return self.last_loud >= window.start_time_s - EMG_MARGIN_S


def watch_face(source, tracker: FaceStateTracker, detector: ClenchDetector, seconds: float,
               sample_rate_hz: int = 256, read_timeout_s: float = 0.2,
               log=print, log_path: Path | None = None, verbose: bool = False) -> dict:
    """Print facial states until ``seconds`` have passed; return counts."""
    assembler = WindowAssembler(sample_rate_hz)
    noise = MuscleNoise(detector)
    counts = {"windows": 0, "eyes_changes": 0, "closed_then_clench": 0,
              "open_then_clench": 0, "unknown_then_clench": 0}
    out = log_path.open("x", encoding="utf-8") if log_path else None
    start = None

    def report(event: FaceEvent) -> None:
        if out is not None:
            record = {"t": round(event.t, 4), "event": event.kind, "eyes": event.eyes,
                      "text": event.text}
            if event.score is not None:
                record["score"] = round(event.score, 4)
            if event.quality is not None:
                record["quality"] = event.quality
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
        if event.kind == "window":
            counts["windows"] += 1
            if verbose or event.quality != SignalQuality.VALID.value:
                log(f"t={event.t - start:7.2f}s   {event.text}")
        elif event.kind == "eyes":
            counts["eyes_changes"] += 1
            log(f"t={event.t - start:7.2f}s {event.text}")
        else:
            counts[f"{event.eyes}_then_clench"] += 1
            beep()
            log(f"\at={event.t - start:7.2f}s *** {event.text} ***")

    try:
        source.start()
        clock = source.clock
        start = clock()
        end = start + seconds
        last_data, warned = start, False
        while clock() < end:
            chunk = source.read(read_timeout_s)
            if chunk is None:
                if not warned and clock() - last_data > STALL_WARNING_S:
                    warned = True
                    log(f"không nhận được EEG {STALL_WARNING_S:g} giây: kiểm tra cửa sổ "
                        "start_lsl.py (Bluetooth có thể đang kết nối lại)")
                continue
            last_data, warned = clock(), False
            assembler.push(chunk)
            for onset in noise.push(chunk):
                report(tracker.on_clench(onset))
            for window in assembler.pop_ready(clock()):
                for event in tracker.on_window(window, noise.spoils(window)):
                    report(event)
    except KeyboardInterrupt:
        log("đã dừng (Ctrl+C)")
    finally:
        source.stop()
        if out is not None:
            out.close()
    log("tổng kết: " + ", ".join(f"{k}={v}" for k, v in counts.items()))
    return counts


def latest_calibration_threshold(folder: Path) -> tuple[float, Path] | None:
    """The alpha threshold from the newest calibration file, if there is one."""
    for path in sorted(folder.glob("calibration-*.json"), reverse=True):
        try:
            alpha = json.loads(path.read_text(encoding="utf-8")).get("alpha")
        except (OSError, ValueError):
            continue
        if alpha and alpha.get("threshold"):
            return float(alpha["threshold"]), path
    return None
