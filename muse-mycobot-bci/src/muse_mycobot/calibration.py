"""Per-wearer calibration: eyes open, eyes closed, then three cued jaw clenches.

The eyes-open and eyes-closed phases give the alpha threshold: the 95th
percentile of the eyes-open scores, so about one eyes-open second in twenty
would still trigger. The clench phase checks the clench detector. Results go
to a JSON file; the raw EEG is not saved.
"""

import json
import time
from pathlib import Path

import numpy as np

from muse_mycobot.acquisition.stream import WindowAssembler
from muse_mycobot.decoding.signal import relative_alpha_power
from muse_mycobot.types import SignalQuality
from muse_mycobot.sound import beep

PAUSE_S = 5
CLENCH_CUES = 3
CLENCH_EVERY_S = 5
CLENCH_LATENCY_S = 2.5  # a detection this soon after a cue counts as a hit
STALL_S = 5.0


def suggest_threshold(open_scores: list[float], closed_scores: list[float]) -> dict:
    if not open_scores or not closed_scores:
        raise ValueError("both phases need valid windows")
    threshold = min(1.0, round(float(np.percentile(open_scores, 95)), 3))
    return {
        "threshold": threshold,
        "eyes_open_trigger_rate": float(np.mean(np.asarray(open_scores) >= threshold)),
        "eyes_closed_trigger_rate": float(np.mean(np.asarray(closed_scores) >= threshold)),
    }


def calibrate(source, detector, sample_rate_hz: int, seconds: int, output_dir: Path,
              log=print) -> dict:
    open_end = PAUSE_S + seconds
    closed_start = open_end + PAUSE_S
    closed_end = closed_start + seconds
    cue_times = [closed_end + PAUSE_S + i * CLENCH_EVERY_S for i in range(CLENCH_CUES)]
    end_s = cue_times[-1] + CLENCH_EVERY_S
    cues = [
        (0, "Sit still, jaw relaxed, eyes OPEN on one point."),
        (PAUSE_S, f"Recording eyes OPEN for {seconds}s."),
        (open_end, "\aCLOSE your eyes and relax. Keep them closed until the next beep."),
        (closed_start, f"Recording eyes CLOSED for {seconds}s."),
        (closed_end, "\aOPEN your eyes. Next: clench your jaw firmly once at each beep."),
        *[(t, f"\aCLENCH now ({i + 1}/{CLENCH_CUES})") for i, t in enumerate(cue_times)],
    ]
    scores = {"eyes_open": [], "eyes_closed": []}
    invalid = {"eyes_open": 0, "eyes_closed": 0}
    onsets: list[float] = []
    assembler = WindowAssembler(sample_rate_hz)
    start: float | None = None

    source.start()
    try:
        while True:
            chunk = source.read(STALL_S)
            if chunk is None:
                raise RuntimeError(f"no EEG for {STALL_S:g}s; calibration stopped")
            if start is None:
                start = float(chunk.times_s[0])
            elapsed = float(chunk.times_s[-1]) - start
            while cues and elapsed >= cues[0][0]:
                text = cues.pop(0)[1]
                if text.startswith("\a"):
                    beep()
                log(text)
            assembler.push(chunk)
            for window in assembler.pop_ready(source.clock()):
                second = window.start_time_s - start
                phase = ("eyes_open" if PAUSE_S <= second <= open_end - 1 else
                         "eyes_closed" if closed_start <= second <= closed_end - 1 else None)
                if phase:
                    score, quality = relative_alpha_power(window)
                    if quality == SignalQuality.VALID:
                        scores[phase].append(score)
                    else:
                        invalid[phase] += 1
            onsets += [t - start for t in detector.push(chunk)]
            if elapsed >= end_s:
                break
    finally:
        source.stop()

    hits = sum(any(t <= o <= t + CLENCH_LATENCY_S for o in onsets) for t in cue_times)
    false_clenches = sum(
        not any(t <= o <= t + CLENCH_LATENCY_S for t in cue_times) for o in onsets)
    for phase, values in scores.items():
        median = f", median score {np.median(values):.3f}" if values else ""
        log(f"{phase}: {len(values)} valid, {invalid[phase]} invalid windows{median}")
    log(f"jaw clench: detected {hits}/{CLENCH_CUES} cues, {false_clenches} detections "
        "without a cue")
    enough = all(len(v) >= seconds / 2 for v in scores.values())
    result = suggest_threshold(scores["eyes_open"], scores["eyes_closed"]) if enough else None
    summary = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "phase_seconds": seconds,
        "scores": scores,
        "invalid_windows": invalid,
        "clench_hits": hits,
        "clench_cues": CLENCH_CUES,
        "clench_false_detections": false_clenches,
        "alpha": result,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / time.strftime("calibration-%Y%m%d-%H%M%S.json")
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    log(f"saved {path}")
    if result is None:
        raise RuntimeError("too many invalid windows: check the headband fit in the "
                           "muse-eeg window, then calibrate again")
    log(f"suggested --threshold {result['threshold']:.3f} (would trigger on "
        f"{result['eyes_open_trigger_rate']:.0%} of eyes-open and "
        f"{result['eyes_closed_trigger_rate']:.0%} of eyes-closed seconds)")
    if result["eyes_closed_trigger_rate"] < 0.5:
        log("WARNING: eyes closed barely differs from eyes open; do not use this threshold")
    if hits < CLENCH_CUES or false_clenches:
        log("WARNING: the clench detector missed cues or fired without one; adjust "
            "[clench] on_ratio before using condition C")
    return summary
