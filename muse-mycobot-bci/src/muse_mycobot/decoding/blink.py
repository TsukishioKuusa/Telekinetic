"""Blink detector on TP9/TP10 for combos.

On the Muse 2 a blink shows most clearly on the ear channels, not the frontal
ones: the reference electrode sits on the forehead, next to AF7 and AF8. The
wearer's recording showed each deliberate blink as a dip of about 100-140 uV in
the mean of TP9 and TP10, the two moving together.

The mean of TP9 and TP10 is inverted, high-passed (first order, ``highpass_hz``)
to remove drift and smoothed over ``smooth_s`` to remove muscle noise. A blink
is a peak above ``threshold_uv``: it is reported once the signal falls back
below half the threshold, at the time of the peak, and peaks closer than
``min_gap_s`` count as one. A jaw clench also moves this signal, so callers
drop blinks that overlap a clench. Missing samples reset the filter.
"""

import math

import numpy as np

from muse_mycobot.acquisition.replay import CHANNELS
from muse_mycobot.acquisition.stream import SampleChunk


class BlinkDetector:
    def __init__(
        self,
        sample_rate_hz: int = 256,
        threshold_uv: float = 60.0,
        highpass_hz: float = 0.5,
        smooth_s: float = 0.04,
        min_gap_s: float = 0.15,
        warmup_s: float = 2.0,
        channels: tuple[str, ...] = ("TP9", "TP10"),
    ):
        if threshold_uv <= 0 or highpass_hz <= 0 or smooth_s <= 0:
            raise ValueError("threshold_uv, highpass_hz and smooth_s must be positive")
        self.threshold_uv = threshold_uv
        self.min_gap_s = min_gap_s
        self._rows = [CHANNELS.index(name) for name in channels]
        rc = 1.0 / (2 * math.pi * highpass_hz)
        self._alpha = rc / (rc + 1.0 / sample_rate_hz)
        self._smooth_n = max(1, round(smooth_s * sample_rate_hz))
        self._warmup_n = round(warmup_s * sample_rate_hz)
        self._reset()
        self._last_peak = -math.inf

    def _reset(self) -> None:
        self._prev_x: float | None = None
        self._hp = 0.0
        self._recent: list[float] = []
        self._settled = 0  # samples since the filter (re)started
        self._peak: tuple[float, float] | None = None  # (value, time) above threshold

    def push(self, chunk: SampleChunk) -> list[float]:
        """Add samples; return the times of blinks that have just ended."""
        signal = -np.mean(chunk.samples_uv[self._rows], axis=0)
        blinks = []
        for t, x in zip(chunk.times_s, signal):
            if not math.isfinite(x):
                self._reset()
                continue
            if self._prev_x is None:
                self._prev_x = x
            self._hp = self._alpha * (self._hp + x - self._prev_x)
            self._prev_x = x
            self._recent.append(self._hp)
            if len(self._recent) > self._smooth_n:
                self._recent.pop(0)
            value = sum(self._recent) / len(self._recent)
            self._settled += 1
            if self._settled < self._warmup_n:
                continue
            if value >= self.threshold_uv:
                if self._peak is None or value > self._peak[0]:
                    self._peak = (value, float(t))
            elif self._peak is not None and value < self.threshold_uv / 2:
                peak_t = self._peak[1]
                self._peak = None
                if peak_t - self._last_peak >= self.min_gap_s:
                    blinks.append(peak_t)
                self._last_peak = peak_t
        return blinks
