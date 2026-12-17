"""Deterministic jaw-clench detector (key 2), independent of the intent decoder.

A clench is an EMG burst that is strongest on TP9/TP10. Every ``hop_samples``
the detector takes the last ``window_samples`` of those channels, computes the
mean spectral power in ``band_hz`` (skipping +-2 Hz around the mains
frequency), and compares it with an adaptive baseline. A burst counts as one
clench when the power stays above ``power_ratio_threshold`` x baseline for
``min_hops`` hops in a row; it must fall below ``release_ratio`` x baseline
before another clench can be reported. The baseline is learned during the
first ``warmup_s`` seconds and then follows quiet periods only.
"""

import numpy as np

from muse_mycobot.acquisition.live import SampleChunk
from muse_mycobot.acquisition.replay import CHANNELS


class JawClenchDetector:
    def __init__(
        self,
        sample_rate_hz: int = 256,
        channels: tuple[str, ...] = CHANNELS,
        use_channels: tuple[str, ...] = ("TP9", "TP10"),
        window_samples: int = 64,
        hop_samples: int = 26,
        band_hz: tuple[float, float] = (25.0, 100.0),
        mains_hz: float = 50.0,
        power_ratio_threshold: float = 8.0,
        release_ratio: float = 3.0,
        min_hops: int = 2,
        warmup_s: float = 2.0,
        baseline_rate: float = 0.05,
    ):
        if window_samples <= 0 or hop_samples <= 0 or min_hops <= 0:
            raise ValueError("window, hop and min_hops must be positive")
        if not 1 < release_ratio < power_ratio_threshold:
            raise ValueError("need 1 < release_ratio < power_ratio_threshold")
        if not band_hz[0] < band_hz[1] <= sample_rate_hz / 2:
            raise ValueError("band must be increasing and below Nyquist")
        self.sample_rate_hz = sample_rate_hz
        self.rows = [channels.index(name) for name in use_channels]
        self.window_samples = window_samples
        self.hop_samples = hop_samples
        self.power_ratio_threshold = power_ratio_threshold
        self.release_ratio = release_ratio
        self.min_hops = min_hops
        self.warmup_hops = max(1, round(warmup_s * sample_rate_hz / hop_samples))
        self.baseline_rate = baseline_rate

        freqs = np.fft.rfftfreq(window_samples, d=1.0 / sample_rate_hz)
        self._bins = (
            (freqs >= band_hz[0]) & (freqs <= band_hz[1]) & (np.abs(freqs - mains_hz) > 2.0)
        )
        if not self._bins.any():
            raise ValueError("no frequency bins left in the clench band")
        self._taper = np.hanning(window_samples)

        self._times = np.empty(0)
        self._samples = np.empty((len(self.rows), 0))
        self._next_hop_end = window_samples  # absolute sample count
        self._consumed = 0  # absolute index of the first sample in the buffer
        self._warmup: list[float] = []
        self.baseline: float | None = None
        self._above = 0
        self._active = False
        self.last_power: float | None = None

    def band_power(self, segment: np.ndarray) -> float:
        centered = segment - segment.mean(axis=1, keepdims=True)
        spectrum = np.abs(np.fft.rfft(centered * self._taper, axis=1)) ** 2
        return float(spectrum[:, self._bins].mean())

    def _step(self, power: float, hop_time_s: float) -> float | None:
        self.last_power = power
        if self.baseline is None:
            self._warmup.append(power)
            if len(self._warmup) >= self.warmup_hops:
                self.baseline = float(np.median(self._warmup))
            return None
        ratio = power / max(self.baseline, 1e-12)
        if self._active:
            if ratio < self.release_ratio:
                self._active = False
                self._above = 0
            return None
        if ratio >= self.power_ratio_threshold:
            self._above += 1
            if self._above >= self.min_hops:
                self._active = True
                return hop_time_s
            return None
        self._above = 0
        if ratio < self.release_ratio:  # learn only from quiet periods
            self.baseline += self.baseline_rate * (power - self.baseline)
        return None

    def push(self, chunk: SampleChunk) -> list[float]:
        """Add streamed samples; return the times (s) at which clenches were detected."""
        self._times = np.concatenate([self._times, chunk.times_s])
        self._samples = np.concatenate([self._samples, chunk.samples_uv[self.rows]], axis=1)
        onsets = []
        total = self._consumed + self._samples.shape[1]
        while self._next_hop_end <= total:
            end = self._next_hop_end - self._consumed
            segment = self._samples[:, end - self.window_samples : end]
            onset = self._step(self.band_power(segment), float(self._times[end - 1]))
            if onset is not None:
                onsets.append(onset)
            self._next_hop_end += self.hop_samples
        keep_from = max(0, self._next_hop_end - self.window_samples - self._consumed)
        self._times = self._times[keep_from:]
        self._samples = self._samples[:, keep_from:]
        self._consumed += keep_from
        return onsets
