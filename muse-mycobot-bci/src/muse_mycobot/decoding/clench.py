"""Jaw-clench detector for key 2 of condition C.

Clenching the jaw produces a burst of muscle activity (EMG) that dominates the
EEG at high frequencies, strongest on TP9 and TP10 behind the ears. Every
``hop_samples`` the detector takes the last ``window_samples`` of those two
channels and computes the mean spectral power from 25 to 100 Hz, skipping the
mains frequency and its harmonics. A clench starts when that power stays at
least ``on_ratio`` times the baseline for ``min_hops`` hops in a row. It ends
(the jaw is released) once the power stays below ``release_ratio`` times the
baseline for ``release_hops`` hops in a row: a held clench often fades to a few
times the baseline after its first burst, so one quiet hop does not end it.
A new burst during a clench, after the power dipped below ``off_ratio``, is a
second clench: two quick clenches often leave no time for a full release.

The baseline is a low percentile (25th) of the first ``warmup_s`` seconds, when
the jaw must be relaxed, so the headband settling at the start cannot inflate it.
Afterwards it follows quiet periods only, and it rises four times more slowly
than it falls, so light jaw tension between clenches does not drag it up.
Windows with missing samples are skipped. ``push`` returns clench starts; the
times at which clenches ended (the first of the quiet hops) collect in
``offsets`` for callers that need the clench's length.
"""

import numpy as np

from muse_mycobot.acquisition.replay import CHANNELS
from muse_mycobot.acquisition.stream import SampleChunk


class ClenchDetector:
    def __init__(
        self,
        sample_rate_hz: int = 256,
        window_samples: int = 64,
        hop_samples: int = 32,
        band_hz: tuple[float, float] = (25.0, 100.0),
        mains_hz: float = 50.0,
        on_ratio: float = 8.0,
        off_ratio: float = 3.0,
        min_hops: int = 2,
        release_ratio: float = 2.0,
        release_hops: int = 3,
        warmup_s: float = 3.0,
        baseline_rate: float = 0.02,
        channels: tuple[str, ...] = ("TP9", "TP10"),
    ):
        if window_samples <= 0 or hop_samples <= 0 or min_hops <= 0:
            raise ValueError("window_samples, hop_samples and min_hops must be positive")
        if not 1 < off_ratio < on_ratio:
            raise ValueError("need 1 < off_ratio < on_ratio")
        if not 1 < release_ratio < on_ratio or release_hops <= 0:
            raise ValueError("need 1 < release_ratio < on_ratio and release_hops > 0")
        if not 0 < band_hz[0] < band_hz[1] <= sample_rate_hz / 2:
            raise ValueError("band_hz must be increasing and at most half the sample rate")
        freqs = np.fft.rfftfreq(window_samples, d=1.0 / sample_rate_hz)
        harmonic = np.abs(freqs - mains_hz * np.round(freqs / mains_hz))
        self._bins = (freqs >= band_hz[0]) & (freqs <= band_hz[1]) & (
            (harmonic > 2.0) | (freqs < mains_hz - 2.0))
        if not self._bins.any():
            raise ValueError("no frequency bins left in band_hz")
        self._rows = [CHANNELS.index(name) for name in channels]
        self._taper = np.hanning(window_samples)
        self.window_samples = window_samples
        self.hop_samples = hop_samples
        self.on_ratio = on_ratio
        self.off_ratio = off_ratio
        self.min_hops = min_hops
        self.release_ratio = release_ratio
        self.release_hops = release_hops
        self._quiet: list[float] = []  # times of the quiet hops ending a clench
        self._dip: float | None = None  # when a clench last fell below off_ratio
        self.warmup_hops = max(1, round(warmup_s * sample_rate_hz / hop_samples))
        self.baseline_rate = baseline_rate
        self._times = np.empty(0)
        self._samples = np.empty((len(self._rows), 0))
        self._warmup: list[float] = []
        self.baseline: float | None = None
        self._above = 0
        self._active = False
        self.loud = False  # the last hop had muscle activity (clench or not yet relaxed)
        self.offsets: list[float] = []  # clench end times; callers drain it
        self._hop_time = 0.0

    def _power(self, segment: np.ndarray) -> float:
        centered = segment - segment.mean(axis=1, keepdims=True)
        spectrum = np.abs(np.fft.rfft(centered * self._taper, axis=1)) ** 2
        return float(spectrum[:, self._bins].mean())

    def _step(self, power: float) -> bool:
        """Update with one hop's power; return True when a clench starts."""
        if self.baseline is None:
            self._warmup.append(power)
            if len(self._warmup) >= self.warmup_hops:
                self.baseline = float(np.percentile(self._warmup, 25))
            return False
        ratio = power / max(self.baseline, 1e-12)
        self.loud = self._active or ratio >= self.off_ratio
        if self._active:
            if ratio < self.off_ratio and self._dip is None:
                self._dip = self._hop_time
            if self._dip is not None and ratio >= self.on_ratio:
                self._above += 1
                if self._above >= self.min_hops:  # a second clench, no full release
                    self.offsets.append(self._dip)
                    self._dip, self._quiet, self._above = None, [], 0
                    return True
            else:
                self._above = 0
            if ratio >= self.release_ratio:
                self._quiet = []
            else:
                self._quiet.append(self._hop_time)
                if len(self._quiet) >= self.release_hops:
                    self._active = False
                    self.offsets.append(self._quiet[0])
                    self._quiet, self._dip = [], None
            return False
        if ratio >= self.on_ratio:
            self._above += 1
            if self._above >= self.min_hops:
                self._active = True
                self._above = 0
                self._dip = None
                return True
            return False
        self._above = 0
        if ratio < self.off_ratio:  # learn only from quiet periods; rise slowly
            rate = self.baseline_rate if power < self.baseline else self.baseline_rate / 4
            self.baseline += rate * (power - self.baseline)
        return False

    def push(self, chunk: SampleChunk) -> list[float]:
        """Add samples; return the times at which clenches were detected."""
        self._times = np.concatenate([self._times, chunk.times_s])
        self._samples = np.concatenate([self._samples, chunk.samples_uv[self._rows]], axis=1)
        onsets = []
        start = 0
        while start + self.window_samples <= len(self._times):
            end = start + self.window_samples
            segment = self._samples[:, start:end]
            if np.isfinite(segment).all():
                self._hop_time = float(self._times[end - 1])
                if self._step(self._power(segment)):
                    onsets.append(float(self._times[end - 1]))
            else:
                self._above = 0
            start += self.hop_samples
        self._times = self._times[start:]
        self._samples = self._samples[:, start:]
        return onsets
