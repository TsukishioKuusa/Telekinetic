"""Causal streaming filters. Live and offline processing use this same code."""
import numpy as np
from scipy import signal

from . import FS

MAX_HOLD = 64      # missing samples bridged by holding the last value
SETTLE = FS        # samples hidden after a filter (re)start
MAX_INTERP = 24    # missing samples per channel tolerated in one decoder window


def design(band_hz, line_hz, order=4):
    """Notch at the mains frequency followed by a Butterworth band-pass."""
    notch = signal.tf2sos(*signal.iirnotch(line_hz, 30, fs=FS))
    return np.vstack((notch, signal.butter(order, band_hz, "bandpass", fs=FS, output="sos")))


class StreamFilter:
    """Filter chunks of shape (n, channels). Missing samples (NaN) stay NaN in the output.

    Short gaps are bridged internally so that one lost Bluetooth packet does not
    restart the filter. After a longer gap the filter restarts and its first
    second is hidden.
    """

    def __init__(self, sos, channels):
        self.sos = sos
        self.zi = signal.sosfilt_zi(sos)
        self.channels = channels
        self.reset()

    def reset(self):
        self.state = [None] * self.channels
        self.last = np.zeros(self.channels)
        self.missing = np.zeros(self.channels, int)
        self.settle = np.zeros(self.channels, int)

    def push(self, x):
        x = np.asarray(x, float)
        if self._clean_run(x):  # common case: no gaps, all channels in one call
            y, state = signal.sosfilt(self.sos, x, axis=0, zi=np.stack(self.state, axis=2))
            self.state = [state[:, :, c] for c in range(self.channels)]
            self.last, self.missing[:] = x[-1].copy(), 0
            return y
        out = np.full_like(x, np.nan)
        for c in range(self.channels):
            good = np.isfinite(x[:, c])
            # Split into runs of good/missing so results do not depend on chunk size.
            edges = np.flatnonzero(np.diff(good)) + 1
            for run in np.split(np.arange(len(x)), edges):
                if not len(run):
                    continue
                if good[run[0]]:
                    self._good(x, out, run, c)
                else:
                    self._gap(len(run), c)
        return out

    def _clean_run(self, x):
        return (len(x) and not self.settle.any() and all(s is not None for s in self.state)
                and np.isfinite(x).all())

    def _good(self, x, out, run, c):
        values = x[run, c]
        if self.state[c] is None:
            self.state[c] = self.zi * values[0]
            self.settle[c] = SETTLE
        y, self.state[c] = signal.sosfilt(self.sos, values, zi=self.state[c])
        hidden = min(self.settle[c], len(run))
        self.settle[c] -= hidden
        out[run[hidden:], c] = y[hidden:]
        self.last[c] = values[-1]
        self.missing[c] = 0

    def _gap(self, n, c):
        self.missing[c] += n
        if self.state[c] is None:
            return
        if self.missing[c] > MAX_HOLD:
            self.state[c] = None
            return
        held = np.full(n, self.last[c])
        _, self.state[c] = signal.sosfilt(self.sos, held, zi=self.state[c])


def fill_short_gaps(window):
    """Interpolate a few missing samples; return None if too much is missing."""
    window = np.array(window, float)
    bad = ~np.isfinite(window)
    if not bad.any():
        return window
    if bad.sum(axis=0).max() > MAX_INTERP:
        return None
    index = np.arange(len(window))
    for c in np.flatnonzero(bad.any(axis=0)):
        ok = ~bad[:, c]
        window[bad[:, c], c] = np.interp(index[bad[:, c]], index[ok], window[ok, c])
    return window


def raw_problem(raw):
    """Contact check on raw microvolts, shape (n, channels). None means usable."""
    if (np.isnan(raw).sum(axis=0) > MAX_INTERP).any():
        return "missing"
    if (np.nanstd(raw, axis=0) < 1).any():
        return "flat"
    if (np.abs(np.nan_to_num(raw)) >= 990).any():
        return "clipping"
    return None


def alpha_log_power(windows):
    """Welch 8-12 Hz mean power per channel, log scale. (n, 4, 256) -> (n, 4)."""
    f, p = signal.welch(windows, FS, nperseg=128, noverlap=64, nfft=256, axis=-1)
    return np.log10(p[..., (f >= 8) & (f <= 12)].mean(-1) + 1e-6)


def band_powers(windows, bands):
    """Log10 mean power per band and channel. (n, 4, 256) -> (n, 4 * bands)."""
    windows = windows - windows.mean(axis=-1, keepdims=True)
    f, p = signal.periodogram(windows, FS, window="hann", axis=-1)
    return np.hstack([np.log10(p[..., (f >= lo) & (f <= hi)].mean(-1) + 1e-6) for lo, hi in bands])
