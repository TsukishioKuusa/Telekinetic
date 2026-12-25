"""Preprocessing that a live stream can do, close to universal-brain's eeg_200hz preset.

The preset filters and scales the whole recording at once (zero-phase filters,
RobustScaler over all samples), which a live stream cannot. Here:
  - causal filters: notch 50/100 Hz, band-pass 0.1-75 Hz (Butterworth, sosfilt)
  - resampling 256 -> 200 Hz (polyphase, on the filtered stream)
  - per-channel median and IQR from a calibration span (the rest phase), clamp +-20
Each window then reads only samples up to its end.
"""

import numpy as np
from scipy.signal import butter, iirnotch, resample_poly, sosfilt, tf2sos

FS_IN, FS_OUT = 256, 200


def causal_filter(uv):
    sos = [butter(4, [0.1, 75.0], "bandpass", fs=FS_IN, output="sos")]
    for f0 in (50.0, 100.0):
        sos.append(tf2sos(*iirnotch(f0, 30.0, fs=FS_IN)))
    x = uv.copy()
    for s in sos:
        x = sosfilt(s, x, axis=1)
    return x


def prepare(uv, calib_span_s):
    x = resample_poly(causal_filter(uv), FS_OUT, FS_IN, axis=1)  # 256*25/32 = 200
    a, b = (int(v * FS_OUT) for v in calib_span_s)
    center = np.median(x[:, a:b], axis=1, keepdims=True)
    q75, q25 = np.percentile(x[:, a:b], [75, 25], axis=1, keepdims=True)
    return x, center, q75 - q25


def windows(x, center, scale, starts, duration):
    n = int(duration * FS_OUT)
    out = [(x[:, int(s * FS_OUT):int(s * FS_OUT) + n] - center) / scale for s in starts]
    return np.clip(np.stack(out), -20, 20).astype(np.float32)
