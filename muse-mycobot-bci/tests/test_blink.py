import numpy as np

from muse_mycobot.acquisition.stream import SampleChunk
from muse_mycobot.decoding.blink import BlinkDetector

FS = 256


def stream(seconds, blinks=(), depth_uv=120.0, seed=0):
    """Ear channels with noise; each blink a 0.2 s dip on TP9 and TP10."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * FS)) / FS
    x = rng.normal(0, 5, (4, len(t)))
    for at in blinks:
        dip = -depth_uv * np.exp(-((t - at) / 0.06) ** 2)
        x[0] += dip
        x[3] += dip
    return t, x


def detect(t, x, **kw):
    det = BlinkDetector(FS, **kw)
    out = []
    for i in range(0, len(t), 12):
        out += det.push(SampleChunk(t[i:i + 12], x[:, i:i + 12]))
    return out


def test_counts_quick_blinks_one_by_one():
    found = detect(*stream(8, blinks=(3.0, 3.3, 3.6, 6.0)))
    assert len(found) == 4
    assert np.allclose(found, [3.0, 3.3, 3.6, 6.0], atol=0.05)


def test_ignores_noise_and_small_dips():
    assert detect(*stream(8)) == []
    assert detect(*stream(8, blinks=(4.0,), depth_uv=30)) == []


def test_missing_samples_reset_without_false_blinks():
    t, x = stream(8, blinks=(6.0,))
    x[:, 3 * FS:3 * FS + 20] = np.nan
    found = detect(t, x)
    assert len(found) == 1 and abs(found[0] - 6.0) < 0.05
