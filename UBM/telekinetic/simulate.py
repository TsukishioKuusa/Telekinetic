"""Synthetic Muse 2 recordings, only for tests and for trying the software without a headband.

Accuracy on this data says nothing about accuracy on a person.
"""
import numpy as np
from scipy import signal

from . import FS, IMU_FS
from .protocol import calibration_cues


def _pink(rng, n, scale):
    f = np.fft.rfftfreq(n, 1 / FS)
    shape = np.zeros(len(f))
    shape[1:] = 1 / np.sqrt(np.maximum(f[1:], 0.5))
    x = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * shape, n)
    return x / x.std() * scale


# Alpha gain at TP9, AF7, AF8, TP10 for each invented mental state.
STATES = dict(rest=(6, 3, 3, 6), left=(11, 4, 1, 0), right=(0, 1, 4, 11),
              math=(0, 0, 0, 0), music=(11, 1, 1, 11), memory=(0, 6, 6, 0), closed=(18, 9, 9, 18))


def _activity(eeg, imu, spans, rng):
    """Rough inventions of talking, chewing and yawning: muscle bursts, jaw and head sway."""
    sos = signal.butter(4, [20, 110], "bandpass", fs=FS, output="sos")
    for label, a, b in spans:
        n = int(b * FS) - int(a * FS)
        t = np.arange(n) / FS
        if label == "talk":    # irregular syllables, about 4 per second
            power = np.clip(np.interp(t, np.arange(0, t[-1] + .3, .12),
                                      rng.uniform(-.6, 1, len(np.arange(0, t[-1] + .3, .12)))), 0, 1)
            muscle, slow, sway = 15 * power, 8 * power, 4.0
        elif label == "chew":  # rhythmic, 1.4 per second
            power = np.clip(np.sin(2 * np.pi * 1.4 * t), 0, 1)
            muscle, slow, sway = 45 * power, 15 * power, 6.0
        else:                  # yawn: one long slow swell every 6 s
            power = np.clip(np.sin(2 * np.pi * t / 6), 0, 1) ** 2
            muscle, slow, sway = 20 * power, 60 * power, 8.0
        for c, gain in enumerate((1, .3, .3, 1)):
            emg = signal.sosfilt(sos, rng.standard_normal(n))
            eeg[int(a * FS):int(b * FS), c] += gain * (muscle * emg / emg.std() + slow)
        i, j = int(a * IMU_FS), int(b * IMU_FS)
        imu[i:j, 4] += sway * np.sin(2 * np.pi * 1.4 * np.arange(j - i) / IMU_FS)


def make_recording(cues=None, seed=0, start=100.0, react=0.6, lead=1.0, **meta):
    """Return a recording dict like protocol.load_recording for the given cue list."""
    rng = np.random.default_rng(seed)
    cues = cues or calibration_cues(("left", "right"))
    total = sum(c[1] for c in cues) + lead + 1
    n, m = int(total * FS), int(total * IMU_FS)
    t, imu_t = np.arange(n) / FS, np.arange(m) / IMU_FS
    clench, moving = np.zeros(n), np.zeros(m)
    gain = np.tile(np.array(STATES["rest"], float), (n, 1))
    times, now, spans = [], lead, []

    def mark(array, fs, a, b):
        array[int(a * fs):int(b * fs)] = 1

    for label, seconds, rep in cues:
        a, b = now + react, now + seconds
        times.append((label, start + now, start + b, rep))
        if label in STATES or label in ("cmd_close", "closed_only", "turn_closed"):
            gain[int(a * FS):int(b * FS)] = STATES.get(label, STATES["closed"])
        if label in ("clench", "cmd_clench"):
            mark(clench, FS, a, a + 1)
        elif label in ("turn", "turn_closed"):
            mark(moving, IMU_FS, a, min(b, a + 2) if label == "turn" else b)
        elif label == "jaw":
            for s in np.arange(a, b - 0.5, 2.0):
                mark(clench, FS, s, s + 1)
        elif label == "head":
            mark(moving, IMU_FS, a, b)
        elif label in ("talk", "chew", "yawn"):
            spans.append((label, a, b))
        now = b

    smooth = np.hanning(FS // 2) / np.hanning(FS // 2).sum()
    gain = np.stack([np.convolve(gain[:, c], smooth, "same") for c in range(4)], axis=1)
    move_eeg = np.interp(t, imu_t, np.convolve(moving, np.ones(10) / 10, "same"))
    alpha_sos = signal.butter(2, [9, 11], "bandpass", fs=FS, output="sos")
    emg_sos = signal.butter(4, [20, 110], "bandpass", fs=FS, output="sos")
    alpha = signal.sosfilt(alpha_sos, rng.standard_normal(n))
    alpha /= alpha.std()
    blink = np.zeros(n)
    for at in np.arange(2, total - 1, 3.7) + rng.uniform(-1, 1, len(np.arange(2, total - 1, 3.7))):
        i = int(at * FS)
        pulse = np.hanning(77) * rng.uniform(90, 160)
        blink[i:i + 77] += pulse[:len(blink[i:i + 77])]
    for label, a, b, _ in times:
        if label == "closed":  # closed eyes do not blink
            blink[int((a - start + react) * FS):int((b - start) * FS)] = 0
    eeg = np.empty((n, 4))
    for c, (b_gain, e_gain) in enumerate([(.1, 60), (1, 10), (1, 10), (.1, 60)]):
        emg = signal.sosfilt(emg_sos, rng.standard_normal(n))
        eeg[:, c] = (_pink(rng, n, 10) + alpha * gain[:, c] + b_gain * blink
                     + clench * e_gain * emg / emg.std() + 1.5 * emg / emg.std()
                     + 25 * np.sin(2 * np.pi * 50 * t + c)
                     + move_eeg * _pink(rng, n, 60))
    wave = np.sin(2 * np.pi * 1.2 * imu_t) * moving
    imu = rng.normal(0, 1, (m, 6)) * ([0.005] * 3 + [0.6] * 3)
    imu[:, 2] += 1
    imu[:, 0] += 0.4 * wave
    imu[:, 3:] += (2.0, -1.0, 0.5)
    imu[:, 4] += 90 * wave
    _activity(eeg, imu, spans, np.random.default_rng([seed, 1]))
    return dict(eeg=eeg, eeg_t=t + start, imu=imu, imu_t=imu_t + start, cues=times,
                meta=dict(synthetic=True, seed=seed, **meta))


def add_clench(rec, start, seconds=1.0, seed=0):
    """Add jaw-muscle noise at TP9/TP10: the simulated wearer answers a question."""
    lo, hi = np.searchsorted(rec["eeg_t"], (start, start + seconds))
    noise = np.random.default_rng(seed).standard_normal((hi - lo, 2))
    sos = signal.butter(4, [20, 110], "bandpass", fs=FS, output="sos")
    rec["eeg"][lo:hi, ::3] += 70 * signal.sosfilt(sos, noise, axis=0)
