import numpy as np

from muse_mycobot.acquisition.replay import CHANNELS
from muse_mycobot.types import EEGWindow, SignalQuality


def validate_window(window: EEGWindow) -> SignalQuality:
    samples = np.asarray(window.samples_uv)
    times = np.asarray(window.sample_times_s)
    if not np.isfinite(window.sample_rate_hz) or window.sample_rate_hz <= 0:
        return SignalQuality.NONFINITE
    if not np.isfinite(window.start_time_s) or not np.isfinite(window.end_time_s):
        return SignalQuality.NONFINITE
    expected_samples = round(window.sample_rate_hz)
    if (
        samples.ndim != 2
        or samples.shape[0] != len(window.channel_names)
        or samples.shape[1] != expected_samples
        or times.ndim != 1
        or len(times) != samples.shape[1]
    ):
        return SignalQuality.MISSING
    if tuple(window.channel_names) != CHANNELS:
        return SignalQuality.MISSING
    if not np.isfinite(samples).all() or not np.isfinite(times).all():
        return SignalQuality.NONFINITE
    if np.any(np.std(samples, axis=1) <= 1e-9):
        return SignalQuality.FLAT

    expected_interval = 1.0 / window.sample_rate_hz
    intervals = np.diff(times)
    if (
        not np.isclose(times[0], window.start_time_s, atol=expected_interval * 0.1)
        or np.any(intervals <= 0)
        or np.any(np.abs(intervals - expected_interval) > expected_interval * 0.1)
        or not np.isclose(
            window.end_time_s - window.start_time_s,
            1.0,
            atol=expected_interval * 0.1,
        )
    ):
        return SignalQuality.DISCONTINUOUS
    return SignalQuality.VALID


def relative_alpha_power(window: EEGWindow) -> tuple[float, SignalQuality]:
    quality = validate_window(window)
    if quality != SignalQuality.VALID:
        return 0.0, quality

    sample_count = window.samples_uv.shape[1]
    frequencies = np.fft.rfftfreq(sample_count, d=1.0 / window.sample_rate_hz)
    power = np.abs(np.fft.rfft(window.samples_uv, axis=1)) ** 2
    total_band = (frequencies >= 4) & (frequencies <= 30)
    alpha_band = (frequencies >= 8) & (frequencies <= 13)
    ratios = []
    for channel in ("TP9", "TP10"):
        channel_power = power[window.channel_names.index(channel)]
        denominator = channel_power[total_band].sum()
        if denominator <= 0:
            return 0.0, SignalQuality.FLAT
        ratios.append(channel_power[alpha_band].sum() / denominator)
    return float(np.mean(ratios)), SignalQuality.VALID
