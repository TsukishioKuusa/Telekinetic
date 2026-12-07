from pathlib import Path
from dataclasses import replace

import numpy as np

from muse_mycobot.acquisition.replay import read_windows
from muse_mycobot.decoding.decoder import AlphaDecoder
from muse_mycobot.decoding.signal import relative_alpha_power, validate_window
from muse_mycobot.types import SignalQuality

FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_eeg.csv"


def test_alpha_decoder_separates_idle_and_synthetic_alpha_windows():
    windows = list(read_windows(FIXTURE))
    scores = [relative_alpha_power(window)[0] for window in windows]
    decoder = AlphaDecoder(score_threshold=0.35)
    assert scores[0] < 0.35
    assert scores[2] > 0.35
    assert decoder.decode(windows[0]).intent.value == "NO_COMMAND"
    assert decoder.decode(windows[2]).intent.value == "REQUEST_DEMO_POSE"


def test_window_validator_flags_discontinuous_sample_timing():
    window = list(read_windows(FIXTURE))[0]
    times = window.sample_times_s.copy()
    times[100:] += 0.01
    assert validate_window(replace(window, sample_times_s=times)) == SignalQuality.DISCONTINUOUS


def test_window_validator_flags_nonfinite_signal():
    window = list(read_windows(FIXTURE))[0]
    samples = window.samples_uv.copy()
    samples[0, 0] = np.nan
    assert validate_window(replace(window, samples_uv=samples)) == SignalQuality.NONFINITE


def test_window_validator_flags_missing_and_flat_signal():
    window = list(read_windows(FIXTURE))[0]
    assert validate_window(replace(window, samples_uv=window.samples_uv[:, :-1])) == SignalQuality.MISSING
    assert validate_window(replace(window, samples_uv=window.samples_uv * 0)) == SignalQuality.FLAT
